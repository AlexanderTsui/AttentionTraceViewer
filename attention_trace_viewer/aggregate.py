from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import torch

from .schemas import (
    AGGREGATE_DATASET_KIND,
    AGGREGATE_SCHEMA_VERSION,
    load_payload,
    save_payload,
)


def _safe_mean(sum_tensor: torch.Tensor, count_tensor: torch.Tensor) -> torch.Tensor:
    mean = torch.zeros_like(sum_tensor, dtype=torch.float32)
    valid = count_tensor > 0
    if sum_tensor.ndim == 2:
        mean[valid] = sum_tensor[valid] / count_tensor[valid].unsqueeze(-1)
    else:
        mean[valid] = sum_tensor[valid] / count_tensor[valid]
        mean[~valid] = float("nan")
    return mean


def _safe_std(
    sum_tensor: torch.Tensor,
    sumsq_tensor: torch.Tensor,
    count_tensor: torch.Tensor,
) -> torch.Tensor:
    mean = _safe_mean(sum_tensor, count_tensor)
    second_moment = torch.zeros_like(sum_tensor, dtype=torch.float32)
    valid = count_tensor > 0
    if sum_tensor.ndim == 2:
        second_moment[valid] = (
            sumsq_tensor[valid] / count_tensor[valid].unsqueeze(-1)
        )
    else:
        second_moment[valid] = sumsq_tensor[valid] / count_tensor[valid]
        second_moment[~valid] = float("nan")
    variance = torch.clamp(second_moment - mean.square(), min=0.0)
    std = torch.sqrt(variance)
    if sum_tensor.ndim == 2:
        std[~valid] = 0.0
    return std


@dataclass
class _LayerAccumulator:
    row_sum: torch.Tensor
    row_sumsq: torch.Tensor
    count: torch.Tensor
    prefix_sum: torch.Tensor
    prefix_sumsq: torch.Tensor
    source_sum: torch.Tensor
    source_count: torch.Tensor
    event_frame_sum: torch.Tensor
    event_frame_count: torch.Tensor
    step_idx_sum: torch.Tensor
    step_idx_count: torch.Tensor
    local_step_idx_sum: torch.Tensor
    local_step_idx_count: torch.Tensor


class PositionAttentionMeanCollector:
    """
    Aggregate position-wise attention rows online across many samples.
    """

    def __init__(
        self,
        *,
        method: str,
        num_shape_tokens: int,
        traced_layers: Iterable[str],
        sample_idx: int = 0,
        row_dtype: torch.dtype = torch.float16,
    ) -> None:
        self.method = str(method)
        self.num_shape_tokens = int(num_shape_tokens)
        self.traced_layers = tuple(str(layer) for layer in traced_layers)
        self._traced_layer_set = set(self.traced_layers)
        self.sample_idx = int(sample_idx)
        self.row_dtype = row_dtype

        self._layers: dict[str, _LayerAccumulator] = {
            layer_key: self._make_layer_accumulator() for layer_key in self.traced_layers
        }
        self._current_frame: Optional[dict[str, Any]] = None
        self._sample_active = False
        self._sample_seen_positions: set[int] = set()
        self._sample_frame_idx = 0
        self._total_samples = 0

    def _make_layer_accumulator(self) -> _LayerAccumulator:
        num_tokens = self.num_shape_tokens
        return _LayerAccumulator(
            row_sum=torch.zeros((num_tokens, num_tokens), dtype=torch.float32),
            row_sumsq=torch.zeros((num_tokens, num_tokens), dtype=torch.float32),
            count=torch.zeros((num_tokens,), dtype=torch.float32),
            prefix_sum=torch.zeros((num_tokens,), dtype=torch.float32),
            prefix_sumsq=torch.zeros((num_tokens,), dtype=torch.float32),
            source_sum=torch.zeros((num_tokens,), dtype=torch.float32),
            source_count=torch.zeros((num_tokens,), dtype=torch.float32),
            event_frame_sum=torch.zeros((num_tokens,), dtype=torch.float32),
            event_frame_count=torch.zeros((num_tokens,), dtype=torch.float32),
            step_idx_sum=torch.zeros((num_tokens,), dtype=torch.float32),
            step_idx_count=torch.zeros((num_tokens,), dtype=torch.float32),
            local_step_idx_sum=torch.zeros((num_tokens,), dtype=torch.float32),
            local_step_idx_count=torch.zeros((num_tokens,), dtype=torch.float32),
        )

    def begin_sample(self) -> None:
        if self._current_frame is not None:
            raise RuntimeError("Cannot begin a new sample while a frame is still open.")
        if self._sample_active:
            raise RuntimeError("begin_sample() was called twice without end_sample().")
        self._sample_active = True
        self._sample_seen_positions.clear()
        self._sample_frame_idx = 0
        self._total_samples += 1

    def end_sample(self) -> None:
        if self._current_frame is not None:
            raise RuntimeError("Cannot end sample while a frame is still open.")
        self._sample_active = False
        self._sample_seen_positions.clear()
        self._sample_frame_idx = 0

    def abort_sample(self) -> None:
        self._current_frame = None
        self._sample_active = False
        self._sample_seen_positions.clear()
        self._sample_frame_idx = 0

    def is_layer_enabled(self, layer_key: str) -> bool:
        return layer_key in self._traced_layer_set

    def start_frame(
        self,
        *,
        metadata: dict[str, Any],
        target_positions: torch.Tensor,
    ) -> None:
        if self._current_frame is not None:
            raise RuntimeError("Cannot start a new frame before finishing the current frame.")
        if not self._sample_active:
            self.begin_sample()
        self._current_frame = {
            "metadata": dict(metadata),
            "target_positions": self._to_cpu_long(target_positions),
            "source_query_positions": None,
            "layer_rows": {},
            "layer_prefix_mass": {},
            "event_frame_idx": int(self._sample_frame_idx),
        }
        self._sample_frame_idx += 1

    def record_layer_rows(
        self,
        *,
        layer_key: str,
        shape_rows: torch.Tensor,
        prefix_mass: torch.Tensor,
        source_query_positions: torch.Tensor,
    ) -> None:
        if self._current_frame is None:
            raise RuntimeError("No active frame. Call start_frame() first.")
        if not self.is_layer_enabled(layer_key):
            return
        target_positions = self._current_frame["target_positions"]
        if shape_rows.ndim != 2:
            raise ValueError(
                f"shape_rows must be rank-2, got shape {tuple(shape_rows.shape)}"
            )
        if shape_rows.shape[0] != target_positions.shape[0]:
            raise ValueError(
                "shape_rows must align with current target_positions, "
                f"got {shape_rows.shape[0]} rows for {target_positions.shape[0]} targets."
            )
        if prefix_mass.ndim != 1 or prefix_mass.shape[0] != target_positions.shape[0]:
            raise ValueError(
                "prefix_mass must be rank-1 and align with target_positions, "
                f"got shape {tuple(prefix_mass.shape)}"
            )
        source_cpu = self._to_cpu_long(source_query_positions)
        existing_source = self._current_frame["source_query_positions"]
        if existing_source is None:
            self._current_frame["source_query_positions"] = source_cpu
        elif not torch.equal(existing_source, source_cpu):
            raise ValueError("Inconsistent source_query_positions for the same frame.")

        self._current_frame["layer_rows"][layer_key] = shape_rows.detach().to(
            device="cpu",
            dtype=torch.float32,
        )
        self._current_frame["layer_prefix_mass"][layer_key] = prefix_mass.detach().to(
            device="cpu",
            dtype=torch.float32,
        )

    def finish_frame(
        self,
        *,
        shape_token_ids: torch.Tensor,
        updated_positions: Optional[torch.Tensor] = None,
    ) -> None:
        del shape_token_ids
        if self._current_frame is None:
            raise RuntimeError("No active frame to finish.")

        frame = self._current_frame
        target_positions = frame["target_positions"]
        if frame["source_query_positions"] is None:
            frame["source_query_positions"] = torch.full(
                target_positions.shape,
                fill_value=-1,
                dtype=torch.long,
            )
        updated = (
            torch.empty((0,), dtype=torch.long)
            if updated_positions is None
            else self._to_cpu_long(updated_positions)
        )
        if updated.numel() == 0:
            self._current_frame = None
            return

        row_lookup = {
            int(position): row_idx for row_idx, position in enumerate(target_positions.tolist())
        }
        selected_positions: list[int] = []
        selected_row_indices: list[int] = []
        for position in updated.tolist():
            position_int = int(position)
            if position_int in self._sample_seen_positions:
                continue
            row_idx = row_lookup.get(position_int)
            if row_idx is None:
                continue
            self._sample_seen_positions.add(position_int)
            selected_positions.append(position_int)
            selected_row_indices.append(int(row_idx))

        if not selected_positions:
            self._current_frame = None
            return

        position_tensor = torch.tensor(selected_positions, dtype=torch.long)
        row_index_tensor = torch.tensor(selected_row_indices, dtype=torch.long)
        source_rows = frame["source_query_positions"].index_select(0, row_index_tensor).to(
            dtype=torch.float32
        )
        event_frame_idx = float(frame["event_frame_idx"])
        metadata = frame["metadata"]
        step_idx = metadata.get("step_idx")
        local_step_idx = metadata.get("local_step_idx")
        event_frame_values = torch.full(
            (position_tensor.shape[0],),
            fill_value=event_frame_idx,
            dtype=torch.float32,
        )
        ones = torch.ones((position_tensor.shape[0],), dtype=torch.float32)

        for layer_key, rows_cpu in frame["layer_rows"].items():
            layer = self._layers[layer_key]
            selected_rows = rows_cpu.index_select(0, row_index_tensor)
            selected_prefix = frame["layer_prefix_mass"][layer_key].index_select(
                0,
                row_index_tensor,
            )

            layer.row_sum.index_add_(0, position_tensor, selected_rows)
            layer.row_sumsq.index_add_(0, position_tensor, selected_rows.square())
            layer.count.index_add_(0, position_tensor, ones)
            layer.prefix_sum.index_add_(0, position_tensor, selected_prefix)
            layer.prefix_sumsq.index_add_(0, position_tensor, selected_prefix.square())
            layer.source_sum.index_add_(0, position_tensor, source_rows)
            layer.source_count.index_add_(0, position_tensor, ones)
            layer.event_frame_sum.index_add_(0, position_tensor, event_frame_values)
            layer.event_frame_count.index_add_(0, position_tensor, ones)
            if step_idx is not None:
                layer.step_idx_sum.index_add_(
                    0,
                    position_tensor,
                    torch.full_like(ones, fill_value=float(step_idx)),
                )
                layer.step_idx_count.index_add_(0, position_tensor, ones)
            if local_step_idx is not None:
                layer.local_step_idx_sum.index_add_(
                    0,
                    position_tensor,
                    torch.full_like(ones, fill_value=float(local_step_idx)),
                )
                layer.local_step_idx_count.index_add_(0, position_tensor, ones)

        self._current_frame = None

    def finalize(self, *, metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if self._current_frame is not None:
            raise RuntimeError("Cannot finalize while a frame is still open.")

        payload_layers: dict[str, dict[str, torch.Tensor]] = {}
        for layer_key in self.traced_layers:
            layer = self._layers[layer_key]
            payload_layers[layer_key] = {
                "mean_rows": _safe_mean(layer.row_sum, layer.count).to(dtype=self.row_dtype),
                "std_rows": _safe_std(layer.row_sum, layer.row_sumsq, layer.count).to(
                    dtype=self.row_dtype
                ),
                "counts": layer.count.round().to(dtype=torch.int32),
                "mean_prefix_mass": _safe_mean(layer.prefix_sum, layer.count),
                "std_prefix_mass": _safe_std(
                    layer.prefix_sum,
                    layer.prefix_sumsq,
                    layer.count,
                ),
                "mean_source_query_position": _safe_mean(layer.source_sum, layer.source_count),
                "mean_event_frame_idx": _safe_mean(
                    layer.event_frame_sum,
                    layer.event_frame_count,
                ),
                "mean_step_idx": _safe_mean(layer.step_idx_sum, layer.step_idx_count),
                "mean_local_step_idx": _safe_mean(
                    layer.local_step_idx_sum,
                    layer.local_step_idx_count,
                ),
            }

        return {
            "schema_version": AGGREGATE_SCHEMA_VERSION,
            "dataset_kind": AGGREGATE_DATASET_KIND,
            "method": self.method,
            "num_shape_tokens": self.num_shape_tokens,
            "traced_layers": list(self.traced_layers),
            "sample_count": int(self._total_samples),
            "metadata": {} if metadata is None else dict(metadata),
            "layers": payload_layers,
        }

    @staticmethod
    def save(payload: dict[str, Any], path: str | Path) -> Path:
        return save_payload(payload, path)

    @staticmethod
    def load(path: str | Path) -> dict[str, Any]:
        return load_payload(path)

    @staticmethod
    def _to_cpu_long(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().to(device="cpu", dtype=torch.long).view(-1)
