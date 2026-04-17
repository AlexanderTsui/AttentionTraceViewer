from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import torch

from .schemas import RAW_TRACE_SCHEMA_VERSION, load_payload, save_payload


@dataclass
class AttentionTraceContext:
    """
    Generic mapping between attention rows/columns and viewer token positions.

    Attributes:
        query_positions:
            Token-space positions for each query row in the attention matrix.
        key_positions:
            Token-space positions for each key column in the attention matrix.
            Values outside ``[0, num_shape_tokens)`` are treated as prefix/context
            positions and contribute to ``prefix_mass`` instead of the token grid.
        active_query_row_indices:
            Query row indices to record for the current event. For autoregressive
            generation this is often the newly generated token; for block updates it
            can be a whole slice of rows.
    """

    query_positions: torch.Tensor
    key_positions: torch.Tensor
    active_query_row_indices: torch.Tensor


class AttentionTraceCollector:
    """
    Record per-event attention rows in a model-agnostic payload format.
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

        self._frames: list[dict[str, Any]] = []
        self._current_frame: Optional[dict[str, Any]] = None

    def is_layer_enabled(self, layer_key: str) -> bool:
        return layer_key in self._traced_layer_set

    def start_frame(
        self,
        *,
        metadata: dict[str, Any],
        target_positions: torch.Tensor,
    ) -> None:
        if self._current_frame is not None:
            raise RuntimeError(
                "Cannot start a new attention-trace frame before finishing the current frame."
            )
        self._current_frame = {
            "frame_idx": len(self._frames),
            "metadata": dict(metadata),
            "target_positions": self._to_cpu_long(target_positions),
            "source_query_positions": None,
            "updated_positions": torch.empty(0, dtype=torch.long),
            "shape_token_ids": None,
            "layer_rows": {},
            "layer_prefix_mass": {},
        }

    def record_layer_rows(
        self,
        *,
        layer_key: str,
        shape_rows: torch.Tensor,
        prefix_mass: torch.Tensor,
        source_query_positions: torch.Tensor,
    ) -> None:
        if self._current_frame is None:
            raise RuntimeError("No active attention-trace frame. Call start_frame() first.")
        if not self.is_layer_enabled(layer_key):
            return
        if shape_rows.ndim != 2:
            raise ValueError(
                f"shape_rows must be rank-2, got shape {tuple(shape_rows.shape)}"
            )
        if prefix_mass.ndim != 1:
            raise ValueError(
                f"prefix_mass must be rank-1, got shape {tuple(prefix_mass.shape)}"
            )
        if shape_rows.shape[0] != prefix_mass.shape[0]:
            raise ValueError(
                "shape_rows and prefix_mass must agree on the number of active rows, "
                f"got {shape_rows.shape[0]} and {prefix_mass.shape[0]}"
            )
        target_positions = self._current_frame["target_positions"]
        if shape_rows.shape[0] != target_positions.shape[0]:
            raise ValueError(
                "Active attention rows must align with current frame target positions, "
                f"got {shape_rows.shape[0]} rows for {target_positions.shape[0]} targets."
            )

        self._current_frame["layer_rows"][layer_key] = shape_rows.detach().to(
            device="cpu",
            dtype=self.row_dtype,
        )
        self._current_frame["layer_prefix_mass"][layer_key] = prefix_mass.detach().to(
            device="cpu",
            dtype=torch.float32,
        )
        source_query_positions_cpu = self._to_cpu_long(source_query_positions)
        existing_source = self._current_frame["source_query_positions"]
        if existing_source is None:
            self._current_frame["source_query_positions"] = source_query_positions_cpu
        elif not torch.equal(existing_source, source_query_positions_cpu):
            raise ValueError(
                "Inconsistent source_query_positions recorded for the same frame."
            )

    def finish_frame(
        self,
        *,
        shape_token_ids: torch.Tensor,
        updated_positions: Optional[torch.Tensor] = None,
    ) -> None:
        if self._current_frame is None:
            raise RuntimeError("No active attention-trace frame to finish.")
        if self._current_frame["shape_token_ids"] is not None:
            raise RuntimeError("finish_frame() was called more than once for the same frame.")
        self._current_frame["shape_token_ids"] = self._to_cpu_long(shape_token_ids)
        if updated_positions is not None:
            self._current_frame["updated_positions"] = self._to_cpu_long(updated_positions)
        if self._current_frame["source_query_positions"] is None:
            self._current_frame["source_query_positions"] = torch.full(
                self._current_frame["target_positions"].shape,
                fill_value=-1,
                dtype=torch.long,
            )
        self._frames.append(self._current_frame)
        self._current_frame = None

    def finalize(self, *, metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if self._current_frame is not None:
            raise RuntimeError("Cannot finalize attention trace while a frame is still open.")
        return {
            "schema_version": RAW_TRACE_SCHEMA_VERSION,
            "method": self.method,
            "num_shape_tokens": self.num_shape_tokens,
            "traced_layers": list(self.traced_layers),
            "sample_idx": self.sample_idx,
            "metadata": {} if metadata is None else dict(metadata),
            "frames": list(self._frames),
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


def record_attention_rows_from_probs(
    *,
    collector: AttentionTraceCollector | None,
    trace_context: AttentionTraceContext | None,
    layer_key: str | None,
    attention_probs: torch.Tensor,
) -> None:
    """
    Project a full attention matrix into the viewer token grid and store it.

    Args:
        attention_probs:
            Tensor with shape ``(batch, heads, query_len, key_len)``.
    """

    if collector is None or trace_context is None or layer_key is None:
        return
    if not collector.is_layer_enabled(layer_key):
        return
    if attention_probs.ndim != 4:
        raise ValueError(
            f"attention_probs must have shape (B, H, Q, K), got {tuple(attention_probs.shape)}"
        )
    if not 0 <= collector.sample_idx < attention_probs.shape[0]:
        raise ValueError(
            "attention trace sample_idx="
            f"{collector.sample_idx} is out of range for batch size {attention_probs.shape[0]}"
        )

    head_avg = attention_probs[collector.sample_idx].mean(dim=0)
    query_positions = _to_device_long(trace_context.query_positions, head_avg.device)
    key_positions = _to_device_long(trace_context.key_positions, head_avg.device)
    active_query_row_indices = _to_device_long(
        trace_context.active_query_row_indices,
        head_avg.device,
    )

    if active_query_row_indices.numel() == 0:
        return
    if active_query_row_indices.min().item() < 0:
        raise ValueError("active_query_row_indices must be non-negative.")
    if active_query_row_indices.max().item() >= head_avg.shape[0]:
        raise ValueError(
            "active_query_row_indices exceed query length "
            f"{head_avg.shape[0]} for layer {layer_key!r}."
        )

    selected_rows = head_avg.index_select(0, active_query_row_indices)
    source_query_positions = query_positions.index_select(0, active_query_row_indices)

    valid_key_mask = (key_positions >= 0) & (key_positions < collector.num_shape_tokens)
    shape_rows = torch.zeros(
        (selected_rows.shape[0], collector.num_shape_tokens),
        dtype=selected_rows.dtype,
        device=selected_rows.device,
    )
    if bool(valid_key_mask.any().item()):
        valid_key_indices = valid_key_mask.nonzero(as_tuple=False).squeeze(-1)
        valid_shape_positions = key_positions.index_select(0, valid_key_indices)
        shape_rows[:, valid_shape_positions] = selected_rows.index_select(1, valid_key_indices)
    prefix_mass = selected_rows[:, ~valid_key_mask].sum(dim=1)

    collector.record_layer_rows(
        layer_key=layer_key,
        shape_rows=shape_rows,
        prefix_mass=prefix_mass,
        source_query_positions=source_query_positions,
    )


def record_self_attention_trace(
    *,
    collector: AttentionTraceCollector | None,
    trace_context: AttentionTraceContext | None,
    layer_key: str | None,
    q: torch.Tensor,
    k: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> None:
    """
    Convenience helper for instrumenting standard self-attention implementations.

    Args:
        q, k:
            Query and key tensors with shape ``(batch, heads, seq_len, head_dim)``.
    """

    if collector is None or trace_context is None or layer_key is None:
        return
    if not collector.is_layer_enabled(layer_key):
        return
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"q and k must have shape (B, H, Q, D), got {tuple(q.shape)} and {tuple(k.shape)}"
        )

    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(
        q.to(dtype=torch.float32),
        k.transpose(-1, -2).to(dtype=torch.float32),
    ) * scale

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.to(dtype=scores.dtype)
    if is_causal:
        q_len = scores.shape[-2]
        k_len = scores.shape[-1]
        causal_mask = torch.ones(
            (q_len, k_len),
            dtype=torch.bool,
            device=scores.device,
        ).triu(diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

    attention_probs = torch.softmax(scores, dim=-1)
    record_attention_rows_from_probs(
        collector=collector,
        trace_context=trace_context,
        layer_key=layer_key,
        attention_probs=attention_probs,
    )


def _to_device_long(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor.to(device=device, dtype=torch.long).view(-1)
