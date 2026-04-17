from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from .schemas import (
    AGGREGATE_DATASET_KIND,
    compute_grid_rows,
    load_payload,
    resolve_wrap_width,
)


@dataclass(frozen=True)
class SamplingEvent:
    token_id: int
    frame_idx: int
    row_index: int
    source_query_position: int


@dataclass
class AttentionViewerDataset:
    dataset_id: str
    label: str
    path: Path
    payload: dict[str, Any]
    summary: dict[str, Any]
    sampling_events: dict[int, SamplingEvent]

    def index_entry(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "label": self.label,
            "method": self.summary["method"],
            "path": self.summary["path"],
            "prompt": self.summary.get("prompt"),
            "traced_layers": list(self.summary["traced_layers"]),
            "total_frames": int(self.summary["total_frames"]),
            "num_shape_tokens": int(self.summary["num_shape_tokens"]),
            "wrap_width": int(self.summary["wrap_width"]),
            "grid_rows": int(self.summary["grid_rows"]),
        }


def build_attention_viewer_dataset(
    trace_path: str | Path,
    *,
    dataset_id: Optional[str] = None,
    label: Optional[str] = None,
) -> AttentionViewerDataset:
    path = Path(trace_path).expanduser().resolve()
    payload = load_payload(path)
    metadata = dict(payload.get("metadata") or {})
    num_shape_tokens = int(payload["num_shape_tokens"])
    if num_shape_tokens <= 0:
        raise ValueError(f"num_shape_tokens must be positive, got {num_shape_tokens}")
    wrap_width = resolve_wrap_width(metadata)

    if _is_aggregate_payload(payload):
        return _build_aggregate_viewer_dataset(
            path=path,
            payload=payload,
            dataset_id=dataset_id,
            label=label,
            metadata=metadata,
            wrap_width=wrap_width,
        )

    method = str(payload["method"])
    dataset_id = _sanitize_id(dataset_id or f"{path.stem}-{method}")
    label = label or metadata.get("viewer_label") or _default_label(path, method)
    frames = payload["frames"]
    sampling_events: dict[int, SamplingEvent] = {}
    frame_summaries: list[dict[str, Any]] = []
    unresolved_token_id = int(metadata.get("unresolved_token_id", -1))

    for frame_idx, frame in enumerate(frames):
        target_positions = _tensor_to_int_list(frame["target_positions"])
        updated_positions = _tensor_to_int_list(frame["updated_positions"])
        source_query_positions = _tensor_to_int_list(frame["source_query_positions"])
        shape_token_ids = _tensor_to_int_list(frame["shape_token_ids"])
        row_lookup = {position: row_idx for row_idx, position in enumerate(target_positions)}

        updated_token_ids = _resolve_updated_token_ids(
            shape_token_ids=shape_token_ids,
            updated_positions=updated_positions,
            unresolved_token_id=unresolved_token_id,
        )
        for position in updated_positions:
            if position not in sampling_events and position in row_lookup:
                row_idx = row_lookup[position]
                sampling_events[position] = SamplingEvent(
                    token_id=int(position),
                    frame_idx=int(frame_idx),
                    row_index=int(row_idx),
                    source_query_position=int(source_query_positions[row_idx]),
                )

        frame_metadata = dict(frame["metadata"])
        block_start = _optional_int(frame_metadata.get("block_start"))
        block_end = _optional_int(frame_metadata.get("block_end"))
        step_idx = _optional_int(frame_metadata.get("step_idx"))
        local_step_idx = _optional_int(frame_metadata.get("local_step_idx"))
        if "focus_row" in frame_metadata:
            focus_row = _optional_int(frame_metadata.get("focus_row"))
        else:
            focus_row = _resolve_focus_row(
                target_positions=target_positions,
                block_start=block_start,
                step_idx=step_idx,
                wrap_width=wrap_width,
            )
        frame_summaries.append(
            {
                "frame_idx": int(frame_idx),
                "focus_row": focus_row,
                "target_positions": target_positions,
                "updated_positions": updated_positions,
                "updated_token_ids": updated_token_ids,
                "step_idx": step_idx,
                "local_step_idx": local_step_idx,
                "block_start": block_start,
                "block_end": block_end,
                "guidance_step_idx": _optional_int(frame_metadata.get("guidance_step_idx")),
                "guidance_total_steps": _optional_int(frame_metadata.get("guidance_total_steps")),
            }
        )

    summary = {
        "dataset_id": dataset_id,
        "label": label,
        "path": str(path),
        "method": method,
        "prompt": metadata.get("prompt"),
        "num_shape_tokens": num_shape_tokens,
        "wrap_width": wrap_width,
        "grid_rows": compute_grid_rows(num_shape_tokens, wrap_width),
        "block_size": int(metadata.get("block_size", wrap_width)),
        "unresolved_token_id": unresolved_token_id,
        "traced_layers": [str(layer) for layer in payload["traced_layers"]],
        "total_frames": len(frame_summaries),
        "frames": frame_summaries,
    }
    return AttentionViewerDataset(
        dataset_id=dataset_id,
        label=label,
        path=path,
        payload=payload,
        summary=summary,
        sampling_events=sampling_events,
    )


def extract_attention_map(
    dataset: AttentionViewerDataset,
    *,
    token_id: int,
    layer_key: str,
) -> dict[str, Any]:
    if _is_aggregate_payload(dataset.payload):
        return _extract_aggregate_attention_map(
            dataset,
            token_id=token_id,
            layer_key=layer_key,
        )
    token_id = int(token_id)
    if not 0 <= token_id < int(dataset.summary["num_shape_tokens"]):
        raise ValueError(
            f"token_id must be in [0, {dataset.summary['num_shape_tokens'] - 1}], got {token_id}"
        )
    if layer_key not in dataset.payload["traced_layers"]:
        raise ValueError(
            f"Unknown layer {layer_key!r}; expected one of {dataset.payload['traced_layers']!r}"
        )
    event = dataset.sampling_events.get(token_id)
    if event is None:
        return {
            "sampled": False,
            "token_id": token_id,
            "layer_key": layer_key,
        }

    frame = dataset.payload["frames"][event.frame_idx]
    layer_rows = frame["layer_rows"][layer_key].to(dtype=torch.float32)
    if not 0 <= event.row_index < layer_rows.shape[0]:
        raise ValueError(
            f"Stored row_index={event.row_index} is out of range for frame {event.frame_idx}"
        )
    row = layer_rows[event.row_index].tolist()
    top_tokens = sorted(
        (
            {"token_id": int(index), "weight": float(weight)}
            for index, weight in enumerate(row)
        ),
        key=lambda item: item["weight"],
        reverse=True,
    )[:8]
    return {
        "sampled": True,
        "token_id": token_id,
        "layer_key": layer_key,
        "frame_idx": int(event.frame_idx),
        "row_index": int(event.row_index),
        "source_query_position": int(event.source_query_position),
        "target_position": token_id,
        "row": [float(value) for value in row],
        "max_weight": float(max(row) if row else 0.0),
        "top_tokens": top_tokens,
    }


def _tensor_to_int_list(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        return [int(item) for item in value.view(-1).tolist()]
    return [int(item) for item in value]


def _is_aggregate_payload(payload: dict[str, Any]) -> bool:
    return str(payload.get("dataset_kind") or "") == AGGREGATE_DATASET_KIND


def _build_aggregate_viewer_dataset(
    *,
    path: Path,
    payload: dict[str, Any],
    dataset_id: Optional[str],
    label: Optional[str],
    metadata: dict[str, Any],
    wrap_width: int,
) -> AttentionViewerDataset:
    method = str(payload["method"])
    dataset_id = _sanitize_id(dataset_id or f"{path.stem}-{method}")
    label = label or metadata.get("viewer_label") or _default_label(path, method)
    num_shape_tokens = int(payload["num_shape_tokens"])
    all_positions = list(range(num_shape_tokens))
    sample_count = int(payload.get("sample_count", 0))
    traced_layers = [str(layer) for layer in payload["traced_layers"]]
    first_layer = traced_layers[0] if traced_layers else None
    source_query_positions = None
    if first_layer is not None:
        first_layer_payload = payload["layers"][first_layer]
        source_query_positions = _tensor_to_int_list(
            torch.nan_to_num(
                first_layer_payload["mean_source_query_position"],
                nan=-1.0,
            ).round().to(dtype=torch.long)
        )
    if source_query_positions is None:
        source_query_positions = [-1] * len(all_positions)

    sampling_events = {
        position: SamplingEvent(
            token_id=int(position),
            frame_idx=0,
            row_index=int(position),
            source_query_position=int(source_query_positions[position]),
        )
        for position in all_positions
    }
    frame_summaries = [
        {
            "frame_idx": 0,
            "focus_row": None,
            "target_positions": list(all_positions),
            "updated_positions": list(all_positions),
            "updated_token_ids": list(all_positions),
            "step_idx": None,
            "local_step_idx": None,
            "block_start": None,
            "block_end": None,
            "guidance_step_idx": None,
            "guidance_total_steps": None,
        }
    ]
    summary = {
        "dataset_id": dataset_id,
        "label": label,
        "path": str(path),
        "method": method,
        "prompt": metadata.get("prompt"),
        "num_shape_tokens": num_shape_tokens,
        "wrap_width": wrap_width,
        "grid_rows": compute_grid_rows(num_shape_tokens, wrap_width),
        "block_size": int(metadata.get("block_size", wrap_width)),
        "unresolved_token_id": int(metadata.get("unresolved_token_id", -1)),
        "traced_layers": traced_layers,
        "total_frames": 1,
        "frames": frame_summaries,
        "aggregate": True,
        "sample_count": sample_count,
    }
    return AttentionViewerDataset(
        dataset_id=dataset_id,
        label=label,
        path=path,
        payload=payload,
        summary=summary,
        sampling_events=sampling_events,
    )


def _extract_aggregate_attention_map(
    dataset: AttentionViewerDataset,
    *,
    token_id: int,
    layer_key: str,
) -> dict[str, Any]:
    token_id = int(token_id)
    if not 0 <= token_id < int(dataset.summary["num_shape_tokens"]):
        raise ValueError(
            f"token_id must be in [0, {dataset.summary['num_shape_tokens'] - 1}], got {token_id}"
        )
    if layer_key not in dataset.payload["traced_layers"]:
        raise ValueError(
            f"Unknown layer {layer_key!r}; expected one of {dataset.payload['traced_layers']!r}"
        )
    layer_payload = dataset.payload["layers"][layer_key]
    counts = layer_payload["counts"].to(dtype=torch.int64)
    count = int(counts[token_id].item())
    if count <= 0:
        return {
            "sampled": False,
            "aggregate": True,
            "token_id": token_id,
            "layer_key": layer_key,
            "sample_count": int(dataset.summary.get("sample_count", 0)),
        }

    row = layer_payload["mean_rows"][token_id].to(dtype=torch.float32).tolist()
    top_tokens = sorted(
        (
            {"token_id": int(index), "weight": float(weight)}
            for index, weight in enumerate(row)
        ),
        key=lambda item: item["weight"],
        reverse=True,
    )[:8]
    mean_prefix_mass = layer_payload["mean_prefix_mass"][token_id]
    mean_source_query_position = layer_payload["mean_source_query_position"][token_id]
    mean_event_frame_idx = layer_payload["mean_event_frame_idx"][token_id]
    mean_step_idx = layer_payload["mean_step_idx"][token_id]
    mean_local_step_idx = layer_payload["mean_local_step_idx"][token_id]
    return {
        "sampled": True,
        "aggregate": True,
        "token_id": token_id,
        "layer_key": layer_key,
        "target_position": token_id,
        "row": [float(value) for value in row],
        "std_row": [
            float(value)
            for value in layer_payload["std_rows"][token_id].to(dtype=torch.float32).tolist()
        ],
        "max_weight": float(max(row) if row else 0.0),
        "top_tokens": top_tokens,
        "count": count,
        "sample_count": int(dataset.summary.get("sample_count", 0)),
        "mean_prefix_mass": (
            None if torch.isnan(mean_prefix_mass) else float(mean_prefix_mass.item())
        ),
        "mean_source_query_position": (
            None
            if torch.isnan(mean_source_query_position)
            else float(mean_source_query_position.item())
        ),
        "mean_event_frame_idx": (
            None if torch.isnan(mean_event_frame_idx) else float(mean_event_frame_idx.item())
        ),
        "mean_step_idx": None if torch.isnan(mean_step_idx) else float(mean_step_idx.item()),
        "mean_local_step_idx": (
            None if torch.isnan(mean_local_step_idx) else float(mean_local_step_idx.item())
        ),
    }


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def _resolve_focus_row(
    *,
    target_positions: list[int],
    block_start: Optional[int],
    step_idx: Optional[int],
    wrap_width: int,
) -> Optional[int]:
    if block_start is not None:
        return int(block_start) // int(wrap_width)
    if step_idx is not None:
        return int(step_idx) // int(wrap_width)
    if target_positions:
        return int(min(target_positions)) // int(wrap_width)
    return None


def _resolve_updated_token_ids(
    *,
    shape_token_ids: list[int],
    updated_positions: list[int],
    unresolved_token_id: int,
) -> list[int]:
    token_ids: list[int] = []
    for position in updated_positions:
        if 0 <= int(position) < len(shape_token_ids):
            token_ids.append(int(shape_token_ids[int(position)]))
        else:
            token_ids.append(int(unresolved_token_id))
    return token_ids


def _default_label(path: Path, method: str) -> str:
    method_label = method.upper()
    if path.parent.name == "raw" and path.parent.parent.name:
        return f"{path.parent.parent.name} / {method_label}"
    return f"{path.stem} / {method_label}"


def _sanitize_id(raw: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(raw))
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    cleaned = cleaned.strip("-")
    return cleaned or "trace"
