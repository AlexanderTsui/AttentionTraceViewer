from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch


RAW_TRACE_SCHEMA_VERSION = 1
AGGREGATE_SCHEMA_VERSION = 1
AGGREGATE_DATASET_KIND = "aggregate_attention"
DEFAULT_WRAP_WIDTH = 32


def save_payload(payload: dict[str, Any], path: str | Path) -> Path:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    return output_path


def load_payload(path: str | Path) -> dict[str, Any]:
    return torch.load(
        Path(path).expanduser().resolve(),
        map_location="cpu",
        weights_only=False,
    )


def resolve_wrap_width(metadata: dict[str, Any]) -> int:
    wrap_width = int(metadata.get("wrap_width", DEFAULT_WRAP_WIDTH))
    if wrap_width <= 0:
        raise ValueError(f"wrap_width must be positive, got {wrap_width}")
    return wrap_width


def compute_grid_rows(num_shape_tokens: int, wrap_width: int) -> int:
    if num_shape_tokens < 0:
        raise ValueError(f"num_shape_tokens must be non-negative, got {num_shape_tokens}")
    if wrap_width <= 0:
        raise ValueError(f"wrap_width must be positive, got {wrap_width}")
    return max(1, math.ceil(num_shape_tokens / wrap_width))
