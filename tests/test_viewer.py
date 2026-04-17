from pathlib import Path

import torch

from attention_trace_viewer.aggregate import PositionAttentionMeanCollector
from attention_trace_viewer.viewer import build_attention_viewer_dataset, extract_attention_map


def _make_raw_payload() -> dict[str, object]:
    unresolved = -1
    num_tokens = 17
    wrap_width = 5
    shape_ids = torch.full((num_tokens,), unresolved, dtype=torch.long)
    shape_ids[0] = 11
    row0 = torch.zeros((1, num_tokens), dtype=torch.float32)
    row0[0, 7] = 0.5

    next_shape_ids = shape_ids.clone()
    next_shape_ids[6] = 22
    row1 = torch.zeros((1, num_tokens), dtype=torch.float32)
    row1[0, 0] = 0.75

    frames = [
        {
            "frame_idx": 0,
            "metadata": {"mode": "ar", "step_idx": 0},
            "target_positions": torch.tensor([0], dtype=torch.long),
            "source_query_positions": torch.tensor([0], dtype=torch.long),
            "updated_positions": torch.tensor([0], dtype=torch.long),
            "shape_token_ids": shape_ids,
            "layer_rows": {"layer_00": row0},
            "layer_prefix_mass": {"layer_00": torch.zeros((1,), dtype=torch.float32)},
        },
        {
            "frame_idx": 1,
            "metadata": {"mode": "ar", "step_idx": 6},
            "target_positions": torch.tensor([6], dtype=torch.long),
            "source_query_positions": torch.tensor([6], dtype=torch.long),
            "updated_positions": torch.tensor([6], dtype=torch.long),
            "shape_token_ids": next_shape_ids,
            "layer_rows": {"layer_00": row1},
            "layer_prefix_mass": {"layer_00": torch.zeros((1,), dtype=torch.float32)},
        },
    ]
    return {
        "schema_version": 1,
        "method": "toy_ar",
        "num_shape_tokens": num_tokens,
        "traced_layers": ["layer_00"],
        "sample_idx": 0,
        "metadata": {
            "wrap_width": wrap_width,
            "unresolved_token_id": unresolved,
            "prompt": "test raw",
        },
        "frames": frames,
        "final_shape_ids": next_shape_ids,
    }


def _make_aggregate_payload() -> dict[str, object]:
    num_tokens = 17
    mean_rows = torch.zeros((num_tokens, num_tokens), dtype=torch.float32)
    mean_rows[16, 4] = 0.75
    std_rows = torch.zeros_like(mean_rows)
    counts = torch.zeros((num_tokens,), dtype=torch.int32)
    counts[16] = 100
    prefix = torch.full((num_tokens,), float("nan"), dtype=torch.float32)
    prefix[16] = 0.125
    source = torch.full((num_tokens,), float("nan"), dtype=torch.float32)
    source[16] = 16.0

    return {
        "schema_version": 1,
        "dataset_kind": "aggregate_attention",
        "method": "toy_ar",
        "num_shape_tokens": num_tokens,
        "traced_layers": ["layer_00"],
        "sample_count": 100,
        "metadata": {
            "wrap_width": 5,
            "unresolved_token_id": -1,
            "prompt": "Mean attention over toy samples",
            "viewer_label": "Toy aggregate",
        },
        "layers": {
            "layer_00": {
                "mean_rows": mean_rows,
                "std_rows": std_rows,
                "counts": counts,
                "mean_prefix_mass": prefix,
                "std_prefix_mass": torch.zeros_like(prefix),
                "mean_source_query_position": source,
                "mean_event_frame_idx": torch.full_like(prefix, float("nan")),
                "mean_step_idx": torch.full_like(prefix, float("nan")),
                "mean_local_step_idx": torch.full_like(prefix, float("nan")),
            }
        },
    }


def test_build_attention_viewer_dataset_supports_arbitrary_grid(tmp_path: Path) -> None:
    path = tmp_path / "toy_attention_trace.pt"
    torch.save(_make_raw_payload(), path)

    dataset = build_attention_viewer_dataset(path)

    assert dataset.summary["num_shape_tokens"] == 17
    assert dataset.summary["wrap_width"] == 5
    assert dataset.summary["grid_rows"] == 4
    assert dataset.summary["frames"][1]["focus_row"] == 1
    assert dataset.summary["frames"][1]["updated_token_ids"] == [22]


def test_extract_attention_map_returns_sampling_frame_row(tmp_path: Path) -> None:
    path = tmp_path / "toy_attention_trace.pt"
    torch.save(_make_raw_payload(), path)

    dataset = build_attention_viewer_dataset(path)
    attention = extract_attention_map(dataset, token_id=6, layer_key="layer_00")

    assert attention["sampled"] is True
    assert attention["frame_idx"] == 1
    assert attention["source_query_position"] == 6
    assert attention["row"][0] == 0.75


def test_extract_attention_map_reports_unsampled_token(tmp_path: Path) -> None:
    path = tmp_path / "toy_attention_trace.pt"
    torch.save(_make_raw_payload(), path)

    dataset = build_attention_viewer_dataset(path)
    attention = extract_attention_map(dataset, token_id=9, layer_key="layer_00")

    assert attention == {
        "sampled": False,
        "token_id": 9,
        "layer_key": "layer_00",
    }


def test_build_attention_viewer_dataset_supports_aggregate_payload(tmp_path: Path) -> None:
    path = tmp_path / "toy_attention_mean.pt"
    torch.save(_make_aggregate_payload(), path)

    dataset = build_attention_viewer_dataset(path)
    attention = extract_attention_map(dataset, token_id=16, layer_key="layer_00")

    assert dataset.summary["aggregate"] is True
    assert dataset.summary["grid_rows"] == 4
    assert attention["aggregate"] is True
    assert attention["count"] == 100
    assert attention["row"][4] == 0.75
    assert attention["mean_prefix_mass"] == 0.125


def test_position_attention_mean_collector_aggregates_first_update_only() -> None:
    collector = PositionAttentionMeanCollector(
        method="toy_bd",
        num_shape_tokens=4,
        traced_layers=["layer_00"],
        row_dtype=torch.float32,
    )

    collector.begin_sample()
    collector.start_frame(
        metadata={"local_step_idx": 0},
        target_positions=torch.tensor([0, 1, 2, 3], dtype=torch.long),
    )
    collector.record_layer_rows(
        layer_key="layer_00",
        shape_rows=torch.tensor(
            [
                [0.1, 0.0, 0.0, 0.0],
                [0.2, 0.3, 0.0, 0.0],
                [0.0, 0.1, 0.4, 0.0],
                [0.0, 0.0, 0.2, 0.5],
            ],
            dtype=torch.float32,
        ),
        prefix_mass=torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=torch.float32),
        source_query_positions=torch.tensor([0, 1, 2, 3], dtype=torch.long),
    )
    collector.finish_frame(
        shape_token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        updated_positions=torch.tensor([1, 3], dtype=torch.long),
    )
    collector.start_frame(
        metadata={"local_step_idx": 1},
        target_positions=torch.tensor([0, 1, 2, 3], dtype=torch.long),
    )
    collector.record_layer_rows(
        layer_key="layer_00",
        shape_rows=torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.9, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.8, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ),
        prefix_mass=torch.zeros((4,), dtype=torch.float32),
        source_query_positions=torch.tensor([0, 1, 2, 3], dtype=torch.long),
    )
    collector.finish_frame(
        shape_token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
        updated_positions=torch.tensor([1, 3], dtype=torch.long),
    )
    collector.end_sample()

    payload = collector.finalize(metadata={"wrap_width": 2, "unresolved_token_id": -1})
    layer = payload["layers"]["layer_00"]

    assert layer["counts"].tolist() == [0, 1, 0, 1]
    assert torch.allclose(
        layer["mean_rows"][1],
        torch.tensor([0.2, 0.3, 0.0, 0.0], dtype=torch.float32),
    )
