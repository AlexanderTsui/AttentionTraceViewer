import json
import threading
from pathlib import Path
from urllib.request import urlopen

import torch

from attention_trace_viewer.server import (
    AttentionViewerHandler,
    ThreadingHTTPServer,
    ViewerStore,
)


def _make_payload(num_tokens: int = 9) -> dict[str, object]:
    shape_ids = torch.full((num_tokens,), -1, dtype=torch.long)
    shape_ids[0] = 5
    return {
        "schema_version": 1,
        "method": "toy_ar",
        "num_shape_tokens": num_tokens,
        "traced_layers": ["layer_00"],
        "sample_idx": 0,
        "metadata": {
            "wrap_width": 3,
            "unresolved_token_id": -1,
            "prompt": "server test",
            "viewer_label": "Server Test Trace",
        },
        "frames": [
            {
                "frame_idx": 0,
                "metadata": {"step_idx": 0},
                "target_positions": torch.tensor([0], dtype=torch.long),
                "source_query_positions": torch.tensor([0], dtype=torch.long),
                "updated_positions": torch.tensor([0], dtype=torch.long),
                "shape_token_ids": shape_ids,
                "layer_rows": {"layer_00": torch.zeros((1, num_tokens), dtype=torch.float32)},
                "layer_prefix_mass": {"layer_00": torch.zeros((1,), dtype=torch.float32)},
            }
        ],
    }


def test_viewer_store_loads_and_deduplicates_dataset_ids(tmp_path: Path) -> None:
    path = tmp_path / "trace.pt"
    torch.save(_make_payload(), path)

    store = ViewerStore()
    dataset_a = store.add_trace_path(path)
    dataset_b = store.add_trace_path(path)

    listed = store.list_datasets()
    assert len(listed) == 2
    assert dataset_a.dataset_id != dataset_b.dataset_id
    assert listed[0]["label"] == "Server Test Trace"


def test_viewer_store_accepts_uploaded_payload(tmp_path: Path) -> None:
    path = tmp_path / "trace.pt"
    torch.save(_make_payload(), path)

    store = ViewerStore()
    dataset = store.save_upload_and_add(
        filename="uploaded_trace.pt",
        content=path.read_bytes(),
    )

    assert dataset.summary["num_shape_tokens"] == 9
    assert store.get_dataset(dataset.dataset_id).label == "Server Test Trace"


def test_http_api_lists_datasets(tmp_path: Path) -> None:
    path = tmp_path / "trace.pt"
    torch.save(_make_payload(), path)

    store = ViewerStore()
    dataset = store.add_trace_path(path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), AttentionViewerHandler)
    server.store = store  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/api/datasets") as response:
            payload = json.load(response)
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert payload["datasets"][0]["dataset_id"] == dataset.dataset_id
    assert payload["datasets"][0]["label"] == "Server Test Trace"
