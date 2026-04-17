import subprocess
import sys
from pathlib import Path

from attention_trace_viewer.viewer import build_attention_viewer_dataset, extract_attention_map


def test_example_script_generates_viewer_compatible_payloads(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "examples" / "record_torch_attention_example.py"

    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--output-dir",
            str(tmp_path),
            "--num-tokens",
            "12",
            "--wrap-width",
            "4",
            "--num-samples",
            "3",
        ],
        cwd=repo_root,
        check=True,
    )

    raw_path = tmp_path / "toy_attention_trace.pt"
    aggregate_path = tmp_path / "toy_attention_mean.pt"
    raw_dataset = build_attention_viewer_dataset(raw_path)
    aggregate_dataset = build_attention_viewer_dataset(aggregate_path)

    assert raw_dataset.summary["grid_rows"] == 3
    assert aggregate_dataset.summary["aggregate"] is True

    raw_attention = extract_attention_map(raw_dataset, token_id=0, layer_key="layer_00")
    aggregate_attention = extract_attention_map(
        aggregate_dataset,
        token_id=0,
        layer_key="layer_00",
    )

    assert raw_attention["sampled"] is True
    assert aggregate_attention["aggregate"] is True
