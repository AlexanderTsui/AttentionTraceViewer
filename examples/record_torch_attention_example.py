from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attention_trace_viewer import (  # noqa: E402
    AttentionTraceCollector,
    AttentionTraceContext,
    PositionAttentionMeanCollector,
    record_self_attention_trace,
)


class ToySelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        collector: AttentionTraceCollector | PositionAttentionMeanCollector | None = None,
        trace_context: AttentionTraceContext | None = None,
        layer_key: str | None = None,
    ) -> torch.Tensor:
        batch, seq_len, embed_dim = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        record_self_attention_trace(
            collector=collector,
            trace_context=trace_context,
            layer_key=layer_key,
            q=q,
            k=k,
            is_causal=True,
        )

        y = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, embed_dim)
        return self.out_proj(y)


class ToyTransformer(nn.Module):
    def __init__(self, *, vocab_size: int, embed_dim: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.ModuleList(
            [ToySelfAttention(embed_dim=embed_dim, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        collector: AttentionTraceCollector | PositionAttentionMeanCollector | None = None,
        trace_context: AttentionTraceContext | None = None,
    ) -> torch.Tensor:
        x = self.token_embed(token_ids)
        for layer_idx, layer in enumerate(self.layers):
            x = x + layer(
                x,
                collector=collector,
                trace_context=trace_context,
                layer_key=f"layer_{layer_idx:02d}",
            )
        return self.norm(x)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate model-agnostic example attention trace payloads."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str((REPO_ROOT / "example_output").resolve()),
    )
    parser.add_argument("--num-tokens", type=int, default=20)
    parser.add_argument("--wrap-width", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _build_sample_tokens(sample_idx: int, num_tokens: int, vocab_size: int) -> torch.Tensor:
    base = torch.arange(num_tokens, dtype=torch.long)
    return (base + sample_idx * 3) % vocab_size


def _run_single_trace(
    *,
    model: ToyTransformer,
    token_ids: torch.Tensor,
    collector: AttentionTraceCollector | PositionAttentionMeanCollector,
    unresolved_token_id: int,
) -> torch.Tensor:
    num_tokens = int(token_ids.shape[0])
    visible_ids = torch.full((num_tokens,), unresolved_token_id, dtype=torch.long)
    for step in range(num_tokens):
        current_ids = token_ids[: step + 1].unsqueeze(0)
        positions = torch.arange(step + 1, dtype=torch.long)
        trace_context = AttentionTraceContext(
            query_positions=positions,
            key_positions=positions,
            active_query_row_indices=torch.tensor([step], dtype=torch.long),
        )
        collector.start_frame(
            metadata={"step_idx": step},
            target_positions=torch.tensor([step], dtype=torch.long),
        )
        _ = model(
            current_ids,
            collector=collector,
            trace_context=trace_context,
        )
        visible_ids[step] = token_ids[step]
        collector.finish_frame(
            shape_token_ids=visible_ids.clone(),
            updated_positions=torch.tensor([step], dtype=torch.long),
        )
    return visible_ids


def generate_example_artifacts(
    *,
    output_dir: Path,
    num_tokens: int,
    wrap_width: int,
    num_samples: int,
    seed: int,
) -> dict[str, Path]:
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    if wrap_width <= 0:
        raise ValueError(f"wrap_width must be positive, got {wrap_width}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    torch.manual_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = ToyTransformer(vocab_size=128, embed_dim=16, num_heads=4, num_layers=2).eval()
    unresolved_token_id = -1
    traced_layers = [f"layer_{idx:02d}" for idx in range(len(model.layers))]

    raw_collector = AttentionTraceCollector(
        method="toy_ar",
        num_shape_tokens=num_tokens,
        traced_layers=traced_layers,
        row_dtype=torch.float32,
    )
    raw_tokens = _build_sample_tokens(0, num_tokens, 128)
    final_ids = _run_single_trace(
        model=model,
        token_ids=raw_tokens,
        collector=raw_collector,
        unresolved_token_id=unresolved_token_id,
    )
    raw_payload = raw_collector.finalize(
        metadata={
            "prompt": "Toy autoregressive attention trace",
            "wrap_width": wrap_width,
            "unresolved_token_id": unresolved_token_id,
            "viewer_label": "Toy raw trace",
        }
    )
    raw_payload["final_shape_ids"] = final_ids
    raw_path = AttentionTraceCollector.save(raw_payload, output_dir / "toy_attention_trace.pt")

    aggregate_collector = PositionAttentionMeanCollector(
        method="toy_ar",
        num_shape_tokens=num_tokens,
        traced_layers=traced_layers,
        row_dtype=torch.float32,
    )
    for sample_idx in range(num_samples):
        aggregate_collector.begin_sample()
        try:
            _run_single_trace(
                model=model,
                token_ids=_build_sample_tokens(sample_idx, num_tokens, 128),
                collector=aggregate_collector,
                unresolved_token_id=unresolved_token_id,
            )
        finally:
            aggregate_collector.end_sample()

    aggregate_payload = aggregate_collector.finalize(
        metadata={
            "prompt": "Toy aggregated attention trace",
            "wrap_width": wrap_width,
            "unresolved_token_id": unresolved_token_id,
            "viewer_label": "Toy aggregate trace",
        }
    )
    aggregate_path = PositionAttentionMeanCollector.save(
        aggregate_payload,
        output_dir / "toy_attention_mean.pt",
    )
    return {
        "raw_trace": raw_path,
        "aggregate_trace": aggregate_path,
    }


def main() -> None:
    args = _parse_args()
    outputs = generate_example_artifacts(
        output_dir=Path(args.output_dir).expanduser().resolve(),
        num_tokens=int(args.num_tokens),
        wrap_width=int(args.wrap_width),
        num_samples=int(args.num_samples),
        seed=int(args.seed),
    )
    print("Generated example artifacts:")
    for label, path in outputs.items():
        print(f"  {label}: {path}")
    print("\nOpen them with:")
    print(
        "  python -m attention_trace_viewer "
        f"--trace-path {outputs['raw_trace']} --trace-path {outputs['aggregate_trace']}"
    )


if __name__ == "__main__":
    main()
