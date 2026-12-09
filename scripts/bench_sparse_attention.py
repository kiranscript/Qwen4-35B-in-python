"""GPU micro-benchmark of one Sparse-attention layer at decode (no model weights, no SSD).

Times ``SparseAttention.forward`` for a single token against a full KV cache. By default the call is captured in a
CUDA graph and replayed, so the number is GPU time without Python launch overhead (how the fast decode path runs
it); ``--eager`` times plain eager calls with CUDA events instead. Run it on two
commits to get a before/after, on mains power only (battery roughly halves GPU speed), under the GPU lock:

    flock -w 3600 ~/.cache/qwen4_ssd/gpu.lock python scripts/bench_sparse_attention.py --context 4608
"""

from __future__ import annotations

import argparse
import statistics
import sys

import torch

from qwen4_ssd import Qwen4Config, SparseAttentionState
from qwen4_ssd.model import RotaryEmbedding, SparseAttention


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--context", type=int, default=4608, help="tokens already in the KV cache")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--eager", action="store_true", help="time eager calls instead of graph replays")
    parser.add_argument("--layers", type=int, default=10, help="layers per token, used only for the ms/token line")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("CUDA is required", file=sys.stderr)
        return 1

    cfg = Qwen4Config()
    device = torch.device("cuda")
    dtype = torch.float16
    torch.manual_seed(0)
    layer = SparseAttention(cfg).to(device=device, dtype=dtype).eval()
    for param in layer.parameters():
        torch.nn.init.normal_(param, std=0.02)
    rotary = RotaryEmbedding(cfg).to(device)

    max_seq = args.context + 1
    groups = max_seq // cfg.indexer_compress_ratio
    ratio = cfg.indexer_compress_ratio
    state = SparseAttentionState(
        k_cache=torch.randn(cfg.num_key_value_heads, max_seq, cfg.head_dim, device=device, dtype=dtype),
        v_cache=torch.randn(cfg.num_key_value_heads, max_seq, cfg.head_dim, device=device, dtype=dtype),
        compressed_k_cache=torch.randn(groups, cfg.indexer_head_dim, device=device, dtype=dtype),
        tail_k=torch.zeros(ratio, cfg.indexer_head_dim, device=device, dtype=dtype),
        tail_cos=torch.zeros(ratio, cfg.rotary_dim, device=device, dtype=dtype),
        tail_sin=torch.zeros(ratio, cfg.rotary_dim, device=device, dtype=dtype),
    )
    x = torch.randn(1, cfg.hidden_size, device=device, dtype=dtype)
    cos, sin = rotary(torch.tensor([args.context], device=device), dtype=dtype)

    def step() -> None:
        with torch.inference_mode():
            layer(x, cos, sin, state, args.context)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    run = step
    if not args.eager:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        run = graph.replay
        for _ in range(args.warmup):
            run()
    times_ms: list[float] = []
    for _ in range(args.iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    median = statistics.median(times_ms)
    mode = "eager" if args.eager else "graph"
    print(f"layer from {sys.modules[SparseAttention.__module__].__file__}")
    print(
        f"mode={mode} context={args.context} median={median:.3f} ms/layer "
        f"x{args.layers} layers = {median * args.layers:.2f} ms/token"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
