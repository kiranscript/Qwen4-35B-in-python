# Three-tier local parity gate and honest cold/warm benchmark rules

No speed claim ships without passing three local **Parity** gates on this machine: (1) **Tiny config** FP32 prefill/decode parity against Hugging Face `transformers` (`max_abs_diff ≤ 1e-4`, cosine `≥ 0.99999`) plus Triton quantized kernel parity (`Q4_0`, `Q4_1`, `Q8_0`, `Q6_K`) against PyTorch dequant references (`max_abs_diff ≤ 1e-3`); (2) full 35B `Q4_0` prefill and multi-step decode logit parity directly against local CUDA `llama.cpp` (`llama-logits`) on the exact same **Pinned GGUF** with **PLE table** active (cosine `≥ 0.995`, greedy top-1 agreement, permitting a top-5 check only on near-tie margins `< 0.05` caused by `llama.cpp`'s `Q8_1` activation quantization vs. our `BF16` activations); and (3) exact greedy token identity and `max_abs_diff ≤ 1e-2` (BF16) between the uncached eager reference path and the cached, prefetched Triton fast path.

Headline benchmarks run on the exact same **Pinned GGUF** (`PLE table` active, **MTP head** off) inside the **Memory envelope** (`≤ 4 GiB` VRAM, `≤ 6 GiB` RAM), reporting both cold-start and warm `tg128` at depth `0` and depth `4096` plus `pp512`, alongside peak VRAM, peak RSS, cache hit rates, and NVMe GB/s. Results compare side-by-side against both the **Baseline** and **Tuned baseline** (and optional `magnitude`), transparently recording if any baseline OOMs or refuses the **Memory envelope**.

## Considered Options

- **Require bit-exact greedy argmax against `llama.cpp` on every token regardless of logit margin**: brittle on `Q4_0` because `llama.cpp` CUDA quantizes activations to `Q8_1` (`dp4a`) while Triton multiplies `Q4_0` against unquantized `BF16` activations; checking tight cosine (`≥ 0.995`), top-1, and `< 0.05` tie margins catches real math bugs without false positives.
- **Report only warm depth-0 `tg128` numbers**: hides cold-start SSD latency and **Sparse-attention layer** behavior above `indexer_budget: 2048`.
