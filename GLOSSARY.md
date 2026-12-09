# Qwen4-35B-in-python

A minimal, readable Python and Triton inference engine for running the `Qwen4-35B-A3B` text model strictly inside a 4 GiB VRAM and 6 GiB RAM budget by streaming routed experts directly from NVMe SSD.

## Language

### Model Scope

**Target checkpoint**:
`Qwen4-35B-A3B`, the sole model checkpoint this engine implements: its 40-layer hybrid text decoder plus its **PLE table**. Its vision encoder is out of scope.
_Avoid_: Qwen4 (unqualified), VLM, multimodal model

**DeltaNet layer**:
One of the 30 linear-attention layers in the **Target checkpoint**, updating a fixed-size **Recurrent state** per token rather than attending over past tokens.
_Avoid_: SSM layer, linear layer, recurrent layer

**Sparse-attention layer**:
One of the 10 Qwen Sparse Attention (QSA) layers in the **Target checkpoint** (every fourth layer), selecting up to `indexer_budget` (2,048) past tokens from its **KV cache** via a learned indexer.
_Avoid_: full-attention layer, global layer, attention layer (unqualified)

**Recurrent state**:
The fixed-size per-head memory and short convolution buffer carried across tokens by each **DeltaNet layer**. Its size does not grow with context length.
_Avoid_: SSM state, hidden state, cache

**KV cache**:
The stored keys and values (plus indexer keys) kept across past tokens by each **Sparse-attention layer**. Only **Sparse-attention layers** have one.
_Avoid_: cache (unqualified), state

**Hyper-connection**:
The four-stream residual mechanism (`hc_count: 4`, `hc_lowrank: 256`) that mixes parallel residual streams around each sub-layer in the **Target checkpoint**.
_Avoid_: residual connection (unqualified), skip connection

**MoE block**:
The feed-forward block present in every layer of the **Target checkpoint**, routing each token through 8 of 256 **Routed experts** plus 1 shared expert.
_Avoid_: MLP, FFN (unqualified), experts

**Routed expert**:
One of the 256 conditional feed-forward triplets (`gate`, `up`, `down`) inside a layer's **MoE block**, stored on NVMe inside the **Pinned GGUF** and promoted into faster **Residency tiers** on demand.
_Avoid_: expert weight, shard, slab

**PLE table**:
The Per-Layer N-gram Embedding lookup table (~20.5B parameters, applied at layer 2) queried sparsely on each token (16 rows per token for bigrams and trigrams) and required for text **Parity** with the **Target checkpoint**.
_Avoid_: engram, embedding table (unqualified — that refers to the token embedding), n-gram weights

**MTP head**:
The Multi-Token Prediction layer (`blk.40`) bundled inside the **Pinned GGUF** for speculative decoding. Not used: measured and rejected for SSD streaming (ADR-0003).
_Avoid_: draft model, nextn layer

### Storage & Residency

**Pinned GGUF**:
The single unmodified `bartowski/Qwen4-35B-A3B-GGUF` (`Qwen4-35B-A3B-Q4_0.gguf`) weight file identified by its Hugging Face revision and SHA-256. Both this engine and the **Baseline** read this exact file directly with zero disk repacking.
_Avoid_: the weights, the GGUF (unqualified), repacked bundle

**Memory envelope**:
The hard operating budget this engine is built and verified against: a `4 GiB` GPU and a Linux/WSL2 machine with `6 GiB` of RAM, with the engine process held under a published memory cap that allows no swap.
_Avoid_: hardware limit, laptop specs, 6 GiB process

**Residency tier**:
One of the three storage levels holding **Routed experts** in descending speed and ascending capacity: the GPU **VRAM bank**, the host **RAM tier**, and the **Pinned GGUF** on NVMe SSD.
_Avoid_: cache level, offload layer

**VRAM bank**:
The fixed-size pool of GPU slots holding hot **Routed experts** alongside the permanently resident non-expert backbone, **Recurrent state**, and **KV cache**.
_Avoid_: GPU cache, expert memory

**RAM tier**:
The bounded pinned host-memory pool holding warm **Routed experts** evicted from the **VRAM bank** within the **Memory envelope**.
_Avoid_: CPU cache, host offload

**Expert slot**:
A fixed-size allocation inside the **VRAM bank** or **RAM tier** storing one complete `(layer, expert_id)` **Routed expert** triplet in the **Pinned GGUF**'s own layout: three page-aligned regions (gate, up, down), so `O_DIRECT` reads land in it with no copy.
_Avoid_: cache entry, buffer slot, weight block

**Head offset**:
A layer's `offset % 4096` for its **Routed expert** matrices: the same for every expert in the layer and for gate, up and down. Each **Expert slot** region is read from the page where its matrix starts, so the matrix sits at the head offset inside its region, and the expert kernels take it as an argument.
_Avoid_: padding, alignment shift

**Spare slot**:
One of a small number of **VRAM bank** **Expert slots** kept free during decoding, so a cold **Routed expert** can run without evicting a hot one. It joins the bank only if it scores higher than the weakest resident expert.
_Avoid_: staging slot, scratch slot

**Staging buffer**:
A dedicated fixed-size GPU workspace that receives double-buffered chunks of **Routed experts** during **Conveyor prefill**.
_Avoid_: scratchpad, temp tensor, bounce buffer (that refers to host `O_DIRECT` I/O memory)

**Lookahead prefetch**:
Speculative asynchronous SSD reading of the few most likely **Routed experts** for layer `L+1`, overlapped with layer `L`'s GPU computation. A wrong guess never delays the layer that needed something else.
_Avoid_: preloading, background fetch

**Conveyor prefill**:
Prompt processing that streams each layer's active **Routed experts** sequentially off NVMe once per layer so prompt tokens share each disk read.
_Avoid_: batched decode, chunked prefill (unqualified)

### Correctness & Benchmarking

**Reference**:
The ground-truth implementation used to verify **Parity**: Hugging Face `transformers` (`qwen4_moe_text`) for the **Tiny config**, and local `llama.cpp` running the exact same **Pinned GGUF** for full 35B checks.
_Avoid_: ground truth, oracle

**Tiny config**:
A shrunken synthetic `qwen4_moe_text` checkpoint preserving every structural feature (3 **DeltaNet layers** + 1 **Sparse-attention layer**, **Hyper-connections**, small **MoE blocks**, small **PLE table**) so unit **Parity** and cache tests run in seconds locally.
_Avoid_: toy model, mini model

**Parity**:
Matching outputs between this engine and the **Reference** (and between the fast cached/Triton path and the uncached eager path) within stated numerical tolerances.
_Avoid_: correctness, equivalence

**Baseline**:
Local `llama.cpp` running the exact same **Pinned GGUF** with all **Routed experts** kept on the CPU (the lightest setting that loads under the **Memory envelope**, since bare defaults run out of GPU memory), reported side-by-side with this engine (alongside `magnitude` when available).
_Avoid_: competitor, reference

**Headline benchmark**:
The single decode-speed figure this project publishes: average generation speed over a committed set of real chat prompts, 128 tokens each with greedy decoding, starting each prompt with an empty expert cache, inside the **Memory envelope**.
_Avoid_: tg128 (that is the random-token benchmark), headline tok/s (unqualified)

**Tuned baseline**:
Local `llama.cpp` running the exact same **Pinned GGUF** with tuned offload flags under the same **Memory envelope**, reported alongside the **Baseline** so headline claims never cherry-pick against defaults.
_Avoid_: best-case llama.cpp, optimized baseline

**SSD probe**:
The standalone local benchmark command (`bench-ssd`) that measures random expert-sized `O_DIRECT` NVMe throughput and predicts expected `Qwen4-35B-A3B` decode speed before downloading the **Pinned GGUF**.
_Avoid_: disk test, hardware check
