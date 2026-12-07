# Pin bartowski Q4_0 GGUF as v1 target checkpoint

We pin `bartowski/Qwen4-35B-A3B-GGUF` (`Qwen4-35B-A3B-Q4_0.gguf`, revision `beca70cfdea28322e3ed11e224848936fb0ccfc6`, `32,171,284,768` bytes, SHA-256 `5e11353aa0d491b399c67f6a27faec40574f33d85c8c6359a3fe1951c541f196`) as v1's **Pinned GGUF** rather than Unsloth's Dynamic `UD-Q4_K_*` shards or `IQ4_XS`. On a 4 GiB GPU, `bartowski Q4_0` keeps the permanently resident non-expert backbone plus `lm_head` to `1.54 GiB` (leaving ~1.9 GiB VRAM for state and ~1,050 hot **VRAM bank** slots) and stores 115 of 120 **Routed expert** tensors in `Q4_0` plus 5 in `Q4_1`, keeping custom Triton kernels minimal and readable.

## Considered Options

- **Unsloth `UD-Q4_K_S` / `UD-Q4_K_M` (11M+ repo downloads)**: higher 4-bit quality and wider community mindshare, but its non-expert backbone + `lm_head` consumes `2.23–2.38 GiB` VRAM (cutting **VRAM bank** capacity sharply) and its **Routed experts** mix 3–4 superblock formats (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`), multiplying Triton kernel complexity and LoC.
- **Bartowski `IQ4_XS` (32.23 GB)**: 100% uniform `IQ4_XS` experts (`15.94 GiB`), but its `Q8_0` backbone + `lm_head` takes `2.36 GiB` VRAM and requires non-linear LUT dequantization in Triton.
- **Unsloth `UD-IQ2_XXS` (23.40 GB)**: higher raw SSD `tok/s`, but codebook dequantization is substantially harder to implement cleanly in Triton and degrades 2-bit text quality.
