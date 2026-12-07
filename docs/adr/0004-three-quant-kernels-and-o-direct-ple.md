# Collapse GPU quant kernels to three formats and stream PLE via O_DIRECT

All GPU quantized matmuls use only three Triton formats — `Q4_0` (with its small `Q4_1` variant), `Q8_0`, and `Q6_K` — while `token_embd` stays in host RAM and the `10.73 GiB` **PLE table** streams via `io_uring` `O_DIRECT` rather than `mmap`. At load time, the 60 small `Q5_0` backbone tensors (`41.2 MiB`) fold bit-for-bit losslessly into `Q8_0` (`+22.8 MiB` VRAM, zero parity drift because `Q5_0`'s `[-16..15]` integers embed exactly in signed `int8`), eliminating a fourth kernel family while `Q6_K` saves `645 MiB` VRAM on `lm_head` and four `attn_q` projections. Reading the 16 per-token **PLE table** rows through `O_DIRECT` (`~0.48 ms/token`) prevents the OS page cache from growing across the 10.73 GiB table and blowing past the 6 GiB **Memory envelope**.

## Considered Options

- **Add a fourth `Q5_0` Triton kernel**: saves `22.8 MiB` VRAM, but adds another quantized kernel family and test surface for negligible memory gain.
- **Memory-map the **PLE table** (`mmap`) like `llama.cpp`**: simpler code, but lets Linux page cache expand unpredictably inside 5.8 GiB WSL2 RAM and undermines the strict `≤ 6 GiB RAM` guarantee.
- **Upcast `Q6_K` `lm_head` to `BF16`**: drops the `Q6_K` kernel, but consumes an extra `~645 MiB` VRAM (~370 fewer **VRAM bank** **Expert slots**).
