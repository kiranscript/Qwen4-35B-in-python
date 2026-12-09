# Decode runs only through CUDA graphs; the eager reference lives in the tests

The package keeps a single decode path: one recorded CUDA graph per layer, replayed each token, with the host syncing once per layer to choose **Expert slots**. There is no eager decode path and no CPU decode. The eager PyTorch reference (`use_triton=False`, CPU dequantization) moves out of the package into `tests/`, where it stays the oracle for the Tier 1 and Tier 3 **Parity** gates of ADR-0006. Prompt processing stays eager, because prompt lengths vary.

We chose this because graphs replay the same kernels and so give identical tokens, while removing about 5,800 Python-launched GPU operations per token. The prototype on branch `prototype/fast-decode` went from 1.67 to 3.28 tok/s on that alone. Keeping a second decode path in the package would double what readers and maintainers have to follow, for no user benefit, in an engine meant to be tiny.

## Consequences

- The engine requires CUDA to generate text.
- Anything a decode graph reads that changes per token (position, expert slot IDs) must live in fixed buffers that are updated before replay, never in Python values captured at recording time.
