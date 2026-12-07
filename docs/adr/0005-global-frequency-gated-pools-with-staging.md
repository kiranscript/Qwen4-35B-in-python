# Use global frequency-gated expert pools with staging bypass

Both the **VRAM bank** (~1.55 GiB default) and the pinned **RAM tier** (~1.5 GiB default) are managed as global pools across all 40 layers with whole-expert `(layer, expert_id)` **Expert slots**, using frequency-gated admission with aging (LFU-with-decay) plus dedicated GPU **Staging buffers** (with a `--cache-policy lru` toggle for ablation). Cold one-off misses execute directly out of a **Staging buffer** without evicting a genuinely hot expert from the ~900-slot **VRAM bank**, preventing long-tail routing noise from thrashing the cache.

## Considered Options

- **Plain global LRU only**: slightly simpler (~40 fewer lines), but every cold miss evicts an active **Expert slot**, degrading hit rates when a single token routes through rare experts.
- **Fixed per-layer static budgets**: avoids global bookkeeping, but wastes slots on uniform-routing layers while starving skewed layers whose top experts dominate reuse.
- **Per-matrix (`gate`/`up`/`down`) slot granularity**: adds triple the metadata and partial-hit complexity for zero benefit because all three matrices of a **Routed expert** always activate together.
