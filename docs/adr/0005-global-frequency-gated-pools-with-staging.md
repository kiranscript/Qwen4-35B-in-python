# Use global frequency-gated expert pools with staging bypass

Both the **VRAM bank** (~1.55 GiB default) and the pinned **RAM tier** (~1.5 GiB default) are managed as global pools across all 40 layers with whole-expert `(layer, expert_id)` **Expert slots**, using frequency-gated admission with aging (LFU-with-decay) plus dedicated GPU **Staging buffers** (with a `--cache-policy lru` toggle for ablation). Cold one-off misses execute directly out of a **Staging buffer** without evicting a genuinely hot expert from the ~900-slot **VRAM bank**, preventing long-tail routing noise from thrashing the cache.

## Considered Options

- **Plain global LRU only**: slightly simpler (~40 fewer lines), but every cold miss evicts an active **Expert slot**, degrading hit rates when a single token routes through rare experts.
- **Fixed per-layer static budgets**: avoids global bookkeeping, but wastes slots on uniform-routing layers while starving skewed layers whose top experts dominate reuse.
- **Per-matrix (`gate`/`up`/`down`) slot granularity**: adds triple the metadata and partial-hit complexity for zero benefit because all three matrices of a **Routed expert** always activate together.

## Measured at v1 (2026-12-08)

The automatic sizes are smaller than estimated above. The **VRAM bank** holds 443 **Expert slots** at an 8,192-token
context. The automatic **RAM tier** is capped at a quarter of the smallest of host RAM, 6 GiB and the cgroup limit, so
it stays inside the **Memory envelope** on larger hosts.

## Amended (2026-12-09)

During decoding, cold misses run from a few **Spare slots** in the **VRAM bank** instead of a **Staging buffer**; **Staging buffers** remain only for **Conveyor prefill**. The `--cache-policy lru` toggle is removed: in simulation on real traces, LFU-with-decay beat LRU at every cache size, and a decay half-life of about 8 tokens beat 24.
