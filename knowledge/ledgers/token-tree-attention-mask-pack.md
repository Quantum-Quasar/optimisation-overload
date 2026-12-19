# Ledger: Compact Bitmask-Packed Tree-Attention Verification Kernel
- **Directory:** `token-tree-attention-mask-pack/`
- **Audit Section(s):** `Wave 66 — Compact Bitmask-Packed Tree-Attention Verification Kernel`
- **Verification Contract:** `python3 token-tree-attention-mask-pack/verify.py` (`PASS`), `/usr/bin/lean token-tree-attention-mask-pack/proofs.lean` (`PASS`), `pytest -q token-tree-attention-mask-pack/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 66 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`BitPack64-TreeAttn`** | `[PROMISING]` | `>= 16x` mask memory compression, `>= 4x` MAC reduction vs dense `N^2` FP16 mask, `0%` padding waste, `< 1e-13` FP64 parity across 64–256 nodes. | Exact (`< 1e-13` FP64) | Arbitrary speculative trees up to `N <= 256` (`<= 4` `uint64` words/node) |
| **`TopoDFS-WarpBlockPack`** | `[PROMISING]` | `> 45%` lower effective warp KV loads and strictly lower SIMT divergence vs naive BFS bitmask layout; `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64) | Unbalanced EAGLE/Medusa trees on 32-thread SIMT warps |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 4-word bound, 16x compression, and warp hoisting savings. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Dense-N2-Padded-Mask`** | `[NOT PROMISING]` | `>= 16x` larger mask footprint and `>= 4x–25x` wasted MACs on `-inf` sibling entries. | Exact baseline | Dense `N x N` FP16 mask scales quadratically with tree size |
| **Dead End D2: `Fixed-Fanout-Balanced-Pad`** | `[NOT PROMISING]` | `> 60%–80%` wasted padding slots on unbalanced EAGLE/Medusa trees. | Exact | Exponential `k^d` blowup when a single high-confidence spine reaches depth `>= 6` |
| **Dead End D3: `Naive-BFS-Bitmask-Divergent`** | `[NOT PROMISING]` | `> 1.8x` higher effective warp KV loads and elevated SIMT branch divergence vs `TopoDFS-WarpBlockPack`. | Exact | BFS ordering mixes unrelated subtrees inside the same 32-thread warp |

## Reusable Verified Primitives (For Other Problems)
- **`pack_ancestor_bitmasks` & `dfs_preorder_permutation`** (`token-tree-attention-mask-pack/simulator.py`): Zero-padding `uint64` ancestor bitmask packer and warp-coherent DFS subtree reorderer.
- **Lean 4.36.0 Tree Bitmask & Warp Hoisting Theorems (`token-tree-attention-mask-pack/proofs.lean`)**: 10 zero-dependency theorems (`uint64_words_le_four`, `mask_memory_16x_compression_256`, `warp_hoisting_reduces_kv_loads`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Store a dense `N x N` FP16 additive `-inf` mask padded to power-of-2 tiles.
  - **`breaks_at`:** `N >= 64` where `> 75%` of entries are `-inf`, consuming `>= 16x` mask memory (`128 KiB` vs `8 KiB` at `N=256`) and `>= 4x–25x` wasted MACs.
  - **`salvage`:** Dense masks remain simple only for tiny trees (`N <= 16`).
  - **`closeness`:** Pack ancestor masks into `<= 4` `uint64` registers and iterate via `ctz` (`BitPack64-TreeAttn`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Pad arbitrary unbalanced speculative trees into a uniform `k`-ary balanced tree of depth `d`.
  - **`breaks_at`:** Any unbalanced tree with a high-confidence spine of depth `d >= 6` forces `> 60%–80%` empty padding slots.
  - **`salvage`:** Balanced layouts work only for static fixed-depth Medusa drafts with uniform fanout.
  - **`closeness`:** Use arbitrary parent-indexed bitmasks with zero padding (`BitPack64-TreeAttn`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Use `uint64` bitmask skipping in BFS level order without warp subtree clustering or common-ancestor hoisting.
  - **`breaks_at`:** At depth `>= 3`, 32-thread warps span disparate subtrees, causing `> 1.8x` redundant KV loads and SIMT branch divergence.
  - **`salvage`:** The `uint64` bitmask representation itself is exact and compact.
  - **`closeness`:** Apply DFS pre-order permutation and hoist `AND`-ed common warp ancestors (`TopoDFS-WarpBlockPack`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `TopoDFS-WarpBlockPack` directly into FlashDecoding split-KV warps for simultaneous long-context prefix KV + 256-node tree verification.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 66 (Bitmask-Packed Tree-Attention):** `[Empirical Note — Promising]` `BitPack64-TreeAttn` and `TopoDFS-WarpBlockPack` eliminate padding waste on 64–256 node speculative trees with `>= 16x` mask compression, `> 45%` warp KV load reduction vs BFS, `< 1e-13` FP64 parity, and `10` Lean 4.36.0 proofs (`token-tree-attention-mask-pack/`).
- **Wave 66:** `[Empirical Note — Not Promising / Falsified]` Dense `N^2` FP16 padded masks, uniform `k`-ary balanced tree padding (`> 60%` waste), and naive BFS bitmask layouts (`> 1.8x` warp KV overhead) are falsified (`token-tree-attention-mask-pack/`).
