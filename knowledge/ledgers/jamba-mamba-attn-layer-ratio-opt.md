# Ledger: Hybrid Mamba-Transformer Layer Interleaving Ratio for KV-Memory vs Recall Pareto
- **Directory:** `jamba-mamba-attn-layer-ratio-opt/`
- **Audit Section(s):** `Wave 74 — Attention Variants & State-Space Hybrids (Jamba Hybrid Ratio)`
- **Verification Contract:** `python3 jamba-mamba-attn-layer-ratio-opt/verify.py` (`PASS`), `/usr/bin/lean jamba-mamba-attn-layer-ratio-opt/proofs.lean` (`PASS`), `pytest -q jamba-mamba-attn-layer-ratio-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 74 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Information-Capacity-Pareto-Ratio-Opt`** | `[PROMISING]` | Finds `1:15` Pareto ratio (`k=2/32` at `4.33 GB`, `k=4/64` at `8.67 GB`): `100.0%` MQAR recall and `15.8x–15.9x` lower state memory than D2 (`68.7–137.4 GB` OOM). | Deterministic FP64 sim + exact byte model | Optimal for long-context (`N >= 128K`) recall + memory Pareto |
| **`Uniform-Strided-Anchor-Placement`** | `[PROMISING]` | At `1:7` Jamba ratio, achieves `gap=6` (`32L`) and `gap=7` (`64L`) with `100.0%` recall (`8.0x` lower memory than D2, `+35.9%` to `+93.8%` higher recall than D3). | Exact pigeonhole-optimal gap | Optimal placement for any fixed attention layer count `k` |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact hybrid memory savings, `8x` KV reduction at `1:7`, `8x` gap reduction at `64L/k=8`, and pigeonhole optimality. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Pure-SSM-Zero-Attention`** | `[NOT PROMISING]` | Collapses to `32.8%` MQAR associative recall when `M = 128 > d_state = 16`. | Deterministic FP64 | Fixed-size SSM state-capacity barrier |
| **Dead End D2: `Pure-Transformer-Full-Attention`** | `[NOT PROMISING]` | `68.7 GB` (`32L/128K`) to `137.4 GB` (`64L/128K–256K`, `32L/512K`) — OOM across all 4 regimes (`8.0x–15.9x` larger than Alg1/Alg2). | Exact | Linear-in-$L \cdot N$ KV-cache HBM wall |
| **Dead End D3: `Clustered-Top-Only-Attention`** | `[NOT PROMISING]` | Identical KV memory to Alg2, but `gap=28` (`32L`) and `gap=56` (`64L`) degrade recall to `64.1%` and `6.2%`. | Deterministic FP64 | Unbroken SSM-only chain causes multi-hop drift |

## Reusable Verified Primitives (For Other Problems)
- **`uniform_strided_indices` & `compute_max_ssm_gap`** (`jamba-mamba-attn-layer-ratio-opt/simulator.py`): Pigeonhole-optimal layer placement scheduler for any hybrid attention/SSM stack.
- **Lean 4.36.0 Hybrid Layer Theorems (`jamba-mamba-attn-layer-ratio-opt/proofs.lean`)**: 10 zero-dependency theorems (`hybrid_mem_savings_exact`, `uniform_gap_strictly_lt_clustered`, `pigeonhole_gap_lower_bound`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Eliminate all attention layers (`k = 0`) for `O(1)` constant state memory.
  - **`breaks_at`:** Once active associative recall pairs `M` exceed SSM state capacity (`M = 128 > d_state = 16`), subspace interference collapses top-1 MQAR recall to `32.8%`.
  - **`salvage`:** `O(1)` state memory per layer (`0.33 MB/layer` per sequence) is exact and reusable for non-retrieval layers.
  - **`closeness`:** Insert `k >= L / 16` uniformly strided full-attention anchors (`Information-Capacity-Pareto-Ratio-Opt`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Retain full attention in every layer (`k = L`) for lossless recall.
  - **`breaks_at`:** Exceeds `40 GB` HBM state budget at `32L/128K/B4` (`68.7 GB` OOM) and `64L/128K/B4` (`137.4 GB` OOM), consuming `8.0x–15.9x` more memory than Alg 1/Alg 2.
  - **`salvage`:** Lossless exact softmax lookup is preserved in the `k` anchor layers of Alg 1/Alg 2.
  - **`closeness`:** Replace `87.5%–93.75%` of layers with Mamba SSM blocks.
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Use a `1:7` hybrid ratio (`k = L / 8`) but cluster all `k` attention layers consecutively at the top of the network.
  - **`breaks_at`:** Creates a contiguous SSM-only bottleneck of length `L - k` (`28` layers at `32L`, `56` layers at `64L`), dropping MQAR recall from `100.0%` to `64.1%` (`32L`) and `6.2%` (`64L`).
  - **`salvage`:** The `8.0x` KV-memory reduction still holds.
  - **`closeness`:** Distribute the same `k` attention layers uniformly (`Uniform-Strided-Anchor-Placement`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Information-Capacity-Pareto-Ratio-Opt` with Sliding-Window Attention on the `k` attention layers for `O(1)` memory at `>1M` tokens.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 74 (Hybrid Mamba-Transformer Layer Interleaving Ratio):** `[Empirical Note — Promising]` `Information-Capacity-Pareto-Ratio-Opt` and `Uniform-Strided-Anchor-Placement` cut long-context state memory by `8.0x–15.9x` vs pure Transformers while keeping `100.0%` MQAR recall, cut max SSM gap by `8.0x` (`7` vs `56` at `64L/k=8`) vs clustered placement, and ship `10` verified Lean 4.36.0 theorems (`jamba-mamba-attn-layer-ratio-opt/`).
- **Wave 74:** `[Empirical Note — Not Promising / Falsified]` Pure SSM (`32.8%` recall collapse), pure Transformer (`68.7–137.4 GB` OOM at `128K–512K`), and clustered top-only attention (`6.2%–64.1%` recall at identical KV memory) are falsified (`jamba-mamba-attn-layer-ratio-opt/`).
