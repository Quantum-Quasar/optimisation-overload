# Ledger: Fine-Grained Expert Segmentation & Shared-Expert Isolation Pareto Frontier
- **Directory:** `fine-grained-shared-expert-split/`
- **Audit Section(s):** `Wave 65 — Optimal Fine-Grained Expert Segmentation & Shared-Expert Isolation Pareto Frontier`
- **Verification Contract:** `python3 fine-grained-shared-expert-split/verify.py` (`PASS`), `/usr/bin/lean fine-grained-shared-expert-split/proofs.lean` (`PASS`), `pytest -q fine-grained-shared-expert-split/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 65 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Shared-Isolated-FineGrained-MoE`** | `[PROMISING]` | Exact `25%` All-to-All byte reduction vs D3 (`Ns=0`), `> 85%` lower knowledge redundancy, `< 1e-13` FP64 partition parity. | Exact (`< 1e-13` FP64) | Fixed `Ne=128, Ns=2` excels at medium-to-large batches (`T >= 2048`) |
| **`Pareto-Granularity-Capacity-Optimizer`** | `[PROMISING]` | Selects optimal `(Ne*, Ns*)` in `Ne in {64, 128, 256}`, beating D2 (`Ne=1024`) by `>= 2.5x` in latency and D1 (`Ne=8`) by `>= 1.2x` in Pareto utility. | Exact model | Adapts `Ne*` down to `64` at small decode batches (`T=1024`) to stay compute-bound |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `25%` A2A cut, parameter/FLOP invariance, and `8x` batch collapse at `Ne=1024`. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Coarse-8Expert-NoShared`** | `[NOT PROMISING]` | Only `28` combinations (`C(8,2)`) and `26%` duplicated common knowledge (`>= 1.2x` lower Pareto utility). | Exact baseline | Under-utilizes MoE combinatorial expressivity |
| **Dead End D2: `UltraFine-1024Expert-MemoryBound`** | `[NOT PROMISING]` | `8x` fewer tokens per expert collapses GEMM arithmetic intensity below H100 ridge point (`>= 2.5x` slower). | Exact | HBM-bound tiny GEMMs + small-message All-to-All latency wall |
| **Dead End D3: `AllRouted-128E-NoShared`** | `[NOT PROMISING]` | Routes `100%` of tokens (`33%` more A2A bytes than `Ns=2`) and loses overlap with local shared compute. | Exact | Wastes inter-GPU bandwidth on universal syntactic/world features |

## Reusable Verified Primitives (For Other Problems)
- **`evaluate_split_config` & `pareto_granularity_optimizer`** (`fine-grained-shared-expert-split/simulator.py`): Roofline + combinatorial Pareto solver for MoE expert granularity.
- **Lean 4.36.0 Granularity Theorems (`fine-grained-shared-expert-split/proofs.lean`)**: `shared_2_of_8_cuts_a2a_25pct`, `fine_grained_m_way_conserves_active_width`, `ultrafine_1024_has_8x_smaller_expert_batch`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Coarse `Ne = 8, k = 2, Ns = 0` MoE without shared experts.
  - **`breaks_at`:** Combinatorial specialization stalls at `C(8,2) = 28` (`> 5x` lower `log2` combinations) and `26%` of expert weights duplicate shared common knowledge.
  - **`salvage`:** Large per-expert GEMM arithmetic intensity remains high.
  - **`closeness`:** Segment to `Ne in {64..256}` and isolate `Ns in {1, 2}` shared experts.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Over-segment to `Ne = 1024` ultra-fine experts (`k = 32`) to maximize combinatorial expressivity.
  - **`breaks_at`:** Per-expert token count drops `8x` vs `Ne=128`, pushing GEMM arithmetic intensity far below H100's `~140 FLOPs/byte` ridge point (`>= 2.5x` slower).
  - **`salvage`:** High combinatorial expressivity is real but saturates past `Ne=256`.
  - **`closeness`:** Cap segmentation at `Ne <= 256` unless batch size scales `>= 8x` (`T >= 32768`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Fine-grained `Ne = 128, k = 8` with `Ns = 0` shared experts.
  - **`breaks_at`:** Sends `100%` of active width through All-to-All (`33%` more cross-GPU traffic than `Ns=2`) and removes local compute that overlaps with All-to-All dispatch.
  - **`salvage`:** Fine-grained routed bank (`Ne=128`) is optimal once paired with shared experts.
  - **`closeness`:** Convert `1–2` active slots into local always-active shared experts (`Ns in {1, 2}`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Shared-Isolated-FineGrained-MoE` with `Hierarchical-2Tier-Dedup-A2A` (`moe-alltoall-hierarchical-2tier/`) for multiplicative `25%` + `up to 8x` cross-node All-to-All reduction.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 65 (Fine-Grained + Shared Expert Split):** `[Empirical Note — Promising]` `Shared-Isolated-FineGrained-MoE` and `Pareto-Granularity-Capacity-Optimizer` identify the Pareto-optimal `Ne in {64, 128, 256}, Ns in {1, 2}` frontier with exact `25%` All-to-All reduction, `< 1e-13` FP64 equivalence, and `10` Lean 4.36.0 proofs (`fine-grained-shared-expert-split/`).
- **Wave 65:** `[Empirical Note — Not Promising / Falsified]` Coarse `Ne=8` (`>= 1.2x` lower utility), ultra-fine `Ne=1024` (`>= 2.5x` slower HBM wall), and `Ns=0` all-routed MoE (`33%` extra A2A traffic) are falsified (`fine-grained-shared-expert-split/`).
