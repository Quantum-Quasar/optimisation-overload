# Ledger: Two-Tier NVLink Intra-Node Combine + InfiniBand Deduplicated All-to-All
- **Directory:** `moe-alltoall-hierarchical-2tier/`
- **Audit Section(s):** `Wave 65 — Two-Tier NVLink Intra-Node Combine + InfiniBand Deduplicated All-to-All`
- **Verification Contract:** `python3 moe-alltoall-hierarchical-2tier/verify.py` (`PASS`), `/usr/bin/lean moe-alltoall-hierarchical-2tier/proofs.lean` (`PASS`), `pytest -q moe-alltoall-hierarchical-2tier/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 65 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Hierarchical-2Tier-Dedup-A2A`** | `[PROMISING]` | Up to exact `8.0x` cross-node IB traffic cut (`k=8, m=1`), `< 1e-13` FP64 combine parity, strictly beats D1 and D2. | Exact (`< 1e-13` FP64) | Gain scales as `k / m` (depends on token-node locality) |
| **`Node-Affinity-Aware-2Tier-A2A`** | `[PROMISING]` | Deterministic `>= 3.5x–8.0x` IB cut across 4–16 nodes, `>= 3.0x` faster than D1, `>= 1.8x` faster than D2, `>= 2.5x` faster than D3. | Exact (`< 1e-13` FP64) | Bounds remote nodes `m <= M in {1, 2}` regardless of entropy |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `8x` IB cut, `4.5x` uncombined-return waste, and `18x` NVLink/IB ratio. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Flat-Pairwise-IB-AllToAll`** | `[NOT PROMISING]` | Sends/returns `k` separate IB copies (`>= 3.5x–8.0x` excess IB bytes, `>= 3.0x` slower than Alg 2). | Exact baseline | Ignores `18x` NVLink-to-IB bandwidth hierarchy |
| **Dead End D2: `Uncombined-Return-AllToAll`** | `[NOT PROMISING]` | Dispatch-only dedup leaves uncombined return over IB (`up to 4.5x` more IB bytes, `>= 1.8x` slower than Alg 2). | Exact | Fails to exploit linearity of weighted combine over NVLink |
| **Dead End D3: `AllGather-AllNodes-Broadcast`** | `[NOT PROMISING]` | Sends `N_nodes - 1` copies of every token over IB (`>= 2.5x` slower and `> 2.5x` more IB traffic than Alg 2). | Exact | Scales linearly with cluster node count instead of `min(k, M)` |

## Reusable Verified Primitives (For Other Problems)
- **`verify_exact_2tier_combine_parity` & `evaluate_cluster`** (`moe-alltoall-hierarchical-2tier/simulator.py`): Multi-node NVLink + IB hierarchical All-to-All bandwidth/latency model and exact combiner.
- **Lean 4.36.0 Hierarchical A2A Theorems (`moe-alltoall-hierarchical-2tier/proofs.lean`)**: `two_tier_dedup_exact_8x_ib_cut`, `uncombined_return_is_4_5x_worse_at_k8_m1`, `node_affinity_m2_at_k8_guarantees_4x_cut`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Run flat pairwise NCCL `all_to_all` across all `N_nodes * 8` GPUs.
  - **`breaks_at`:** Sends up to `k = 8` duplicate copies of the same token over `50 GB/s` NDR InfiniBand (`>= 3.0x` slower than 2-tier).
  - **`salvage`:** Pairwise RDMA transport primitives are reused between node-leader proxies.
  - **`closeness`:** Deduplicate per destination node over IB and fan out over `900 GB/s` NVLink.
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D2 — Deduplicate forward dispatch over IB, but return each expert's output separately over IB before combining on the source GPU.
  - **`breaks_at`:** Return path still transfers `k` uncombined vectors (`(m + k) / (2m) = 4.5x` more IB bytes at `k=8, m=1`, `>= 1.8x` slower).
  - **`salvage`:** Forward IB deduplication logic is reusable.
  - **`closeness`:** Perform weighted reduction `sum(g_e * y_e)` locally over NVLink on the destination node before returning 1 vector over IB.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Use `AllGather` across all nodes to avoid dynamic sparse routing metadata.
  - **`breaks_at`:** At `N_nodes >= 4`, broadcasting `N_nodes - 1` copies exceeds node-affinity 2-tier IB traffic by `> 2.5x–7.5x`.
  - **`salvage`:** Fixed-size collective buffers simplify memory registration.
  - **`closeness`:** Only competitive when `N_nodes <= 2` and `k >= 2`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Node-Affinity-Aware-2Tier-A2A` with `Shared-Isolated-FineGrained-MoE` (`fine-grained-shared-expert-split/`) to cut cross-node IB bytes by `8x * 1.33x = 10.67x`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 65 (Hierarchical 2-Tier NVLink+IB MoE All-to-All):** `[Empirical Note — Promising]` `Hierarchical-2Tier-Dedup-A2A` and `Node-Affinity-Aware-2Tier-A2A` cut cross-node IB traffic by up to exact `8.0x` (`>= 3.5x` guaranteed across 4–16 nodes) with `< 1e-13` FP64 combine parity and `10` Lean 4.36.0 proofs (`moe-alltoall-hierarchical-2tier/`).
- **Wave 65:** `[Empirical Note — Not Promising / Falsified]` Flat pairwise IB All-to-All (`>= 3.0x` slower), uncombined-return A2A (`up to 4.5x` excess IB), and AllGather node broadcast (`>= 2.5x` slower) are falsified (`moe-alltoall-hierarchical-2tier/`).
