# Autonomous Scientific Discovery Self-Play at Exascale (`autonomous-sci-discovery-selfplay/`)

**Wave 26 (Loop 2/15, 2028+ Frontier #10)** — Composing verifier-free zone-optimal self-play (`ZoneOpt-SelfPlay-RLVR` + `DualAudit-Verifier-Gate`), off-policy async V-trace KL-trust RLVR (`VTrace-KLTrust-RLVR`), async formal tactic search (`AsyncProof-PUCT-RAG`), $O(N^2)$ biomolecular triangle attention (`FlashTri-DP-Chunk`), and density-gated sparse graph kernels (`HubSplit-BSR-GraphTC`) into a unified autonomous scientific discovery engine on a 1,024x B200-SXM exascale cluster.

## Novel Composed Algorithms

1. **`CoEvolve-FormalSim-SelfPlay` (`simulator.py`):** Coupled asynchronous Proposer-Solver-MultiOracle co-evolution across Formal Theorem Proving (Lean 4), Biomolecular Design ($N=5120$ Pairformer), and Materials Crystal-Graph Simulation (3D molecular GNN). Combines `ZoneOpt-SelfPlay-RLVR` ($p^* = 0.5$ Bernoulli variance frontier), cross-oracle `DualAudit-Verifier-Gate` ($m=6$ mutant/invariance probes), `VTrace-KLTrust-RLVR` ($\rho_t \in [0.45, 1.35]$, exact Kantorovich $\text{ESS} \ge 75.0\%$), and cross-oracle transfer coupling.
2. **`MultiOracle-BudgetPareto-Router` (`router.py`):** Exact discrete concave steepest-marginal-gain allocator (`0.00e+00` gap vs brute-force integer enumeration) + continuous KKT water-filling solver (`2.17e-19` residual) + Little's Law Lean CPU worker provisioning ($W^* = 119$ workers/GPU) + hardware guardrails (`FlashTri-DP-Chunk` 192 GB B200 HBM ceiling & `HubSplit-BSR-GraphTC` 4.00% B200 density gate).

## Headline Quantitative Results (Fixed 4,000 GPU-Hours, 1,024x B200-SXM)

| Pathway | Verdict | OOD Pass@1 | Hard OOD ($d \ge 7.5$) | Min ESS | Hack Rate | GPU Util | Disc / 1k GPU-h | GPU-h to 75% OOD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CoEvolve-FormalSim-SelfPlay` + `MultiOracle-BudgetPareto-Router` ($\tau=6, m=6$)** | `[PROMISING]` | **84.2%** | **60.6%** | **78.0%** | **0.11%** | **96.2%** | **1,091.85** | **3,287.3 h** |
| `CoEvolve-FormalSim-SelfPlay` ($\tau=6, m=6$, Uniform Budget) | `[PROMISING]` | 80.8% | 53.5% | 77.9% | 0.11% | 96.2% | 1,102.11 | 3,487.0 h |
| `Strong-Baseline-Sync-Accelerated` ($\tau=0$, Accel Oracles + DualAudit) | `[MIXED]` | 27.9% | 2.9% | 100.0% | 0.11% | 22.5% | 81.34 | `INF` |
| `Boundary-ExtremeStaleness` ($\tau=16$, VTrace-KLTrust) | `[MIXED]` | 23.9% | 1.2% | 77.2% | 0.11% | 96.2% | 261.91 | `INF` |
| `Boundary-LowMutantProbes` ($m=2$, DualAudit) | `[MIXED]` | 54.5% | 12.0% | 77.9% | 11.89% | 96.2% | 491.91 | `INF` |
| `DeadEnd-D1-OpenLoop-Ungrounded-LLM` (No Oracle Gating) | `[NOT PROMISING]` | 0.2% | 0.0% | 100.0% | 95.58% | 96.2% | 0.00 | `INF` |
| `DeadEnd-D2-Sync-SingleOracle-Sequential-Unaccel` | `[NOT PROMISING]` | 6.4% | 0.1% | 100.0% | 0.11% | 13.3% | 0.15 | `INF` |
| `DeadEnd-D3-Async-RawIS-StalenessCollapse` ($\tau=6$) | `[NOT PROMISING]` | 0.3% | 0.0% | 0.6% | 0.11% | 96.2% | 3.09 | `INF` |
| `DeadEnd-D4-NoDualAudit-RewardHack` ($m=0$) | `[NOT PROMISING]` | 0.2% | 0.0% | 77.8% | 60.00% | 96.2% | 12.37 | `INF` |

### Static Exascale Cluster Allocation (`MultiOracle-BudgetPareto-Router`, 1,024x B200-SXM)
- **Discrete 32-Pod Allocation:** `[15, 12, 5]` pods (`480` Formal-Lean4 GPUs, `384` Bio-FlashTri GPUs, `160` Mat-HubSplitBSR GPUs) — **exact `0.00e+00` optimality gap** vs brute-force enumeration, **`+10.62%`** yield over uniform pods (`2.4447` vs `2.2100`).
- **Continuous KKT Water-Filling:** `[492.09, 379.42, 152.49]` GPUs, stationarity residual **`2.17e-19`**, **`+7.56%`** yield over uniform.
- **Hardware Guardrails:** `57,120` Lean 4 CPU workers (`119`/GPU $\implies$ `96.0%` Formal GPU util); `FlashTri-DP-Chunk` fits $N=5120$ in `26.35 GB <= 192 GB` B200 HBM (vs `8,642.63 GB` naive OOM); `HubSplit-BSR-GraphTC` activates at `60.37% >= 4.00%` B200 gate and falls back cleanly to CSR on structureless graphs.

## Reproduction Commands

```bash
/usr/bin/lean autonomous-sci-discovery-selfplay/proofs.lean
python3 autonomous-sci-discovery-selfplay/verify.py
pytest -q autonomous-sci-discovery-selfplay/
```
