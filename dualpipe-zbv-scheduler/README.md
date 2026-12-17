# Problem 11: Zero-Bubble & Bidirectional Pipeline Parallelism + MoE All-to-All Overlap

Exact discrete-event DAG verification, MoE All-to-All overlap analysis, constrained $F/B/W$ auto-scheduling, and activation-memory vs. bubble-ratio Pareto mapping across **1F1B**, **Interleaved 1F1B**, **ZB-H1**, **ZB-V**, **DualPipe**, and **DualPipeV** (Audit Section 4.6.1).

## Structure

- `simulator.py` — Exact discrete-event DAG pipeline simulator and independent post-hoc verifier (`verify_schedule`) checking zero data-dependency violations ($F \to F$, $F \to B$, $B \to B$, $B \to W$), rank serialization, exact synchronous SGD completeness, exact peak activation HBM (in full-stage units), P2P transfer counts, and weight memory multiplier.
- `schedules.py` — Implementations of all 6 schedules (`1F1B`, `Interleaved-1F1B(V=2)`, `ZB-H1`, `ZB-V`, `DualPipe`, `DualPipeV`) with comm-aware steady-state `F&B` overlap.
- `auto_scheduler.py` — Pathway C constrained $F/B/W$ optimizers subject to an explicit per-rank peak activation HBM cap $M_{\text{cap}}$:
  1. `beam_auto_schedule`: Critical-path + local-search policy optimizer for arbitrary $P, M$, $V \in \{1, 2\}$, and heterogeneous stages.
  2. `milp_auto_schedule`: Exact HiGHS MILP (`scipy.optimize.milp`) using the exact FIFO activation-cap linearization $\text{start}(F(m,r)) \ge \text{end}(W(m-K,r))$.
- `experiments.py` — End-to-end runner for Pathways A–D, saving structured results to `results.json`.
- `test_scheduler.py` — 78-test `pytest` suite verifying zero dependency violations across all $(PP, M, \text{schedule})$ combinations, analytical identities, crossover regimes, HBM caps, and negative violation-detection checks.

## How to Run

```bash
python3 experiments.py
pytest -v test_scheduler.py
```

## Key Quantitative Findings

### Pathway A — Exact DAG Verification ($PP \in \{4, 8, 16\}, M \in \{8, 16, 32, 64\}$)
All **144** schedules (72 symmetric $T_F=T_B=T_W=1.0$ + 72 asymmetric $T_F=1.0, T_B=1.2, T_W=0.8, T_{\text{p2p}}=0.05$) pass `verify_schedule()` with **zero dependency violations** and exact synchronous SGD equivalence.

| Schedule ($PP=8, M=32$, Dense) | Makespan | Bubble % | Peak Act (stages) | Weight Mult | P2P Transfers |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1F1B` | 117.00 | 17.95% | 8.00 | 1.0x | 448 |
| `Interleaved-1F1B(V=2)` | 106.50 | 9.86% | 11.50 | 1.0x | 960 |
| `ZB-H1` | 105.00 | 8.57% | 8.00 | 1.0x | 448 |
| `ZB-V` | **101.00** | **4.95%** | **8.00** | **1.0x** | 896 |
| `DualPipe` | 104.00 | 7.69% | 9.00 | 2.0x | 448 |
| `DualPipeV` | 101.50 | 5.42% | 9.00 | 1.0x | 896 |

### Pathway B — MoE All-to-All Overlap & Imbalanced Stage Times
With realistic `intra_comm_overlap = 10%` and `fb_contention = 3%` ($PP=8, M=64$):
- **Dense ($\rho = 0.00$):** `ZB-V` (`197.00`) beats `DualPipeV` (`201.57`, `0.977x`) and `DualPipe` (`207.34`, `0.950x`). With zero EP All-to-All communication, DualPipe's `F&B` pairing incurs SM contention and $2\times$ weight memory for negative speedup (`[NOT PROMISING]`).
- **MoE Crossover ($\rho \ge 0.15$):** `DualPipeV` and `DualPipe` immediately overtake `ZB-V` (`1.054x` at $\rho=0.15$), scaling to **`1.330x`** (`DualPipeV`, `84.3%` F&B overlap, `1.0x` weights) vs **`1.212x`** (`DualPipe`, `2.0x` weights) at $\rho = 0.75$, and peaking at **`1.439x`** (`DualPipeV`) vs **`1.286x`** (`DualPipe`) at $\rho = 1.00$.
- **V-Shape Rank-0 Endpoint Bottleneck (Non-Obvious Failure Mode):** Under heavy Embedding + LM-Head overhead (`+60%` each, Dense, $PP=8, M=32$), naive uniform-layer V-shape (`ZB-V`, `DualPipeV`) folds **both** Stage 0 (Embedding) and Stage $2P-1$ (LM-Head) onto **Rank 0**, doubling Rank-0 compute (`ZB-V = 211.2`, `DualPipeV = 212.7`) and losing by **24%–27%** to linear `ZB-H1` (`161.2`) and bidirectional `DualPipe` (`154.7`, which mirrors endpoints 50/50 across Rank 0 and Rank $P-1$). Under full imbalance (`Emb+Head +50%, MoE Skew +40%, rho=0.75`), `DualPipe` (`181.8`) beats `DualPipeV` (`208.0`), `ZB-H1` (`218.5`), and `ZB-V` (`239.1`) unless V-shape explicitly redistributes transformer layers away from Rank 0.

### Pathway C — Automated Constrained $F/B/W$ Scheduling (Explicit HBM Cap $M_{\text{cap}}$)
- **Critical-Path + Local-Search Auto-Scheduler (`beam_auto_schedule`) `[PROMISING]`:** Strictly enforces `peak_activation_mem <= M_cap` across all tested caps ($0.5P$ to $1.5P$). Beats `ZB-H1` by **+3.0% to +5.2%** under tight HBM caps ($M_{\text{cap}}=0.75P$: `109.00` vs `115.00` at $PP=8, M=32$) and **+2.2% to +2.9%** under imbalanced stages; improves on `ZB-V` by **+0.9% to +2.1%** at tight caps ($M_{\text{cap}} \in \{0.5P, 0.75P, 1.0P\}$).
- **Big-M Disjunctive MILP (`milp_auto_schedule`, HiGHS) `[NOT PROMISING]` for online/large-scale use:** Proves global optimality at $PP=4, M=8, M_{\text{cap}}=2$ (`41.0`, 84 binaries, 1.4s) and hits the exact lower bound `27.0` at $M_{\text{cap}}=4$, but hits an LP-relaxation scaling wall at $M \ge 12$ (252–540 binaries, timing out at 3s without proving optimality).

### Pathway D — Exact 3D Pareto Frontier `(effective_bubble_vs_comp, peak_activation_mem, weight_mem_multiplier)`
- **Dense ($PP=8, M=32, \rho=0.0$):** Pareto-optimal frontier is `{ZB-V (4.95%, 8.0 act, 1x wt), AutoV(0.75P) (8.57%, 6.0 act, 1x wt), AutoV(0.50P) (19.33%, 4.0 act, 1x wt)}`. `1F1B`, `Interleaved-1F1B`, `ZB-H1`, `DualPipe`, and `DualPipeV` are all strictly dominated.
- **MoE ($PP=8, M=64, \rho=0.75$):** Pareto-optimal frontier is `{DualPipeV (12.40% eff-bub, 9.0 act, 1x wt), ZB-V (34.13%, 8.0 act, 1x wt), AutoV(0.75P) (35.46%, 6.0 act, 1x wt), AutoV(0.50P) (48.82%, 4.0 act, 1x wt)}`. Original `DualPipe` (`20.20%`, `9.0` act, `2.0x` wt) is strictly dominated by `DualPipeV` on balanced MoE workloads.
