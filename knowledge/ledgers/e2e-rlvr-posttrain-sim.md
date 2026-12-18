# Ledger: End-to-End RLVR Post-Training Stack Synthesis (`e2e-rlvr-posttrain-sim`)
- **Directory:** `e2e-rlvr-posttrain-sim/`
- **Audit Section(s):** `Cross-Cutting Synthesis (Sec 4.2, 4.4, 4.5.1, 4.11, 4.12)`
- **Verification Contract:** `python3 e2e-rlvr-posttrain-sim/verify.py && pytest e2e-rlvr-posttrain-sim/tests && lean e2e-rlvr-posttrain-sim/proofs.lean` (`PASS`)
- **Last Updated:** Loop 9 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **S3: Novel `StaleGuard-StreamRL` + `VarOpt-AdaptiveG` + Exact EAGLE-3 + Muon-PE3 + Async P2P + Async XGrammar** | `[PROMISING]` | **`92.9%–95.6%`** cluster utilization across 64× H100/B200 (70B & 32B) under $3\times$ CoT growth; **`8.12×`** (H100 70B), **`14.60×`** (B200 70B), **`14.48×`** (H100 32B), **`26.14×`** (B200 32B) Time-to-Target-Pass@1 vs Sync GRPO (`1.52×–1.56×` over Static 50/50 Composed Stack); $\bar{\tau}=1.10 \le 2$, `99.73%–99.76%` ETTR | Exact SpecDec ($\text{TVD}<10^{-15}$), bounded off-policy ($\tau \le 2$) | Elastic TP-aligned ratio solver prevents EAGLE-3 + $3\times$ CoT drift from starving Rollout GPUs; requires $B \ge 128$ prompts/step for Muon-PE3 (`<1.7%` overhead) and bounded queue $Q_{\max} \le 2 B_{\text{train}}$ |
| **S3b: `StaleGuard-StreamRL` + `AdaFreq-SOAP-B1024` Trainer Variant** | `[PROMISING]` | **`93.4%–95.5%`** cluster utilization; **`7.00×`** (H100 70B) to **`22.57×`** (B200 32B) Time-to-Target-Pass@1 vs Sync GRPO; `99.68%–99.74%` ETTR | Exact SpecDec ($\text{TVD}=0$), bounded off-policy ($\tau \le 2$) | Strong second-order alternative when curvature phase shifts dominate; trails Muon-PE3 by `~14%–16%` wall-clock due to `3.60` vs `1.06 B/param` checkpoint state and `1.58×` vs `1.78×` convergence |
| **S2: Composed RLVR Stack with Static 50/50 Rollout:Trainer Split** | `[MIXED]` | **`5.19×–17.24×`** over Sync GRPO, but collapses cluster utilization to **`62.4%–69.6%`** (`25.4%–42.3%` rollout util) | Exact SpecDec ($\text{TVD}=0$), bounded $\tau \le 2$ | EAGLE-3 speeds up rollout `2.3×–4.9×` without speeding up the trainer, leaving static 50% rollout GPUs idle; strictly dominated by `StaleGuard-StreamRL` by `+23.3 to +31.5 pp` util |
| **F1 / S0: Colocated Synchronous GRPO Under Pareto Rollout Lengths** | `[NOT PROMISING]` | **`25.8%–62.4%`** cluster util (`1.00×` baseline, `1.55–2.45 h` TTT); heavy-tailed 32K stragglers block entire 64-GPU cluster at batch barrier | Exact ($\tau=0$) | Straggler makespan $M \max_i L_i \gg \sum_i L_i$ under Pareto $\alpha=1.65$ lengths; Sync PFS + FP32 AdamW (`706 GB` ckpt on 70B) drops ETTR to `97.89%` under 10× fault stress |
| **F2: Unbounded Async Staleness ($\tau \in [4, 8]$)** | `[NOT PROMISING]` | IS variance explodes to **`16.89–17.90`** (vs `0.69` at $\tau \le 2$), collapsing Pass@1 to **`4.0%`** (`TTT = INF`) across all 4 regimes | Approximate (off-policy collapse) | Exponential IS variance $\text{Var}(\rho_\tau) = \exp(2\tau D_{\text{KL}}) - 1$ collapses ESS below `6%` despite `94.5%–96.9%` raw GPU utilization |
| **F3: Lossy / Unverified Speculative Rollout Drafting ($\text{TVD} > 0$)** | `[NOT PROMISING]` | Collapses Pass@1 to **`4.0%`** (`TTT = INF`) across all 4 regimes at $\text{TVD} = 0.154$ despite `95.8%–96.3%` raw utilization | **Lossy** ($\text{TVD} > 0$) | Unverified draft tokens bias RL log-probs ($\log q \neq \log \pi_\theta$), creating $O(\delta \sqrt{L})$ policy-gradient bias and KL divergence blowup |
| **F4: Static 50/50 Split Without Straggler Preemption Under $3\times$ CoT Growth** | `[NOT PROMISING]` | Drops cluster utilization to **`62.5%–64.1%`** (`25.3%–29.5%` rollout util), `3.35×–3.50×` slower TTT than `StaleGuard-StreamRL` | Approximate ($\bar{\tau}=1.76$) | Compounds static-split mismatch with batch-end straggler bubbles and uniform-$G$ zero-advantage waste |

## Reusable Verified Primitives (For Other Problems)
- **`StaleGuard-StreamRL` Elastic Equilibrium Partition Solver (`e2e-rlvr-posttrain-sim/simulator.py:solve_optimal_partition_gpus`, `PROOFS.md` Theorem 1, `proofs.lean:throughput_balance_optimality`)**: Closed-form $r^*_{\text{RT}}(\bar{L}) = \frac{\mu_T(\bar{L})}{\mu_R(\bar{L}) + \mu_T(\bar{L})}$ and TP-aligned discrete solver with hysteresis ($H=6$ steps) guaranteeing `>92%` cluster utilization when composing SpecDec + $3\times$ CoT length drift.
- **`VarOpt-AdaptiveG` Cauchy-Schwarz Rollout Allocator (`e2e-rlvr-posttrain-sim/simulator.py:compute_varopt_g_allocation`, `PROOFS.md` Theorem 4, `proofs.lean:grpo_zero_advantage_all_pass`)**: Allocates $G_d \propto \sqrt{\hat{p}_d(1-\hat{p}_d)/\bar{L}_d}$ with Easy-tier saturation gating ($\hat{p} > 0.92$) to eliminate GRPO zero-advantage waste at `0.75×` token budget.
- **Machine-Checked RLVR Systems Theorem Suite (`e2e-rlvr-posttrain-sim/proofs.lean`)**: 9 declarations / 6 core theorems in pure Lean 4.36.0 core (0 `sorry`, 0 custom `axiom`s, 0 `Mathlib`) covering throughput balance optimality, idle-capacity mismatch identity, bounded queue staleness, GRPO zero-advantage identity, straggler makespan dominance, and lossless SpecDec marginal preservation.
- **Compact Optimizer-State Checkpoint Synergy (`e2e-rlvr-posttrain-sim/hardware_models.py:exact_renewal_ettr`)**: Composing `Muon-PE3` (`1.06 B/2D-param`) with Elastic Async P2P shrinks 70B checkpoint payload `3.27×` (`706.0 GB -> 216.0 GB`), lifting 10×-fault-stress ETTR from `97.89%` to `99.73%`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Composing EAGLE-3 SpecDec (`2.3×–4.9×` rollout speedup) with a static 50/50 disaggregated StreamRL Rollout:Trainer split under $3\times$ CoT length growth (`S2` / `F4`).
  - **`breaks_at`:** Rollout utilization collapses to `25.3%–42.3%` (total cluster utilization `62.4%–69.6%`) immediately once EAGLE-3 shifts the true equilibrium $r^*_{\text{RT}}$ from `~0.42` down to `~0.20–0.25`, costing `1.52×–3.50×` Time-to-Target-Pass@1 vs elastic partitioning.
  - **`salvage`:** StreamRL's disaggregated architecture and partial-rollout preemption remain fully reusable once paired with `StaleGuard-StreamRL`'s dynamic TP-aligned partition controller.
  - **`closeness`:** Static 50/50 only approaches `>85%` utilization without SpecDec (`S1` AR decode: `86.5%–91.3%`) and under stationary CoT lengths.

- **`kind`:** `known_barrier`
  - **`strategy`:** Unbounded asynchronous RLVR rollouts (`F2`, removing the queue-depth cap $Q_{\max} \le \tau_{\max} B_{\text{train}}$ and letting $\tau \in [4, 8]$).
  - **`breaks_at`:** At $\bar{\tau} = 6.03\text{--}6.14$ (with $D_{\text{KL}}^{\text{step}} \approx 0.24$), IS weight variance explodes to `16.89–17.90` ($\text{ESS} < 6\%$), collapsing Pass@1 to `4.0%` (`TTT = INF`) across all 4 cluster/model regimes.
  - **`salvage`:** Bounded async streaming with $Q_{\max} \le 2 B_{\text{train}}$ + partial-rollout preemption ($\bar{\tau} = 1.10$, IS variance `0.69`) + DAPO Clip-Higher ($\epsilon_{\text{hi}}=0.28$).
  - **`closeness`:** Higher staleness ($\tau \ge 4$) would require orders-of-magnitude smaller per-step KL ($D_{\text{KL}}^{\text{step}} < 0.04$), negating RLVR learning speed.

- **`kind`:** `counterexample`
  - **`strategy`:** Lossy / unverified speculative rollout drafting (`F3`, skipping target-policy rejection sampling to gain `+10%` raw token throughput).
  - **`breaks_at`:** Per-token $\text{TVD} = 0.154$ induces sequence-level off-policy log-prob bias $\Omega(\delta \sqrt{L})$ over 2K–32K CoTs, collapsing Pass@1 to `4.0%` (`TTT = INF`) across all 4 regimes.
  - **`salvage`:** Exact rejection sampling (`TVD = 0`, `<1e-15` FP64 parity) preserves `100%` of EAGLE-3's `2.26×–4.99×` batch-adaptive speedup with zero off-policy bias.
  - **`closeness`:** Lossy drafting is only viable for pure inference serving where exact policy log-probs are not differentiated, never for on-policy/bounded-off-policy RLVR training.

- **`kind`:** `known_barrier`
  - **`strategy`:** Colocated synchronous GRPO with uniform $G=16$, AR rollout, FP32 AdamW, and Sync PFS checkpointing (`S0` / `F1`) under heavy-tailed Pareto($\alpha=1.65$) lengths $L \in [256, 32768]$.
  - **`breaks_at`:** Single 32K straggler blocks all 64 GPUs at the batch-end barrier (`25.8%–62.4%` cluster utilization), while uniform $G=16$ wastes `>44%` zero-advantage Easy groups at $p \ge 0.95$, resulting in `8.12×–26.14×` slower Time-to-Target-Pass@1 than `StaleGuard-StreamRL`.
  - **`salvage`:** Strict $\tau = 0$ on-policy semantics remain useful as a reference oracle for validating off-policy clipping thresholds.
  - **`closeness`:** Colocated sync GRPO is only competitive on short, light-tailed prompts ($L_{\max} / \bar{L} < 1.5$) with uniform medium difficulty.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `StaleGuard-StreamRL` to heterogeneous multi-SKU RLVR clusters (e.g., mixed H100 Rollout + B200 Trainer) with dynamic NVLink/RDMA weight-quantization (FP8) broadcast.
- [ ] Formalize continuous Cauchy-Schwarz optimality of `VarOpt-AdaptiveG` over real numbers in Lean 4 once a local Mathlib cache is available.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Synthesis (Full-Stack RLVR Post-Training):** `[Empirical Note — Promising / Cross-Stack Collision]` End-to-end 64× H100 and 64× B200 RLVR simulations (70B & 32B, Pareto $L \in [256, 32768]$ with $3\times$ CoT growth) reveal a key cross-stack interaction: composing exact EAGLE-3 SpecDec with disaggregated StreamRL shifts the Rollout:Trainer equilibrium ratio $r^*_{\text{RT}}(\bar{L})$ sharply toward Trainer GPUs, causing static 50/50 splits to drop to `62.4%–69.6%` cluster utilization (`25.4%–42.3%` rollout util). Our novel **`StaleGuard-StreamRL` + `VarOpt-AdaptiveG`** stack (elastic TP-aligned partitioning + bounded queue $\tau \le 2$ + partial-rollout preemption + exact EAGLE-3 $\text{TVD}=0$ + Muon-PE3 + Elastic Async P2P + Async XGrammar) sustains **`92.9%–95.6%` cluster utilization** and **`99.73%–99.76%` ETTR**, delivering **`8.12×–26.14×`** Time-to-Target-Pass@1 speedup over colocated sync GRPO (`1.52×–1.56×` over static 50/50 composed stacks). Unbounded async staleness ($\tau=6$, IS variance `16.9–17.9`) and lossy SpecDec ($\text{TVD}=0.154$) both collapse Pass@1 to `4.0%` (`[Not Promising]`). All 6 core theorems are machine-checked in pure Lean 4.36.0 (`e2e-rlvr-posttrain-sim/proofs.lean`, 0 `sorry`).
