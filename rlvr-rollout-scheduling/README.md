# RLVR Rollout-vs-Train Engine Scheduling & Off-Policy Staleness Lab (Problem 13)

Adversarial systems & RL theory benchmark auditing **Section 4.11** of `docs/AI Compute Optimization Audit.md`: **GRPO / RLVR rollout-vs-train engine scheduling**, straggler tail mitigation, off-policy staleness cliffs, GRPO zero-advantage collapse, and heterogeneous GPU pool co-design for 70B-class reasoning models (Llama-3-70B, 80 layers, GQA $H_q=64, H_{kv}=8$, FP8 rollout / BF16 train, CoT lengths $512\text{--}65{,}536$ tokens).

## Architecture & Reproducibility

| File | Purpose |
| :--- | :--- |
| `hardware_models.py` | Roofline decode/prefill/training latency, KV-cache capacity, weight-sync latency, and correlated heavy-tailed CoT length generator (`H100`, `H200`, `B200`, `H20`, `MI300X`). |
| `pathway_a_cluster_sim.py` | Conservation-preserving discrete-event simulator for 64–256 GPU RLVR clusters comparing Synchronous Colocated (`veRL / HybridFlow`), Static Disaggregated, and Streaming Partial-Rollout Disaggregation (`StreamRL / SeamlessFlow`). |
| `pathway_b_stragglers.py` | Straggler mitigation lab: EAGLE-3 speculative rollout decoding (Always-On vs. Adaptive Tail-Only + RL drift), Dynamic Migration + Elastic TP4$\to$TP8, Dynamic Length-Budgeting, vs. Static Pool Resizing. |
| `pathway_c_rl_staleness.py` | Numerical GRPO policy-optimization lab measuring off-policy staleness $\tau \in \{0,1,2,4,8,16\}$ across 4 IS/clipping objectives, StreamRL mixed-policy partial rollouts, zero-advantage collapse $p^G+(1-p)^G$, and Dr. GRPO length bias. |
| `pathway_d_hetero_pools.py` | Iso-budget ($\$384/\text{hr}$, 8-GPU node granularity) heterogeneous GPU pool co-design and Cost-per-RL-Step Pareto frontier + H20 re-prefill compute-cliff stress test. |
| `run_all.py` | Runs all four pathways, writes `results/all_results.json`, and generates 4 figures in `results/`. |
| `test_suite.py` | Pytest invariant suite (`6 passed`). |

```bash
python3 -m pytest -v test_suite.py
python3 run_all.py
```

---

## Pathway A: Heavy-Tailed RLVR Cluster Simulator

**Key Finding:** On heavy-tailed Pareto CoTs ($\alpha=1.65$, $512\text{--}64\text{K}$ tokens, $G=8$), **Static Disaggregation** is `[NOT PROMISING]` ($1.02\times\text{--}1.09\times$ over veRL) because without partial-rollout streaming, the rollout pool hits the exact same batch-end 64K straggler barrier while sacrificing GPUs to the training pool. **Conservation-Preserving Streaming Disaggregation (StreamRL / SeamlessFlow)** with bounded staleness $\tau_{\max}=2$ delivers **`2.07x–2.41x`** wall-clock speedup over veRL across 64–256 H100 GPUs without silently dropping long-CoT trajectories (`toks_ratio = 0.94–0.99`).

### Cluster Scale Sweep (H100, 70B FP8 Rollout / BF16 Train, $G=8$, Pareto $\alpha=1.65$)

| Cluster | Naive Colocated | veRL Colocated ($\tau=0$) | veRL Rollout Bubble | Static Disagg ($\tau=1$) | StreamRL ($\tau_{\max}=1$) | StreamRL ($\tau_{\max}=2$) | Speedup ($\tau_{\max}=2$ vs. veRL) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **64× H100** | 481.0 s | 463.0 s | 68.4% | 424.6 s (1.09×) | 358.8 s (1.29×) | **223.5 s** | **2.07×** ($\bar{\tau}=1.76$) |
| **128× H100** | 599.3 s | 577.9 s | 74.1% | 556.8 s (1.04×) | 397.9 s (1.45×) | **239.3 s** | **2.41×** ($\bar{\tau}=1.77$) |
| **256× H100** | 664.5 s | 635.8 s | 76.3% | 607.5 s (1.05×) | 519.9 s (1.22×) | **306.8 s** | **2.07×** ($\bar{\tau}=1.71$) |

### Additional Pathway A Findings
- **Group Size ($G=8$ vs $G=16$ on 128× H100):** StreamRL ($\tau_{\max}=2$) sustains **`1.97×`** ($G=16, B_p=32$) to **`2.03×`** ($G=16, B_p=64$) speedup over veRL.
- **Emergent CoT Length Drift Penalty:** A fixed disaggregated split (`62.5%` rollout) tuned for late-RL long CoTs incurs a **`13.4%–13.9%`** throughput penalty during early/mid RL when the optimal rollout fraction is `75%–87.5%`, confirming the necessity of SeamlessFlow-style elastic pool resizing.

![Pathway A Cluster Scaling](results/pathway_a_cluster_scaling.png)

---

## Pathway B: Straggler Mitigation (EAGLE-3 vs. Dynamic Migration vs. Length-Budgeting)

Evaluated on identical 128× H100 heavy-tailed traces (70B, $G=8$, Pareto $\alpha=1.65$):

| Method (on 128× H100 veRL, except Resize) | Exact? | Mean Step | Speedup | Cost Eff. (Speedup/$) | Rollout Bubble | Truncated Trajs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline veRL (128 GPUs)** | Exact | 606.5 s | 1.00× | 1.00× | 74.0% | 0.0% |
| **Static Pool Resize (+50% GPUs $\to$ 192)** | Exact | 597.0 s | 1.02× | **0.68×** | 79.7% | 0.0% |
| **Dynamic Migration (Rebalance Only)** | Exact | 602.3 s | 1.01× | 1.01× | 70.7% | 0.0% |
| **Dynamic Migration + Elastic TP4$\to$TP8** | Exact | 408.9 s | **1.48×** | **1.48×** | 65.5% | 0.0% |
| **EAGLE-3 Tail-Only (Stale Draft, KL=0.30)** | Exact | 390.8 s | 1.55× | 1.55× | 72.8% | 0.0% |
| **EAGLE-3 Always-On (Fresh, KL=0.02)** | Exact | **241.3 s** | **2.51×** | **2.51×** | 73.5% | 0.0% |
| **EAGLE-3 Adaptive Tail-Only ($B \le 8$, Fresh)** | Exact | 248.6 s | **2.44×** | **2.44×** | 71.2% | 0.0% |
| **Length-Budget Cap (32K)** | Approx. | 332.3 s | 1.83× | 1.83× | 58.9% | 0.7% |
| **Length-Budget Cap (16K)** | Approx. | 178.8 s | 3.39× | 3.39× | 36.0% | 1.9% |

**Key Takeaways:**
1. **Static Pool Resizing (+50% GPUs) is `[NOT PROMISING]` (`1.02×` speedup, `0.68×` cost efficiency):** Amdahl's Law on a single serial 64K straggler means adding extra TP=4 replicas merely adds idle GPUs.
2. **Rebalance-Only Migration is `[NOT PROMISING]` (`1.01×`):** Once a lone 64K straggler occupies its replica, rebalancing other trajectories cannot accelerate it. Pairing migration with **Elastic TP4$\to$TP8 expansion** (harvesting an idle peer replica to double HBM bandwidth) unlocks **`1.48×` exact on-policy speedup** with zero draft-model coupling.
3. **EAGLE-3 Speculative Rollout Decoding is `[PROMISING]` (`2.44×–2.51×` exact on-policy):** Because the straggler tail runs at $B \le 8$ (strictly memory-BW bound), EAGLE-3 delivers $2.76\times\text{--}2.89\times$ token acceleration on the critical path; even after RL policy drift ($D_{\text{KL}}=0.30$), it retains `1.55×`. Compute-bound saturation degrades speedup from `2.89×` ($B=1$) to `2.08×` ($B=64$) and `1.82×` ($B=96$).

![Pathway B Straggler Mitigation](results/pathway_b_stragglers.png)

---

## Pathway C: Off-Policy Staleness Cliff & GRPO Zero-Advantage Collapse Lab

### C1. Off-Policy Staleness Cliff ($\tau \in \{0, 1, 2, 4, 8, 16\}$, 4-seed mean, $H=8, G=8$)

| Update Rule | $\tau=0$ (On-Policy) | $\tau=1$ | $\tau=2$ | $\tau=4$ | $\tau=8$ | $\tau=16$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GRPO PPO-Clip ($\epsilon=0.2$)** — Pass@1 / Steps$\to$80% | 99.1% / 32.2 | 99.1% / 37.2 | **98.7% / 42.2** | 98.2% / 56.0 | 94.7% / 74.8 | **82.8% / 113.2** |
| **DAPO Clip-Higher ($\epsilon_{\text{hi}}=0.28$)** — Pass@1 / Steps$\to$80% | 99.0% / 32.2 | 99.1% / 36.0 | **99.0% / 39.8** | 98.7% / 48.5 | 96.7% / 63.5 | 89.3% / 94.8 |
| **Sequence-Level IS Clip** — Pass@1 / ESS% | 98.4% / 97.2% | 97.2% / 95.5% | 94.0% / 93.7% | 90.2% / 90.1% | 82.8% / 83.9% | **72.7% / 74.5%** |
| **StreamRL Partial-Rollout Mix (PPO)** — Pass@1 / Steps$\to$80% | — | 99.1% / 36.0 | **99.0% / 37.2** | 99.0% / 41.0 | 98.5% / 43.5 | 96.6% / 59.8 |

- **Exact Staleness Cliff ($\tau^*$):**
  - Combining Pathway A's throughput speedup (`2.41×` at $\tau_{\max}=2$) with Pathway C's sample-efficiency factor (`42.2 / 32.2 = 1.31×` steps for PPO-Clip; `37.2 / 32.2 = 1.16×` for StreamRL partial-rollout mix), **$\tau \in \{1, 2\}$ is the `[PROMISING]` sweet spot** (`1.84×–2.08×` net wall-clock speedup to 80% Pass@1).
  - At **$\tau = 4$**, PPO-Clip needs `1.74×` more steps (`5.9%` clipping); by **$\tau \ge 8$**, sample-efficiency loss (`2.32×–3.52×` more steps, `11.1%–19.0%` clipping, Pass@1 dropping to `82.8%`) completely cancels throughput gains — **$\tau \ge 8$ is `[NOT PROMISING]`**.
  - **Sequence-Level IS (`seq_is_clip`) is `[NOT PROMISING]`:** Multiplying ratios across tokens collapses ESS (`74.5%` even at $H=8$, `33.8%` clipping, Pass@1 `72.7%`); token-level clipped IS (especially DAPO Clip-Higher) is mandatory.

### C2. GRPO Zero-Advantage Collapse & Remedies
- Exact analytical collapse $\mathbb{E}[p^G + (1-p)^G]$ at $G=8$ reaches **`41.0%`** in Early RL ($\bar{p}=0.17$), **`43.7%`** in Late RL ($\bar{p}=0.85$), and **`44.3%`** on Bimodal Polarized datasets (dropping to `27.1%–33.2%` at $G=16$).
- On a polarized RLVR task (easy/medium/hard prompts):
  - `fixed_G8`: `94.1%` overall (`83.0%` Hard), only `29.2%` active prompts, `1.00×` rollout cost.
  - `fixed_G16`: `99.0%` overall (`97.2%` Hard), `2.00×` rollout cost.
  - `dapo_dynamic_resample`: `99.6%` overall (`98.9%` Hard), **`2.41×` rollout compute tax** (hits a compute-tax cliff when $\bar{P}_{\text{zero}} > 75\%$).
  - `adaptive_G_curriculum`: Beats `fixed_G8` on Hard (`85.1%` vs `83.0%`) while **cutting rollout compute by 21% (`0.79×`)** by skipping saturated prompts ($\hat{p} > 0.92$).
- **Dr. GRPO Length-Bias Fix:** Standard $1/|y_i|$ normalization imposes a **`32.0×`** stronger per-token gradient penalty on 1K-token failures than 32K-token failures, biasing the actor toward verbose rambling; constant $1/L_{\max}$ normalization restores exact `1.0×` balance.

![Pathway C Staleness and Zero Advantage](results/pathway_c_staleness_grpo.png)

---

## Pathway D: Heterogeneous GPU Pool Co-Design (Iso-Budget `~$384/hr`)

| Configuration (8-GPU Node Granularity) | Pool Split (R/T) | Hourly Spend | Mean Step | Cost / RL Step | vs. H100 veRL |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **StreamRL: B200(R) + B200(T)** *(Pareto Optimal)* | 32R / 24T | $364/hr | **110.6 s** | **$11.19** | **-82.6%** |
| StreamRL: H200(R) + H200(T) | 40R / 64T | $395/hr | 147.8 s | $16.22 | -74.8% |
| StreamRL: H200(R) + B200(T) | 32R / 40T | $382/hr | 153.6 s | $16.28 | -74.7% |
| StreamRL: MI300X(R) + B200(T) | 72R / 32T | $388/hr | 151.9 s | $16.37 | -74.5% |
| StreamRL: H100(R) + H100(T) | 40R / 88T | $384/hr | 187.8 s | $20.03 | -68.8% |
| StreamRL: H20(R) + H100(T) | 152R / 48T | $387/hr | 202.4 s | $21.76 | -66.2% |
| StreamRL: H20(R) + B200(T) | 48R / 48T | $389/hr | 204.1 s | $22.04 | -65.7% |
| veRL Colocated: B200 | 56 (shared) | $364/hr | 337.8 s | $34.16 | -46.9% |
| veRL Colocated: MI300X | 152 (shared) | $380/hr | 441.0 s | $46.55 | -27.6% |
| veRL Colocated: H200 | 104 (shared) | $395/hr | 464.6 s | $51.00 | -20.7% |
| veRL Colocated: H100 *(Baseline)* | 128 (shared) | $384/hr | 602.8 s | $64.30 | 0.0% |

**Adversarial Falsification Finding (`H20(R) + B200(T)` is `[NOT PROMISING]` vs. Homogeneous `B200`):**
Despite H20 offering $2\times$ higher headline HBM bandwidth per dollar ($2.50$ vs. $1.23\text{ TB/s/\$}$), `H20(R) + B200(T)` costs **`$22.04/step` (`204.1 s`)** — nearly **$2\times$ worse** than homogeneous `StreamRL B200` (**`$11.19/step`, `110.6 s`**) and even worse than `H100+H100` (`$20.03/step`), for two physical reasons:
1. **Low Ridge-Point Compute Cliff:** H20's $148\text{ TFLOPS}$ BF16 / $296\text{ TFLOPS}$ FP8 yields a ridge point of only $37\text{--}74\text{ FLOP/byte}$, turning continuous-batching decode ($B \ge 16$) and long-prompt prefill ($4\text{K}\text{--}16\text{K}$, where cost degrades to `$30.39–$34.26/step`) compute-bound.
2. **Per-Replica Serial Straggler Ceiling:** Under bounded staleness $\tau_{\max}=2$, extra cheap H20 replicas cannot accelerate a single serial 64K trajectory; B200's $8.0\text{ TB/s}$ per-GPU HBM bandwidth finishes 64K stragglers in half the wall-clock time.

![Pathway D Heterogeneous Pareto](results/pathway_d_hetero_pareto.png)
