# End-to-End RLVR Post-Training Stack Simulator (`e2e-rlvr-posttrain-sim`)

**Audit Section:** Cross-Cutting Synthesis (`Sec 4.2, 4.4, 4.5.1, 4.11, 4.12`)  
**Scope:** Full-stack deterministic discrete-event + RL policy-gradient simulator composing **StreamRL Async Disaggregated Rollouts** $\times$ **Exact EAGLE-3 Tree SpecDec** $\times$ **Adaptive-$G$ Dr. GRPO** $\times$ **Muon-PE3 / AdaFreq-SOAP** $\times$ **Elastic Async P2P Checkpointing** $\times$ **Async XGrammar Verification** on **64× H100-SXM5** and **64× B200-SXM** clusters for **70B** and **32B** reasoning post-training under heavy-tailed Pareto rollout lengths ($L \in [256, 32768]$) with $3\times$ CoT length growth.

---

## 1. Grounded Repository Parameters

Every subsystem in `hardware_models.py` and `simulator.py` is calibrated directly against verified `claim.json` contracts in this repository:
- **`rlvr-rollout-scheduling`**: StreamRL ($\tau_{\max}=2$) partial-rollout preemption, DAPO Clip-Higher ($\epsilon_{\text{hi}}=0.28$), staleness cliff at $\tau \in [4, 8]$, Dr. GRPO length-bias removal.
- **`speculative-tree-medusa-eagle`**: Batch-adaptive EAGLE-3 tree speedup anchors ($B=1 \to 4.99\times$, $B=16 \to 3.63\times$, $B=64 \to 2.26\times$, $B=128 \to 1.78\times$) and exact rejection sampling ($\text{TVD} = 0$).
- **`ttc-budget-forcing-lab`**: Mixed-difficulty 50/30/20 (Easy $p_0=0.85$, Medium $p_0=0.40$, Hard $p_0=0.08$) reasoning workload and uniform-allocation waste bounds.
- **`muon-vs-adamw-opt` & `second-order-kfac-shampoo`**: `Muon-PE3` (`1.78×` FLOP convergence efficiency, `<1.7%` overhead at $B \ge 128$, `1.06 B/2D-param` Int8 momentum — `7.53×` smaller than FP32 AdamW) and `AdaFreq-SOAP-B1024` (`1.58×` convergence, `3.60 B/param`).
- **`async-checkpoint-recovery`**: Exact Renewal-Reward ETTR with nested recovery failures and Lambert-$W$ optimal cadence $\tau^*$.
- **`fsm-cfg-constrained-overhead` & `fused-topp-xgrammar`**: Async XGrammar CPU-GPU overlap (`0.0%` overhead) + grammar-pruned speculative verification (`99.53%` 1-pass resolution, `0` illegal tokens).

---

## 2. Novel Research-Grade Algorithms (`PROOFS.md` & `proofs.lean`)

1. **`StaleGuard-StreamRL` (Staleness-Bounded Elastic Ratio Controller + Truncated-IS + Straggler Preemption):**
   - **Key Cross-Stack Discovery:** Composing EAGLE-3 SpecDec with StreamRL accelerates rollout generation by `2.3×–4.9×` *without* accelerating the trainer, causing a naive **static 50/50 Rollout:Trainer split (`S2`)** to collapse to `25.4%–42.3%` rollout utilization (`62.4%–69.6%` total cluster utilization). Simultaneously, $3\times$ CoT length growth shifts the equilibrium ratio $r^*_{\text{RT}}(\bar{L}_t)$ dynamically over training.
   - `StaleGuard-StreamRL` solves the exact TP-aligned discrete balance problem $n_R^*(t) \mu_R(\bar{L}_t) \approx (N - n_R^*(t)) \mu_T(\bar{L}_t)$ with hysteresis ($H = 6$ steps, `1.8 s` amortized rebinding), enforces a hard queue cap $Q_{\max} = \tau_{\max} B_{\text{train}}$ ($\tau_{\max} = 2$), and preempts/resumes long stragglers under fresh weights ($\bar{\tau} = 1.10$).
2. **`VarOpt-AdaptiveG` (Cauchy-Schwarz Information-Optimal Difficulty-Aware Rollout Allocator):**
   - Allocates $G_d \propto \sqrt{\hat{p}_d(1 - \hat{p}_d)/\bar{L}_d}$ clipped to $[4, 24]$, cutting rollout compute on saturated Easy prompts ($\hat{p}_d > 0.92$, where uniform $G=16$ suffers `>44%` zero-advantage waste) and concentrating rollouts on high-variance Medium/Hard prompts with Dr. GRPO length normalization.

---

## 3. Headline Quantitative Results (Deterministic Seed = 42, $B = 128$ Prompts/Step)

| Regime | Stack Configuration | Cluster Util | Rollout / Train Util | Eff. $\tau$ | IS Var | ETTR | Final Pass@1 | TTT (h) | Speedup vs S0 | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **64× H100 (70B)** | `S0` Colocated Sync GRPO Baseline | 62.4% | 26.6% / 35.8% | 0.00 | 0.00 | 97.89% | 98.4% | 2.45 | `1.00×` | OK |
| **64× H100 (70B)** | `S1` Static 50/50 StreamRL (AR) | 86.5% | 73.3% / 99.8% | 1.10 | 0.77 | 97.89% | 97.8% | 1.57 | `1.56×` | OK |
| **64× H100 (70B)** | `S2` Composed Static 50/50 Stack | 62.4% | 25.4% / 99.4% | 1.10 | 0.69 | 99.73% | 96.8% | 0.47 | `5.19×` | OK |
| **64× H100 (70B)** | **`S3` `StaleGuard-StreamRL` + Muon-PE3** | **93.9%** | **80.0% / 98.6%** | **1.10** | **0.69** | **99.73%** | **96.8%** | **0.30** | **`8.12×`** | **OK** |
| **64× H100 (70B)** | `S3b` `StaleGuard-StreamRL` + AdaFreq-SOAP | 94.0% | 79.8% / 98.7% | 1.10 | 0.71 | 99.68% | 96.6% | 0.35 | `7.00×` | OK |
| **64× H100 (70B)** | `F2` Unbounded Async Staleness ($\tau=6$) | 94.5% | 84.4% / 97.9% | 6.14 | **17.90** | 99.73% | **4.0%** | **INF** | **FAIL** | **COLLAPSED** |
| **64× H100 (70B)** | `F3` Lossy / Unverified SpecDec ($\text{TVD}>0$) | 95.8% | 88.9% / 98.0% | 1.10 | 0.69 | 99.73% | **4.0%** | **INF** | **FAIL** | **COLLAPSED** |
| **64× H100 (70B)** | `F4` Static 50/50 No-Preempt ($3\times$ CoT) | 62.5% | 25.3% / 99.8% | 1.76 | 1.32 | 99.73% | 98.7% | 1.04 | `2.35×` | OK (Slow) |
| **64× B200 (70B)** | `S0` Colocated Sync GRPO Baseline | 37.8% | 16.5% / 21.3% | 0.00 | 0.00 | 97.89% | 98.4% | 1.80 | `1.00×` | OK |
| **64× B200 (70B)** | **`S3` `StaleGuard-StreamRL` + Muon-PE3** | **95.1%** | **88.8% / 97.1%** | **1.10** | **0.69** | **99.73%** | **96.8%** | **0.12** | **`14.60×`** | **OK** |
| **64× H100 (32B)** | **`S3` `StaleGuard-StreamRL` + Muon-PE3** | **95.6%** | **89.4% / 97.5%** | **1.10** | **0.69** | **99.76%** | **96.8%** | **0.14** | **`14.48×`** | **OK** |
| **64× B200 (32B)** | **`S3` `StaleGuard-StreamRL` + Muon-PE3** | **92.9%** | **90.1% / 94.0%** | **1.10** | **0.69** | **99.76%** | **96.8%** | **0.06** | **`26.14×`** | **OK** |

---

## 4. Exact Reproduction Commands

```bash
python3 e2e-rlvr-posttrain-sim/verify.py
pytest e2e-rlvr-posttrain-sim/tests
lean e2e-rlvr-posttrain-sim/proofs.lean
```
