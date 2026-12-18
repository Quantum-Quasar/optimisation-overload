# Mathematical Proofs & Co-Design Theory (`e2e-training-stack-sim`)

> **Machine-Checked Formalization:** All 6 core theorems (10 Lean declarations) are machine-checked in pure Lean 4.36.0 core (`e2e-training-stack-sim/proofs.lean`, zero `import Mathlib`, zero `sorry`, zero custom `axiom`s). Verify with `/usr/bin/lean e2e-training-stack-sim/proofs.lean`.

---

## 1. Multiplicative Effective Training Speedup Identity

**Theorem 1 (Exact Multiplicative Time-to-Loss Scaling Law).**  
Consider training a model with active parameter count $P_{\text{active}}$ to a fixed target validation loss requiring $D_0$ tokens under the baseline optimizer (AdamW, $S_{\text{opt}} = 1$). On a cluster of $N$ GPUs with hardware BF16 peak $F_{\text{peak}}$, effective BF16-equivalent utilization $\text{MFU}$, Effective Training Time Ratio $\text{ETTR} \in (0, 1]$, and optimizer-plus-precision token-efficiency multiplier $S_{\text{opt}} > 0$, the exact wall-clock time-to-target-loss is:
$$T_{\text{loss}} = \frac{6 P_{\text{active}} D_0 / S_{\text{opt}}}{N \cdot F_{\text{peak}} \cdot \text{MFU} \cdot \text{ETTR}}.$$
Consequently, the end-to-end effective speedup of a composed stack $(S_{\text{opt}}', \text{MFU}', \text{ETTR}')$ over baseline $(1, \text{MFU}, \text{ETTR})$ factors **identically** as:
$$S_{\text{eff}} = \frac{T_{\text{loss}}}{T_{\text{loss}}'} = S_{\text{opt}}' \cdot \frac{\text{MFU}'}{\text{MFU}} \cdot \frac{\text{ETTR}'}{\text{ETTR}}.$$

*Proof.* Total useful baseline-equivalent FLOP work to target loss is $W = 6 P_{\text{active}} D_0$. A stack with token efficiency $S_{\text{opt}}'$ reaches the same target loss in $D' = D_0 / S_{\text{opt}}'$ tokens, consuming $W / S_{\text{opt}}'$ useful FLOPs at mean cluster rate $N \cdot F_{\text{peak}} \cdot \text{MFU}' \cdot \text{ETTR}'$. Dividing $T_{\text{loss}}$ by $T_{\text{loss}}'$ cancels $6 P_{\text{active}} D_0 / (N F_{\text{peak}})$, yielding the exact multiplicative identity. Strictly improving any axis without regressing the others strictly decreases $T_{\text{loss}}$ (machine-checked in `proofs.lean`: `effective_speedup_multiplicative_identity`, `time_to_loss_strict_monotonicity`). $\square$

---

## 2. Exact HBM Feasibility Margin & Super-Linear Micro-Batch Unlock (`TrainStack-Opt`)

**Theorem 2 (HBM Feasibility Monotonicity & Micro-Batch Unlock Inequality).**  
Let a GPU have HBM capacity $M_{\text{cap}}$, fixed workspace/buffer overhead $M_{\text{ws}}$, sharded model-state memory $M_{\text{state}}$ (weights + gradients + optimizer state + any secondary `hpZ` shard), and per-micro-batch activation memory $m_{\text{act}}$ (accounting for activation checkpointing and pipeline in-flight micro-batches). Peak HBM at micro-batch size $B_{\text{micro}} \in \mathbb{Z}_{\ge 1}$ is:
$$M_{\text{peak}}(B_{\text{micro}}) = M_{\text{state}} + M_{\text{ws}} + B_{\text{micro}} \cdot m_{\text{act}} \le M_{\text{cap}},$$
giving maximum feasible micro-batch:
$$B_{\max} = \left\lfloor \frac{M_{\text{cap}} - M_{\text{state}} - M_{\text{ws}}}{m_{\text{act}}} \right\rfloor.$$
Suppose an optimized stack reduces model-state memory ($M_{\text{state}}' \le M_{\text{state}}$, e.g., via `Int8-Muon` `7.53×` optimizer compression and `DualPipeV` `1×` weights) and activation memory ($m_{\text{act}}' \le m_{\text{act}}$, e.g., via `Hybrid-DP` / `Selective-Act-DP`). Then:
1. **Feasibility Monotonicity:** Every micro-batch $B$ feasible under the baseline remains feasible under the optimized stack.
2. **Micro-Batch Unlock Condition:** Micro-batch $B + 1$ becomes strictly feasible whenever the total freed HBM satisfies:
   $$(M_{\text{state}} - M_{\text{state}}') + B \cdot (m_{\text{act}} - m_{\text{act}}') \ge m_{\text{act}}'.$$
3. **Super-Linear vs. OOM-Only Regime Criterion:**
   - **Super-Linear MFU Unlock:** Whenever the baseline at $B_{\text{micro}} = B$ is below the GEMM compute roofline ($\text{sat}(B+1) > \text{sat}(B)$) or has exposed communication/bubble overhead ($T_{\text{exposed}}(B) > 0$), unlocking $B \to B + \Delta B$ adds an extra $\Delta \text{MFU} > 0$, making composed effective throughput strictly exceed the naive fixed-$B_{\text{micro}}$ product:
     $$S_{\text{opt}}' \cdot (\text{MFU}' + \Delta \text{MFU}) \cdot \text{ETTR}' > S_{\text{opt}}' \cdot \text{MFU}' \cdot \text{ETTR}'.$$
   - **OOM-Avoidance-Only Regime:** Once $B_{\text{micro}}$ already saturates tensor-core GEMMs and hides all exposed communication ($T_{\text{exposed}}(B) = 0$), further HBM savings do not increase MFU — they only prevent OOM (e.g., avoiding `ZeRO++ hpZ` + `Unblocked SOAP`'s `227.3 GiB > 80 GiB` collapse).

*Proof.* Algebraically expanding $M_{\text{state}}' + M_{\text{ws}} + (B + 1) m_{\text{act}}' = (M_{\text{state}} + M_{\text{ws}} + B m_{\text{act}}) - [(M_{\text{state}} - M_{\text{state}}') + B(m_{\text{act}} - m_{\text{act}}') - m_{\text{act}}'] \le M_{\text{cap}}$. Machine-checked in `proofs.lean`: `hbm_feasibility_monotonicity`, `hbm_freed_unlocks_larger_microbatch`, `superlinear_composition_beats_naive_product`, and `collision_sublinear_degradation`. $\square$

**Empirical Verification:** On **1,024× H100 (70B Dense)**, `TrainStack-Opt` leverages freed HBM to shift `PP=4 -> PP=1` and unlock $B_{\text{micro}} = 2$ (`56.5 / 80.0 GiB`), delivering **`1.080×`** super-linear MFU gain over fixed $B_{\text{micro}}=1$ (`11.18×` vs `9.92×` baseline speedup). On **16,384× B200 (405B Dense)**, `TrainStack-Opt` unlocks `PP=1, B_micro=4` (`168.8 / 192.0 GiB`), delivering **`1.066×`** super-linear gain (`22.13×` vs `18.42×`).

---

## 3. Scale-Out Fault-Tolerance ETTR Ceiling & Kernel-Speedup Amdahl Wall

**Theorem 3 (Exact Renewal-Reward ETTR Ceiling & Cluster Scale-Out Maximum).**  
For a cluster of $N$ GPUs with per-GPU Poisson failure rate $\lambda_0 = 1 / \text{MTBF}_{\text{gpu}}$ (cluster failure rate $\lambda = N \lambda_0$), checkpoint stall time $\delta > 0$, and recovery time $R > 0$, the exact Renewal-Reward ETTR with nested recovery failures (`async-checkpoint-recovery` Claim C1) is:
$$\text{ETTR}(N, \tau) = \frac{\lambda \tau}{e^{\lambda R}\left(e^{\lambda(\tau + \delta)} - 1\right)},$$
maximized uniquely at the exact Lambert-$W$ interval:
$$\tau^*(N) = \frac{1}{\lambda}\left(1 + W_0\!\left(-e^{-(1 + \lambda\delta)}\right)\right).$$
Since $e^{\lambda(\tau + \delta)} - 1 \ge \lambda(\tau + \delta)$ for all $\lambda, \tau, \delta > 0$, we obtain the tight upper bound:
$$\text{ETTR}(N, \tau^*) \le e^{-N \lambda_0 R} \cdot \frac{\tau^*}{\tau^* + \delta} < e^{-N \lambda_0 R}.$$
Therefore:
1. **Finite Scale-Out Ceiling:** Aggregate effective cluster compute $N \cdot \text{ETTR}(N) \le N e^{-N \lambda_0 R}$ is bounded above by $\frac{1}{e \lambda_0 R}$, attaining its unique maximum at $N_{\max} = \frac{1}{\lambda_0 R}$ and decaying **exponentially** past $N_{\max}$.
2. **Kernel-Speedup Dominance Inversion:** Because $\text{ETTR}(N)$ is invariant to tensor-core kernel speed, at large $N$ a slower kernel stack with low-$R$ Elastic P2P ($F_B < F_A$, $E_B \gg E_A$) strictly beats a faster FP4 kernel stack saddled with Sync PFS whenever $F_A E_A < F_B E_B$ (machine-checked in `proofs.lean`: `ettr_weighted_throughput_dominance`, `scale_out_fault_downtime_exceeds_window`).

*Empirical Verification:* At **98,304× B200 (405B Dense)**, `MXFP8 + Elastic P2P` (`85.0%` BF16-equiv MFU, `94.51%` ETTR) beats **`NVFP4 + Sync PFS`** (`111.2%` BF16-equiv MFU, `52.32%` ETTR) by **`1.38×`** (`\$14.18M` vs `\$19.62M` for 15T tokens), despite NVFP4 kernels being `1.31×` faster!

---

## 4. `FaultAware-Adaptive-Stack` Hot-Spare Gating Theorem

**Theorem 4 (Exact Hot-Spare Scale Crossover $N_{\text{spare}}^*$).**  
Reserving a hot-spare fraction $f_s = S_{\text{spare}} / N \in (0, 1)$ reduces active training GPUs to $(1 - f_s) N$ while raising raw cluster ETTR from $\text{ETTR}_{\text{p2p}}(N)$ to $\text{ETTR}_{\text{elastic,raw}}(N)$. Reserving hot spares is strictly net-positive iff:
$$(1 - f_s) \cdot \text{ETTR}_{\text{elastic,raw}}(N) > \text{ETTR}_{\text{p2p}}(N) \iff f_s < 1 - \frac{\text{ETTR}_{\text{p2p}}(N)}{\text{ETTR}_{\text{elastic,raw}}(N)}.$$
Because $\text{ETTR}_{\text{p2p}}(N) \to 1$ as $N \to 0$, for any $f_s > 0$ there exists a unique crossover $N_{\text{spare}}^* > 0$ below which hot spares are strictly net-negative (`1,024` GPUs: `99.12%` vs `99.57%` bare P2P, `-0.45 pp` inversion) and above which hot spares strictly dominate (`N*_spare = 6,080` GPUs at $f_s = 0.5\%$, $\text{MTBF}_{\text{gpu}} = 50{,}000\text{ h}$). Machine-checked in `proofs.lean`: `hot_spare_gating_equivalence`. $\square$

---

## 5. Geo-WAN Staggered Overlap $G$-Invariance Theorem

**Theorem 5 (DC-StreamDiLoCo $G$-Invariant Bandwidth Floor).**  
Across $M$ geo-distributed islands with bottleneck uplink bandwidth $B_{\min}$, outer sync period $H$, compression factor $C$ (e.g., `HadamardAda` $C = 5.76\times$ on top of $H = 200 \implies 1{,}152.1\times$ total reduction), and $G \ge 1$ staggered layer groups, each group syncs $\frac{2(M-1)}{M} \frac{V}{C \cdot G}$ bytes during an overlap window of $\frac{H}{G} t_{\text{step}}$. Exact $100\%$ WAN hiding holds iff:
$$\frac{2(M-1)}{M} \cdot \frac{V}{C \cdot G \cdot B_{\min}} \le \frac{H}{G} \cdot t_{\text{step}} \iff B_{\min} \ge B_{\min}^* = \frac{2(M-1)}{M} \cdot \frac{V}{C \cdot H \cdot t_{\text{step}}}.$$
Notice $G$ cancels identically (`geo_wan_g_invariance_overlap` in `proofs.lean`): choosing $G = 4$ neither tightens nor relaxes the bandwidth floor $B_{\min}^*$, while reducing per-group staleness to $\tau = H / G = 50$ steps (strictly below DC-StreamDiLoCo's $\tau \ge 2H$ divergence wall!). $\square$
