# Ledger: Distributed FP8/BF16 Muon Optimizer with Low-Rank Newton-Schulz & ZeRO-2 Overlap
- **Directory:** `muon-newton-schulz-fp8-comm/`
- **Audit Section(s):** Wave 29 — Distributed Low-Precision Optimizers & ZeRO-2/FSDP Overlap
- **Verification Contract:** `python3 muon-newton-schulz-fp8-comm/verify.py` (`PASS`) + `/usr/bin/lean muon-newton-schulz-fp8-comm/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`) + `pytest -q muon-newton-schulz-fp8-comm/` (`PASS`)
- **Last Updated:** Wave 29 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Subspace-NS-FP8-SR`** (Master-Free BF16+SR + Blockwise FP8 Momentum + Low-Rank NS5) | `[PROMISING]` | 3.0625 B/param state (**4.57x** vs FP32 AdamW, **3.27x** vs FP32 Muon); **41.15x** NS5 FLOP reduction (4096², r=256); 0.0537 vs 0.0519 loss ratio parity (+0.18 pp); 0.2097 top-$r$ polar error (spec 1.1370). | Exact bit/FLOP bounds in Lean 4; deterministic fixed-seed numerical parity (SR bias $<10^{-4}$). | Requires BF16/FP32 intermediate accumulators inside NS5 and effective gradient rank $r \ll \min(m,n)$. |
| **`ZeRO2-Muon-Overlap`** (Layer-Pipelined FP8 RS + Overlapped Low-Rank NS5 + Low-Rank Factor FP8 AG) | `[PROMISING]` | At 64L/4096²/$N_{dp}=64$: 427.26 ms step vs 483.29 ms unoverlapped (-11.6%); **98.1%** overlap efficiency (0.36 ms exposed comm vs 48.04 ms); **3.35x** less comm volume (5.05 GB vs 16.91 GB); 13.22 GB vs 17.72 GB state HBM. | Exact discrete-event overlap simulator + Lean 4 makespan/crossover proofs. | Low-rank AG strictly beats full-matrix AG iff $2r < \min(m,n)$. |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | 10 theorems compiled with 0 `sorry`, 0 custom axioms, 0 warnings (`Init` only). | Machine-checked exact integer/natural arithmetic. | Covers discrete bit-width, FLOP, crossover, RTN/SR, sensitivity, and overlap inequalities. |
| **`Naive-BF16-RTN-Muon`** (Dead End D1: Master-Free BF16 with Deterministic RTN) | `[NOT PROMISING]` | **98.25%** zero-update vanishing; final loss ratio stalls at 0.8789 (**16.4x worse** than `Subspace-NS-FP8-SR`). | Exact RTN bit-level simulation + Lean 4 Theorem 7. | Breaks whenever $|\eta O_{ij}| < \frac{1}{2}\text{ulp}_{\text{BF16}}(|W_{ij}|) \approx 2^{-8}|W_{ij}|$. |
| **`Pure-FP8-Accum-NS5`** (Dead End D2: Pure FP8-E4M3 Intermediate Accumulation in NS5) | `[NOT PROMISING]` | Top-$r$ polar error explodes to 1.6907 (**8.06x worse**); spectral norm overshoots to 1.9091 (+90.9%). | Exact tiled FP8-E4M3 simulation + Lean 4 Theorem 9. | Breaks because quintic NS5 sensitivity $|a|+3|b|+5|c| = 27.927$ amplifies $\epsilon_{\text{FP8}} = 2^{-4}$ by $1.745\times > 1$ per step. |
| **`Distributed-Full-NS5-AllReduce`** (Dead End D3: Sharded Full-Rank NS5 with 5x Gram All-Reduce/Layer) | `[NOT PROMISING]` | Comm volume blows up to 101.47 GB (**20.1x** vs `ZeRO2-Muon-Overlap`); exposed comm 270.95 ms (**752x**); step time 706.20 ms (**1.65x slower**). | Exact ZeRO-2/All-Reduce comm model + Lean 4 Theorem 10. | Breaks due to $K=5$ sequential blocking $m \times m$ Gram All-Reduces per layer. |

## Reusable Verified Primitives (For Other Problems)
- **`Subspace-NS-FP8-SR` (Master-Free 3.0625 B/param Optimizer State)**: Exact BF16 stochastic rounding (`bf16_sr`) + UE8M0 block-16 FP8-E4M3 momentum (`blockwise_fp8_e4m3`) + 1-power-iter randomized polar NS5 (`ns5_low_rank_fp8_mixed`) in `muon-newton-schulz-fp8-comm/muon_sim.py`.
- **`Low-Rank Factor All-Gather Crossover` (`r*(m+n) < m*n`)**: Machine-checked in `muon-newton-schulz-fp8-comm/proofs.lean` (`low_rank_comm_crossover`); reusable for any distributed low-rank optimizer (GaLore, Muon, Shampoo) under ZeRO-2/FSDP.
- **`Quintic NS5 Sensitivity Bound` (`|a|+3|b|+5|c| = 27.927`)**: Machine-checked in `muon-newton-schulz-fp8-comm/proofs.lean` (`ns5_fp8_error_amplification`); establishes the exact minimum accumulator precision floor (BF16/FP32) for polynomial matrix iterations.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-BF16-RTN-Muon` — eliminate FP32 master weights by storing weights directly in BF16 and applying deterministic round-to-nearest (`bf16_rtn`) after each Muon orthogonalized update.
  - **`breaks_at`:** Entrywise update magnitude $|\eta O_{ij}| < \frac{1}{2}\text{ulp}_{\text{BF16}}(|W_{ij}|) = 2^{-8}|W_{ij}|$ (`0.00390625` at $|W| \in [1, 2)$). In our 140-step cosine-decayed benchmark, **98.25%** of updates vanish to zero and final loss stalls at `0.8789` vs `0.0537` (**16.4x worse**).
  - **`salvage`:** Eliminating FP32 master weights is completely sound once deterministic RTN is replaced by unbiased 16-bit stochastic rounding (`bf16_sr`, Theorem 8), which achieves $<10^{-4}$ bias below half-ULP at zero extra memory.
  - **`closeness`:** Only works during early high-LR warmup when $|\eta O_{ij}| \gg 0.004 |W_{ij}|$; fails immediately during cosine decay or fine-tuning unless SR or residual error feedback is added.

- **`kind`:** `known_barrier`
  - **`strategy`:** `Pure-FP8-Accum-NS5` — execute both GEMM inputs and intermediate tile/polynomial accumulators of 5-step quintic Newton-Schulz in FP8-E4M3 to maximize Tensor Core throughput.
  - **`breaks_at`:** 3-bit FP8-E4M3 mantissa ($\epsilon = 2^{-4} = 0.0625$) combined with quintic NS5 sensitivity $|a|+3|b|+5|c| = 27.927$ yields per-step error amplification $27.927 / 16 = 1.7454 > 1$ (Theorem 9), driving top-$r$ polar error to `1.6907` (**8.06x worse**) and spectral norm to `1.9091` (+90.9% overshoot).
  - **`salvage`:** Quantizing GEMM *inputs* to blockwise FP8-E4M3 (`blockwise_fp8_e4m3`, block=16) while keeping Tensor Core *accumulators* in BF16/FP32 recovers `0.2097` polar error and `1.1370` spectral norm while retaining full FP8 Tensor Core input bandwidth.
  - **`closeness`:** Would require either $\ge 6$ mantissa bits in the accumulator (FP16/BF16/FP32) or a lower-degree damped iteration with sensitivity $< 16$.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Distributed-Full-NS5-AllReduce` — shard each $m \times n$ matrix across $N_{dp}$ ranks and execute full-rank 5-step NS5 via 5 sequential Gram matrix All-Reduces per layer.
  - **`breaks_at`:** $K=5$ sequential $m \times m$ Gram All-Reduces per layer at $N_{dp}=64$ inflate communication volume to `101.47 GB` (**20.1x** vs `ZeRO2-Muon-Overlap`) and exposed comm to `270.95 ms` (**752x**), increasing step time to `706.20 ms` (**1.65x slower**).
  - **`salvage`:** Shard-owned full-matrix assignment (each DP rank owns whole matrices and runs local low-rank NS5) completely eliminates intra-NS5 collectives.
  - **`closeness`:** Only viable if intra-node NVLink bandwidth exceeds compute by $>20\times$ with zero collective latency barriers (never true at $N_{dp} \ge 16$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Adaptive rank scheduling $r(t)$ tied to live spectral-tail energy $\sigma_{r+1}/\sigma_1$ across pretraining phases.
- [ ] Composing `Subspace-NS-FP8-SR` with FP4 forward/backward activations (`zero-bubble-dualpipe-fp4-pp/`) to verify zero dynamic-range collision.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 29 / Distributed Optimizers:** `[Empirical Note — Promising]` `Subspace-NS-FP8-SR` + `ZeRO2-Muon-Overlap` (`muon-newton-schulz-fp8-comm/`) cuts persistent optimizer+weight state to **3.0625 B/param** (4.57x vs FP32 AdamW), reduces NS5 FLOPs **41.15x**, and hides **98.1%** of ZeRO-2 communication (0.36 ms exposed at $N_{dp}=64$), backed by 10 machine-checked Lean 4.36.0 theorems.
- **Wave 29 / Distributed Optimizers:** `[Empirical Note — Not Promising / Falsified]` Master-free BF16-RTN Muon stalls at 98.25% zero-update vanishing (16.4x worse loss), pure FP8-accum NS5 blows up polar error 8.06x, and 5x-AllReduce sharded NS5 inflates exposed comm 752x.
