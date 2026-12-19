# Ledger: Parallel Chunked & Associative-Scan Titans Neural Long-Term Memory (LTM) Kernels
- **Directory:** `titans-neural-longterm-mem-opt/`
- **Audit Section(s):** Wave 45 — Titans Neural Long-Term Memory (LTM) Parallel Chunked & Associative-Scan Kernels
- **Verification Contract:** `python3 titans-neural-longterm-mem-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 45 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `ChunkedMiniBatchTitansGD`** | `[PROMISING]` | **5.55e-17** FP64 parity, **16.0x** HBM state traffic ↓, **8.5x** AI ↑ (`8.0` vs `0.9412` FLOPs/B), **0.037667** recall MSE | Exact vs chunked mini-batch ref (`<1e-12`) | Exact causal prefix decay/momentum weights convert intra-chunk updates & readouts into BLAS3 GEMMs; stable for $B \theta \|k\|^2 \ll 2$ |
| **Algo 2: `AssociativeScanExactTitansLTM`** | `[PROMISING]` | **1.11e-16** FP64 parity vs strictly online LTM, **7** parallel rounds ($\log_2 128$ vs `128`), **0.037911** recall MSE | Exact vs token-by-token online ref (`<1e-12`) | 2x2 block-affine lifting $[M_t, S_t] = [M_{t-1}, S_{t-1}] A_t + B_t$ is strictly associative, enabling exact Blelloch prefix scan |
| **F1: `UnboundedNoForgetTitans`** | `[NOT PROMISING]` | **10.3427** final mem norm (**12.9x** inflation), **0.1863** recall MSE (**4.9x** degradation) | Exact recurrence failure | Disabling forgetting gate ($\alpha_t = 0$) with high momentum ($\eta = 0.92$) retains stale associations and rings across regime shifts |
| **F2: `OversizedStaleChunkGD`** | `[NOT PROMISING]` | **4.0394** max output error, **1.3390** recall MSE (**35.5x** worse than Algo 1) | Approximate divergence | Freezing $M_{cB}$ across $B=64$ with $\theta=0.35$ violates GD stability ($B\theta\|k\|^2 \ge 2$), causing severe overshoot |
| **F3: `NaiveSequentialHBMStateMat`** | `[NOT PROMISING]` | **0.9412** FLOPs/B AI, **262,144 B** HBM state traffic (**16x** Algo 1), **128** sequential steps | Exact but HBM-bound | Per-token materialization of $(M_t, S_t)$ to HBM pins execution deep in the memory-bandwidth-bound regime |

## Reusable Verified Primitives (For Other Problems)
- **`CausalPrefixMomentumGEMM`**: Exact lower-triangular prefix weight construction $(W_S, W_M, p_a, c_S)$ collapsing coupled decay + momentum recurrences into BLAS3 GEMMs with `5.55e-17` FP64 parity. Lives in `titans-neural-longterm-mem-opt/simulator.py` (`algo1_chunked_minibatch_gemm`) and `proofs.lean` (`chunked_depth_reduction`, `hbm_state_traffic_reduction`).
- **`BlockAffineTitansPrefixScan`**: Exact $2d \times 2d$ right-acting affine semigroup composition $(A_1 A_2, B_1 A_2 + B_2)$ lifting second-order online surprise-momentum GD to $O(\log T)$ parallel scan depth with `1.11e-16` parity. Lives in `simulator.py` (`algo2_associative_scan_exact_online`) and `proofs.lean` (`affine_composition_associativity`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Running Titans LTM with forgetting gate disabled ($\alpha_t = 0$) and high surprise momentum ($\eta_t = 0.92$) to preserve infinite-horizon memory.
  - **`breaks_at`:** $\alpha_t = 0$ on $T=256$ streams with mid-stream distribution shift: memory Frobenius norm inflates to `10.3427` (`12.9x` normal) and recall MSE degrades `4.9x` (`0.1863` vs `0.0379`).
  - **`salvage`:** Momentum accumulation matrix $S_t$ remains useful whenever paired with strictly positive forgetting $\alpha_t \in [0.05, 0.2]$.
  - **`closeness`:** Only viable on short, strictly stationary streams ($T \le 16$) with zero associative key overwrites.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Maximizing Tensor Core GEMM width by increasing mini-batch chunk size to $B = 64$ with aggressive learning rate $\theta = 0.35$.
  - **`breaks_at`:** Effective chunk step $B \theta \|k\|^2 \ge 2$ (`B=64, theta=0.35`): stale chunk-start gradients overshoot, causing `4.0394` output error and `1.3390` recall MSE (`35.5x` worse).
  - **`salvage`:** The exact prefix-weight GEMM kernel (`Algo 1`) is completely sound; only the chunk-size / step-size stability envelope was violated.
  - **`closeness`:** Recovers stability if $B \theta \|k\|^2 \ll 1$ (e.g., $B=16, \theta \le 0.12$) or by switching to `Algo 2` exact online associative scan.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F3 — Materializing $(M_t, S_t)$ to HBM at every token step ($B = 1$) in unfused kernels.
  - **`breaks_at`:** Arithmetic intensity collapses to `0.9412` FLOPs/byte (well below modern GPU ridge points $\sim 200$ FLOPs/byte) with `16x` excess HBM state traffic.
  - **`salvage`:** Exact reference semantics for unit-testing fused chunked kernels.
  - **`closeness`:** Only competitive at batch size $1$ single-token autoregressive decode when $(M_t, S_t)$ stays pinned in on-chip SRAM/registers.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ChunkedMiniBatchTitansGD` from linear associative memory $M_t \in \mathbb{R}^{d \times d}$ to 2-layer MLP Titans LTM with chunk-boundary Gauss-Newton Jacobian linearization.
- [ ] Compose `AssociativeScanExactTitansLTM` with FP8/BF16 mixed-precision inter-chunk state compression while keeping intra-chunk prefix weights in FP32.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 45 (Titans Neural LTM):** `[Empirical Note — Promising]` `ChunkedMiniBatchTitansGD` (`5.55e-17` parity, `16x` HBM state reduction, `8.5x` AI gain) and `AssociativeScanExactTitansLTM` (`1.11e-16` exact online parity in $\log_2 T = 7$ rounds) overcome the `0.94` FLOPs/B HBM wall (`F3`) while avoiding zero-forget norm inflation (`F1`, `12.9x`) and stale-chunk divergence (`F2`, `35.5x` MSE blowup) (`titans-neural-longterm-mem-opt/`, 10 Lean 4.36.0 theorems).
