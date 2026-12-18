# Ledger: End-to-End 70B–671B Distributed Training Stack Synthesis & Stress Testing
- **Directory:** `e2e-training-stack-sim/`
- **Audit Section(s):** `Cross-Cutting Synthesis (Sections 4.5, 4.6, 4.12, 5.2)`
- **Verification Contract:** `python3 e2e-training-stack-sim/verify.py && pytest e2e-training-stack-sim/tests && /usr/bin/lean e2e-training-stack-sim/proofs.lean` (`PASS`)
- **Last Updated:** Wave 13 / Loop 9 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TrainStack-Opt` (Joint 4D HBM–MFU–ETTR Pareto Co-Allocator)** | `[PROMISING]` | **`11.18×`** (1K H100 70B: `40.1d / $2.95M` vs `447.8d / $33.02M`, `+8.0%` super-linear $B_m=2$ unlock), **`22.13×`** (16K B200 405B: `4.8d / $8.57M` vs `107.2d / $189.61M`, `+6.6%` $B_m=4$ unlock), **`28.53×`** (16K B200 671B MoE: `0.5d / $0.95M` vs `15.3d / $27.05M`) | Exact FP64 parity (`<1e-13`), 0 OOM, Lean 4 proved | Converts freed Int8-Muon + Hybrid-DP HBM into larger $B_{\text{micro}}$ & lower PP; saturates once GEMMs hit roofline & $T_{\text{exposed}}=0$ |
| **Conflict-Free Datacenter Dense & MoE Stacks (Fixed $B_m=1$)** | `[PROMISING]` | **`9.92×`** (70B H100), **`18.42×`** (405B B200 Muon), **`17.09×`** (405B B200 AdaFreq-SOAP), **`27.04×`** (671B MoE B200 + DualPipeV + Asym-Q-A2A + DM-Sinkhorn) | Exact multiplicative identity (`<1e-13` rel err) | Composes orthogonally across $S_{\text{opt}} \times \text{MFU} \times \text{ETTR}$ when C4/C6/C9 collision guardrails are enforced |
| **Composed Geo-WAN Stack (`DC-StreamDiLoCo + HadamardAda + Muon + MXFP8`)** | `[PROMISING]` | **`100.0%` WAN hiding** across `1G/10G/100G` & Het `1G/10G/10G/100G` WAN (`0.65×` straggler): `93.9%` BF16-equiv MFU, `43.3d / $3.20M` (**`2.66×`** vs Loop-1 DiLoCo-BF16, **`200×–19,554×`** vs Flat ZeRO-3) | Exact $G$-invariant overlap bound (Lean 4 proved) | Requires IID islands & staleness $\tau = H/G < 2H$ (breaks under strong non-IID skew $\ge 0.40$ or $\tau \ge 2$ rounds) |
| **`FaultAware-Adaptive-Stack` (Exact Hot-Spare Scale-Gating)** | `[PROMISING]` | Exact crossover **`N*_spare = 6,080` GPUs** (`0.5%` spares, `50K h` MTBF): avoids `-0.45 pp` 1K-GPU inversion (`99.57%` P2P vs `99.12%` Elastic) while delivering `97.79%` (16K, `1.28×` Sync) and `94.07%` (100K, **`3.13×`** Sync) | Exact Lambert-$W$ $\tau^*$ (`1.11e-16` ETTR err), Lean 4 proved | Requires Cold PFS tier for 3% correlated rack outages and $\ge 8\text{K}$ GPUs for hot-spare break-even |
| **Fast NVFP4 Kernels + Sync PFS at 98K–100K GPUs** | `[NOT PROMISING]` | Sync PFS collapses ETTR to **`52.32%`** (98K 405B) / **`30.02%`** (100K 12TB); slower `MXFP8 + Elastic P2P` (`94.51%` ETTR) beats faster `NVFP4 + Sync PFS` by **`1.38×`** (`$14.18M` vs `$19.62M`) | Exact Renewal-Reward ETTR & Lean 4 dominance theorem | Kernel speedups cannot bypass exponential $e^{-N\lambda_0 R}$ fault-tolerance ceiling |
| **Unblocked SOAP + Original DualPipe + ZeRO++ `hpZ`** | `[NOT PROMISING]` | Immediate **`227.3 GiB > 80.0 GiB`** (`2.84×` HBM OOM) on 405B H100 `N=128` | Exact HBM accounting | Unblocked Kronecker state (`49.9 B/param`) + `2×` DualPipe weights + `hpZ` shard exceeds HBM cap |
| **BF16 Coupled Newton `p=4` / Muon + Un-Damped MXFP4 RTNE (No Bwd SR)** | `[NOT PROMISING]` | Complete convergence collapse (`S_opt = 0`): BF16 CN `rel_err = 8.009` at $\kappa \ge 10^4$; un-damped MXFP4 RTNE loses `-2.92 dB` SQNR and injects biased noise into Muon orthogonalization | Grounded in verified numerical experiments | Mandate FP32 SR-CN/AdaFreq-SOAP and NVFP4/2D-Had + backward SR + MXFP8-E4M3 grads |
| **Flat ZeRO-3 over `1G/10G/100G` Geo-WAN Without DiLoCo** | `[NOT PROMISING]` | `0.0%–2.4%` WAN hiding (`97.6%–100%` comm stall): `8,679d` (100G), `84,926d` (10G), `847,395d` (1G) for 15T tokens | Exact alpha-beta WAN transfer model | Per-microbatch AllGather/ReduceScatter saturates WAN links; requires `DC-StreamDiLoCo + HadamardAda` |

## Reusable Verified Primitives (For Other Problems)
- **Exact Multiplicative Effective Speedup Identity (`PROOFS.md` Thm 1, `proofs.lean:effective_speedup_multiplicative_identity`)**: $S_{\text{eff}} = S_{\text{opt}} \cdot (\text{MFU}'/\text{MFU}) \cdot (\text{ETTR}'/\text{ETTR})$ verified to `<1e-13` FP64 relative error and machine-checked in Lean 4.
- **`TrainStack-Opt` Joint 4D HBM–MFU–ETTR Pareto Co-Allocator (`e2e-training-stack-sim/co_allocator.py`)**: Exact constrained solver over `(PP, DP, Opt, Prec, ActCkpt, B_micro, CkptTier)` proving when freed HBM crosses $(M_{\text{state}}-M_{\text{state}}') + B(m_{\text{act}}-m_{\text{act}}') \ge m_{\text{act}}'$ to unlock super-linear MFU gains (`proofs.lean:hbm_freed_unlocks_larger_microbatch`).
- **`FaultAware-Adaptive-Stack` Hot-Spare Scale-Gating Rule (`e2e-training-stack-sim/co_allocator.py`, `proofs.lean:hot_spare_gating_equivalence`)**: Exact threshold $(1-f_s)\text{ETTR}_{\text{elastic,raw}}(N) > \text{ETTR}_{\text{p2p}}(N)$ giving $N_{\text{spare}}^* = 6{,}080$ GPUs at $f_s=0.5\%$.
- **Exact Renewal-Reward + Halley Lambert-$W_0$ Solver (`e2e-training-stack-sim/simulator.py`)**: Zero-dependency FP64 `lambert_w0` + `optimal_tau_lambert_w` matching golden-section optimization to `1.11e-16` ETTR error.
- **Machine-Checked Pure Lean 4.36.0 Core Proof Suite (`e2e-training-stack-sim/proofs.lean`)**: 6 core theorems (10 declarations), zero `import Mathlib`, zero `sorry`, zero custom axioms.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Accelerating tensor-core kernels (`NVFP4`, `2.35×` step speedup) at `98K–100K` GPUs while retaining Synchronous PFS checkpointing.
  - **`breaks_at`:** `N >= 16,384` GPUs (ETTR drops to `76.66%` at 16K, `52.32%` at 98K 405B, and `30.02%` at 100K 12TB), where `MXFP8 + Elastic P2P` (`94.51%` ETTR) beats `NVFP4 + Sync PFS` by `1.38×` (`$14.18M` vs `$19.62M`).
  - **`salvage`:** `NVFP4-2D-Had` kernels remain fully valid and reach `1.81×` over `NVFP4 + Sync PFS` (`$10.86M`) once paired with `Elastic-P2P + HotSpare + Cold-PFS`.
  - **`closeness`:** Sync PFS only stays competitive at `N <= 1,024` GPUs (`95.41%–98.50%` ETTR) or if per-GPU MTBF improves `>10×` while PFS recovery drops below `15 s`.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Naive stacking of Unblocked SOAP (`49.9 B/param`) + Original DualPipe (`2×` weights) + ZeRO++ secondary weight sharding (`hpZ`).
  - **`breaks_at`:** `405B` Dense on `128× H100-80GB` (`PP=4, TP=4, Bm=1`) hits **`227.3 GiB`** peak HBM (`2.84×` over the `80.0 GiB` HBM cap), causing immediate OOM.
  - **`salvage`:** Replacing Unblocked SOAP with `Int8-Muon-PE3` (`1.06 B/2D-param`) or Block-1024 `AdaFreq-SOAP`, Original DualPipe with `DualPipeV`/`ZB-V` (`1×` weights), and `ZeRO++ hpZ` with `TopoHSDP-Q` eliminates OOM completely (`17.9–27.7 GiB`).
  - **`closeness`:** Only fits if sharded over `DP >= 1,024` on `192 GiB` B200s, and even then incurs `490×` higher unblocked `eigh` refresh cost.

- **`kind`:** `counterexample`
  - **`strategy`:** Combining `BF16 Coupled Newton p=4` or `Muon-PE3` with un-damped `MXFP4 RTNE` (without backward stochastic rounding or Hadamard rotation).
  - **`breaks_at`:** `BF16 Coupled Newton` diverges at condition number `kappa >= 1e4` (`rel_err = 8.009` vs `8.7e-6` FP32); un-damped `MXFP4 RTNE` loses `-2.92 dB` SQNR (`-6.30 dB` vs NVFP4 on `±12σ` outliers) and biases Muon's polar orthogonalization (`S_opt -> 0`).
  - **`salvage`:** `Muon-PE3` and `NVFP4/MXFP4` compose cleanly at `+0.34%` val loss delta once backward SR + 2D Dual-Axis Hadamard + `MXFP8-E4M3` gradients (`0.0%` underflow) are enabled.
  - **`closeness`:** Un-damped RTNE FP4 only survives on toy well-conditioned Gaussian layers without outliers (`max|w|/sigma <= 4.0`).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Running Flat Global `ZeRO-3` across geo-distributed islands (`4×256 H100`) over `1G/10G/100G` WAN without outer-loop DiLoCo.
  - **`breaks_at`:** Every tested WAN bandwidth (`100G`: `2.4%` hiding, `8,679 d`; `10G`: `0.2%` hiding, `84,926 d`; `1G`: `0.0%` hiding, `847,395 d`) because per-microbatch AllGather/ReduceScatter transfers `3×` model bytes per microbatch over the bottleneck WAN link.
  - **`salvage`:** Intra-island `TopoHSDP-Q` + `OptBucket-FSDP` remains optimal inside each 256-GPU island when paired with inter-island `DC-StreamDiLoCo + Hadamard-DeMo-DiLoCo` (`100.0%` WAN hiding, `43.3 d`).
  - **`closeness`:** Flat inter-island sync requires dedicated `>= 400 Gbps/GPU` optical fabric (i.e., single-datacenter IB/RoCE, not geo-WAN).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `TrainStack-Opt` to joint **energy/carbon Pareto frontiers** by coupling `dvfs-energy-pareto` phase-aware DVFS and `context-parallel-ring-attn` long-context ($L=128\text{K}\text{--}1\text{M}$) training schedules.
- [ ] Integrate discrete-event Monte Carlo Weibull wear-out ($\beta \in \{0.7, 1.3\}$) directly into the 4D co-allocator objective for tail-risk (p99 completion time) optimization.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Synthesis (Training Stack):** `[Empirical Note — Promising]` End-to-end stack composition (`e2e-training-stack-sim`) verified across `1K H100` (70B Dense), `16K B200` (405B Dense & 671B MoE), and `4×256 H100` Geo-WAN proves `TrainStack-Opt` achieves **`11.18×`** (`40.1d / $2.95M`), **`22.13×`** (`4.8d / $8.57M`), and **`28.53×`** (`0.5d / $0.95M`) 15T-token speedup via super-linear micro-batch HBM unlock, while `FaultAware-Adaptive-Stack` gates hot spares at `N*_spare = 6,080` GPUs (`3.13×` ETTR at 100K GPUs). All 6 core theorems are machine-checked in Lean 4 (`proofs.lean`, `0 sorry`).
- **Cross-Cutting Synthesis (Collisions):** `[Empirical Note — Not Promising / Falsified]` At `98K–100K` GPUs, `Sync PFS` collapses ETTR (`52.32%` / `30.02%`) so severely that slower `MXFP8 + Elastic P2P` beats faster `NVFP4 + Sync PFS` by `1.38×`; stacking `Unblocked SOAP + Original DualPipe + ZeRO++ hpZ` OOMs `2.84×` (`227.3 / 80 GiB`); `Flat ZeRO-3` over `10G` WAN stalls `99.8%`.
