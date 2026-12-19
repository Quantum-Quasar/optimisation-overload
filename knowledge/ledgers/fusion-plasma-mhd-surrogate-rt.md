# Ledger: Sub-Millisecond Real-Time Tokamak Plasma Disruption & MHD Magnetic-Control Surrogate
- **Directory:** `fusion-plasma-mhd-surrogate-rt/`
- **Audit Section(s):** `Sec 9.6 (Wave 48-49 — Scientific AI)`
- **Verification Contract:** `python3 fusion-plasma-mhd-surrogate-rt/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `StaticDAG-INT8-MHD-Surrogate` | `[PROMISING]` | `126.5 us` WCET (`7.91x` under `1000 us`), `100%` recall (`18 ms` lead), `1.09%` INT8 err | Exact FP64 (`1.55e-15`), `<1.5%` INT8 | Branchless $O(1)$ diagonal-SSM + static ping-pong buffers eliminate tail jitter |
| `CBF-QP-Projected-CoilControl` | `[PROMISING]` | `0` wall breaches (`max |Z_p|=0.0099 m`), `0` coil violations across `1000` ticks (`4.5 us`) | Yes (forward-invariant CBF) | Closed-form $O(M)$ KKT halfspace + box clamp guarantees safety under $3\sigma$ ELMs |
| `Full-GradShafranov-FEM-RT` | `[NOT PROMISING]` | `18,400 us` (`18.4 ms`) WCET — misses `1000 us` deadline by `18.4x` | Yes (PDE reference) | Iterative sparse FEM solves cannot fit inside 1 kHz PCS loop |
| `DynamicBatch-Autoregressive-Transformer` | `[NOT PROMISING]` | `2,650 us` tail latency (`2.65x` over deadline) | No (jitter) | $O(W^2)$ window attention + dynamic KV allocation violates hard real-time determinism |
| `Unconstrained-OpenLoop-NN-Control` | `[NOT PROMISING]` | `12` wall breaches (`0.0851 m > 0.08 m`), `2` coil violations | No (unsafe) | Raw NN lacks Lyapunov/CBF invariance against $3\sigma$ ELM perturbations |

## Reusable Verified Primitives (For Other Problems)
- **`StaticDAG Mixed-Precision Diagonal-SSM (INT16-B / INT8-MLP)`**: Keeping the recurrent input matrix `B_in` at INT16 while quantizing feed-forward MLP layers to per-channel INT8 prevents multi-step recurrent quantization drift (`1.44% -> 1.09%`) while preserving `126.5 us` hard WCET (`fusion-plasma-mhd-surrogate-rt/simulator.py:ssm_mhd_static_dag_recurrent`, Lean Theorems 1, 2, 5, 7, 8).
- **`Closed-Form O(M) Discrete CBF Halfspace Safety Filter`**: Single-step minimum-norm KKT projection onto the lookahead barrier halfspace + box clamp enforces provable forward invariance in `4.5 us` (`simulator.py:cbf_qp_project_coil_control`, Lean Theorems 3, 4).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Full-GradShafranov-FEM-RT` — Running iterative nonlinear Grad-Shafranov FEM equilibrium solves directly inside the 1 kHz PCS loop.
  - **`breaks_at`:** `18,400 us` per cycle vs `1,000 us` PCS deadline (`18.4x` violation; Lean Theorem 6).
  - **`salvage`:** Offline Grad-Shafranov FEM remains the ground-truth training oracle for generating neural surrogate equilibrium datasets.
  - **`closeness`:** Only viable for slow outer-loop equilibrium reconstruction ($\le 20\,\text{Hz}$), never fast vertical-stability control ($1\text{--}10\,\text{kHz}$).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `DynamicBatch-Autoregressive-Transformer` — Running variable-window attention with dynamic KV-cache allocation in the real-time loop.
  - **`breaks_at`:** Context window $W = 256$ incurs `2,650 us` p99.9 latency (`2.65x` over `1,000 us` deadline; Lean Theorem 7 proves $O(W)$ attention strictly lags $O(1)$ SSM).
  - **`salvage`:** Multi-scale temporal representations can be distilled into the fixed-state diagonal-SSM surrogate.
  - **`closeness`:** Only usable for asynchronous slow-timescale ($\ge 10\,\text{ms}$) plasma profile forecasting.
- **`kind`:** `counterexample`
  - **`strategy`:** `Unconstrained-OpenLoop-NN-Control` — Applying raw neural PF coil commands directly to the unstable VDE plant without safety projection.
  - **`breaks_at`:** Periodic $3\sigma$ ELM edge perturbations (`14.0` kick every 120 ms) cause `12` wall breaches (`max |Z_p| = 0.0851 m > 0.08 m`) and `2` coil saturation violations within `1,000` ticks.
  - **`salvage`:** The neural controller provides nominal tracking commands that `CBF-QP-Projected-CoilControl` minimally perturbs only when approaching the safety boundary.
  - **`closeness`:** Safe only in quiescent, low-elongation discharges with negligible vertical instability ($\gamma_{\text{vde}} \approx 0$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `CBF-QP-Projected-CoilControl` to multi-constraint coupled shape + vertical + divertor strike-point barriers via 2-iteration active-set QP.
- [ ] Verify end-to-end FPGA HLS synthesis of `StaticDAG-INT8-MHD-Surrogate` at 10 kHz (`100 us` cycle budget).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 9.6:** `[Empirical Note — Promising]` `StaticDAG-INT8-MHD-Surrogate` achieves `126.5 us` certified WCET (`7.9x` under 1 ms PCS deadline, `1.55e-15` FP64 parity, `100%` disruption recall at `18 ms` lead); `CBF-QP-Projected-CoilControl` eliminates all VDE wall/coil violations (`0/1000` vs `12` raw NN) in `4.5 us`.
- **Sec 9.6:** `[Empirical Note — Not Promising / Falsified]` Online Grad-Shafranov FEM (`18.4 ms`) and dynamic-KV transformers (`2.65 ms`) violate the 1 ms hard real-time PCS deadline; unconstrained neural coil controllers breach wall envelopes (`12` breaches/1000 ticks).
