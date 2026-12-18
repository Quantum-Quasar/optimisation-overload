# `diloco-demo-comms/` — Low-Communication & Geo-Distributed Training (Loop 1 + Loop 2)

Empirical, analytical, and machine-checked study of low-communication distributed training (**Sync DDP**, **DiLoCo**, **DeMo**, **PowerSGD**, **Hierarchical Hybrids**, and **Loop-2 Novel Algorithms: `DC-StreamDiLoCo` & `Hadamard-DeMo-DiLoCo`**) for `docs/AI Compute Optimization Audit.md` **Section 4.6.3**.

## Quick Reproduction

```bash
# Fast deterministic verification & parity suite (Loop 1 + Loop 2 + Lean 4 machine-check, ~2.5s)
python3 diloco-demo-comms/verify.py

# Machine-check formal theorems in pure Lean 4 core (0 sorry, 0 custom axioms)
lean diloco-demo-comms/proofs.lean

# Full Loop-1 (32-run) and Loop-2 (15-run) empirical + analytical benchmark suites
python3 diloco-demo-comms/run_benchmarks.py
python3 diloco-demo-comms/run_loop2_benchmarks.py
```

## Architecture & Files
- `model.py` — Pure-NumPy Causal Transformer LM (`23,456` params: 2 layers, `d=32`, `H=4`, `d_ff=96`, `V=32`, `T=24`, RMSNorm, GELU) with exact analytic backpropagation (`1.71e-8` max rel err vs. central finite differences) and `StructuredSequenceDataset`.
- `algorithms.py` — Loop-1 implementations: **SyncDDP**, **DiLoCo** (BF16, INT8, INT4-EF, TopK-EF, DCT-TopK-EF, naive stale-1), **DeMo**, **PowerSGD**, and **Hierarchical DeMo + DiLoCo**.
- `analytical_model.py` — Exact closed-form break-even bandwidth $B^*(N, H, M, c, F_{\text{island}}, D_{\text{step}}, \alpha, \epsilon)$ and homogeneous cluster wall-clock simulator (10G WAN, 100G RoCEv2, 400G IB NDR).
- `loop2_algorithms.py` — Loop-2 novel research-grade algorithms:
  1. **`DC-StreamDiLoCo` (`run_dc_stream_diloco`):** Layer-staggered ($G=4$) Streaming DiLoCo with diagonal-Hessian (outer Fisher EMA) Taylor delay compensation, delay-damped outer Nesterov momentum, and residual-preserving local-global merge.
  2. **`Hadamard-DeMo-DiLoCo` (`run_hadamard_demo_diloco`):** Randomized orthonormal Walsh-Hadamard Transform (WHT) decorrelation + energy-adaptive mixed INT4/INT2 outer quantization with error feedback + Gauss-Markov optimal inverse-variance heterogeneous island aggregation.
  3. Exact companion-matrix spectral radius evaluator (`dc_nesterov_spectral_radius`), WHT coherence/MSE analyzer, and controlled `NonIIDSequenceDataset` for adversarial falsification.
- `loop2_heterogeneous_sim.py` — Asymmetric heterogeneous WAN island simulator (`1G/10G/10G/100G`, packet jitter, `0.65x` straggler islands, ring vs. star-PS, and Theorem 2 $G$-group 100% overlap verifier).
- `PROOFS.md` & `proofs.lean` — Complete mathematical derivations (Theorems 1–4) plus pure Lean 4.36.0 machine-checked proofs (zero `sorry`, zero custom axioms).
- `run_benchmarks.py` / `results.json` & `run_loop2_benchmarks.py` / `results_loop2.json` — Deterministic empirical results (`T=2000`, matched `global_batch=16` = `768,000` tokens across all runs).
- `tests/test_diloco_demo.py`, `tests/test_loop2.py`, `verify.py`, `claim.json` (canonical v1 schema).

## Key Loop-2 Empirical Results (`T=2000`, `M=4`, `H=200`, Apples-to-Apples vs. Loop 1)

| Method | Final Val Loss | $\Delta$ vs. Sync DiLoCo (`2.8826`) | Comm (MB) | Reduction vs. DDP | Steps to `2.95` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *SyncDDP-M4 (Loop-1 Ref)* | `2.7662` | `-0.1165` | `140.74` | `1.0×` | `549.3` |
| *DiLoCo-M4-H200 BF16 (Loop-1 Ref)* | `2.8826` | `+0.0000` | `0.7037` | `200.0×` | `957.0` |
| *DiLoCo-M4-H200-INT4-EF (Loop-1 SOTA)* | `2.8822` | `-0.0004` | `0.1979` | `711.1×` | `958.4` |
| *StreamingDiLoCo stale-1 (Loop-1 FAIL)* | `3.3033` | `+0.4207` | `0.7037` | `200.0×` | `N/A` |
| **`DC-StreamDiLoCo` ($G=4, \tau=50$, BF16)** | **`2.8952`** | **`+0.0126`** (`-0.4081` vs. L1 stale-1) | `0.7037` | `200.0×` | **`951.7`** |
| **`DC-StreamDiLoCo` + `HadamardAda` ($G=4, \tau=50$)** | **`2.8948`** | **`+0.0122`** | **`0.1222`** | **`1,152.1×`** | **`952.4`** |
| **`DC-StreamDiLoCo` ($G=1$, stale-1 fixed)** | **`2.9061`** | **`+0.0235`** (`-0.3972` vs. L1 stale-1) | `0.7037` | `200.0×` | `1282.4` |
| **`Hadamard-DiLoCo-Ada4/2-EF`** | **`2.8836`** | **`+0.0009`** | **`0.1222`** | **`1,152.1×`** | **`956.5`** |
| **`Hadamard-DiLoCo-INT2-EF`** | **`2.8855`** | **`+0.0028`** | **`0.0990`** | **`1,421.2×`** | `956.8` |
| **`Hadamard-DiLoCo` Straggler `[0.5,1,1,1]` OptW** | **`2.8899`** | **`+0.0072`** (`-0.0051` vs. UniW) | `0.1222` | `1,152.1×` | **`1022.2`** *(vs. 1082.7)* |
| *`DC-StreamDiLoCo` $G=1$ stale-2 [FAIL]* | `3.7409` | `+0.8582` | `0.7037` | `200.0×` | `N/A` |
| *`DC-StreamDiLoCo` $G=4$ Non-IID 95% [FAIL]* | `3.3430` | `+0.4603` | `0.7037` | `200.0×` | `N/A` |
| *Raw 1-bit no-WHT no-EF [FAIL]* | `2.9107` | `+0.0280` | `0.0551` | `2,556.5×` | `1290.0` |

## Heterogeneous WAN Wall-Clock Simulation (7B LLM, `1G/10G/10G/100G` + `0.65×` Straggler, `T=2000`)

| Method | Wall-Clock (s) | WAN Hidden | Effective MFU | Speedup vs. SyncDDP |
| :--- | :---: | :---: | :---: | :---: |
| SyncDDP (BF16, ring, barrier) | `338,070.2 s` | `0.3%` | `0.5%` | `1.00×` |
| DiLoCo-BF16 ($H=200$, ring, barrier) | `4,063.7 s` | `0.0%` | `38.1%` | `83.19×` |
| DiLoCo-INT4-EF ($H=200$, ring, barrier) | `2,857.5 s` | `0.0%` | `54.1%` | `118.31×` |
| `DC-StreamDiLoCo` ($G=4, \tau=50$, ring, BF16) | `2,665.4 s` | `82.9%` | `58.0%` | `126.83×` |
| `DC-StreamDiLoCo` + `HadamardAda` ($G=4, \tau=50$, ring) | `2,384.8 s` | `100.0%` | `64.8%` | `141.76×` |
| **Full Loop-2 (`DC-Stream` + `HadamardAda` + `StarPS` + `OptW`)** | **`1,557.3 s`** | **`100.0%`** | **`99.3%`** | **`217.09×`** *(2.61× vs. L1 DiLoCo)* |
