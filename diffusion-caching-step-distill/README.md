# Diffusion Feature Caching vs. Flow-Matching Step Distillation (`diffusion-caching-step-distill`)

Controlled numerical-ODE and algorithmic benchmark comparing **training-free DiT feature caching** (Uniform Stride, TeaCache, TaylorSeer $m \in \{1,2,3,4\}$, Curvature-Protected Stride-Aligned TaylorSeer) against **training-based step distillation** (Consistency/Shortcut Distillation $T=50 \to \{1,2,4,8\}$, 2-Rectified Flow straightening) and their **hybrid compositions**.

## Files
- `dit_flow_env.py`: Singularity-free analytic multi-modal GMM Flow-Matching velocity field + nonlinear DiT AdaLN residual blocks ($D=32$: 16 structural + 16 high-frequency coordinates, $K=6$ modes), plus exact endpoint L2, FID-proxy, HF-L2, mode accuracy, and curvature metrics.
- `solvers.py`: Exact ODE solvers (`RK4-200` ground truth, `Euler-50`, `Heun-25/50`, `DPM-Solver++ 2M-50`).
- `caching.py`: `UniformStride`, calibrated `TeaCache` (degree-4 polynomial rescaling with monotonic tail continuation), `TaylorSeer` ($m=1\dots4$), `CurvProtTaylorSeer` (stride-aligned interior stencil), and theoretical finite-difference noise amplification bound.
- `distillation.py`: Out-of-sample `ConsistencyDistilledModel` ($S \in \{1,2,4,8\}$), `RectifiedFlowModel` (2-Reflow trajectory straightening), `HybridReflow2 + TaylorSeer`, and `Distill(S=4) + TeaCache` stress test.
- `benchmark.py`: End-to-end deterministic Pareto and stress-test runner (~4s).
- `verify.py` & `tests/test_diffusion_caching_distill.py`: Deterministic verification scripts (~10s).
- `PROOFS.md`: Analytic derivations and finite-difference noise amplification bounds.
- `claim.json`: Machine-readable verification contract.

## Quick Reproduction
```bash
python3 benchmark.py
python3 verify.py
python3 -m pytest -q tests/test_diffusion_caching_distill.py
```

## Key Verified Results (Held-Out $N=512$, vs. RK4-200 GT)

| Method | Regime | NFE | Speedup | L2 RMSE | FID-Proxy | HF-L2 | Mode Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DPM-Solver++2M-50` | Base 2nd-order ODE | 50 | 1.00× | 0.0173 | 0.0002 | 0.0169 | 100.0% |
| `Euler-50` | Base 1st-order ODE | 50 | 1.00× | 0.3749 | 0.0043 | 0.2559 | 99.4% |
| `CurvProtTaylorSeer(m=2,N=6,w=7,t=7)` | Training-free caching | 20 | 2.48× | 0.3182 | **0.0032** | 0.2265 | 99.2% |
| `TeaCache(delta=0.18)` | Training-free caching | 18 | 2.66× | 0.4670 | 0.0147 | 0.3160 | 98.8% |
| `TaylorSeer(m=2,N=4)` | Training-free caching | 13 | **3.79×** | **0.3012** | **0.0113** | **0.2263** | 99.4% |
| `TeaCache(delta=0.28)` | Training-free caching | 13 | 3.59× | 0.6931 | 0.0343 | 0.4660 | 97.5% |
| `UniformStride(S=4)` | Training-free caching | 13 | 3.82× | 0.7063 | 0.0269 | 0.4715 | 97.7% |
| `UniformStride(S=5)` | `[NOT PROMISING]` | 10 | 4.96× | 0.8856 | 0.1308 | 0.6400 | 96.9% |
| `UnalignedTaylor-BF16(m=4,N=5)` | `[NOT PROMISING]` | 15 | 3.29× | 0.8814 | 0.0987 | 0.6335 | 96.5% |
| `ConsistencyDistill(S=8)` | Step distillation | 8 | **6.25×** | 0.6926 | **0.0058** | 0.4692 | 97.3% |
| `ConsistencyDistill(S=4)` | Step distillation | 4 | **12.50×** | 0.9813 | **0.0304** | 0.6347 | 94.7% |
| `HybridReflow2(S=12)+TaylorSeer(m=2,N=2)` | Hybrid | 8 | 6.23× | 1.5185 | 0.0529 | 0.9596 | 87.7% |
| `Distill(S=4)+TeaCache(d=0.05)` | `[NOT PROMISING]` | 4 | 12.27× | 0.9813 | 0.0304 | 0.6347 | 94.7% |
| `Distill(S=4)+TeaCache(d=0.45)` | `[NOT PROMISING]` | 2 | 24.10× | 3.1786 | **2.2314** | 1.6446 | 55.9% |
