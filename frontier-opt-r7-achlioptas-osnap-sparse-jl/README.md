# Achlioptas Sparse Ternary & Kane-Nelson OSNAP Johnson-Lindenstrauss Projections

Fundamental algorithmic optimization for gradient, KV-cache, and Hessian sketching: replacing dense $O(kd)$ Gaussian Johnson-Lindenstrauss projections with **Achlioptas `{-1, 0, +1}` sparse ternary JL** (`3×` fewer nonzeros, zero inner multiplications) and **Kane-Nelson Block-OSNAP** (`s` distinct nonzeros per column, zero inner multiplications), eliminating **67%–95%** of nonzeros (**6.0×–39.8×** total FLOP reduction) while preserving $(1 \pm \varepsilon)$ pairwise norms and inner products.

## Files
- `proofs.lean` — Pure Lean 4 (`Init` only; zero `Mathlib`, zero `sorry`, zero custom `axiom`) formalizing **12 theorems**: scalar & vector polarization identities (`4 <u, v> = ||u + v||^2 - ||u - v||^2`), vector parallelogram law, polarization-derived inner-product distortion bound, exact unbiased squared-norm expectation (`E[||S x||^2] = ||x||^2`) over finite uniform Rademacher, Achlioptas ternary `{-1, 0, 0, 0, 0, +1}`, and `s`-block OSNAP models, Achlioptas `3×` sparsity reduction, general & concrete `16×` / `20×` OSNAP FLOP reductions, and add-only `s * d + k < 2 * k * d` dominance.
- `sim.py` — Deterministic NumPy implementation of Dense Gaussian JL, Achlioptas `s=3` sparse JL, and Kane-Nelson Block-OSNAP (CSR-indexed positive/negative gather with **zero inner-loop multiplications**), Monte Carlo unbiasedness verifier, `(1 ± ε)` distortion benchmark on dense + spiky heavy-hitter vectors, and 4 graveyard probes.
- `verify.py` — Full verification suite (Lean 4 compilation + unbiasedness + exact parity + distortion/FLOP reductions + graveyard probes).
- `test_osnap_jl.py` — 9-test pytest suite.
- `graveyard.md` — 4 rejected sparse-JL designs with exact measured failure modes.

## Verified Results (`N = 64, d = 4096`, dense + spiky heavy-hitter vectors, 2,016 pairs)

| Sketcher | Nonzeros / Vec | Inner Mults | NNZ Reduction | Total FLOP Reduction | p95 Pair Dist | Max Pair Dist | Max IP Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense Gaussian JL (`k=320`) | 1,310,720 | 1,310,720 | 1.00× | 1.00× | 0.1671 | 0.3626 | 0.2214 |
| Achlioptas `s=3` (`k=320`) | 437,553 | **0** | **3.00×** | **5.99×** | 0.1432 | 0.2993 | 0.2366 |
| Kane-Nelson OSNAP (`k=320, s=16`) | 65,536 | **0** | **20.00×** | **39.81×** | 0.1533 | 0.2904 | 0.1953 |
| Kane-Nelson OSNAP (`k=256, s=16`) | 65,536 | **0** | **16.00×** | **31.88×** | 0.1895 | 0.3285 | 0.2185 |

- **Sparse-vs-Dense OSNAP Algebraic Parity:** `8.88e-15` (`< 1e-12`).
- **Monte Carlo Unbiasedness (`120` trials, `E[||S x||^2] / ||x||^2`):** Gaussian `0.9946`, Achlioptas `0.9868`, OSNAP `1.0157`.

## Reproducing
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
