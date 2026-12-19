# Oseledets Tensor-Train Decomposition (TT-SVD) & Optimal Core-Order Contraction

Fundamental tensor-network compression and direct matvec/embedding-lookup acceleration for large LLM embedding and linear projection tables ($V \times D$ reshaped into a $k$-way paired tensor $p_1 \times \dots \times p_k$), collapsing exponential $O(\prod_i p_i)$ parameters and matvec cost to $O(k p r^2)$ with Oseledets' certified Frobenius truncation bound $\|T - T_{\text{TT}}\|_F \le \sqrt{\sum_{i=1}^{k-1} \varepsilon_i^2}$.

## Files
- `proofs.lean` — Pure Lean 4 (`Init` only; zero `Mathlib`, zero `sorry`, zero custom `axiom`) formalizing **12 theorems**: Oseledets' Pythagorean additive squared-error bound, full-rank zero-error exactness, $k n r^2$ parameter upper bound, general $k=4$ and LLM-scale ($> 3,855\times$) compression theorems, `4096×4096` direct TT-matvec dominance ($> 14\times$ MACs, $> 14,563\times$ params), optimal contraction-order dominance ($10\times$ asymmetric MAC separation), rank monotonicity, and separable $r=1$ identity.
- `sim.py` — Deterministic NumPy implementation of Oseledets TT-SVD, 4D TT-Matrix (MPO) decomposition, direct sequential TT-matvec in both right-to-left (`rtl`) and left-to-right (`ltr`) orders (never materializing the dense matrix), exact $O(k)$ TT-embedding row lookup, exact MAC accounting, and 4 graveyard probes.
- `verify.py` — End-to-end verification harness (Lean 4 compiler check + exactness + Oseledets bound + compression/speed + graveyard probes).
- `test_tt_svd.py` — 10-test pytest suite.
- `graveyard.md` — 4 rejected tensor-network designs with exact measured failure ratios.

## Verified Results

| Benchmark / Check | Dense Baseline | TT-SVD Direct | Compression / Parity |
|---|---:|---:|---:|
| `256×256` Full-Rank Reconstruction (`k=4`) | 65,536 params | exact TT-SVD | `7.29e-14` Frob err, `1.91e-14` matvec err, `8.74e-16` emb lookup err |
| `256×256` Oseledets Bound (`r = 2, 4, 8`) | 65,536 params | 192 / 640 / 2,304 params | `actual <= sqrt(sum eps_i^2)` holds tightly at all ranks (`341.3x` / `102.4x` / `28.4x`) |
| `1024×1024` End-to-End TT-SVD (`k=5, r=4`) | 1,048,576 params / MACs | 896 params / 229,376 MACs | **1,170.3×** params, **4.57×** MACs (`rel_err = 0.0443`) |
| `4096×4096` Direct TT-Matvec (`k=6, r=4`) | 16,777,216 params / MACs | 1,152 params / 1,179,648 MACs | **14,563.6×** params, **14.22×** MACs, **22.09×** wall-clock (`3.55e-15` parity) |
| `65536×4096` LLM Embedding (`k=4, r=16`) | 268,435,456 params | 69,632 params | **3,855.1×** param compression (`993.0×` at `r=32`) |
| Asymmetric Contraction Order (`out=(16,4,4,4), in=(4,4,4,16)`) | 655,360 MACs (`ltr`) | 65,536 MACs (`rtl`) | **10.0×** exact MAC reduction (`1.33e-15` parity) |

## Reproducing
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
