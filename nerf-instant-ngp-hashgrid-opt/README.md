# `nerf-instant-ngp-hashgrid-opt`

Cache-coherent multi-resolution hash-grid encoding & Morton-ordered ray marching for sub-millisecond neural radiance fields (Instant-NGP).

## Problem Statement
Instant-NGP queries 8 trilinear corners across $L$ resolution hash tables per ray-marching sample. Unsorted uniform ray marching wastes `89.7%` of compute on empty space and thrashes GPU L2 cache (`36.53%` miss rate, `143,655` misses), while naive prime-XOR hashing causes `7,558` avoidable collisions on coarse levels where $(N_l+1)^3 \le T$.

## Pathways & Headline Results (`seed=42`, 6-level grid $N \in [16..128]$, $T=16384$, 256-line LRU L2, H100 roofline)

| Pathway | Verdict | Samples Eval | L2 Miss Rate (Misses) | Coarse Collisions | Rel $L_2$ (PSNR) | Modeled Frame |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Morton-ZOrder-Occupancy-RayBatcher`** | `[PROMISING]` | `840` (`89.7%` skip) | `22.80%` (`9,193`) | `7,558` | `0.00e+00` (`120.0 dB`) | `0.793 ms` |
| **`CoarseDense-FineTiled-HashGrid`** | `[PROMISING]` | `840` (`89.7%` skip) | `16.54%` (`6,667`) | `0` | `0.00e+00` (`120.0 dB`) | `0.756 ms` |
| **`Naive-Unsorted-Uniform-RayMarch`** | `[NOT PROMISING]` | `8,192` (`0.0%` skip) | `36.53%` (`143,655`) | `7,558` | `0.00e+00` (`120.0 dB`) | `8.544 ms` |
| **`RowMajor-PrimeXOR-HashOnly`** | `[NOT PROMISING]` | `840` (`89.7%` skip) | `35.60%` (`14,354`) | `7,558` | `0.00e+00` (`120.0 dB`) | `0.870 ms` |
| **`Lossy-NearestNeighbor-Lookup`** | `[NOT PROMISING]` | `840` (`89.7%` skip) | `58.12%` (`2,929`) | `7,558` | `1.25e+00` (`11.69 dB`) | `0.700 ms` |

- **Exactness:** `0.00e+00` FP64 relative $L_2$ parity, `0` Morton roundtrip mismatches, `0` coarse-level collisions.
- **Formal Verification:** 9 theorems in `proofs.lean` checked in pure Lean 4.36.0 core (`Init`-only, 0 `sorry`).

## Reproduction
```bash
/usr/bin/lean nerf-instant-ngp-hashgrid-opt/proofs.lean
python3 nerf-instant-ngp-hashgrid-opt/verify.py
pytest -q nerf-instant-ngp-hashgrid-opt/
```
