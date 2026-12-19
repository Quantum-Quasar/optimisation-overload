# `sharp-in-network-fp8-allreduce/`

In-network switch-accelerated **SHARP v4 FP8/BF16 AllReduce** with two-phase **block-exponent alignment**, **48-bit integer super-accumulators**, **straggler-tolerant dual-rail shadow-tree failover**, and **machine-checked numerical associativity bounds** at 64K-GPU scale ($N = 65{,}536$, radix $r = 16$, depth $d = 4$, 800G IB XDR).

## Tested Pathways & Headline Results

| Pathway | Verdict | Key Quantitative Result | Exact / Associative? |
| :--- | :--- | :--- | :--- |
| **`SHARP-BEA-Exact`** (Novel Algo 1) | `[PROMISING]` | `0` int64 / `0.0` BF16 permutation diff across radix-16 & radix-4 at $N=4096$; `2.95e-6` grid relL2 (`1.21e-3` BF16 out: **115.8x** better than F1, **21.4x** better than F2); **1.94x** / **7.76x** lower egress traffic than FP8 / FP32 Ring | **Yes** (`0` ULP drift; certified error bound; 10 Lean 4 theorems) |
| **`SHARP-DualTree-ShadowFailover`** (Novel Algo 2) | `[PROMISING]` | 64K-GPU healthy `1.464 ms` (`8` vs `131,070` hops, **270.56x** faster than FP8 Ring); under 5% stragglers + 1% link flaps: **`1.606 ms`** p99 (**8.40x** faster than F3) & **`1.611 ms`** max (**255.21x** faster than F3) | **Yes** (bit-identical output across primary & shadow trees) |
| **`Naive-InSwitch-FP8-Tree`** (F1) | `[NOT PROMISING]` | `14.05%` relL2 error & `32.0` permutation divergence at $N=4096$ ($\pm 12\sigma$ outliers) | No (3-bit swamping + saturation) |
| **`Unaligned-BF16-Tree-AllReduce`** (F2) | `[NOT PROMISING]` | `2.60%` relL2 error & `3.5` permutation divergence at $N=4096$ ($\pm 12\sigma$ outliers) | No (7-bit swamping + non-associativity) |
| **`Static-SingleTree-SHARP-Teardown`** (F3) | `[NOT PROMISING]` | `13.492 ms` p99 & `411.022 ms` max under 1% link flap (15 ms global teardown + 131K-hop Ring fallback) | N/A (global barrier stall) |

## Reproduction Commands

```bash
/usr/bin/lean sharp-in-network-fp8-allreduce/proofs.lean
python3 sharp-in-network-fp8-allreduce/verify.py
pytest -q sharp-in-network-fp8-allreduce/
```
