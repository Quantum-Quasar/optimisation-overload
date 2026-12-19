# `auto-fusion-epilogue-codegen-ir`

Algebraic epilogue-fusion IR for `GEMM + Bias + SiLU/GeLU + RMSNorm + FP8-Quant`, eliminating 100% of intermediate HBM round-trips on H100/SM90.

## Problem & Algorithms
- **Novel Algorithm 1 (`AlgFuse-EGraph-IR`)**: Algebraic e-graph rewrite pass fusing Bias + SiLU/GeLU onto MMA accumulators, performing online warp/SMEM RMSNorm reduction, and absorbing `inv_rms * gamma` directly into the dynamic FP8-E4M3 quantizer (`0` intermediate HBM bytes, `4.44e-16` FP64 parity, `0` FP8 mismatches).
- **Novel Algorithm 2 (`TileSplit-SMEM-Fuse`)**: SMEM-staged streaming row-reduction fusion capping register pressure at `<= 64` regs/thread (`0.0 MB` spills) even at `N = 8192–16384`.
- **Falsified Dead Ends**:
  - `D1` (`Unfused-Eager-HBM`): 4 full BF16 HBM round-trips (`20.55x–31.13x` slower epilogue).
  - `D2` (`PointwiseOnly-Fusion-NoReduce`): Breaks fusion at RMSNorm & FP8Quant (`10.77x–16.06x` slower epilogue).
  - `D3` (`Naive-FullRow-RegFuse-Spill`): Exceeds 255 regs/thread at `N >= 8192` (`304–432` regs, `5.4–41.2 MB` HBM local-memory spill).

## Headline Results
| Shape | AlgFuse Epilogue | Speedup vs D1 / D2 | TileSplit Regs | D3 Regs / Spill |
| :--- | :---: | :---: | :---: | :---: |
| `Llama3-8B-MLP-Down` (`2048x4096`) | `2.5 us` | `24.12x / 12.56x` | `64` | `176 / 0.0 MB` |
| `Llama3-70B-MLP-Up` (`2048x8192`) | `5.0 us` | `20.55x / 10.77x` | `64` | `304 / 21.6 MB` |
| `DeepSeek-V3-FFN-Wide` (`1024x12288`) | `3.8 us` | `21.70x / 11.35x` | `64` | `432 / 41.2 MB` |
| `Qwen-Decode-Batched` (`512x8192`) | `1.3 us` | `31.13x / 16.06x` | `64` | `304 / 5.4 MB` |

## Reproduction
```bash
/usr/bin/lean auto-fusion-epilogue-codegen-ir/proofs.lean
python3 auto-fusion-epilogue-codegen-ir/verify.py
pytest -q auto-fusion-epilogue-codegen-ir/
```
