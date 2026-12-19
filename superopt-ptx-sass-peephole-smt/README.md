# `superopt-ptx-sass-peephole-smt`

Bounded SMT superoptimization of PTX/SASS inner-loop instruction schedules eliminating dual-issue stalls and modulo-4 register bank conflicts on SM90/SM100 warp schedulers.

## Problem & Algorithms
- **Novel Algorithm 1 (`SMT-BoundedSchedule-BankColor`)**: Exact bounded branch-and-bound / SMT co-solver over dual-issue Pipe A/B dispatch slots paired with exact DSATUR/backtracking 4-bank register coloring and operand-reuse tracking.
- **Novel Algorithm 2 (`DualIssue-ListBankReuse`)**: Fast $O(N^2)$ critical-path dual-issue list scheduler with exact 4-bank coloring that matches the SMT optimum (`0.00%` gap) across all 4 inner-loop benchmarks.
- **Falsified Dead Ends**:
  - `D1` (`Greedy-InOrder-NoBankColor`): Sequential lowering with stride-4 register numbering (`19–22` bank conflicts, `1.71x–1.83x` slower).
  - `D2` (`LatencyOnly-ListSched`): Latency-only list scheduling without bank coloring or dual-issue (`1.89x–1.95x` slower).
  - `D3` (`Naive-Unroll-RegisterBloat`): Blind 4x unrolling exceeding SM90 register occupancy limits (`64 -> 16–24` warps/SM).

## Headline Results
| Benchmark | SMT (cycles / bc / dual) | ListDual | D1 (cycles / bc) | D2 | Speedup vs D1 / D2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GEMM-FMA-Inner` | `21c / 0 / 0` | `21c` | `37c / 22` | `41c` | `1.76x / 1.95x` |
| `FlashAttn-Rescale` | `21c / 0 / 3` | `21c` | `36c / 21` | `41c` | `1.71x / 1.95x` |
| `INT4-Dequant-MMA` | `18c / 0 / 1` | `18c` | `33c / 20` | `34c` | `1.83x / 1.89x` |
| `RMSNorm-SiLU-Epilogue` | `17c / 0 / 2` | `17c` | `31c / 19` | `33c` | `1.82x / 1.94x` |

## Reproduction
```bash
/usr/bin/lean superopt-ptx-sass-peephole-smt/proofs.lean
python3 superopt-ptx-sass-peephole-smt/verify.py
pytest -q superopt-ptx-sass-peephole-smt/
```
