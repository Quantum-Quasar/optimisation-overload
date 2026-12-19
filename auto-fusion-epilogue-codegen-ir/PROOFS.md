# Formal Proofs: Algebraic Epilogue-Fusion IR

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Theorem Summary

1. **`fused_zero_intermediate_bytes`**: Full algebraic fusion ($k = 0$ materialized stages) incurs strictly $0$ intermediate HBM bytes.
2. **`fused_equals_base_hbm`**: Total HBM traffic of full fusion equals exact unavoidable base I/O (`base`).
3. **`unfused_four_stage_traffic`**: Unfused 4-stage epilogue (`Bias`, `Act`, `RMSNorm`, `FP8Quant`) incurs $8 \times \text{elemBytes}$ of intermediate traffic (Dead End D1).
4. **`pointwise_only_still_incurs_4x`**: Pointwise-only fusion ($k = 2$ remaining reduction boundaries) still incurs $4 \times \text{elemBytes}$ of intermediate traffic (Dead End D2).
5. **`fusion_strictly_reduces_hbm`**: For any $k > 0$ and $\text{elemBytes} > 0$, full fusion strictly reduces total HBM traffic.
6. **`epilogue_fp16_to_fp8_17x_reduction`**: When intermediate tensors are FP16/BF16 (2B) and final output is FP8 (1B), unfused epilogue tensor traffic is $17\times$ the FP8 output volume (`1 + 16 = 17` B/elem).
7. **`pointwise_only_fp16_to_fp8_9x_overhead`**: Pointwise-only fusion still transfers $9\times$ the FP8 output volume (`1 + 8 = 9` B/elem).
8. **`scale_absorption_assoc`**: Exact associativity `(x * s1) * s2 = x * (s1 * s2)` legitimizes absorbing `inv_rms * gamma` directly into the FP8 quantizer scaling pass.
9. **`full_row_reg_spill_at_8192`**: Naive full-row register fusion (`48 + N/32`) stays $\le 255$ at $N=4096$ (`176`) but strictly exceeds SM90's `255` regs/thread cap at $N=8192$ (`304 > 255`, Dead End D3).
10. **`intermediate_bytes_monotone`**: Intermediate HBM traffic is monotonically non-decreasing in the number of unfused stage boundaries $k$.

## Verification
```bash
/usr/bin/lean auto-fusion-epilogue-codegen-ir/proofs.lean
```
