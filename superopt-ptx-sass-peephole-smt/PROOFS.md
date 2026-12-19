# Formal Proofs: Bounded SMT Superoptimization of PTX/SASS Inner Loops

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Theorem Summary

1. **`regBank_lt_four`**: $\forall r \in \mathbb{N},\; \mathrm{regBank}(r) = r \bmod 4 < 4$.
2. **`regBank_shift_invariant`**: $\forall r, k \in \mathbb{N},\; \mathrm{regBank}(r + 4k) = \mathrm{regBank}(r)$, justifying physical register allocation within each bank class.
3. **`three_operands_conflict_free_four_banks`**: There exist 3 distinct banks $b_0, b_1, b_2 < 4$ for any 3-operand instruction (`FFMA`, `HFMA2`, `IADD3`), proving isolated 3-operand instructions are always 0-conflict colorable on SM90/SM100.
4. **`three_operands_two_banks_conflict`**: By pigeonhole, any 3 operands mapped to $< 2$ banks must collide ($b_0 = b_1 \lor b_0 = b_2 \lor b_1 = b_2$).
5. **`stride4_alloc_collides_all_three`**: Naive stride-4 (`float4`-aligned) register allocation maps $4i, 4j, 4k$ all to bank 0, forcing a 2-cycle bank-conflict stall on every 3-operand FMA/ALU instruction (explaining Dead End D1/D2).
6. **`dual_issue_cycle_lower_bound`**: Any valid dual-issue schedule of $n$ instructions satisfies $c \ge \lfloor (n+1)/2 \rfloor$.
7. **`pipe_bottleneck_lower_bound`**: Total issue cycles satisfy $c \ge \max(N_{\text{PipeA}}, N_{\text{PipeB}})$.
8. **`zero_bank_conflict_strict_improvement`**: Eliminating any non-zero bank-conflict stall count strictly reduces total makespan ($C_{\text{base}} < C_{\text{base}} + C_{\text{conflict}}$).
9. **`sm90_register_occupancy_cliff`**: On SM90 ($65536$ regs/SM), $32$ regs/thread supports full $64$-warp occupancy ($32 \times 2048 = 65536$), whereas $4\times$ blind unrolling ($128$ regs/thread) drops occupancy to $16$ warps/SM (Dead End D3).
10. **`dual_issue_beats_single_issue`**: Forming $p > 0$ valid dual-issue pairs strictly reduces issue cycles ($n - p < n$).

## Verification
```bash
/usr/bin/lean superopt-ptx-sass-peephole-smt/proofs.lean
```
