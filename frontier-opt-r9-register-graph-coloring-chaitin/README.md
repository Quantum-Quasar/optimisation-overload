# Chaitin-Briggs Graph-Coloring Register Allocation & Belady's MIN Optimal Spilling

Implements exact SSA liveness analysis, interference graph construction, **Chaitin-Briggs Optimistic Graph-Coloring Register Allocation** with conservative move coalescing, and **Belady's MIN Farthest-Next-Use Local Spill Scheduling**, verified end-to-end against Naive Linear-Scan, Chaitin Pessimistic coloring, and LRU/FIFO spilling on fused FlashAttention/GEMM-epilogue SSA kernels (`64–256` virtual registers, `K = 8, 16, 32` physical registers).

## Verified Benchmarks (Zero Conflicts, 100% Bit-Exact SSA Execution)

### Global Graph-Coloring Register Allocation
| VRegs | `K` | Linear-Scan Spills (Mem Ops) | Chaitin Pess Spills (Mem Ops) | **Briggs Opt+Coal Spills (Mem Ops)** | Coalesced Moves |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 8 | `10` (`20`) | `5` (`9`) | **`4` (`8`)** | `3 / 8` |
| 128 | 16 | `14` (`39`) | `16` (`33`) | **`13` (`29`)** | `2 / 16` |
| 256 | 16 | `32` (`90`) | `34` (`70`) | **`32` (`68`)** | `8 / 33` |
| 256 | 32 | `3` (`8`) | `1` (`2`) | **`1` (`2`)** | `4 / 31` |
| **Total** | — | `59` (`157`) | `56` (`114`) | **`50` (`107`)** | `17 / 88` |

- **Spill traffic cut**: **31.8% fewer memory ops** than Naive Linear-Scan (`107` vs `157`) and **10.7% fewer spills** than Chaitin Pessimistic (`50` vs `56`).
- **Optimistic witness (`C4` & `K_{2,3}`, `K = 2`)**: Chaitin Pessimistic spills `>= 1`; Briggs Optimistic spills `0`.

### Local Spill Scheduling: Belady's MIN vs LRU vs FIFO
| VRegs | `K` | **Belady MIN Ops** | LRU Ops | FIFO Ops | Reduction vs LRU | Reduction vs FIFO |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 8 | **`18`** | `35` | `44` | **48.6%** | **59.1%** |
| 128 | 16 | **`30`** | `74` | `82` | **59.5%** | **63.4%** |
| 256 | 16 | **`64`** | `151` | `168` | **57.6%** | **61.9%** |
| 256 | 32 | **`6`** | `6` | `8` | `0.0%` | **25.0%** |
| **Total** | — | **`118`** | `266` | `302` | **55.6%** | **60.9%** |

## Formal Lean 4 Proofs (`proofs.lean`)
Pure Lean 4 (`Init` only — `0` Mathlib imports, `0` `sorry`, `0` custom axioms, `0` warnings), **15 public theorems**:
1. `eraseOne_length_of_mem`: erasing a member decreases list length by 1
2. `mem_eraseOne_of_ne`: erasing `a` preserves all `x ≠ a`
3. `pigeonhole_forall_lt_mem_le_length`: finite pigeonhole principle (`∀ x < n, x ∈ L → n ≤ L.length`)
4. `exists_free_color`: constructive free-color existence (`used.length < K → ∃ c < K, c ∉ used`)
5. `kempe_simplification_sound`: `deg(w) < K` + `G \ {w}` `K`-colorable implies `G` is `K`-colorable
6. `briggs_optimistic_sound`: even when `deg(w) ≥ K`, `< K` distinct neighbor colors implies `G` is `K`-colorable
7. `interference_coloring_no_conflict`: valid `K`-coloring guarantees zero physical register conflicts for simultaneously live variables
8. `nodup_lt_length_le`: a `Nodup` list of elements `< K` has length `≤ K`
9. `clique_kept_le_K`: at most `K` variables of a clique can remain unspilled
10. `clique_spill_lower_bound`: any clique of size `ω > K` forces at least `ω - K` spills
11. `move_coalescing_eliminates_copy`: `col u = col v` eliminates a copy instruction
12. `belady_exchange_no_earlier_miss`: evicting farthest-next-use `b` (`nextUse a ≤ nextUse b`) maximizes the miss-free horizon
13. `belady_step_optimality_invariant`: 1-step exchange reload-count dominance (`miss_B ≤ miss_A`)
14. `briggs_dominates_chaitin_spills`: optimistic spill dominance over pessimistic Chaitin
15. `spill_memory_traffic_reduction`: exact `2 * B` bytes/spill traffic reduction

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_reg_cache
```
