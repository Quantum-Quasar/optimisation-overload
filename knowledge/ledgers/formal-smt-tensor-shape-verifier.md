# Ledger: Automated Symbolic Tensor-Shape, Broadcast, and Memory-Aliasing Verification
- **Directory:** `formal-smt-tensor-shape-verifier/`
- **Audit Section(s):** Wave 38 — Automated Symbolic Tensor-Shape, Broadcast, and Memory-Aliasing Verification
- **Verification Contract:** `python3 formal-smt-tensor-shape-verifier/verify.py` (`PASS`)
- **Last Updated:** Wave 38 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Interval-Affine-SMT-ShapeVerifier`** | `[PROMISING]` | **`5/5`** (`100.0%` recall, `0` FN, `0` FP) dynamic-shape/broadcast bugs caught with verified counterexamples; `5/5` safe graphs proved | Exact affine SMT + Lean 4 | Sound affine normal-form equality, divisibility, & broadcast verification across entire dynamic domain |
| **Algo 2: `Strided-Polyhedral-AliasVerifier`** | `[PROMISING]` | **`4/4`** aliasing hazards caught (`0` FN) + **`4/4`** safe shared-storage splits/even-odd views proved safe (`0` FP) | Exact interval/GCD + Lean 4 (`gcd_lattice_disjoint_no_alias`) | Combines hierarchical strided injectivity, bounding-interval disjointness, and GCD/Bézout lattice congruence |
| **F1: `Concrete-Sample-Fuzzing-Only`** | `[NOT PROMISING]` | **`0/5`** (`0.0%` recall, `5` FN) on adversarial dynamic graphs passing `(B=1, S=16, H=8)` | Incomplete | Accidental `B=1` broadcast and `S=16` divisibility hide catastrophic dynamic-shape bugs |
| **F2: `StorageID-Only-AliasCheck`** | `[NOT PROMISING]` | **`4/4`** (`100%` FP) on safe disjoint splits/even-odd slices + `1` FN on positive-stride self-alias | Unsound & over-conservative | Rejects all shared-storage views regardless of offsets/strides, forcing unnecessary copies |
| **F3: `Naive-ZeroStride-Only-Check`** | `[NOT PROMISING]` | **`3/4`** (`75%` FN) aliasing hazards missed (positive-stride sliding windows & overlapping slices) | Unsound | Positive-stride `as_strided` windows `(4,3)` with strides `(1,1)` still collide at `offset + 1` |

## Reusable Verified Primitives (For Other Problems)
- **`AffineSymbolicShapeChecker`**: Pure-Python sound linear-integer affine equality, divisibility, and NumPy broadcast verifier with concrete counterexample synthesis (`formal-smt-tensor-shape-verifier/simulator.py:verify_graph_smt`, proved in `proofs.lean:broadcast_compat_symm`, `reshape_volume_conservation`).
- **`GCDLatticeStridedAliasProver`**: Exact hierarchical strided injectivity + bounding-interval + GCD/Bézout lattice disjointness checker (`simulator.py:check_inplace_safe_polyhedral`, proved in `proofs.lean:gcd_lattice_disjoint_no_alias`, `strided_1d_injective`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Validating dynamic computation graphs solely on 1–3 concrete trace shapes (`B=1, S=16, H=8`).
  - **`breaks_at`:** Any dynamic bug masked by `B=1` accidental unit-broadcast, `S=16` coincidental divisibility, or `H=8` hardcoded `D=512`; misses `5/5` (`0%` recall) dynamic bugs in the benchmark suite.
  - **`salvage`:** Concrete evaluation remains fast as a witness checker to confirm SMT-synthesized counterexamples.
  - **`closeness`:** Only sound for strictly static-shape graphs with fixed compile-time constants.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Rejecting every in-place mutation whenever any read view shares the same `storage_id`.
  - **`breaks_at`:** Disjoint split/chunk/even-odd strided views sharing one tensor buffer; causes `4/4` (`100%`) false positives, forcing redundant buffer copies, while still missing positive-stride self-aliasing (`1` FN).
  - **`salvage`:** Distinct `storage_id` remains a valid $O(1)$ fast-path pre-filter before running `Strided-Polyhedral-AliasVerifier`.
  - **`closeness`:** Only acceptable when compilers never generate split/chunk/strided views into shared allocations.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Checking only `0 in strides` to certify in-place write safety.
  - **`breaks_at`:** Overlapping positive-stride sliding windows (`shape=(4,3), strides=(1,1)`, colliding at `(0,1)` and `(1,0)` -> `offset+1`) and overlapping pairwise slices; misses `3/4` (`75%` FN) real memory-corruption hazards.
  - **`salvage`:** Zero-stride check is a necessary $O(\text{rank})$ fast rejection rule, but never sufficient without hierarchical stride-span and pairwise lattice checks.
  - **`closeness`:** Only sufficient for single non-windowed contiguous/transposed views with no other live read views.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Interval-Affine-SMT-ShapeVerifier` to non-linear symbolic products ($S_1 \cdot S_2 = S_3 \cdot S_4$) via polynomial Groebner/NIA heuristics.
- [ ] Compose `Strided-Polyhedral-AliasVerifier` with ragged dynamic compilers (`dynamic-shape-ragged-compiler/`) and verified MLIR rewrites (`verified-mlir-kernel-rewrites/`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 38 (Formal SMT Tensor-Shape & Aliasing Verification):** `[Empirical Note — Promising]` `Interval-Affine-SMT-ShapeVerifier` and `Strided-Polyhedral-AliasVerifier` achieve `100%` bug/hazard recall (`0` FN, `0` FP) across dynamic Transformer/GQA graphs and strided in-place views using affine normal forms and GCD/Bézout lattice disjointness, falsifying concrete trace fuzzing (`0%` recall), storage-ID-only alias checks (`100%` FP on disjoint splits), and zero-stride-only checks (`75%` FN on sliding windows/slices) (`formal-smt-tensor-shape-verifier/`, 10 Lean 4.36.0 theorems).
