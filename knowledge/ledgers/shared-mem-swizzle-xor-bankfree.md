# Ledger: Formal XOR-Swizzle Shared-Memory Address Permutation Synthesis
- **Directory:** `shared-mem-swizzle-xor-bankfree/`
- **Audit Section(s):** `Wave 63 — Formal XOR-Swizzle Shared-Memory Address Permutation Synthesis`
- **Verification Contract:** `python3 shared-mem-swizzle-xor-bankfree/verify.py` (`PASS`), `/usr/bin/lean shared-mem-swizzle-xor-bankfree/proofs.lean` (`PASS`), `pytest -q shared-mem-swizzle-xor-bankfree/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 63 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Canonical-XOR-Swizzle-Synth`** | `[PROMISING]` | Exact `0`-way bank conflicts (`1`-way access), `0` collisions, `0%` SMEM padding, `100%` 16B alignment on all 64B/128B BF16/FP8/FP4 tiles. | Exact (`0` mismatches) | Power-of-2 chunk row widths (`32B`, `64B`, `128B`) |
| **`MultiStride-GF2-RankSwizzle`** | `[PROMISING]` | Exact `0`-way bank conflicts, `0` collisions, `0%` padding across both power-of-2 and non-power-of-2 (`96B` FP4) tiles; `2.0x–8.0x` SMEM BW vs D1. | Exact (`0` mismatches) | Arbitrary 16B-multiple tile row strides |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving bijectivity and `0`-way conflicts for 128B, 64B, and 96B FP4 swizzles. | Exact (machine-checked) | Unconditional over `Fin 8` / `Fin 6` / `Fin 4` |
| **Dead End D1: `D1-Naive-RowMajor-NoSwizzle`** | `[NOT PROMISING]` | `8`-way bank conflicts on 128B tiles (`12.5%` effective SMEM bandwidth) and `4`-way on 64B tiles. | Exact baseline | Power-of-2 row stride aliases all rows to identical banks |
| **Dead End D2: `D2-Static-Padding-Plus16B-WastedSMEM`** | `[NOT PROMISING]` | Wastes `12.5%–25.0%` SMEM capacity and breaks 128B Hopper/Blackwell TMA alignment (`144 % 128 != 0`). | Exact | Incompatible with hardware TMA 128B swizzle descriptors |
| **Dead End D3: `D3-Naive-RowXorCol-MisalignedBits`** | `[NOT PROMISING]` | Corrupts 16-byte vector alignment (`addr % 16 != 0`) required by `ldmatrix` / `stmatrix`. | Exact | Fails to preserve low `M = 4` offset bits |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_canonical_xor_swizzle` & `eval_alg2_gf2_multistride_swizzle`** (`shared-mem-swizzle-xor-bankfree/simulator.py`): Bank-conflict-free GF(2) swizzle synthesizers and 32-bank verifiers.
- **Lean 4.36.0 Swizzle Bijectivity Theorems (`shared-mem-swizzle-xor-bankfree/proofs.lean`)**: 10 zero-dependency theorems (`swizzle128_row_injective`, `swizzle128_col_injective`, `swizzle64_col_bankfree`, `swizzle96_fp4_col_bankfree`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Unswizzled row-major SMEM layout for 64B/128B BF16/FP8/FP4 tiles.
  - **`breaks_at`:** `128B` row stride equals the `32 * 4B = 128B` bank cycle, causing `8`-way bank conflicts on every transposed `ldmatrix` load (`8x` SMEM bandwidth loss).
  - **`salvage`:** Linear indexing has `0%` padding and `0`-way conflicts for strictly horizontal loads.
  - **`closeness`:** Apply `SWIZZLE_128B` (`c ^ (r & 7)`) at `M = 4` chunk granularity.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Classic `+16B` static row padding to shift column bank indices.
  - **`breaks_at`:** Wastes `12.5%–25.0%` of the 228 KB/SM SMEM budget (reducing TMA pipeline depth) and produces non-128B strides (`144B`), breaking Hopper/Blackwell TMA swizzle compatibility.
  - **`salvage`:** Eliminates bank conflicts on legacy non-TMA `cp.async` kernels.
  - **`closeness`:** Replace static padding with zero-overhead XOR swizzling (`SWIZZLE_128B/64B`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — XORing row index directly into raw byte addresses (`addr ^ (r & 7)`).
  - **`breaks_at`:** Perturbs the lower 4 address bits (`M = 0 < 4`), violating 16-byte alignment for `ldmatrix`/`stmatrix` and triggering hardware alignment faults.
  - **`salvage`:** XOR involution property remains valid.
  - **`closeness`:** Shift the XOR mask left by `M = 4` bits (16-byte chunk granularity).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `MultiStride-GF2-RankSwizzle` with `TMA-Asymmetric-AB-SplitRing` (`tma-async-bulk-tensor-prefetch/`) for conflict-free non-power-of-2 FP4 microscaled tiles.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 63 (Formal XOR-Swizzle SMEM Synthesis):** `[Empirical Note — Promising]` `Canonical-XOR-Swizzle-Synth` and `MultiStride-GF2-RankSwizzle` guarantee exact `0`-way bank conflicts, `0` collisions, `0%` padding, and `2x–8x` higher effective SMEM bandwidth across BF16/FP8/FP4 tiles with `10` Lean 4.36.0 proofs (`shared-mem-swizzle-xor-bankfree/`).
- **Wave 63:** `[Empirical Note — Not Promising / Falsified]` Unswizzled row-major (`8`-way conflicts), `+16B` static padding (`12.5%–25%` SMEM waste + broken TMA alignment), and byte-level `M=0` XOR (16B misalignment) are falsified (`shared-mem-swizzle-xor-bankfree/`).
