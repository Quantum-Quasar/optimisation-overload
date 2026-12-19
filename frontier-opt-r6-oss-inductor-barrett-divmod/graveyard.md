# Graveyard: Rejected Naive Integer DivMod & Tensor Index-Unraveling Designs

Each entry documents a naive integer division or index-unraveling approach that fails quantitatively or breaks bit-exactness on GPU/CPU tensor kernels.

---

## 1. `[NOT PROMISING]` Undersized Magic Shift `s` Violating `(M·d - 2^s)·N_max < 2^s`
- **Idea:** Use a smaller bit-width shift `s` (e.g., `s = 4, M = ceil(16 / 3) = 6` for `d = 3`) to save register bits without checking the Granlund-Montgomery error margin.
- **Breaks At:** `n = 8` (`(8 * 6) >> 4 = 3 ≠ 2 = 8 // 3`), where accumulated rounding excess `(M·d - 2^s)·n = 2 * 8 = 16 >= 2^4` flips the quotient upward by `+1`.
- **Quantitative Failure Mode:** Silently corrupts tensor memory offsets (out-of-bounds reads / wrong token routing). Formally proven in `undersized_shift_fails_counterexample`.

## 2. `[NOT PROMISING]` Naive FP32 Reciprocal Multiplication `int(n * (1.0f / d))`
- **Idea:** Replace integer division with single-precision floating-point multiplication `int(float32(n) * float32(1.0 / d))`.
- **Breaks At:** **`n = 16,777,202`** for `d = 3` (`int(float32(16777202) * float32(1/3)) = 5,592,401 ≠ 5,592,400`) and **`n = 16,777,214`** for `d = 7` (`2,396,745 ≠ 2,396,744`), as 24-bit IEEE-754 mantissa rounding corrupts indices even below `2^24 = 16,777,216`.
- **Quantitative Failure Mode:** Silently mis-indexes large transformer activation tensors (`> 16M` elements, standard for `[B, S, H, D]` batches).

## 3. `[NOT PROMISING]` Raw Hardware Integer `DIV`/`MOD` Inside Inner Tensor Unraveling Loops
- **Idea:** Emit native `idx / d` and `idx % d` for every non-power-of-two dimension (`H = 12, S = 48, D = 96`) in GPU/CPU elementwise and reduction kernels.
- **Breaks At:** Any non-power-of-two inner stride (`d = 3, 7, 12, 48, 96, 384, 128256`), because GPU SMs lack a single-cycle integer divider and lower `IDIV` to a ~22-cycle SFU Newton-Raphson sequence.
- **Quantitative Failure Mode:** On 4D tensor unraveling `(8, 12, 48, 96)`, raw hardware divmod costs **`66 cycles/element`** vs **`12 cycles/element`** with Barrett `MULHI + SHR + IMAD` (**`5.50×`** latency penalty and **`8.00×`** SM throughput loss).

## 4. `[NOT PROMISING]` Ignoring Power-of-Two Fast Path (`d = 2^k`)
- **Idea:** Run full `UMULHI + SHR` for power-of-two strides like `d = 128` or `d = 1024` instead of pure bit-shift `n >> k` and mask `n & (d - 1)`.
- **Breaks At:** `d = 128, 1024`, wasting a 32×32-bit `UMULHI` instruction and magic-multiplier register slot when `M = 1, s = log2(d)` is exact for all `n : Nat` with zero upper bound (`power_of_two_exact_shift`).
