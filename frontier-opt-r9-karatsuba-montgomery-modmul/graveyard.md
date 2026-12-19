# Graveyard: Rejected Naive Modular Arithmetic & NTT Designs

Three critical hardware and algebraic failure modes documented and quantitatively verified in `sim.py`.

## 1. Naive Hardware `% q` Integer Division Inside NTT Butterflies
- **Design:** Compute `(a * twiddle) % q` directly using the CPU/GPU integer divider (`idiv` / `divq`) inside every radix-2 Cooley-Tukey butterfly.
- **Why it fails:** Hardware 64-bit integer division is non-pipelined with **20–90 cycle latency** (typically ~35–40 cycles on x86-64/ARM64), creating a severe execution bottleneck compared to pipelined integer multiply (`3` cycles) and bit-shift/mask (`1` cycle).
- **Quantitative failure (`sim.py`, $q = 998244353, N = 16384$):**
  - Naive `% q` NTT executes **`376,832` integer divisions** per polynomial multiply (~`40` cycles/butterfly).
  - Montgomery REDC + Harvey lazy NTT executes **`0` integer divisions** (~`11` cycles/butterfly) — **`3.636×` hardware cycle speedup** and **`1.626×` actual NumPy wall-clock speedup** (`5.254 ms` vs `8.543 ms`) at $N = 16384$.

## 2. Even Modulus (`gcd(N, R) != 1`)
- **Design:** Attempt Montgomery reduction with radix $R = 2^{32}$ on an even modulus such as $N = 12288$.
- **Why it fails:** Montgomery REDC requires $N' = -N^{-1} \bmod R$ satisfying $(N \cdot N' + 1) \equiv 0 \pmod R$, and round-trip inversion requires $R^{-1} \bmod N$. Both exist **if and only if** $\gcd(N, R) = 1$, i.e., $N$ must be **odd** when $R = 2^w$.
- **Quantitative failure (`sim.py`):**
  - `MontgomeryCtx.create(12288)` raises `ValueError` immediately (`gcd(12288, 2^32) = 4096 != 1`).

## 3. Computing `T = a * b` Without Widening to a `2w`-Bit Intermediate
- **Design:** Multiply two 32-bit Montgomery residues $x, y < q < 2^{31}$ in 32-bit arithmetic (`(x * y) & 0xFFFFFFFF`) instead of widening to `2w = 64`-bit (`uint64`) before REDC.
- **Why it fails:** REDC relies on the exact upper $w$ bits of $T + m \cdot N$ (`>> 32`). Truncating $T = x \cdot y$ to 32 bits before reduction destroys the high-order quotient bits needed to recover $(x \cdot y) \cdot R^{-1} \bmod q$.
- **Quantitative failure (`sim.py`, $q = 998244353$, 256 random products):**
  - Without `2w`-bit widening: **`100.0%` output corruption rate** (`no_2w_widening_corruption_rate = 1.0`).
  - With `uint64` (`2w = 64`-bit) intermediate: **`0.0%` error** (`0` mismatches across all edge cases and NTT convolutions).
