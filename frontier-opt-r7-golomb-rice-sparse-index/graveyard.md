# Graveyard: Rejected Naive Sparse Index Compression Designs

Four naive index-coding designs evaluated and quantitatively rejected against Optimal Golomb-Rice Gap Coding (`sim.py`, 64×4096 CSR matrices).

## 1. Fixed Pure Unary (`k = 0`) at High Sparsity ($s = 99\%$)
- **Design:** Always use `k = 0` (unary bit length $d + 1$) without adapting $k$ to the mean gap.
- **Why it fails:** Unary code length grows linearly with the gap $d$ (Theorem 11: `grBitLen 0 n = n + 1`). At $99\%$ sparsity ($\mu \approx 96.7$), the unary quotient explodes.
- **Quantitative failure (`sim.py`, $s = 99\%$):**
  - Pure unary (`k = 0`): **`97.658 bits/nnz`** — **3.05× WORSE than uncompressed INT32 (`32 bits/nnz`)** and **12.1× worse** than optimal Golomb-Rice ($k^* = 6$, `8.075 bits/nnz`).

## 2. Coding Raw Column Indices Directly (Omitting the Sorted Gap Transform)
- **Design:** Apply Golomb-Rice directly to raw column indices $c_i \in [0, 4096)$ instead of first computing sorted gaps $d_i = c_i - c_{i-1} - 1$.
- **Why it fails:** Raw column indices are roughly uniform on $[0, 4096)$ ($\mu \approx 2048$) rather than geometrically concentrated near 0 ($\mu \approx 9$ at $90\%$ sparsity), destroying the entropy advantage of geometric gap coding.
- **Quantitative failure (`sim.py`, $s = 90\%$):**
  - Raw un-gapped indices (even with re-tuned $k$): **`12.501 bits/nnz`**.
  - Sorted Gap + Optimal Golomb-Rice ($k^* = 2$): **`4.881 bits/nnz`** — **2.56× smaller** than coding raw indices.

## 3. Fixed Oversized Parameter (`k = 10`) at Moderate Sparsity ($s = 50\%$)
- **Design:** Hardcode a large fixed Rice parameter $k = 10$ ($M = 1024$) to prevent unary blowup at extreme sparsity.
- **Why it fails:** Every single gap pays at least $k + 1 = 11$ bits even when $d_i \in \{0, 1\}$.
- **Quantitative failure (`sim.py`, $s = 50\%$):**
  - Fixed $k = 10$: **`11.000 bits/nnz`** (`2.91x` compression).
  - Optimal $k^* = 0$: **`1.998 bits/nnz`** (`16.013x` compression) — fixed $k = 10$ wastes **5.51×** more index bits.

## 4. Elias-Gamma Alone on High-Sparsity Geometric Gaps ($s = 95\%\text{–}99\%$)
- **Design:** Use parameter-free Elias-Gamma ($2\lfloor \log_2(d+1) \rfloor + 1$ bits) for all sparsity levels.
- **Why it fails:** Elias-Gamma implies a heavy-tailed power-law prior $P(d) \propto 1/(d+1)^2$, whereas random/attention sparse gaps follow a light-tailed geometric distribution $P(d) = s^d (1-s)$. As $\mu$ grows, Elias-Gamma pays $2\log_2 \mu$ bits instead of $\log_2 \mu + O(1)$.
- **Quantitative failure (`sim.py`, $s = 99\%$):**
  - Elias-Gamma: **`11.721 bits/nnz`** (`2.730x` vs INT32).
  - Optimal Golomb-Rice ($k^* = 6$): **`8.075 bits/nnz`** (`3.963x` vs INT32, matching Shannon entropy `8.079 bits/nnz`) — Elias-Gamma wastes **+45.2%** extra index bandwidth.
