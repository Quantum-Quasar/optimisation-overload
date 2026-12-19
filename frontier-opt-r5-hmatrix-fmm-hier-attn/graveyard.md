# Graveyard: Rejected Naive Long-Range Attention Designs

Four naive designs evaluated and quantitatively rejected against Dyadic H-Matrix / FMM Attention (`sim.py`, $N=512, b=32, r=16$).

## 1. Local Sliding-Window Attention (Zero Far-Field Receptive Field, $r = 0$)
- **Design:** Keep only the near-field band $|i - j| \le b$ and drop all off-diagonal far-field interactions.
- **Why it fails:** Discards 100% of long-range token interactions outside the window, destroying global context aggregation and violating Theorem 12 (`global_receptive_field_all_pairs`).
- **Quantitative failure (`sim.py`, $N=512, b=32$):**
  - Sliding-window output error: **`rel_l2_err = 1.0307` (`103.1%`)**.
  - Dyadic H-Matrix ($r=16$): **`rel_l2_err = 3.34e-4` (`0.033%`)** — **3,085×** more accurate while preserving full global receptive field.

## 2. Global Uniform Low-Rank Attention (No Exact Near-Field Diagonal)
- **Design:** Apply a single global rank-$r$ SVD / Nyström approximation directly to the entire $N \times N$ attention matrix $K$ without separating out the near-field diagonal blocks.
- **Why it fails:** The near-field diagonal ($|i - j| \le b$) has sharp, high-rank local peaks ($1 / (1 + |i - j|/\tau)$) whose singular values decay slowly. Global rank-$r$ compression wastes its rank budget trying to approximate the diagonal and smears local attention.
- **Quantitative failure (`sim.py`, $N=512, r=16$):**
  - Global low-rank output error: **`rel_l2_err = 0.1755` (`17.55%`)**.
  - Dyadic H-Matrix ($b=32, r=16$): **`rel_l2_err = 3.34e-4` (`0.033%`)** — **525×** more accurate at the same far-field rank $r$.

## 3. Per-Block Local Softmax Normalization (Ignoring Global Denominator $Z = K_H \mathbf{1}_N$)
- **Design:** Normalize each leaf diagonal block independently and add far-field contributions divided by the local diagonal row sum instead of computing the joint global denominator $Z_i = \sum_{j=0}^{N-1} (K_H)_{ij}$.
- **Why it fails:** Violates global probability-mass conservation across near-field and far-field scales; far-field tokens contribute unbounded weight relative to the local denominator.
- **Quantitative failure (`sim.py`, $N=512, b=32, r=16$):**
  - Per-block local normalization bug: **`rel_l2_err = 2.8972` (`289.7%`)** — complete output explosion (**8,673×** worse than joint global normalization on $[V, \mathbf{1}_N]$).

## 4. Over-Large Far-Field Rank Violating the Asymptotic Crossover ($b + 2 r L \ge N$)
- **Design:** Use a high far-field rank $r = 40$ on a short sequence ($N = 256, b = 32, L = 3$).
- **Why it fails:** Theorem 8 & Theorem 9 prove that H-Matrix attention strictly beats dense $O(N^2)$ attention **if and only if** $b + 2 r L < N$. At $N=256, b=32, L=3, r=40$, $b + 2 r L = 32 + 240 = 272 > 256$.
- **Quantitative failure (`sim.py`, $N=256, b=32, r=40$):**
  - FLOP reduction: **`-6.25%`** (`0.941x` speedup — slower than dense $O(N^2)$ attention).
