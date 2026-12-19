# Falsification Graveyard: Rejected Naive Designs (`InfAware-Chinchilla`)

All experiments below are evaluated on the canonical Chinchilla iso-loss contour $L^* = 2.00$ (`E = 1.6934`, `A = 482.01`, `B = 2085.43`, $\alpha = 0.3478$, $\beta = 0.3658$; theoretical parameter floor $N_{\min}(2.00) = 1.551\text{B}$) with total lifecycle compute $C_{\text{tot}}(N; D_{\text{inf}}) = 6 N D(N) + 2 N D_{\text{inf}}$.

---

## 1. `[NOT PROMISING]` Classic Chinchilla (`20:1`, $D_{\text{inf}} = 0$ Optimum)

- **Design:** Train at the classic training-compute-optimal point $N = 10.593\text{B}$, $D = 214.11\text{B}$ ($D/N = 20.21:1$, $C_{\text{train}} = 1.361 \times 10^{22}$ FLOPs) regardless of downstream serving volume $D_{\text{inf}}$.
- **Failure Mode:** Inference compute $2 N D_{\text{inf}}$ grows linearly with $N$ and dominates training compute once $D_{\text{inf}} > 3 D \approx 642\text{B}$ tokens. Keeping $N$ at $10.593\text{B}$ locks serving into an unnecessarily wide model.
- **Exact Quantitative Failure (`breaks_at` $D_{\text{inf}} \ge 10^{12}$ tokens):**
  - At $D_{\text{inf}} = 10^{12}$ (1T): `InfAware-Chinchilla` saves **20.54%** (`Classic Chinchilla` pays **+25.85%** excess lifecycle FLOPs).
  - At $D_{\text{inf}} = 10^{13}$ (10T): `InfAware-Chinchilla` saves **56.26%** (`Classic Chinchilla` pays **+128.61%** / `2.29x` lifecycle FLOPs).
  - At $D_{\text{inf}} = 10^{14}$ (100T): `InfAware-Chinchilla` saves **73.19%** (`Classic Chinchilla` pays **+272.97%** / `3.73x` lifecycle FLOPs).

---

## 2. `[NOT PROMISING]` Naive Smallest-Model ($N = 1.05 \cdot N_{\min}(L^*)$)

- **Design:** Pick a model just 5% above the theoretical capacity floor ($N = 1.628\text{B}$ vs. $N_{\min} = 1.551\text{B}$) to minimize per-token inference cost $2N$, then train for however many tokens $D(N)$ are needed to reach $L^* = 2.00$.
- **Failure Mode:** Along the iso-loss contour $D(N) = \left(\frac{B}{\Delta L - A N^{-\alpha}}\right)^{1/\beta}$, approaching the pole $N \to N_{\min}^+$ causes a power-law blowup in training tokens $D(N) \propto (N - N_{\min})^{-1/\beta}$ (exponent $-1/\beta \approx -2.73$). Here $D = 2{,}123.6\text{T}$ tokens ($D/N = 1{,}304{,}060:1$), creating a massive upfront training wall that is never amortized even at 100T served tokens.
- **Exact Quantitative Failure (`breaks_at` all $D_{\text{inf}} \in [0, 10^{14}]$):**
  - At $D_{\text{inf}} = 10^{10}$ (10B): **1,501.6x** lifecycle compute overhead vs. `InfAware-Chinchilla` (`99.93%` wasted).
  - At $D_{\text{inf}} = 10^{12}$ (1T): **750.6x** lifecycle compute overhead (`99.87%` wasted).
  - At $D_{\text{inf}} = 10^{14}$ (100T): **36.87x** lifecycle compute overhead (`97.29%` wasted).

---

## 3. `[NOT PROMISING]` Fixed `100:1` Overtrain Heuristic

- **Design:** Replace Chinchilla's `20:1` rule with a static `100:1` tokens-per-parameter rule on the iso-loss contour ($N = 5.313\text{B}$, $D = 531.3\text{B}$).
- **Failure Mode:** Fails in *both* directions because optimal overtraining depends strongly on $D_{\text{inf}}$:
  1. **Below break-even ($D_{\text{inf}} < D_{\text{inf}}^* = 3.271 \times 10^{11}$ tokens):** Pays extra training compute that serving never amortizes, performing strictly worse than Classic Chinchilla (proved formally in Lean Theorem 4, `overtraining_strictly_worse_below_breakeven`).
  2. **At high serving demand ($D_{\text{inf}} \ge 10^{13}$):** Severely under-overtrains compared to the true optimum (`473.7:1` at 10T, `2,838.6:1` at 100T).
- **Exact Quantitative Failure (`breaks_at` $D_{\text{inf}} < 3.27 \times 10^{11}$ and $D_{\text{inf}} \ge 10^{13}$):**
  - At $D_{\text{inf}} = 10^{10}$ (10B): **+24.17%** overhead vs. `InfAware-Chinchilla` (`19.46%` worse).
  - At $D_{\text{inf}} = 10^{11}$ (100B): **+16.54%** overhead vs. `InfAware-Chinchilla` (`14.19%` worse).
  - At $D_{\text{inf}} = 10^{13}$ (10T): **+25.39%** overhead (`InfAware` saves `20.25%`).
  - At $D_{\text{inf}} = 10^{14}$ (100T): **+89.53%** overhead (`InfAware` saves `47.24%`).

---

## 4. `[NOT PROMISING]` Mispriced `1:1` Inference-to-Training FLOP Heuristic ($C_{\text{inf}} = 6 N D_{\text{inf}}$)

- **Design:** Optimize lifecycle compute under the naive assumption that each served token costs the same FLOPs as a training token ($6N$ instead of $2N$), omitting the `1/3` factor in the KKT right-hand side $1 + D_{\text{inf}} / (3D)$.
- **Failure Mode:** Overprices inference by `3x`, shrinking $N^*$ prematurely and pushing the training run up the steep side of the iso-loss curve.
- **Exact Quantitative Failure (`breaks_at` $D_{\text{inf}} \in [10^{11}, 10^{13}]$):**
  - At $D_{\text{inf}} = 10^{12}$ (1T): Selects $D/N = 188.9:1$ instead of the true optimum $86.7:1$, incurring **+7.25%** excess true lifecycle FLOPs.
  - At $D_{\text{inf}} = 10^{13}$ (10T): Incurs **+8.62%** excess true lifecycle FLOPs.
