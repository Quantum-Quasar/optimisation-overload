# Graveyard — Rejected & Failed Activation Checkpointing Schedules

Every entry below was executed on the exact reverse-mode AD tape simulator in `sim.py` under a strict `c`-slot activation memory budget (`seed = 42`) and compared against Griewank-Walther `Revolve`.

## 1. `[NOT PROMISING]` Single-Slot Full Recomputation (`c = 1`, No Intermediate Checkpoints)
- **Idea:** Pin only the input $x_0$ and recompute from $x_0$ to $x_k$ for every backward step $k = L-1, \dots, 0$.
- **Why it fails:** Forward recomputation scales quadratically as $\frac{L(L-1)}{2} = \Theta(L^2)$.
- **`breaks_at`:** Breaks past **$L \ge 32$**: at `L = 64`, `c = 1` costs **2,016 advances** vs. **200** for Revolve (`c = 4`, **`10.1×`** worse); at `L = 1024`, `c = 1` explodes to **523,776 advances** vs. **2,956** for Revolve (`c = 16`, **`177×`** worse).

## 2. `[NOT PROMISING]` Naive Uniform Equal-Segment Checkpointing (`Uniform-Segment`, Fixed Stride $\lceil L / c \rceil$)
- **Idea:** Place $c$ evenly spaced checkpoints at $0, s, 2s, \dots$ during the initial forward pass, then reverse each segment of length $s = \lceil L / c \rceil$ without nested binomial re-checkpointing.
- **Why it fails:** Every segment still pays $\frac{s(s-1)}{2}$ quadratic intra-segment recomputation, giving total cost $\Theta(L^2 / c)$ instead of Revolve's $O(L \cdot L^{1/c})$.
- **`breaks_at`:** Breaks whenever **$L > c^2$**:
  - At `(L = 256, c = 8)`: **4,192 advances** vs. Revolve's **804** (**`80.8%`** wasted forward passes).
  - At `(L = 1024, c = 16)`: **33,216 advances** vs. Revolve's **2,956** (**`91.1%`** wasted forward passes, **`11.2×`** slower).

## 3. `[NOT PROMISING]` Naive Uniform Equal-Bisection (`Uniform-Bisect`, $m = \lfloor L / 2 \rfloor$)
- **Idea:** Recursively split every interval in half ($m = \lfloor L / 2 \rfloor$) rather than using the asymmetric binomial split $m^* \in [\beta(t-2, c), \beta(t-1, c)]$.
- **Why it fails:** Splitting symmetrically ignores the fundamental asymmetry of reverse-mode checkpointing: the **right** subproblem $[m, L]$ has only $c - 1$ available slots (while $x_0$ stays pinned!), whereas the **left** subproblem $[0, m]$ recovers all $c$ slots after $x_m$ is freed. Equal bisection over-allocates length to the slot-starved right subproblem and under-allocates to the slot-rich left subproblem, forcing deep $O(L \log_2 L)$ recomputation.
- **`breaks_at`:** Breaks across **all $L \ge 16, c \ge 2$**, widening sharply with depth:
  - `(L = 256, c = 8)`: **1,024** vs. Revolve **804** (**`21.5%`** redundant passes).
  - `(L = 512, c = 12)`: **2,304** vs. Revolve **1,488** (**`35.4%`** redundant passes).
  - `(L = 1024, c = 16)`: **5,120** vs. Revolve **2,956** (**`42.3%`** redundant passes).
  - `(L = 1024, c = 32)`: **5,120** vs. Revolve **2,477** (**`51.6%`** redundant passes).

## 4. `[NOT PROMISING]` Memory-Matched Two-Level Uniform `sqrt(L)` Checkpointing (`Uniform-Sqrt-Budget`)
- **Idea:** Standard PyTorch `checkpoint_sequential` style: split the $c$-slot memory budget into $c/2$ evenly spaced segment checkpoints and $c/2$ local intra-segment buffer slots.
- **Why it fails:** Static two-level partitioning wastes half the checkpoint slots on a fixed local buffer and cannot adaptively place deeper checkpoints when $L > (c/2)^2$, falling back to suboptimal intra-segment recomputation.
- **`breaks_at`:** Breaks whenever **$L > (c/2)^2$** (and even when $L = (c/2)^2$ due to the $2\times$ slot tax):
  - `(L = 512, c = 12)`: **1,970** vs. Revolve **1,488** (**`24.5%`** redundant passes).
  - `(L = 1024, c = 16)`: **4,480** vs. Revolve **2,956** (**`34.0%`** redundant passes).
  - `(L = 1024, c = 32)`: **4,032** vs. Revolve **2,477** (**`38.6%`** redundant passes).
