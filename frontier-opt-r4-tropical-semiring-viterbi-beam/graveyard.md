# Graveyard — Rejected Naive Designs for Viterbi, FSM Beam Search, & APSP

All quantitative failure modes below are deterministically reproduced in `sim.py` and verified by `verify.py`.

---

## 1. `[NOT PROMISING]` Standard Probability-Space (`exp(-cost)`) Viterbi (`viterbi_exp_space_graveyard`)
- **Idea:** Run Viterbi in the standard `(max, *)` probability semiring by exponentiating NLLs (`p = exp(-cost)`) instead of working natively in the Tropical Semiring `(min, +)`.
- **Why it breaks (`breaks_at`: cumulative NLL $> 709.78$, reached by $T \approx 260\text{–}512$ tokens in IEEE-754 float64):** Product of per-step probabilities underflows strictly to `0.0`, collapsing all surviving paths to `0.0` (`-log(0) = +inf`) and destroying argmax decoding.
- **Verified witness:** At $T=1024, S=16$ (and $T=512, S=8$), `viterbi_exp_space_graveyard` returns `underflow=True` (`cost = +inf`), whereas tropical `viterbi_parallel_tree` matches exact sequential Viterbi to `7.28e-12`.

## 2. `[NOT PROMISING]` Sequential $O(T)$ Viterbi / $O(N)$ Floyd-Warshall Critical Path
- **Idea:** Evaluate Viterbi DP step-by-step from $t=0$ to $T-1$ (or Floyd-Warshall outer loop $k=0$ to $N-1$).
- **Why it breaks (`breaks_at`: $T \ge 64$ on parallel GPU/TPU hardware):** Strictly sequential data dependency imposes $O(T)$ parallel depth (`1024` sequential stages at $T=1024$), underutilizing parallel hardware even though tropical matrix multiplication is associative (`tMatMul_assoc`).
- **Verified metrics:** Balanced binary-tree tropical reduction cuts depth from `1024` to `11` (**93.1× depth reduction**) at $T=1024$, and repeated tropical matrix squaring cuts APSP depth from `32` to `5` (**6.4× depth reduction**) at $N=32$, both with **100% exact optimal-cost parity**.

## 3. `[NOT PROMISING]` Unmemoized Beam Search (`unmemoized_beam`) & Naive Trajectory Enumeration (`naive_unpruned_enum`)
- **Idea:** Track beam hypotheses as raw token sequences without merging trajectories that land on the same FSM state `(t, state)`, or enumerate all legal FSM paths.
- **Why it breaks (`breaks_at`: $T \ge 16$ with branching factor $d=3$):**
  - Unpruned enumeration explodes to $S \cdot d^{T-1} = 16 \cdot 3^{31} \approx 9.88 \times 10^{15}$ trajectories at $T=32$.
  - Unmemoized beam search at $K=16$ wastes beam slots on dominated duplicate paths arriving at the same FSM state, pushing optimal states out of the beam.
- **Verified metrics ($T=32, S=16, K=16$):** `unmemoized_beam` degrades to cost `86.504` (`opt_match=False`, `+4.981` NLL worse than optimal) for the exact same `1,504` evaluations, whereas `tropical_prefix_memo_beam` merges colliding states via tropical `min` (`prefix_dominance_pruning_sound`) and achieves **exact global optimality (`81.523`, `opt_match=True`)**.

## 4. `[NOT PROMISING]` Unconstrained Beam Search Without Tropical $+\infty$ Grammar Mask (`unconstrained_beam`)
- **Idea:** Run standard beam search over model logits and check grammar validity only post-hoc, rather than encoding illegal FSM transitions as the tropical additive identity $+\infty$.
- **Why it breaks (`breaks_at`: any constrained-grammar FSM where illegal edges have lower raw NLL than legal edges):** Because $+\infty$ is not applied in the transition matrix, illegal paths dominate the beam and crowd out all valid derivations.
- **Verified metrics ($T=32, S=16, K=16$):** `unconstrained_beam` evaluates `7,952` trajectories (`5.3×` more work) and outputs an invalid trajectory (`grammar_ok=False`, hallucinated cost `28.283`).
