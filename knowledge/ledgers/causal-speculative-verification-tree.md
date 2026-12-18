# Ledger: Adaptive Speculative Verification Trees & Multi-Draft Ensemble Routing
- **Directory:** `causal-speculative-verification-tree/`
- **Audit Section(s):** `Section 4.4.2` (Wave 23, 7-Loop Extension 6/7)
- **Verification Contract:** `python3 causal-speculative-verification-tree/verify.py` (`PASS`), `pytest -q causal-speculative-verification-tree/` (`PASS`), `/usr/bin/lean causal-speculative-verification-tree/proofs.lean` (`PASS`)
- **Last Updated:** Wave 23 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`EntropyMorph-SpecTree + SpecBandit-Router`** (O(N log N) online entropy-adaptive tree morpher + D-UCB single-routed multi-draft bandit) | `[PROMISING]` | **5.371x–5.400x** AR ($B=1..8$), **4.946x** ($B=16$), **3.864x** ($B=32$) on H100-SXM5 TP=4 (**+55.5% to +78.1%** over Stationary Sequoia; **+7.4% to +22.3%** over Oracle Parallel-All-M; **87.6%–90.7%** of Oracle); **5.107x–3.720x** on B200-SXM TP=2 | Yes (`TVD <= 1.844e-16`, tree-attn err `5.551e-16`, Lean 4 verified) | Morphs between deep chains (low-H) and wide trees (high-H) while paying `1x` draft latency; breaks only if regime switches occur faster than ~3–4 verification steps. |
| **`EntropyMorph-SpecTree` (Single General Draft)** | `[PROMISING]` | **3.300x** ($B=1$) to **2.625x** ($B=32$) on H100-SXM5 (**+5.6% to +7.4%** over Stationary Sequoia on identical draft head); `8.882e-16` parity vs $O(N^2 K)$ Sequoia DP | Yes (`TVD <= 1.844e-16`) | Captures full topology-morphing gain with zero extra draft models; capped by single general head's lower domain acceptance ($\alpha_1 \le 0.78$ vs $0.96$). |
| **`StaticWide-Tree` ($D=2, W=8, N=16$)** | `[NOT PROMISING]` | **2.602x** AR on `code_boilerplate` vs **8.435x** (`-69.2%`); **1.299x** at $B=32$ (`-66.4%` vs `3.864x`) | Yes (with tree mask) | Hard-capped at $E[\tau] \le D+1 = 3.0$ tokens/step (Lean Theorem 4); wastes $>70\%$ of verification slots on boilerplate and hits H100 compute wall at $B=32$. |
| **`StaticDeep-Chain` ($D=15, W=1, N=16$)** | `[NOT PROMISING]` | **1.127x** AR on `prose_creative` and **1.182x** on `math_proof_branch` vs **2.684x/2.817x**; **1.354x** at $B=32$ (`-65.0%` vs `3.864x`) | Yes | Pays $15\times$ sequential draft latency while acceptance collapses to $<1.8$ tokens whenever $p_2 > p_1^2$ in high-entropy spans. |
| **`Parallel-All-M-Ensemble` ($M=3$ every step)** | `[NOT PROMISING]` | **4.395x** ($B=1$), **4.417x** ($B=8$), **3.579x** ($B=32$) — loses **-18.2%** ($B=1..8$) and **-7.4%** ($B=32$) vs single-routed `SpecBandit` even with oracle head selection | Yes | Running all $M$ draft heads every step adds $(M-1)c_d$ latency overhead (Lean Theorem 7), outweighing the ~15–20% exploration/switching cost of single-routed D-UCB. |
| **`Unmasked-FlatCausal / No-Residual Tree Verify`** | `[NOT PROMISING]` | Flat causal mask: **0.3859** attn err, **0.6052** logit TVD; no-residual fallback: **0.2334** TVD (vs `1.844e-16` exact) | **No** (corrupts target distribution) | Flat lower-triangular mask leaks sibling KV states (violating Lean Theorem 8); omitting $(p-q)_+/Z$ residual biases high-overlap tokens. |

## Reusable Verified Primitives (For Other Problems)
- **`morph_optimal_tree_fixed_budget` ($O(N \log N)$ Exact Prefix-Closed Tree Morpher)**: Proves and implements exact max-heap global maximization of $E[\tau(T)]$ over all trees of size $N$ and depth $\le D$ under monotone rank acceptance $p_1 \ge \dots \ge p_K$ (`8.882e-16` parity vs $O(N^2 K)$ Sequoia DP; Lean Theorem 5). Lives in `causal-speculative-verification-tree/entropy_morph.py`.
- **`chain_vs_star_exact_crossover` ($p_2 \gtrless p_1^2$ Exact Topology Switch Criterion)**: Exact biconditional threshold for switching between depth extension and width branching at $N=3$ (Lean Theorem 3) and general depth-$D$ ceiling $E[\tau] \le D+1$ (Lean Theorem 4). Lives in `causal-speculative-verification-tree/proofs.lean` and `PROOFS.md`.
- **`SpecBanditRouter` (Discounted-UCB + Abrupt Drop Detector)**: Zero-FLOP online non-stationary bandit router selecting 1 of $M$ specialized draft heads with ~2–4 step adaptation latency and exact target-distribution invariance. Lives in `causal-speculative-verification-tree/multi_draft_bandit.py`.
- **`build_tree_attention_mask` + `exact_multibranch_single_step_marginal`**: Exact ancestor-only causal mask ($M_{ij} = \mathbb{I}[j \in \text{Anc}(i)]$, Lean Theorem 8) and telescopic multi-branch rejection sampler (`TVD <= 1.844e-16`, Lean Theorem 6). Lives in `causal-speculative-verification-tree/tree_verification.py`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `StaticWide-Tree` ($D=2, W=8, N=16$) fixed wide shallow tree across mixed streams.
  - **`breaks_at`:** Low-entropy spans with $\alpha_1 \ge 0.85$ (where $E[\tau] \le D+1 = 3.0$ caps `code_boilerplate` at `2.602x` vs `8.435x` for adaptive chains) and batch size $B \ge 16$ where fixed $N=16$ crosses the H100 compute cliff (`1.299x` at $B=32$).
  - **`salvage`:** Wide shallow topology remains optimal strictly inside high-entropy regimes where $p_2 > p_1^2$ (e.g., `prose_creative`, `math_proof_branch`) when paired with adaptive budget $N^*(B)$.
  - **`closeness`:** Works only on permanently high-entropy creative streams at low batch ($B \le 8$); requires online depth/budget morphing (`EntropyMorph`) to survive mixed streams.

- **`kind`:** `regime_inversion`
  - **`strategy`:** `StaticDeep-Chain` ($D=15, W=1, N=16$) fixed deep narrow chain across mixed streams.
  - **`breaks_at`:** High-entropy branching spans where $p_2 > p_1^2$ ($\alpha_1 \approx 0.42\text{--}0.48$, collapsing `prose_creative` to `1.127x` and `math_proof_branch` to `1.182x` while paying $15\times$ sequential draft latency) and $B=32$ (`1.354x` AR).
  - **`salvage`:** Deep narrow chains remain optimal inside deterministic boilerplate spans ($\alpha_1 \ge 0.90$, $p_1^2 \gg p_2$) at $B \le 8$.
  - **`closeness`:** Works only on near-deterministic code/JSON completion streams at low batch; requires online entropy-triggered width expansion (`EntropyMorph`) on branching spans.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Parallel-All-M-Ensemble` running all $M=3$ specialized draft heads every verification step and picking the oracle-best output.
  - **`breaks_at`:** Any $M \ge 2$ where draft latency scales linearly with $M$ (Theorem 7): at $M=3$ on H100-SXM5, paying $3\times c_d$ degrades net throughput by `-18.2%` at $B=1..8$ (`4.417x` vs `5.400x`) and `-7.4%` at $B=32$ (`3.579x` vs `3.864x`) relative to single-routed `SpecBandit-Router`.
  - **`salvage`:** Domain-specialized draft heads themselves yield huge acceptance gains (`+55%` to `+78%` over a single general head) when routed selectively (`1x` active head per step).
  - **`closeness`:** Could only beat single-routed bandits if $M$ draft heads execute in zero-contention parallel hardware with zero shared HBM bandwidth overhead AND regime switches happen every 1–2 steps.

- **`kind`:** `false_step`
  - **`strategy`:** Naive flat lower-triangular causal masking (`M[i,j] = I[j <= i]`) or greedy acceptance without exact $(p - q)_+ / Z$ residual resampling.
  - **`breaks_at`:** Any tree with width $\ge 2$ (first sibling pair violates `IsAncestor` isolation, Theorem 8): flat masking leaks sibling KV states causing `0.3859` max attention error and `0.6052` target-distribution TVD; omitting residual subtraction causes `0.2334` TVD.
  - **`salvage`:** Flattened tree token buffers remain valid for single-pass batched GEMM/attention ONLY when paired with the exact ancestor-only mask $M_{ij} = \mathbb{I}[j \in \text{Anc}(i)]$ and exact residual resampling.
  - **`closeness`:** Flat lower-triangular masking is sound ONLY for width-1 chains ($W=1$, zero siblings); any branching tree strictly requires ancestor masking and exact residual correction.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `EntropyMorph-SpecTree + SpecBandit-Router` with `speculative-kv-compress-coopt` (`BitPlane-DualView KV`) to jointly optimize draft KV compression ratio $r_t$ and tree topology $(N_t, D_t)$ at $L \in [32\text{K}, 128\text{K}]$.
- [ ] Extend `SpecBandit-Router` with per-sequence asynchronous routing inside ragged continuous-batching queues where different sequences in batch $B$ sit in different domains simultaneously.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4.2:** `[Empirical Note — Promising]` `EntropyMorph-SpecTree + SpecBandit-Router` (`causal-speculative-verification-tree/`) replaces stationary single-draft speculative trees with an $O(N \log N)$ exact max-heap topology morpher (`8.882e-16` parity vs $O(N^2 K)$ Sequoia DP) and a zero-overhead Discounted-UCB single-head router, achieving `5.371x–3.864x` exact speedup (`TVD <= 1.844e-16`) across $B \in [1, 32]$ on H100-SXM5 (`+55.5%` to `+78.1%` over Stationary Sequoia; `87.6%–90.7%` of Oracle) with 8 machine-checked pure Lean 4.36.0 core theorems.
- **Section 4.4.2:** `[Empirical Note — Not Promising / Falsified]` Static wide trees ($D=2, N=16$, `-69.2%` on boilerplate), static deep chains ($D=15, N=16$, `1.127x` on creative branching), parallel all-$M$ draft ensembles (`-18.2%` from $M\times$ draft latency), and flat-causal / no-residual tree verification (`0.6052` / `0.2334` TVD corruption) are formally and empirically falsified in `causal-speculative-verification-tree/`.
