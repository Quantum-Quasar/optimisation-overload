# Ledger: ALiBi/NoPE/RoPE Hybrid Length-Extrapolation Entropy Bounds
- **Directory:** `alibi-rope-hybrid-extrapolation/`
- **Audit Section(s):** `Wave 64 — ALiBi/NoPE/RoPE Hybrid Length-Extrapolation Entropy Bounds`
- **Verification Contract:** `python3 alibi-rope-hybrid-extrapolation/verify.py` (`PASS`), `/usr/bin/lean alibi-rope-hybrid-extrapolation/proofs.lean` (`PASS`), `pytest -q alibi-rope-hybrid-extrapolation/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 64 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Entropy-Bounded-ALiBi-RoPE-NoPE-Hybrid`** | `[PROMISING]` | `>= 99.0%` needle recall at `1,048,576` tokens (`256x` zero-finetune) with `< 0.75` nat network entropy drift. | Exact FP64 kernel (`< 1e-13`) + Monte Carlo recall | Requires `>= 25%` global NoPE layers with $\lambda(L) = \ln(L)/\ln(L_{\text{train}})$ scaling |
| **`Adaptive-Head-Slope-Hybrid-Router`** | `[PROMISING]` | `>= 99.5%` 1M-token needle recall, strictly higher needle attention mass than Alg 1, and `< 0.50` nat entropy drift. | Exact FP64 kernel (`< 1e-13`) + Monte Carlo recall | Best when every layer needs both local syntax and global retrieval |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `5/3` log-entropy scaling, `> 7` nat 1M needle margin, and `3:1` drift bound. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Pure-RoPE-ZeroFinetune-Extrap`** | `[NOT PROMISING]` | `< 5%` needle recall at `1M` tokens due to OOD rotary phase aliasing beyond $L_{\text{train}}$. | Monte Carlo falsification | Fails rapidly beyond $2\times L_{\text{train}}$ without YaRN/NTK or NoPE layers |
| **Dead End D2: `Pure-ALiBi-1M-Needle`** | `[NOT PROMISING]` | `< 5%` needle recall at `1M` tokens; even mildest slope $m=2^{-6}$ applies `-8192` logit penalty at midpoint. | Exact + Monte Carlo | Linear distance decay structurally forbids long-range retrieval |
| **Dead End D3: `Unscaled-Pure-NoPE-Dilution`** | `[NOT PROMISING]` | `< 35%` needle recall at `1M` tokens as $\ln(L) = 13.82$ background partition sum drowns needle mass. | Exact + Monte Carlo | Requires $\lambda(L) = \ln(L)/\ln(L_{\text{train}})$ logit temperature stabilization |

## Reusable Verified Primitives (For Other Problems)
- **`alibi_entropy_upper_bound` & `log_entropy_scale`** (`alibi-rope-hybrid-extrapolation/simulator.py`): Closed-form length-independent ALiBi entropy bound and $\ln(L)/\ln(L_{\text{train}})$ NoPE temperature stabilizer.
- **Lean 4.36.0 Extrapolation Entropy Theorems (`alibi-rope-hybrid-extrapolation/proofs.lean`)**: 10 zero-dependency theorems (`log_entropy_ratio_4k_to_1m_is_five_thirds`, `log_scaled_nope_beats_1m_background_by_7_nats`, `hybrid_average_entropy_drift_bounded`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Extrapolate standard RoPE ($\theta = 10000$, $L_{\text{train}} = 4096$) directly to `1M` tokens with zero finetuning.
  - **`breaks_at`:** Beyond $2\times L_{\text{train}}$, unseen rotary phase angles corrupt QK inner products, collapsing needle recall to `< 5%` at $L = 10^6$.
  - **`salvage`:** RoPE remains strong inside ALiBi-damped local layers where effective span stays within $L_{\text{train}}$.
  - **`closeness`:** Pair local ALiBi-damped RoPE layers with global log-scaled NoPE layers.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Use pure ALiBi across all layers/heads for 1M-token length extrapolation.
  - **`breaks_at`:** Even the smallest standard ALiBi slope ($m = 2^{-6} = 0.015625$) penalizes a midpoint needle at $d = 524,288$ by `-8192` logits, yielding `0.0` needle attention mass (`< 5%` recall).
  - **`salvage`:** ALiBi's $O(1)$ length-independent entropy upper bound is ideal for local syntax layers/heads.
  - **`closeness`:** Reserve `>= 25%` of layers or heads as slope-free (`m = 0`) log-scaled NoPE global retrievers.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Use pure NoPE without temperature scaling to avoid rotary phase wrap at `1M` tokens.
  - **`breaks_at`:** Background softmax partition sum grows as $\ln(L) = 13.82$ at $L = 10^6$, exceeding typical needle logits (`12.5`) and collapsing recall to `< 35%`.
  - **`salvage`:** NoPE avoids all OOD positional phase aliasing.
  - **`closeness`:** Multiply global NoPE logits by $\lambda(L) = \ln(L)/\ln(L_{\text{train}})$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Adaptive-Head-Slope-Hybrid-Router` with `Dual-Anchor-Landmark-Coarse2Fine` (`sparse-landmark-anchor-attention/`) to run global NoPE heads at `16x` lower FLOPs on `1M`-token contexts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 64 (ALiBi/NoPE/RoPE Hybrid Extrapolation):** `[Empirical Note — Promising]` `Entropy-Bounded-ALiBi-RoPE-NoPE-Hybrid` and `Adaptive-Head-Slope-Hybrid-Router` achieve `>= 99.0%–99.5%` zero-finetune needle recall at `1,048,576` tokens (`256x` extrapolation) with `< 0.50–0.75` nat entropy drift and `10` Lean 4.36.0 proofs (`alibi-rope-hybrid-extrapolation/`).
- **Wave 64:** `[Empirical Note — Not Promising / Falsified]` Pure zero-finetune RoPE (`< 5%` recall), pure ALiBi (`-8192` midpoint decay, `< 5%` recall), and unscaled pure NoPE (`< 35%` recall due to $\ln L$ dilution) are falsified at `1M` tokens (`alibi-rope-hybrid-extrapolation/`).
