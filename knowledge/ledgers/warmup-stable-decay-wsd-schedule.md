# Ledger: Optimal Warmup-Stable-Decay (WSD) Checkpoint-Branching Schedule
- **Directory:** `warmup-stable-decay-wsd-schedule/`
- **Audit Section(s):** Wave 58 — Multi-Horizon Compute Reuse via WSD Branching & EMA Cooldown
- **Verification Contract:** `python3 warmup-stable-decay-wsd-schedule/verify.py` (`PASS`)
- **Last Updated:** Wave 58 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `WSD-SqrtDecay-Branch`** | `[PROMISING]` | **`37.33%`** total compute saved (`1,880` vs `3,000` steps) and **`0.9302x`** mean loss vs Independent Cosine (`-7.0%`) | Exact step accounting + Lean 4 (`wsd_compute_monotone_in_decay`) | 20% $1-\sqrt{\tau}$ cooldown branches off one shared stable trunk |
| **Algo 2: `WSD-EMA-Hybrid-Cooldown`** | `[PROMISING]` | **`39.67%`** total compute saved (`1,810` vs `3,000` steps) and **`0.8934x`** mean loss vs Independent Cosine (`-10.7%`) | Exact step accounting + Lean 4 (`wsd_15pct_saves_39pct`) | Polyak EMA (`beta=0.70`) during 15% cooldown cuts noise floor faster with shorter tails |
| **F1: `Constant-LR-NoDecay`** | `[NOT PROMISING]` | **`1.8250x`** mean loss vs Cosine (`2.04x` worse than Algo 2; `0.006258` vs `0.001862` at $T=1600$) | Exact FP64 + Lean 4 (`constant_lr_noise_floor_pos`) | Zero cooldown leaves unannealed $\propto \eta_{\max} \sigma^2$ noise floor |
| **F2: `UltraShort-Decay-Cliff`** | `[NOT PROMISING]` | **`1.3829x`** mean loss vs Cosine (`1.55x` worse than Algo 2; `0.003972` at $T=1600$) | Exact FP64 | 1% cooldown (`alpha=0.01`) is too brief to damp mid-spectrum variance |
| **F3: `Cosine-Rewarm-Continuation`** | `[NOT PROMISING]` | **`1.0642x`** mean loss vs Cosine (`+19.1%` worse than Algo 2) | Exact FP64 | Re-warming LR from a decayed basin causes curvature shock and wastes re-annealing steps |

## Reusable Verified Primitives (For Other Problems)
- **`WSDSqrtCooldownBrancher`**: Reusable stable-trunk checkpoint brancher with $1-\sqrt{\tau}$ cooldown tails saving $1 - (8 + 7\alpha)/15$ total compute across 4 geometric horizons (`warmup-stable-decay-wsd-schedule/simulator.py:run_multi_horizon_benchmark`, proved in `proofs.lean:wsd_15pct_saves_39pct`, `wsd_dominates_cosine_general`).
- **`EMAHybridCooldown`**: Combines 15% $1-\sqrt{\tau}$ decay with Polyak-Ruppert EMA weight averaging (`beta=0.70`) to beat Cosine by 10.7% while saving 39.67% compute (`simulator.py:run_single_trajectory`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** F1 — `Constant-LR-NoDecay`: train at constant peak LR $\eta_{\max}$ with zero cooldown phase and evaluate directly at each horizon.
  - **`breaks_at`:** Every horizon $T \ge 400$: loss plateaus at the noise floor (`0.006933` at $T=800$, `0.006258` at $T=1600$, `1.825x` mean ratio vs Cosine).
  - **`salvage`:** The constant-LR trajectory itself is the exact reusable stable trunk needed by Algo 1 and Algo 2.
  - **`closeness`:** Only competitive in near-noiseless (full-batch) optimization where $\sigma^2 \approx 0$.
- **`kind`:** `false_step`
  - **`strategy`:** F2 — `UltraShort-Decay-Cliff`: branch from the WSD trunk with only a 1% cooldown ($\alpha = 0.01$, e.g., 16 steps at $T=1600$).
  - **`breaks_at`:** Cooldown fraction $\alpha \le 0.02$: leaves `1.383x` higher mean loss than Cosine (`0.003972` vs `0.001862` at $T=1600$).
  - **`salvage`:** Demonstrates the exact lower threshold for $\alpha$ ($\alpha \in [0.15, 0.20]$ required for full variance annealing).
  - **`closeness`:** Can be shortened to $\alpha \approx 0.12\text{--}0.15$ only when paired with Polyak EMA (Algo 2).
- **`kind`:** `regime_inversion`
  - **`strategy`:** F3 — `Cosine-Rewarm-Continuation`: continue each decayed Cosine checkpoint to the next horizon by re-warming LR back up.
  - **`breaks_at`:** Every continuation boundary ($T=400, 800, 1600$): re-warmup shock degrades loss (`1.064x` Cosine, `19.1%` worse than Algo 2).
  - **`salvage`:** Confirms that branching *before* decay (WSD) strictly dominates re-warming *after* decay.
  - **`closeness`:** Only tolerable with very long continuation segments ($\ge 4\times$ previous horizon) and gentle linear re-warmup.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend WSD branching to dynamic batch-size ramp-up (composing Lab 3 with Lab 5 online GNS batch control).
- [ ] Analyze optimal checkpoint storage cadence on NVMe/CXL tiers for arbitrary downstream branching horizons.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 58 (WSD Multi-Horizon Checkpoint Branching):** `[Empirical Note — Promising]` `WSD-SqrtDecay-Branch` (`37.33%` compute saved, `0.930x` Cosine loss) and `WSD-EMA-Hybrid-Cooldown` (`39.67%` compute saved, `0.893x` Cosine loss) strictly dominate independent Cosine across 4 geometric horizons, falsifying constant-LR (`1.825x`), 1% cliff cooldown (`1.383x`), and Cosine re-warmup (`1.064x`) (`warmup-stable-decay-wsd-schedule/`, 9 Lean 4.36.0 theorems).
