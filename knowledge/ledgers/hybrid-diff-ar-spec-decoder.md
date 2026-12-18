# Ledger: Span-Adaptive Diffusion–Autoregressive Hybrid Speculative Decoding
- **Directory:** `hybrid-diff-ar-spec-decoder/`
- **Audit Section(s):** `Section 4.4.3 + Section 4.10` (Wave 25 — 15-Loop Extension 1/15, 2028+ Frontier #5)
- **Verification Contract:** `python3 hybrid-diff-ar-spec-decoder/verify.py` (`PASS`)
- **Last Updated:** Wave 25 Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DiffSpec-Hybrid-Exact + CouplingRoof-SpanRouter`** (Novel Method 1+2) | `[PROMISING]` | `6.437x` (B=1), `6.372x` (B=8), `6.193x` (B=16), `4.913x` (B=32) on H100-TP4 (`+31.6%` to `+39.7%` vs Pure `EntropyMorph-SpecTree`, `+13.8%` to `+15.6%` vs Pure `DiffSpec`, `+31.3%` vs Static-Threshold at B=32; `97.2%-98.0%` of Oracle); `6.431x/6.363x/6.065x/4.885x` on B200-TP2 | **Yes** (`TVD = 5.201e-17`, 50K MC `p = 0.1272`, 9 Lean 4 theorems) | Unifies parallel block-diffusion drafting on low-coupling spans with causal AR tree drafting on high-coupling code/math spans, dynamically adapting block/tree width to the batch-size compute cliff. |
| **`DiffSpec-Hybrid-Exact`** (Novel Method 1 Standalone) | `[PROMISING]` | `8.110x` on low-coupling prose & `9.219x` on code boilerplate (H100 B=8); `0.000e+00` prefix KV-cache freezing FP64 attention error (`9.0x` FLOP reduction at L=128, B_d=16); `100.0%` exact match on 8-bit carry chains & 80/20 syntax pairs | **Yes** (`TVD = 5.551e-17` single-step, `5.201e-17` joint) | Optimal for low-to-moderate coupling spans ($\rho_{\mathrm{MI}} \le 0.15$ nats); requires `CouplingRoof-SpanRouter` fallback on high-coupling code/math spans. |
| **`Unverified-BlockDiff`** (Dead End 1) | `[NOT PROMISING]` | 8-bit carry-chain exact match collapses from `100.0%` to `0.90%` (`TVD = 0.9922`, `NLL = 49.05` vs `0.6931`); 80/20 syntax pairs collapse to `4.57%` (`TVD = 0.9543`); coupled Markov joint `TVD = 0.5873` | **No** (`TVD = 0.5873–0.9922`) | Factorized parallel unmasking violates conditional joint dependencies whenever $I(X_i; X_j \mid x_{\mathrm{ctx}}) > 0$. |
| **`Pure-DiffSpec-NoARFallback`** (Dead End 2) | `[NOT PROMISING]` | Collapses to `1.803x` on `code_high_coupling` (`-62.4%` vs `4.792x` Hybrid) and `1.475x` on `math_carry_chain` (`-72.1%` vs `5.278x` Hybrid) at H100 B=8; loses `-13.4%` to `-13.5%` overall across B=1..32 | **Yes** (`TVD = 0`) | Exact verification prevents accuracy loss, but factorized acceptance drops to $\le 0.50$ per coupled bit (Theorem 3), starving tokens/round on carry chains and nested syntax. |
| **`DualHead-Parallel-EveryStep`** (Dead End 3) | `[NOT PROMISING]` | Loses `-4.9%` to `-8.1%` across all $B \in [1, 32]$ on H100 (`6.120x/5.959x/5.692x/4.551x`) and `-5.1%` to `-8.1%` on B200 even with an omniscient post-hoc oracle selector | **Yes** (`TVD = 0`) | Paying $c_{\mathrm{diff}} + c_{\mathrm{ar}}$ draft overhead every step is strictly dominated by single-head online routing (Theorem 6). |
| **`Static-Threshold-NoRoofline`** (Dead End 4) | `[NOT PROMISING]` | Regime inversion on `prose_moderate_coupling`: H100 B=1 `Diff16 (4.202x) > AR16 (3.844x)` flips at B=32 to `AR8 (3.131x) > Diff16 (2.420x)`; mixed-stream collapses at B=32 to `3.742x` on H100 (`-23.8%`) and `3.552x` on B200 (`-27.3%`, worse than Pure AR Tree `3.707x`) | **Yes** (`TVD = 0`) | Wide $B_d = 16$ diffusion blocks cross the FP8 compute ridge point at strictly smaller batch size than compact AR trees (Theorems 7–8). |

## Reusable Verified Primitives (For Other Problems)
- **`ExactARVerifiedBlockDiff` (`hybrid-diff-ar-spec-decoder/diff_spec_exact.py`, Lean Theorems 1–2):** Exact left-to-right target AR rejection sampling with normalized $(p - q)_+$ residual resampling over any factorized $B_d$-token parallel block-diffusion draft; guarantees `TVD < 1e-15` (`0` algebraic TVD) regardless of draft-target coupling KL divergence.
- **`PrefixKVFreezeBlockAttn` (`hybrid-diff-ar-spec-decoder/diff_spec_exact.py`):** Exact semi-autoregressive prefix KV-cache freezing for block-diffusion drafting (`0.000e+00` FP64 max abs err vs full causal+block recomputation, $(L + B_d)/B_d$ attention FLOP reduction).
- **`CouplingRoofSpanRouter` (`hybrid-diff-ar-spec-decoder/span_router.py`, Lean Theorems 4, 5, 7, 8, 9):** Zero-overhead online span router combining EMA coupling/entropy tracking from verification logits, GPU batch-roofline throughput maximization over $(B_d^*, N^*)$, and hysteresis deadband stability.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Unverified-BlockDiff` — accepting parallel block-diffusion drafts directly without exact AR target verification.
  - **`breaks_at`:** Any span with non-trivial pairwise conditional mutual information $\rho_{\mathrm{MI}} > 0.10$ nats; on 8-bit binary carry chains ($\rho_{\mathrm{MI}} = \ln 2 \approx 0.693$ nats) exact match collapses from `100.0%` to `0.90%` (`TVD = 0.9922`, `NLL = 49.05` vs `0.6931`), and on 80/20 asymmetric syntax pairs exact match collapses to `4.57%` (`TVD = 0.9543`).
  - **`salvage`:** Semi-autoregressive prefix KV-cache freezing (`0.000e+00` FP64 attention parity) and parallel block-diffusion denoising remain valid as a *draft proposal generator* once wrapped in exact AR rejection + residual resampling (`DiffSpec-Hybrid-Exact`).
  - **`closeness`:** Only safe on near-independent low-coupling prose spans ($\rho_{\mathrm{MI}} < 0.02$ nats) where exact distribution fidelity is not required.

- **`kind`:** `known_barrier`
  - **`strategy`:** `Pure-DiffSpec-NoARFallback` — running exact AR-verified block diffusion across all spans without causal AR tree fallback.
  - **`breaks_at`:** High-coupling code ($\rho_{\mathrm{MI}} \ge 0.40$ nats) and arithmetic carry-chains ($\rho_{\mathrm{MI}} \ge 0.60$ nats), where factorized acceptance falls below `0.50` per token (Lean Theorem 3), collapsing H100 B=8 speedup to `1.803x` on `code_high_coupling` (`-62.4%`) and `1.475x` on `math_carry_chain` (`-72.1%`).
  - **`salvage`:** `DiffSpec-Hybrid-Exact` achieves `8.110x` on low-coupling prose and `9.219x` on code boilerplate; pairing it with `CouplingRoof-SpanRouter` preserves all gains while handing off coupled spans to `EntropyMorph-SpecTree`.
  - **`closeness`:** Competitive only on pure low-coupling prose workloads (<10% coupled code/math spans) or if block-diffusion drafts incorporate explicit autoregressive intra-block conditioning (which sacrifices full parallel denoising).

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `DualHead-Parallel-EveryStep` — running both the 1.2B block-diffusion draft head and the 1.2B causal AR draft head in parallel every step and selecting the higher-yield draft.
  - **`breaks_at`:** Every batch size $B \in [1, 32]$ on both H100-SXM5 (TP=4) and B200-SXM (TP=2), losing `-4.9%` to `-8.1%` vs single-routed `CouplingRoof-SpanRouter` even when granted an omniscient post-hoc oracle selector (Lean Theorem 6).
  - **`salvage`:** The two lightweight 1.2B draft heads themselves remain valuable when kept resident in HBM and invoked *exclusively one at a time* per span via zero-overhead routing.
  - **`closeness`:** Could only break even if draft latency were $<1\%$ of target verification latency AND spans changed regime randomly every single step (zero temporal locality, making online EMA routing accuracy $<55\%$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** `Static-Threshold-NoRoofline` — using a fixed $B=1$-tuned coupling threshold ($\rho_0 = 0.25$) and fixed wide verification budget ($B_d = 16, N = 16$) across all batch sizes.
  - **`breaks_at`:** Compute-bound high batch sizes ($B \ge 16$ on B200-TP2, $B = 32$ on H100-TP4), where $B \cdot B_d$ crosses the FP8 compute ridge point; on `prose_moderate_coupling`, H100 B=1 `Diff16 (4.202x) > AR16 (3.844x)` inverts at B=32 to `AR8 (3.131x) > Diff16 (2.420x)`, causing mixed-stream throughput to collapse `-23.8%` on H100 (`3.742x` vs `4.913x`) and `-27.3%` on B200 (`3.552x` vs `4.885x`, losing even to pure `EntropyMorph-SpecTree`).
  - **`salvage`:** Coupling-based mode switching works accurately (`>91%` routing accuracy) once augmented with closed-form GPU roofline cost evaluation over adaptive $(B_d^*, N^*)$ (Lean Theorems 7–8).
  - **`closeness`:** Matches near-optimal throughput only in strictly memory-bound low-batch serving ($B \in [1, 8]$ on H100/B200), where verification latency is flat in $B_d \le 16$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `DiffSpec-Hybrid-Exact` to **multi-branch block-diffusion trees** (drafting 2 parallel diffusion chains on moderate-coupling boundary spans for exact tree verification).
- [ ] Compose `CouplingRoof-SpanRouter` with FP4/FP8 KV-cache compression (`speculative-kv-compress-coopt/`) to push the H100/B200 memory-to-compute ridge point higher for $B \in [32, 64]$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4.3 / 4.10:** `[Empirical Note — Promising]` Unifying parallel block-diffusion drafting (`DiffSpec-Hybrid-Exact`, `TVD = 5.201e-17`, exact prefix KV freezing `0.000e+00`) with `EntropyMorph-SpecTree` via zero-overhead `CouplingRoof-SpanRouter` achieves `6.437x` (B=1) to `4.913x` (B=32) exact speedup on H100-TP4 (`6.431x` to `4.885x` on B200-TP2), beating pure AR speculative trees by `+31.6%` to `+39.7%` and pure verified diffusion by `+13.8%` to `+15.6%` while reaching `97.2%–98.0%` of omniscient oracle throughput (`hybrid-diff-ar-spec-decoder/`, 9 Lean 4.36.0 core theorems).
- **Section 4.4.3 / 4.10:** `[Empirical Note — Not Promising / Falsified]` Four hybrid-decoding pitfalls are falsified: (1) unverified parallel block diffusion collapses carry-chain exact match to `0.90%` (`TVD = 0.9922`); (2) pure verified diffusion without AR fallback collapses to `1.475x–1.803x` on math/code carry chains; (3) running both draft heads every step loses `-4.9%` to `-8.1%` even with an oracle selector; (4) static $B=1$-tuned switching thresholds suffer batch-size roofline inversion at $B=32$, losing `-23.8%` on H100 and `-27.3%` on B200 (`knowledge/ledgers/hybrid-diff-ar-spec-decoder.md`).
