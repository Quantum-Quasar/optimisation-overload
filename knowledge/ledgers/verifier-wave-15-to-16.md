# Ledger: Independent Verification Sweep — Waves 15–16 (10 Labs + 10 Lean 4.37.1 Proof Suites)
- **Directory:** `verifier-wave-15-to-16/`
- **Audit Section(s):** Cross-Cutting Independent Verification (Waves 15–16, Wave 17)
- **Verification Contract:** `python3 verifier-wave-15-to-16/verify.py` (`PASS`) | `python3 -m pytest verifier-wave-15-to-16/` (`PASS`) | `$HOME/.elan/bin/lean verifier-wave-15-to-16/proofs.lean` (`PASS`)
- **Last Updated:** Loop 17 / Wave 17 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Independent Verification Sweep (Waves 15–16: 10 Labs + 10 Lean 4.37.1 Suites)** | `[PROMISING]` | **`10/10 PASS` (`100.0%`)** in `<10s`: `10/10` canonical v1 `claim.json`, `10/10` required files & `SCHEMA.md` ledgers, `0` stray ELF binaries, and **`10/10` Lean 4.37.1 PASS (`101` theorems: `46` Wave 15 + `55` Wave 16; `0` `sorry`, `0` `import Mathlib`, `0` custom axioms)** | Yes | Pure CPU VM (`<20s` budget), Lean 4.37.1 (`$HOME/.elan/bin/lean`), comment-stripped hygiene checks |
| **Deterministic Claim & Graveyard Tally (`wave_15_16_audit.json`)** | `[PROMISING]` | **`69` total claims** (`23 PROMISING`, `6 MIXED`, `40 NOT_PROMISING`; Wave 15: `34`, Wave 16: `35`) and **`41` structured graveyard entries** (Wave 15: `20`, Wave 16: `21`); `58.0%` negative/falsification claim coverage | Yes | Canonical v1 `claim.json` + `knowledge/SCHEMA.md` ledgers across all 10 labs |
| **Pure Lean 4.37.1 Meta-Verification Proofs (`verifier-wave-15-to-16/proofs.lean`)** | `[PROMISING]` | **`9/9` pure `Init` theorems** compiled (`exit 0`, `0` `sorry`, `0` `import Mathlib`, `0` custom axioms): completeness/soundness monotonicity, zero-violation compositional soundness, claim partition conservation, collision-free stack depth bound, C21 Byzantine disconnect quorum violation, and Wave 15–16 tally certificate | Yes (machine-checked) | Pure Lean 4.37.1 `Init` core (zero external dependencies) |
| **Guarded Cross-Lab Synergies (C19, C20, C22)** | `[PROMISING]` | **C19** (`HybMicro-FP4` `65.4×` bwd UF cut × `SupportLock-SOAP-T24` `18.54×` Kronecker memory cut), **C20** (`TMEM-Fuse-Mega` `0`-spill `224 KB` TMEM × `TC-RoPE-BlockFMM` $L^*=889$ B200 crossover), **C22** (`ClipIS-AsyncRLVR` $\tau=4\text{--}8$ stability × `Online-ACD-CRC` `6.3×–7.8×` lower peak drift risk) | Yes (contract-grounded) | Requires explicit guardrails (SR + $\varepsilon \ge 10^{-6}$, `<=2` TMEM stages + `64×64`/`128×64` WGMMA tiles, sync $k \le 2$ + feedback delay `<50`) |
| **Collision Guardrail C21: Ungated `ByzGuard-DelayDiLoCo` × `disconnect_prob`** | `[NOT PROMISING]` | At nominal $f/n=0.25$ with `disconnect_prob=0.20`, honest dropouts shrink active quorum $m_{\text{act}}$ so effective $f_{\text{act}}/m_{\text{act}} \ge 0.50$, flipping the round-3 anchor (`byz_rep=1.000` vs `0.000` at `disconnect_prob=0.0`) | Yes | Geo-WAN DiLoCo without active quorum gate $m_{\text{act}} > 2 f_{\max} + \text{margin}$ |
| **Unguarded Cross-Lab Stacking Across C19 / C20 / C22 Boundaries** | `[NOT PROMISING]` | Fails sharply without guardrails: RTNE FP4 `100%` bias below `0.25*scale` & $\varepsilon=0$ Kronecker $\lambda_{\min}=0$ (C19); 3-stage TMEM `336 KB > 256 KB` `28`-reg spill & `16×16` `93.75%` WGMMA waste (C20); feedback `delay >= 50` spikes `Online-ACD-CRC` bursty `PeakR` `0.090 -> 0.250..0.535` (C22) | Yes | Naive co-scheduling omitting numerical, hardware-budget, or latency-coupling constraints |

## Reusable Verified Primitives (For Other Problems)
- **`verifier-wave-15-to-16/audit_w15_16.py`**: Reusable deterministic Wave audit runner featuring comment-aware Lean 4 hygiene scanner (`strip_lean_comments` + `analyze_lean_source` checking `sorry`, `import Mathlib`, and custom `axiom`s), canonical v1 `claim.json` validator, `SCHEMA.md` ledger & graveyard counter, recursive `\x7fELF` scanner, and parallel `ThreadPoolExecutor` Lean compilation (`<5s` for 10 proof suites).
- **`verifier-wave-15-to-16/proofs.lean`**: 9 pure Lean 4.37.1 `Init` meta-theorems (`audit_completeness_append`, `audit_completeness_le_length`, `audit_soundness_monotonicity`, `zero_sorry_compositional_soundness`, `claim_partition_conservation`, `collision_guardrail_necessity`, `collision_free_stack_depth_bound`, `byzantine_disconnect_quorum_violation`, `wave_15_16_audit_tally`).
- **`verifier-wave-15-to-16/wave_15_16_audit.json`**: Machine-readable audit ledger for all 10 Wave 15–16 labs plus structured C19–C22 composition guardrails ready for coordinator merge into `knowledge/COMPOSITION.md`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Composing `ByzGuard-DelayDiLoCo` (nominal $f/n=0.25$) with stochastic WAN worker drops (`disconnect_prob=0.20`) without active-quorum gating (**Collision C21**).
  - **`breaks_at`:** Random honest disconnects push active Byzantine share $f_{\text{act}}/m_{\text{act}} \ge 0.50$ (proven in `byzantine_disconnect_quorum_violation`), inverting the round-$r=3$ reputation anchor (`byz_rep=1.000`).
  - **`salvage`:** `ByzGuard-DelayDiLoCo` remains robust (`loss=0.0451`, `byz_rep=0.000`, `89.1%` WAN hiding) whenever active honest majority holds (`disconnect_prob=0.0`).
  - **`closeness`:** Gate reputation EMA updates strictly on active quorum $m_{\text{act}} > 2 f_{\max} + \text{margin}$.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Over-fusing a 3rd TMEM accumulator stage in `TMEM-Fuse-Mega` or pairing `TMEM-Fuse-Mega` with unaligned `16×16` sparse micro-blocks in `TC-RoPE-BlockFMM` (**Collision C20**).
  - **`breaks_at`:** 3 TMEM stages consume `336 KB > 256 KB` Blackwell TMEM (evicting `80` cells/thread back to RF $\implies$ `228 > 200` cap, `28`-reg RF spill), and `16×16` micro-blocks incur `93.75%` WGMMA tile padding waste inside `64×64` instructions.
  - **`salvage`:** 2-stage TMEM (`224 KB <= 256 KB`, `0` RF spills) composes cleanly with `64×64` / `128×64` WGMMA-aligned `TC-RoPE-BlockFMM` ($L^*=889$ on B200, `100%` tile efficiency).
  - **`closeness`:** Enforce `<= 2` TMEM stages, `64×64`/`128×64` WGMMA alignment, and dense fallback for $L \le 256$ or flat-spectrum $H/\ln L \ge 0.99$.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Coupling `Online-ACD-CRC` directly to delayed async RLVR rollout verification (`delay >= 50` steps) or stale speculative draft weights ($k \ge 8$) in `ClipIS-AsyncRLVR` (**Collision C22**).
  - **`breaks_at`:** At `delay = 50..400`, `Online-ACD-CRC` bursty `PeakR` jumps `2.8×–5.9×` (`0.090 -> 0.250..0.535`, $E[R]=0.0753\text{--}0.1062 > 0.05$); at draft sync $k \ge 8$, acceptance collapses to `0.195` (`0.99×` speedup).
  - **`salvage`:** Both primitives achieve strong standalone and co-deployed wins when feedback latency and draft sync cadence are bounded (`0.898–0.930` Pass@1 at $\tau=4\text{--}8$; `6.3×–7.8×` lower peak drift risk).
  - **`closeness`:** Keep draft sync $k \le 2$, $\varepsilon_{\text{hi}} \in [0.12, 0.25]$, and decouple fast Online-ACD-CRC risk feedback (`delay < 50`) from asynchronous RLVR policy staleness $\tau$.
- **`kind`:** `known_barrier`
  - **`strategy`:** Feeding deterministic RTNE FP4 gradients or unregularized ($\varepsilon=0$) 2:4-masked Kronecker blocks into `SupportLock-SOAP-T24` (**Collision C19**).
  - **`breaks_at`:** Deterministic RTNE incurs `100.0%` gradient bias for $|g| < 0.25\cdot\text{scale}$ (Higham poles at $n=4$ FP4 / $n=8$ FP8-E5M2 per `lean4-ieee754-fp-bounds-dyadic`), while $\varepsilon=0$ on 2:4-zeroed blocks produces $\lambda_{\min}=0$ / $\text{cond}=\infty$ and flip rates $>2.60\%$ blow up loss `131.9×`.
  - **`salvage`:** `HybMicro-FP4` (E5M2 $B=16$ + 2D-WHT + unbiased SR + $\tau_{\text{guard}}=2^{-14}$) and `SupportLock-SOAP-T24` (Block-1024 + DD-T24) compose cleanly with FP32/BF16 Kronecker factors ($\varepsilon \ge 10^{-6}$).
  - **`closeness`:** Enforce unbiased SR in FP4 backward, $\varepsilon \ge 10^{-6}$ damping on Kronecker factors, and DD-T24 support locking.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Coordinator merge of **C19–C22** from `verifier-wave-15-to-16/README.md` and `wave_15_16_audit.json` into `knowledge/COMPOSITION.md` and `knowledge/INDEX.md`.
- [ ] Extend `byzantine-geo-wan-diloco` with an explicit active-quorum EMA freeze gate ($m_{\text{act}} > 2 f_{\max} + \text{margin}$) to close Collision C21 empirically.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Verification (Waves 15–16 / Wave 17):** `[Empirical Note — Promising]` Independent audit (`verifier-wave-15-to-16`) verified **`10/10 PASS` (`100.0%`)** across all Wave 15–16 labs in `<10s` CPU: **`10/10`** strict canonical v1 `claim.json` contracts (**`69` claims**: `23 PROMISING`, `6 MIXED`, `40 NOT_PROMISING`), **`10/10`** valid `SCHEMA.md` ledgers (**`41` graveyard entries**), **`0`** stray ELF binaries, and **`10/10` pure Lean 4.37.1 proof suites (`101` theorems, `0` `sorry`, `0` `import Mathlib`, `0` custom axioms)** plus **`9`** Lean 4.37.1 meta-verification theorems and **Collision Guardrails C19–C22**.
