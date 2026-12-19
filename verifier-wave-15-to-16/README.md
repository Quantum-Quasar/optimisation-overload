# Independent Verification Lab: Waves 15–16 (`verifier-wave-15-to-16`, Wave 17)

## Problem Statement
Independent, deterministic audit of all **10 Wave 15–16 research labs** in `optimisation-overload`, verifying schema compliance, artifact hygiene, Lean 4 formal-proof soundness (comment-stripped), claim/graveyard accounting, and cross-lab composition guardrails (**C19–C22**) within a `<20s` CPU budget.

### Audited Scope (10 Labs)
- **Wave 15 (5 labs):** `hybrid-microscale-fp4-e5m2`, `blackwell-tmem-megakernel-parity`, `subquad-blocksparse-crossover`, `soap-t24-scale-invariance`, `byzantine-geo-wan-diloco`
- **Wave 16 (5 labs):** `cxl-kv-survival-prefetch`, `lean4-ieee754-fp-bounds-dyadic`, `online-crc-agent-drift`, `async-rlvr-importance-clip`, `unified-multimodal-blt-mimi`

---

## Audit Gates & Baselines
Every lab is audited deterministically by `audit_w15_16.py` against five strict gates:
1. **Canonical v1 `claim.json` schema (`contribution.md`):** Requires `schema_version == "1.0"`, matching `lab`, non-empty `audit_section`, `verify_command`, `exactness_contract`, and non-empty `claims` list with unique `id`s and verdicts in `{PROMISING, MIXED, NOT_PROMISING}`.
2. **Required files & `knowledge/SCHEMA.md` ledger:** Verifies `README.md`, `verify.py`, `proofs.lean`, `tests/test_*.py`, and `knowledge/ledgers/<lab>.md` containing `## Pathway Verdict Summary`, `## Reusable Verified Primitives`, and `## Structured Graveyard / Failure Reports`.
3. **Binary hygiene:** Recursive `\x7fELF` header scan verifying **0 stray ELF binaries**.
4. **Pure Lean 4 formal verification (`$HOME/.elan/bin/lean`, v4.37.1):** Compiles every `proofs.lean` (`exit 0`) and verifies on comment-stripped source (`--` and nested `/- ... -/` stripped while preserving string literals) that `sorry == 0`, `import Mathlib == 0`, `custom axiom == 0`, and `theorems > 0`.
5. **Machine-readable summary:** Writes `verifier-wave-15-to-16/wave_15_16_audit.json` with per-lab results, Wave 15 vs. Wave 16 subtotals, grand totals, and C19–C22 guardrails.

---

## Headline Quantitative Audit Results

| Lab | Wave | Schema v1 | Files & Ledger | Stray ELFs | Lean 4.37.1 | Theorems | Claims (`P / M / NP`) | Graveyard | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid-microscale-fp4-e5m2` | 15 | PASS | PASS | 0 | PASS | 9 | 7 (`2 / 1 / 4`) | 4 | **PASS** |
| `blackwell-tmem-megakernel-parity` | 15 | PASS | PASS | 0 | PASS | 7 | 5 (`1 / 0 / 4`) | 4 | **PASS** |
| `subquad-blocksparse-crossover` | 15 | PASS | PASS | 0 | PASS | 9 | 7 (`2 / 0 / 5`) | 4 | **PASS** |
| `soap-t24-scale-invariance` | 15 | PASS | PASS | 0 | PASS | 10 | 7 (`2 / 1 / 4`) | 4 | **PASS** |
| `byzantine-geo-wan-diloco` | 15 | PASS | PASS | 0 | PASS | 11 | 8 (`4 / 0 / 4`) | 4 | **PASS** |
| **Wave 15 Subtotal** | **15** | **5/5** | **5/5** | **0** | **5/5** | **46** | **34 (`11 / 2 / 21`)** | **20** | **5/5 PASS** |
| `cxl-kv-survival-prefetch` | 16 | PASS | PASS | 0 | PASS | 8 | 6 (`1 / 1 / 4`) | 4 | **PASS** |
| `lean4-ieee754-fp-bounds-dyadic` | 16 | PASS | PASS | 0 | PASS | 14 | 7 (`3 / 0 / 4`) | 4 | **PASS** |
| `online-crc-agent-drift` | 16 | PASS | PASS | 0 | PASS | 16 | 9 (`4 / 1 / 4`) | 4 | **PASS** |
| `async-rlvr-importance-clip` | 16 | PASS | PASS | 0 | PASS | 9 | 7 (`2 / 1 / 4`) | 4 | **PASS** |
| `unified-multimodal-blt-mimi` | 16 | PASS | PASS | 0 | PASS | 8 | 6 (`2 / 1 / 3`) | 5 | **PASS** |
| **Wave 16 Subtotal** | **16** | **5/5** | **5/5** | **0** | **5/5** | **55** | **35 (`12 / 4 / 19`)** | **21** | **5/5 PASS** |
| **Waves 15–16 Grand Total** | **15–16** | **10/10** | **10/10** | **0** | **10/10** | **101** | **69 (`23 / 6 / 40`)** | **41** | **10/10 PASS** |

- **Zero Lean 4 hygiene defects:** `0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s across all 10 audited `proofs.lean` files (`101` theorems) plus `9` meta-theorems in `verifier-wave-15-to-16/proofs.lean` (`110` theorems total including this verifier).
- **Falsification rigor:** `40/69` (`58.0%`) of audited Wave 15–16 claims are explicit `NOT_PROMISING` falsifications backed by `41` structured graveyard entries.

---

## Proposed Cross-Lab Composition Synergies & Collision Guardrails (C19–C22)

Extending `knowledge/COMPOSITION.md` (Collisions **C1–C18**; not edited here per scope rules):

| ID | Composed Pair | Verdict | Synergy & Exact Collision Mechanism | Safe Architectural Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **C19** | `HybMicro-FP4` × `SupportLock-SOAP-T24` (`hybrid-microscale-fp4-e5m2` × `soap-t24-scale-invariance`, certified by `lean4-ieee754-fp-bounds-dyadic`) | **SYNERGY + GUARDRAIL** | `HybMicro-FP4` cuts backward gradient underflow **`65.4×`** (`30.40% -> 0.47%`) via FP8-E5M2 $B=16$ + 2D-WHT + unbiased SR, composing cleanly with `SupportLock-SOAP-T24`'s Block-1024 Kronecker preconditioning (`18.54×` memory cut, `445.99×` `eigh` FLOP cut). **Collision:** Deterministic RTNE FP4 flushes `100%` of gradients with $|g| < 0.25\cdot\text{scale}$ (and `lean4-ieee754-fp-bounds-dyadic` proves Higham poles at $n=4$ FP4 / $n=8$ FP8-E5M2), while unregularized $\varepsilon=0$ 2:4-masked Kronecker blocks hit $\lambda_{\min}=0$, $\text{cond}=\infty$, and chattering $>2.60\%$ flips/step explodes loss `131.9×`. | Mandate unbiased SR + subnormal guard $\tau_{\text{guard}}=2^{-14}$ on FP4 gradients, accumulate Kronecker factors in FP32/BF16 with $\varepsilon \ge 10^{-6}$, and enforce `DD-T24` support locking ($\le 2.60\%$ flips/step). |
| **C20** | `TMEM-Fuse-Mega` × `TC-RoPE-BlockFMM` (`blackwell-tmem-megakernel-parity` × `subquad-blocksparse-crossover`) | **SYNERGY + GUARDRAIL** | `TMEM-Fuse-Mega` eliminates Hopper Collision **C1** on Blackwell (`0` RF spills, `224 KB <= 256 KB` TMEM, `312` equiv regs/thread via asymmetric `setmaxnreg` + `AdaSplit-KV`), while `TC-RoPE-BlockFMM` lowers B200 sparse-attention crossover to $L^*=889$ (`4.21×` lower than Wave 12 SA-FMM) at `100%` `64×64`/`128×64` WGMMA tile efficiency. **Collision:** Adding a 3rd TMEM accumulator stage hits `336 KB > 256 KB` (`28`-reg RF spill), unaligned `16×16` micro-blocks waste `93.75%` of WGMMA tiles, and flat-spectrum attention ($H/\ln L \ge 0.99$) or $L \le 256$ inverts below FA3 (`0.852×–0.91×`). | Cap TMEM accumulator pipeline at `<= 2` stages (`<= 224 KB`), align sparse blocks strictly to `64×64` / `128×64` WGMMA tiles, keep `AdaSplit-KV` enabled on tiny grids ($B \cdot H_{\text{kv}} < N_{\text{SM}}$), and bypass sparse pruning when $H/\ln L \ge 0.99$ or $L \le 256$. |
| **C21** | `ByzGuard-DelayDiLoCo` × `disconnect_prob` (`byzantine-geo-wan-diloco`) | **COLLISION (HIGH)** | `ByzGuard-DelayDiLoCo` achieves `0.0451` loss (`byz_rep=0.000`, `89.1%` WAN hiding, `609.3×` vs SyncDDP) at nominal $f/n=0.25, \tau=4$. **Collision:** Under `disconnect_prob=0.20` random worker drops, intermittent honest dropouts shrink active quorum $m_{\text{act}}$ so effective $f_{\text{act}}/m_{\text{act}}$ spikes $\ge 0.50$, flipping the round-$r=3$ anchor (`byz_rep=1.000`, formalized in Lean 4 `byzantine_disconnect_quorum_violation`). | Enforce active quorum gate $m_{\text{act}} > 2 f_{\max} + \text{margin}$ before updating reputation EMAs; freeze EMA updates on under-quorum rounds. |
| **C22** | `ClipIS-AsyncRLVR` × `Online-ACD-CRC` (`async-rlvr-importance-clip` × `online-crc-agent-drift`) | **SYNERGY + GUARDRAIL** | `ClipIS-AsyncRLVR` eliminates $\tau \in \{4,6,8\}$ Pass@1 collapse (`0.898–0.930` Pass@1, `1.64×–2.84×` CoT tail speedup) via dual-clipped IS + ESS staleness gating, while `Online-ACD-CRC` bounds agentic drift risk ($E[R] \le 0.0522$, `6.3×–7.8×` lower peak risk than Periodic-500). **Collision:** Delayed verifier feedback (`delay >= 50` steps) spikes `Online-ACD-CRC` bursty `PeakR` `2.8×–5.9×` (`0.090 -> 0.250..0.535`), while stale draft sync (`k >= 8`) drops acceptance to `0.195` (`0.99×`) and over-clipping ($\varepsilon_{\text{hi}} \le 0.05$) stalls learning (`95.2%–98.1%` clip fraction). | Co-bind `ClipIS-AsyncRLVR` draft sync cadence to $k \le 2$ with $\varepsilon_{\text{hi}} \in [0.12, 0.25]$ and keep `Online-ACD-CRC` verifier feedback latency `< 50` steps (decouple fast risk-control feedback from slow async rollout staleness $\tau$). |

*Additional Wave 16 Cross-Stack Synergy:* `SurvPrefetch-CXL` (`cxl-kv-survival-prefetch`, `-24.3%` to `-35.3%` latency vs LRU, `-100%` zero-reuse NVMe writes) composes orthogonally underneath `UniDyn-TokenFree KKT` (`unified-multimodal-blt-mimi`, `100%` byte/OCR/Turn-2 BG fidelity with `Rev-Delta-Paging`) provided CXL prefetch depth stays dynamically gated (`Gate 2/3`) to avoid static `d=8` CXL 3.1 queue saturation (`134,283 µs` p99, `3.0%` SLO).

---

## Lean 4 Meta-Verification Proofs (`proofs.lean`)
`verifier-wave-15-to-16/proofs.lean` formalizes **9 pure Lean 4.37.1 `Init` theorems** (`0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):
1. `audit_completeness_append` — exact additivity of passed-lab counts across waves.
2. `audit_completeness_le_length` — completeness monotonicity (`passedCount w ≤ w.length`).
3. `audit_soundness_monotonicity` — compositional soundness equivalence (`waveSound (w1 ++ w2) ↔ waveSound w1 ∧ waveSound w2`).
4. `zero_sorry_compositional_soundness` — zero-hygiene-violation (`sorry + Mathlib + axiom + ELF`) invariance under wave composition.
5. `claim_partition_conservation` — exact verdict partition conservation (`total = PROMISING + MIXED + NOT_PROMISING`).
6. `collision_guardrail_necessity` — shared hardware/algorithmic budget overflow necessity (`r1 + r2 > cap`).
7. `collision_free_stack_depth_bound` — collision-free stack composition count bound (`m * rMin ≤ cap → m ≤ cap / rMin`).
8. `byzantine_disconnect_quorum_violation` — formal proof of C21 active-quorum inversion under honest worker disconnects.
9. `wave_15_16_audit_tally` — machine-checked arithmetic certificate (`46+55=101` theorems, `34+35=69=23+6+40` claims, `20+21=41` graveyard entries).

---

## Exact Reproduction Commands
```bash
$HOME/.elan/bin/lean verifier-wave-15-to-16/proofs.lean
python3 verifier-wave-15-to-16/verify.py
python3 -m pytest verifier-wave-15-to-16/
```
