# Ledger: Independent Cross-Problem Verification & Composition Audit
- **Directory:** `cross-problem-verifier/`
- **Audit Section(s):** Cross-Cutting (Sections 4, 5, 6, 8)
- **Verification Contract:** `python3 cross-problem-verifier/run_verification.py && python3 cross-problem-verifier/composition_audit.py` (`PASS`)
- **Last Updated:** Wave 4 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **1. Independent Verification Runner (`run_verification.py`)** | `[PROMISING]` | **13/13** completed labs pass their parity/unit verification suites (at 120s/cmd timeout; **12/13** within 90s/cmd because `hybrid-wand-bounds/test_exactness.py` runs 30,240+ Python checks in `79–95s` on 2-vCPU KVM). | Yes (direct execution of each lab's test suite) | Exposed 13/13 missing `claim.json` contracts and 3/13 missing Wave-1 ledgers prior to backfill; flags CPU-only Triton (`fused-topp-xgrammar`) and pre-P&R RTL (`gemmini-subarray-dequant`) caveats transparently. |
| **2. Wave-1 Ledger & `claim.json` Backfill** | `[PROMISING]` | Backfilled **3/3** missing Wave-1 ledgers (`engram-cpu-benchmark`, `fused-topp-xgrammar`, `gemmini-subarray-dequant`) and **13/13** missing `claim.json` contracts with zero overwrites. | Yes (grounded strictly in each lab's files & outputs) | Brings all 13 Waves 1–3 labs into full `knowledge/SCHEMA.md` compliance. |
| **3. Quantitative Composition & Interference Audit (`composition_audit.py`, `knowledge/COMPOSITION.md`)** | `[PROMISING]` | Audited **3** multiplicative/synergistic stacks (Decode `2.49×` lat × `5.71×` cap; Pre-Training `2.79×–3.02×` BF16 / `5.59×–7.55×` FP4 at `9.06 B/param`; Agentic/RLVR `2.79×–3.74×` RLVR + `1.48×` p99) and **5** high/medium destructive collisions (`C1–C5`). | Analytical + verified `claim.json` invariants | Prevents double-counting overlapping tail speedups (StreamRL × EAGLE-3) and surfaces non-obvious cross-lab regressions (e.g., `KIVI+Quest` pushing compaction $R^* \ge 29.6$ turns). |

## Reusable Verified Primitives (For Other Problems)
- **Automated `claim.json` Schema & Verification Harness (`cross-problem-verifier/run_verification.py`)**: Discovers and executes per-lab verification contracts via `shlex.split` + isolated `PYTHONPATH`, validates required contract keys, parses pytest/`[PASS]`/TVD/mismatch metrics, and outputs machine-readable `verification_report.json`.
- **Quantitative Cross-Lab Composition Auditor (`cross-problem-verifier/composition_audit.py`)**: Reads verified `claim.json` contracts programmatically and asserts hardware/algorithmic composition invariants (register ceiling $R^*$, compaction horizon $R^*$ scaling under KV quantization, memory-per-parameter budgets, and systolic $T^*$ crossovers).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `gap`
  - **`strategy`:** Launching Waves 1–3 research labs without enforcing automated `claim.json` emission in each lab's completion gate.
  - **`breaks_at`:** **13/13** completed labs lacked `claim.json` and **3/13** Wave-1 labs lacked structured ledgers prior to Wave 4 verification, forcing heuristic test discovery and manual backfill.
  - **`salvage`:** All 13 underlying test suites were intact and passed once invoked with proper `cwd` and `PYTHONPATH`.
  - **`closeness`:** Resolved for Waves 1–3 via backfill; Wave 4+ coordinator gates should assert `claim.json` existence automatically.
- **`kind`:** `other`
  - **`strategy`:** Running `bash -lc` / `bash -c` or bare `pytest` without `PYTHONPATH` in automated verification harnesses on KVM sandboxes.
  - **`breaks_at`:** Login/shell rc files reset `cwd` to `/working_dir`, and bare `pytest` omits the lab root from `sys.path` (causing collection `ModuleNotFoundError` in `kv-eviction-quant-lab` and `video-sparse-attn-lab`).
  - **`salvage`:** Executing `shlex.split(cmd)` directly with `cwd=lab_dir` and `PYTHONPATH=lab_dir` eliminates shell side-effects cleanly.
  - **`closeness`:** Permanently fixed in `cross-problem-verifier/run_verification.py`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Naive uncoordinated stacking of individually winning optimizations across labs (e.g., Monolithic MPK + Fused Sampling on H100; Eager Full-Prefix Compaction + KIVI+Quest; Original DualPipe + SOAP-2S; K-Split OS + EAGLE-3).
  - **`breaks_at`:** Exceeds H100 `168`/`184` register cliff (`~208+` regs), drives compaction $R^* \ge 29.6$ turns, balloons training state to `43.28 B/param`, or crosses systolic $T^*=2$ (`1.82×–8.86×` loss).
  - **`salvage`:** Every individual primitive remains a verified win when composed along the guardrails in `knowledge/COMPOSITION.md`.
  - **`closeness`:** Resolved by hardware-aware isolation (4-way H100 sub-megakernel, tail-only pruning `A2`, `DualPipeV` + Int8 Muon, Adaptive WS Sub-Arrays).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `run_verification.py` and `composition_audit.py` to include the 4 Wave-4 labs once completed (`diloco-demo-comms`, `dvfs-energy-pareto`, `rabitq-seismic-retrieval`, `vlm-token-pruning-lab`).
- [ ] Add a `--fast` verification mode to `hybrid-wand-bounds/test_exactness.py` (or compile C++ exactness test into its default gate) so full 13-lab verification completes in `<120s` total under 2-vCPU KVM load.
- [ ] Validate `fused-topp-xgrammar` Triton kernels on physical H100/RTX 4090 hardware and `gemmini-subarray-dequant` RTL in Chipyard/OpenROAD.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Verification & Composition Note:** `[Empirical Note — Promising]` Independent verification (`cross-problem-verifier/run_verification.py`) confirms **13/13** completed labs pass their exactness/parity suites (with all 13 `claim.json` contracts and 3 missing Wave-1 ledgers backfilled). Quantitative composition analysis (`knowledge/COMPOSITION.md`) demonstrates multiplicative gains across Decode (`2.49×` latency × `5.71×` concurrency), Pre-Training (`2.79×–3.02×` BF16 / `5.59×–7.55×` FP4 at `-43.4%` state memory), and Agentic/RLVR (`2.79×–3.74×` RLVR + `1.48×` p99), while identifying 5 concrete destructive collisions (`C1–C5`) that must be gated by hardware/regime guardrails.
