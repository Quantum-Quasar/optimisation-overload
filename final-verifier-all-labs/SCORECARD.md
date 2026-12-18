# Master Verification Scorecard — All 58 Committed Labs (Waves 1–13)

- **Audit Date:** 2026-12-18
- **Verifier:** `final-verifier-all-labs` (Wave 14 / Loop 10/10 — Final Master Verification Sweep)
- **Toolchain:** Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release) | Python 3.11.2 | pytest 9.2.0
- **Sweep Runtime:** `202.25s` (per-lab timeout: `45s`, workers: `1`)

## Headline Repository Metrics

| Metric | Result |
| :--- | :--- |
| **Total Committed Labs Audited** | **58 / 58** (100% enumerated from `knowledge/INDEX.md`) |
| **Overall Audit Status** | **55 / 58 PASS (94.8%)** — **45 / 45 (100.0%) PASS across Waves 4–13** |
| **Valid `claim.json`** | **58 / 58** (20 canonical v1, 38 legacy dialect; **922** total claims, **169** `NOT_PROMISING` entries) |
| **Valid `knowledge/ledgers/<slug>.md`** | **58 / 58** (48 `SCHEMA.md` v2 + 10 pre-SCHEMA v1; **250** total graveyard/dead-end entries: 208 `kind` + 42 legacy; **229** `[NOT PROMISING]` tags) |
| **Documentation Coverage** | `README.md`: **58/58** | `PROOFS.md`: **24/58** | `verify.py`: **44/58** |
| **Lean 4.36.0 Machine-Checked Proofs** | **20 / 20 PASS (100%)** — **199 declared theorems** (+0 lemmas), **0 active `sorry`**, **0 custom `axiom`** |
| **Pytest Test Suites** | **46 / 47 PASS** (0 failed, 1 timed out, 11 earlier labs without pytest files) — **541 passed, 0 failed, 0 errors** |
| **Stray Compiled ELF Binaries (`\x7fELF`)** | **7** total (7 pre-existing in 3 Wave 1–3 C++ labs; **0 across all 45 Wave 4–13 labs**) |

## Wave-by-Wave Rollup

| Wave Cohort | Labs | Overall PASS | Lean 4 Files (PASS) | Lean 4 Theorems | Pytest Suites PASS | Pytest Tests Passed | Graveyard Entries | Stray ELFs |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Waves 1-4 | 14 | 11/14 | 0/0 | 0 | 10/11 | 164 | 56 | 7 |
| Wave 5 | 4 | 4/4 | 0/0 | 0 | 2/2 | 23 | 17 | 0 |
| Wave 6 | 5 | 5/5 | 0/0 | 0 | 3/3 | 29 | 22 | 0 |
| Wave 7 | 5 | 5/5 | 0/0 | 0 | 4/4 | 28 | 21 | 0 |
| Wave 8 | 5 | 5/5 | 0/0 | 0 | 3/3 | 29 | 19 | 0 |
| Wave 9 | 5 | 5/5 | 0/0 | 0 | 4/4 | 35 | 17 | 0 |
| Wave 10 | 5 | 5/5 | 5/5 | 43 | 5/5 | 105 | 36 | 0 |
| Wave 11 | 5 | 5/5 | 5/5 | 51 | 5/5 | 42 | 20 | 0 |
| Wave 12 | 5 | 5/5 | 5/5 | 51 | 5/5 | 41 | 23 | 0 |
| Wave 13 | 5 | 5/5 | 5/5 | 54 | 5/5 | 45 | 19 | 0 |

## All 20 Lean 4.36.0 Proof Suites (Waves 10–13)

| # | Wave | Lab | Exit Code | Theorems | Lemmas | `sorry` | Custom `axiom` | Runtime (s) |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | Wave 10 | `diloco-demo-comms` | `0` | 11 | 0 | 0 | 0 | 0.35 |
| 2 | Wave 10 | `dvfs-energy-pareto` | `0` | 6 | 0 | 0 | 0 | 0.28 |
| 3 | Wave 10 | `rabitq-seismic-retrieval` | `0` | 9 | 0 | 0 | 0 | 0.55 |
| 4 | Wave 10 | `vlm-token-pruning-lab` | `0` | 9 | 0 | 0 | 0 | 0.53 |
| 5 | Wave 10 | `mla-nsa-attention-lab` | `0` | 8 | 0 | 0 | 0 | 0.84 |
| 6 | Wave 11 | `cuda-persistent-warp-spec` | `0` | 7 | 0 | 0 | 0 | 0.74 |
| 7 | Wave 11 | `kv-tiering-cxl-nvme` | `0` | 8 | 0 | 0 | 0 | 0.50 |
| 8 | Wave 11 | `zero-fsdp-comm-overlap` | `0` | 9 | 0 | 0 | 0 | 0.84 |
| 9 | Wave 11 | `lora-multi-tenant-serving` | `0` | 17 | 0 | 0 | 0 | 0.66 |
| 10 | Wave 11 | `quantized-comm-collectives` | `0` | 10 | 0 | 0 | 0 | 0.72 |
| 11 | Wave 12 | `fast-matmul-practical-crossover` | `0` | 8 | 0 | 0 | 0 | 0.93 |
| 12 | Wave 12 | `subquadratic-kernel-attn` | `0` | 7 | 0 | 0 | 0 | 0.60 |
| 13 | Wave 12 | `optimal-transport-routing` | `0` | 14 | 0 | 0 | 0 | 0.80 |
| 14 | Wave 12 | `second-order-kfac-shampoo` | `0` | 9 | 0 | 0 | 0 | 0.54 |
| 15 | Wave 12 | `sparse-training-rigl-24` | `0` | 13 | 0 | 0 | 0 | 1.79 |
| 16 | Wave 13 | `e2e-inference-stack-sim` | `0` | 8 | 0 | 0 | 0 | 0.42 |
| 17 | Wave 13 | `e2e-training-stack-sim` | `0` | 10 | 0 | 0 | 0 | 0.49 |
| 18 | Wave 13 | `e2e-agentic-rag-stack-sim` | `0` | 18 | 0 | 0 | 0 | 0.66 |
| 19 | Wave 13 | `e2e-rlvr-posttrain-sim` | `0` | 10 | 0 | 0 | 0 | 0.50 |
| 20 | Wave 13 | `verifier-wave-9-to-12` | `0` | 8 | 0 | 0 | 0 | 0.37 |

## Full 58-Lab Master Scorecard

| # | Wave | Lab | Status | `claim.json` (Total / NP) | Ledger (Grave) | Docs (R/P/L) | Lean 4 | Pytest | Runtime (s) | ELF |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | Waves 1-4 | `engram-cpu-benchmark` | **FAIL** | leg (5/0) | v2 (4) | Y/N/N | — | NO_PYTEST | 0.00 | 4 |
| 2 | Waves 1-4 | `fused-topp-xgrammar` | **PASS** | leg (6/0) | v2 (3) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 3 | Waves 1-4 | `gemmini-subarray-dequant` | **PASS** | leg (7/0) | v2 (4) | Y/N/N | — | PASS (7p) | 2.20 | 0 |
| 4 | Waves 1-4 | `hybrid-wand-bounds` | **FAIL** | leg (5/0) | v1 (4) | Y/Y/N | — | TIMEOUT (45s) | 45.05 | 1 |
| 5 | Waves 1-4 | `mxfp4-hadamard-training` | **PASS** | leg (4/0) | v1 (6) | Y/N/N | — | PASS (6p) | 1.24 | 0 |
| 6 | Waves 1-4 | `muon-vs-adamw-opt` | **PASS** | leg (7/0) | v1 (5) | Y/N/N | — | PASS (7p) | 0.90 | 0 |
| 7 | Waves 1-4 | `kv-eviction-quant-lab` | **PASS** | leg (7/0) | v1 (4) | Y/N/N | — | PASS (6p) | 1.81 | 0 |
| 8 | Waves 1-4 | `trellis-rate-distortion` | **FAIL** | leg (5/0) | v1 (4) | Y/N/N | — | PASS (18p) | 1.25 | 2 |
| 9 | Waves 1-4 | `mpk-megakernel-sched` | **PASS** | leg (7/0) | v1 (3) | Y/N/N | — | PASS (6p) | 2.41 | 0 |
| 10 | Waves 1-4 | `agentic-cache-speculation` | **PASS** | leg (6/0) | v1 (4) | Y/N/N | — | PASS (22p) | 0.89 | 0 |
| 11 | Waves 1-4 | `dualpipe-zbv-scheduler` | **PASS** | leg (7/0) | v1 (4) | Y/N/N | — | PASS (78p) | 7.55 | 0 |
| 12 | Waves 1-4 | `video-sparse-attn-lab` | **PASS** | leg (6/0) | v1 (4) | Y/N/N | — | PASS (8p) | 2.50 | 0 |
| 13 | Waves 1-4 | `rlvr-rollout-scheduling` | **PASS** | leg (5/0) | v1 (4) | Y/N/N | — | PASS (6p) | 2.64 | 0 |
| 14 | Wave 10 | `diloco-demo-comms` | **PASS** | v1 (15/8) | v2 (8) | Y/Y/Y | PASS (11t) | PASS (17p) | 1.70 | 0 |
| 15 | Wave 10 | `dvfs-energy-pareto` | **PASS** | v1 (9/4) | v2 (6) | Y/Y/Y | PASS (6t) | PASS (37p) | 7.00 | 0 |
| 16 | Wave 10 | `rabitq-seismic-retrieval` | **PASS** | v1 (9/3) | v2 (7) | Y/Y/Y | PASS (9t) | PASS (9p) | 18.43 | 0 |
| 17 | Wave 10 | `vlm-token-pruning-lab` | **PASS** | v1 (8/4) | v2 (9) | Y/Y/Y | PASS (9t) | PASS (28p) | 11.74 | 0 |
| 18 | Waves 1-4 | `cross-problem-verifier` | **PASS** | leg (10/0) | v2 (3) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 19 | Wave 10 | `mla-nsa-attention-lab` | **PASS** | v1 (12/6) | v2 (6) | Y/Y/Y | PASS (8t) | PASS (14p) | 5.93 | 0 |
| 20 | Wave 5 | `disaggregated-pd-routing` | **PASS** | leg (19/0) | v2 (4) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 21 | Wave 5 | `ssm-hybrid-state-routing` | **PASS** | leg (32/0) | v2 (4) | Y/Y/N | — | PASS (6p) | 4.91 | 0 |
| 22 | Wave 5 | `moe-ep-alltoall-overlap` | **PASS** | leg (9/5) | v2 (5) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 23 | Wave 5 | `speculative-tree-medusa-eagle` | **PASS** | leg (14/2) | v2 (4) | Y/N/N | — | PASS (17p) | 1.28 | 0 |
| 24 | Wave 6 | `ttc-budget-forcing-lab` | **PASS** | leg (30/12) | v2 (4) | Y/N/N | — | PASS (11p) | 0.80 | 0 |
| 25 | Wave 6 | `latent-reasoning-coconut` | **PASS** | leg (32/0) | v2 (4) | Y/Y/N | — | PASS (8p) | 3.32 | 0 |
| 26 | Wave 6 | `async-checkpoint-recovery` | **PASS** | leg (10/5) | v2 (6) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 27 | Wave 6 | `activation-checkpointing-dp` | **PASS** | leg (21/0) | v2 (4) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 28 | Wave 6 | `context-parallel-ring-attn` | **PASS** | leg (8/4) | v2 (4) | Y/N/N | — | PASS (10p) | 1.10 | 0 |
| 29 | Wave 7 | `byte-latent-tokenizer-lab` | **PASS** | leg (42/12) | v2 (4) | Y/N/N | — | PASS (5p) | 3.89 | 0 |
| 30 | Wave 7 | `distill-onpolicy-logit-lab` | **PASS** | leg (42/0) | v2 (5) | Y/N/N | — | PASS (6p) | 4.09 | 0 |
| 31 | Wave 7 | `data-mixing-scaling-laws` | **PASS** | leg (38/0) | v2 (4) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 32 | Wave 7 | `diffusion-caching-step-distill` | **PASS** | leg (20/5) | v2 (3) | Y/Y/N | — | PASS (9p) | 9.36 | 0 |
| 33 | Wave 7 | `speech-codec-streaming-lab` | **PASS** | leg (9/5) | v2 (5) | Y/N/N | — | PASS (8p) | 9.28 | 0 |
| 34 | Wave 8 | `tmac-lut-gemv-kernel` | **PASS** | leg (22/4) | v2 (4) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 35 | Wave 8 | `structured-linear-monarch` | **PASS** | leg (20/0) | v2 (4) | Y/N/N | — | PASS (9p) | 2.58 | 0 |
| 36 | Wave 8 | `fp8-fp4-microscaling-formats` | **PASS** | leg (33/7) | v2 (4) | Y/N/N | — | PASS (11p) | 0.80 | 0 |
| 37 | Wave 8 | `wafer-sram-dataflow-sim` | **PASS** | leg (33/0) | v2 (3) | Y/N/N | — | PASS (9p) | 1.15 | 0 |
| 38 | Wave 8 | `randomized-sketching-svd` | **PASS** | leg (38/0) | v2 (4) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 39 | Wave 9 | `tool-graph-parallel-sched` | **PASS** | leg (30/4) | v2 (4) | Y/N/N | — | PASS (9p) | 1.12 | 0 |
| 40 | Wave 9 | `neural-pde-operator-lab` | **PASS** | leg (49/0) | v2 (4) | Y/N/N | — | PASS (10p) | 1.01 | 0 |
| 41 | Wave 9 | `fsm-cfg-constrained-overhead` | **PASS** | leg (37/4) | v2 (4) | Y/N/N | — | PASS (7p) | 6.73 | 0 |
| 42 | Wave 9 | `multi-agent-routing-cascades` | **PASS** | leg (76/17) | v2 (4) | Y/N/N | — | PASS (9p) | 1.97 | 0 |
| 43 | Wave 9 | `verifier-wave-5-to-8` | **PASS** | leg (15/0) | v2 (1) | Y/N/N | — | NO_PYTEST | 0.00 | 0 |
| 44 | Wave 11 | `cuda-persistent-warp-spec` | **PASS** | v1 (7/4) | v2 (4) | Y/Y/Y | PASS (7t) | PASS (9p) | 1.73 | 0 |
| 45 | Wave 11 | `kv-tiering-cxl-nvme` | **PASS** | v1 (6/4) | v2 (4) | Y/Y/Y | PASS (8t) | PASS (7p) | 4.51 | 0 |
| 46 | Wave 11 | `zero-fsdp-comm-overlap` | **PASS** | v1 (6/4) | v2 (4) | Y/Y/Y | PASS (9t) | PASS (10p) | 3.50 | 0 |
| 47 | Wave 11 | `lora-multi-tenant-serving` | **PASS** | v1 (7/4) | v2 (4) | Y/Y/Y | PASS (17t) | PASS (9p) | 2.08 | 0 |
| 48 | Wave 11 | `quantized-comm-collectives` | **PASS** | v1 (7/4) | v2 (4) | Y/Y/Y | PASS (10t) | PASS (7p) | 3.52 | 0 |
| 49 | Wave 12 | `fast-matmul-practical-crossover` | **PASS** | v1 (7/5) | v2 (5) | Y/Y/Y | PASS (8t) | PASS (6p) | 1.84 | 0 |
| 50 | Wave 12 | `subquadratic-kernel-attn` | **PASS** | v1 (7/4) | v2 (5) | Y/Y/Y | PASS (7t) | PASS (9p) | 4.41 | 0 |
| 51 | Wave 12 | `optimal-transport-routing` | **PASS** | v1 (7/4) | v2 (4) | Y/Y/Y | PASS (14t) | PASS (8p) | 1.61 | 0 |
| 52 | Wave 12 | `second-order-kfac-shampoo` | **PASS** | v1 (7/3) | v2 (5) | Y/Y/Y | PASS (9t) | PASS (9p) | 1.47 | 0 |
| 53 | Wave 12 | `sparse-training-rigl-24` | **PASS** | v1 (7/4) | v2 (4) | Y/Y/Y | PASS (13t) | PASS (9p) | 3.09 | 0 |
| 54 | Wave 13 | `e2e-inference-stack-sim` | **PASS** | v1 (8/5) | v2 (5) | Y/Y/Y | PASS (8t) | PASS (10p) | 1.23 | 0 |
| 55 | Wave 13 | `e2e-training-stack-sim` | **PASS** | v1 (8/4) | v2 (4) | Y/Y/Y | PASS (10t) | PASS (8p) | 1.36 | 0 |
| 56 | Wave 13 | `e2e-agentic-rag-stack-sim` | **PASS** | v1 (7/4) | v2 (4) | Y/Y/Y | PASS (18t) | PASS (7p) | 1.51 | 0 |
| 57 | Wave 13 | `e2e-rlvr-posttrain-sim` | **PASS** | v1 (6/3) | v2 (4) | Y/Y/Y | PASS (10t) | PASS (13p) | 1.75 | 0 |
| 58 | Wave 13 | `verifier-wave-9-to-12` | **PASS** | v1 (6/2) | v2 (2) | Y/Y/Y | PASS (8t) | PASS (7p) | 1.89 | 0 |

## Honest Audit Exceptions / Pre-Existing Hygiene Findings

- **`engram-cpu-benchmark`** (Waves 1-4): flags=`stray_elf_binaries:4` | pytest=`NO_PYTEST_FILES` (0.00s) | stray_elfs=`['engram-cpu-benchmark/benchmark', 'engram-cpu-benchmark/benchmark_loop2', 'engram-cpu-benchmark/test_parity', 'engram-cpu-benchmark/test_parity_loop2']`
- **`hybrid-wand-bounds`** (Waves 1-4): flags=`legacy_ledger_v1_heading, stray_elf_binaries:1, pytest_timeout:45s` | pytest=`TIMEOUT` (45.05s) | stray_elfs=`['hybrid-wand-bounds/hybrid_bmw_cpp']`
- **`trellis-rate-distortion`** (Waves 1-4): flags=`legacy_ledger_v1_heading, stray_elf_binaries:2` | pytest=`PASS` (1.25s) | stray_elfs=`['trellis-rate-distortion/bench_decode', 'trellis-rate-distortion/libtcq.so']`
