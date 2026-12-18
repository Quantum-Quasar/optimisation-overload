# Ledger: Primitives Library v2 (Waves 1–23 Synthesis & 12 Frontier Primitives)
- **Directory:** `primitives-library-v2/`
- **Audit Section(s):** Cross-Cutting Synthesis (Wave 24 — 7-Loop Extension 7/7)
- **Verification Contract:** `python3 primitives-library-v2/verify.py` (`PASS`), `pytest -q primitives-library-v2/tests/test_primitives_v2.py` (`13 passed`), `/usr/bin/lean primitives-library-v2/proofs.lean` (`PASS`, 12 public theorems, 0 `sorry`, 0 custom axioms)
- **Last Updated:** Wave 24 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| Programmatic 108-Lab Primitives Extractor (`extract_primitives_v2.py`) | `[PROMISING]` | 409 verified primitives across all 108 committed labs (98 canonical + 10 Wave 1–4 legacy, 0 empty, 0 unmapped); 70/108 Lean 4 labs / 828 theorems audited with 0 `sorry`s | Exact deterministic scan | Explicitly classifies all 108 labs into 7 categories and preserves backward compatibility with Wave 1–4 legacy ledgers |
| Zero-Dependency Frontier Primitives Library v2 (`core_primitives_v2.py`, 12 Wave 15–23 primitives) | `[PROMISING]` | 12/12 frontier primitives pass FP64 `<= 1e-12` / exact integer / 64-code bijection gates (`0` mismatches, `0.00e+00` DP gap, `5.73e-16` LoRA interference, `1.000000x` CP balance, `89.4%` KV waste reduction) | Exact FP64 (`<= 1e-12`) / exact integer | Pure Python 3.11 + NumPy + stdlib; zero SciPy/PyTorch dependencies |
| Pure Lean 4.36.0 Core Algebraic Proofs (`proofs.lean`) | `[PROMISING]` | 12 public theorems (+ 1 private helper) covering all 12 new frontier primitives compile in `< 3s` with `0 sorry`, `0` custom axioms, zero Mathlib | Machine-checked (`Init`) | Self-contained core Lean 4; directly invoked by `verify.py` |
| Rigid `total_labs == 108` Live Assertion & Unmapped Default Categorization | `[NOT PROMISING]` | Hardcoded `== 108` breaks immediately under concurrent Wave 24+ ledger additions; omitting explicit Wave 15–23 mappings misroutes 47/108 labs (43.5%) into Category 7 | Fails under concurrency / skews taxonomy | Replaced by `>= 108` live check + per-lab count parity against `primitives_catalog_v2.json` and explicit 108-lab mapping |

## Reusable Verified Primitives (For Other Problems)
- **`extract_all_primitives_v2` & `PRIMITIVES_V2.md`** (`primitives-library-v2/extract_primitives_v2.py`, `primitives_catalog_v2.json`): Deterministic 108-lab ledger extractor and 7-category catalog covering 409 verified primitives and 828 repo Lean 4 theorems with 0 empty or unmapped labs.
- **`core_primitives_v2.py` (12 Executable Wave 15–23 Frontier Primitives)**: Zero-dependency NumPy/stdlib reference implementations of `hyscale_fp4_block`, `tmem_partition_dp`, `byz_trimmed_mean`, `vtrace_kl_weights`, `online_crc_step`, `splitplane_fp6_pack`/`unpack`, `abft_verify_gemm`, `zigzag_prefix_cp_schedule`, `buddyslab_kv_alloc`, `ortho_lora_project`, `len_norm_ipo_loss`, and `hysteresis_migrate_gate` verified to `<= 1e-12` FP64 or exact integer/bit parity.
- **`PrimitivesLibraryV2` Lean 4.36.0 Core Theorem Suite** (`primitives-library-v2/proofs.lean`): 12 machine-checked pure `Init` theorems (`hyscale_fp4_bitwidth_exact`, `tmem_double_buffer_capacity_exact`, `byz_trimmed_mean_honest_hull`, `vtrace_kantorovich_pointwise_and_ratio`, `online_crc_telescoping_step`, `splitplane_fp6_pack_unpack_bijection`, `abft_linearity_and_separation`, `zigzag_prefix_cp_exact_balance`, `buddyslab_strict_frag_reduction`, `ortho_lora_pythagorean_conservation`, `len_norm_ipo_unique_minimizer_and_noise`, `hysteresis_net_margin_and_antithrash_cap`) with `0 sorry` and `0` custom axioms.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Enforcing strict equality `total_labs_scanned == 108` in live `verify.py` and falling back to Category 7 for any lab missing from `LAB_PRIMARY_CATEGORY`.
  - **`breaks_at`:** Fails immediately when `>= 1` concurrent Wave 24+ ledger is added (`109 != 108`), and silently dumps `47/108` Wave 15–23 labs (`43.5%`) into Category 7 when extending v1's 61-lab dictionary without updating mappings.
  - **`salvage`:** `extract_all_primitives_v2` regex extraction and per-lab `disk_json` vs live `primitive_count` parity verification remain exact.
  - **`closeness`:** Fixed by asserting `total_labs_scanned >= 108` with exact per-lab count parity on all 108 cataloged labs and explicitly mapping all 108 slugs in `LAB_PRIMARY_CATEGORY`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Unify `primitives-library-audit/core_primitives.py` (10 Wave 1–14 primitives) and `primitives-library-v2/core_primitives_v2.py` (12 Wave 15–23 primitives) into a single installable `optimisation_primitives` wheel during coordinator merge.
- [ ] Extend `extract_primitives_v2.py` with automated cross-primitive composition-conflict tagging against `knowledge/COMPOSITION.md`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Cross-Cutting Synthesis (Wave 24):** `[Empirical Note — Promising]` `primitives-library-v2/` catalogs **409** verified primitives across all **108** committed Waves 1–23 labs (`70/108` labs / `828` Lean 4 theorems, `0` empty labs) and provides a zero-dependency executable Python/NumPy library (`core_primitives_v2.py`) + **12** pure Lean 4.36.0 core theorems (`proofs.lean`, `0 sorry`) covering the 12 highest-impact Wave 15–23 frontier primitives.
