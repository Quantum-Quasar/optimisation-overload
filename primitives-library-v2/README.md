# Primitives Library v2 (`primitives-library-v2/`)

Wave 24 (7-Loop Extension 7/7) repository-wide primitives synthesis extending `primitives-library-audit/` across all **108 committed labs (Waves 1–23)**, pairing a programmatic 7-category catalog (`PRIMITIVES_V2.md`, `primitives_catalog_v2.json`) with a zero-dependency executable Python/NumPy reference library (`core_primitives_v2.py`) for the **12 highest-impact Wave 15–23 frontier primitives** and **12 machine-checked pure Lean 4.36.0 core theorems** (`proofs.lean`).

## Headline Results

- **Programmatic 108-Lab Catalog (`extract_primitives_v2.py`):** Extracted **409** reusable verified primitives across all **108** committed Waves 1–23 labs (`98` canonical `## Reusable Verified Primitives` sections + `10` Wave 1–4 legacy fallbacks, `0` empty labs, `0` unmapped labs).
- **Repo-Wide Lean 4 Audit:** **70/108** labs include machine-checked `proofs.lean` files totaling **828** verified Lean 4 theorems with `0` `sorry`s, plus **12** new public theorems in `primitives-library-v2/proofs.lean`.
- **12 Executable Wave 15–23 Frontier Primitives (`core_primitives_v2.py`):** Zero-dependency Python 3.11 + NumPy + stdlib implementations verified to `<= 1e-12` FP64 parity or exact integer / 64-code bit-level bijection:

| # | Primitive | Source Lab | Verified Result |
| :---: | :--- | :--- | :--- |
| 1 | `hyscale_fp4_block` | `fp4-hybrid-bwd-quant` | 251 finite codes, `0` codec mismatches, exact `4.50` / `4.25` b/e |
| 2 | `tmem_partition_dp` | `blackwell-tmem-megakernel` | `0.00e+00` gap vs exhaustive $2^{N-1}$ enumeration (`480/512` TMEM cols) |
| 3 | `byz_trimmed_mean` | `noniid-wan-diloco-byzantine` | Honest convex-hull containment intact, `0.30` trust cap, `1/(1+tau)` damping |
| 4 | `vtrace_kl_weights` | `async-rlvr-beyond-tau2` | `ESS = 0.8168 >= 0.7500` Kantorovich lower bound + KL-trust gate |
| 5 | `online_crc_step` | `online-conformal-agent-ood` | Non-negative dual clamp, `avg_loss = 0.1476 <= 0.1476` telescoping UB |
| 6 | `splitplane_fp6_pack`/`unpack` | `fp6-int3-weight-dequant-lut` | Exact `64/64` bijection (`0` mismatches), 0 cross-word straddles |
| 7 | `abft_verify_gemm` | `silent-data-corruption-sdc-guard` | Clean FP64 residual `9.24e-14`, 100% single-element bit-flip detection |
| 8 | `zigzag_prefix_cp_schedule` | `million-token-prefill-chunk-cp` | Exact `1.000000x` rank-invariant causal load balance + Pass-Q crossover |
| 9 | `buddyslab_kv_alloc` | `sparse-kv-paged-attention-v4` | `0.0` KV gather error, `37` vs `349` wasted slots (`89.4%` waste cut) |
| 10 | `ortho_lora_project` | `continual-lora-merging-catastrophe` | `5.73e-16` backward interference, `1.14e-13` Pythagorean norm error |
| 11 | `len_norm_ipo_loss` | `preference-opt-dpo-ipo-grpo-math` | `0.00e+00` length-scaling invariance, exact analytic gradient parity |
| 12 | `hysteresis_migrate_gate` | `energy-carbon-aware-fleet-sched` | Net margin `8.0 >= 5.0` (`(eta-1)M`), cap `6`, exact wait breakeven |

## Reproduction Commands

```bash
# 1. Regenerate 108-lab catalog (primitives_catalog_v2.json & PRIMITIVES_V2.md)
python3 primitives-library-v2/extract_primitives_v2.py

# 2. Verify Lean 4.36.0 core proofs (12 public theorems, 0 sorry, 0 custom axioms)
/usr/bin/lean primitives-library-v2/proofs.lean

# 3. Run deterministic verification suite (catalog + 12 primitives + Lean 4)
python3 primitives-library-v2/verify.py

# 4. Run full pytest unit & parity suite
pytest -q primitives-library-v2/tests/test_primitives_v2.py
```
