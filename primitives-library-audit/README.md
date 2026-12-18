# Reusable Verified Primitives Library Audit (`primitives-library-audit`)

**Wave 14 (Loop 10/10 — Final Synthesis)** | **Audit Section:** Cross-Cutting Synthesis

Consolidates, programmatically catalogs, unit-tests, and formally verifies in Lean 4 the reusable verified primitives accumulated across all research labs in `optimisation-overload`.

## Headline Results

1. **Programmatic Repository-Wide Catalog (`extract_primitives.py` -> `primitives_catalog.json` & `PRIMITIVES.md`):**
   - Audited **61 labs** (`58` pre-Wave-14 labs + `3` Wave 14 sibling synthesis labs): **51** with canonical `## Reusable Verified Primitives` sections and **10** Wave 1–4 legacy ledgers extracted cleanly via `## Promising Pathways (Verified)`.
   - Extracted **236 verified primitives** (`0` empty labs; 2–8 primitives/lab) organized into **7 engineering categories**:
     - `1. Attention & KV-Cache`: 25
     - `2. Quantization, Rotations & Low-Bit Arithmetic`: 25
     - `3. Optimizers & Second-Order Solvers`: 19
     - `4. Distributed Collectives, Parallelism & Fault Tolerance`: 38
     - `5. Serving, Routing, SpecDec & DVFS`: 40
     - `6. Retrieval, Multimodal & Agentic Scheduling`: 46
     - `7. Formal Verification & Roofline Oracles`: 43
   - Audited Lean 4 proof coverage across the repository: **23 labs / 229 theorems** with **0 `sorry`** tokens (plus **9 theorems** in this lab's `proofs.lean` -> **24 labs / 238 theorems** total).

2. **Zero-Dependency Executable Core Primitives Reference Library (`core_primitives.py`):**
   Self-contained NumPy + Python stdlib implementations of the **10 highest-impact reusable primitives**, all verified to `<= 1e-12` FP64 parity or exact integer / `0`-violation guarantees:

| # | Primitive | Source Lab | Verified Parity / Invariant |
| :---: | :--- | :--- | :--- |
| 1 | `fwht_block` | `mxfp4-hadamard-training` | Involution err `1.33e-15`, Parseval err `4.26e-14`, Kronecker matrix parity `<= 1e-13` |
| 2 | `log_sinkhorn` | `optimal-transport-routing` | `0` NaNs & `0` top-$k$ log-dual mismatches down to $\varepsilon = 10^{-4}$ |
| 3 | `lambert_w0_ettr` | `async-checkpoint-recovery` | Pure-Python Halley $W_0$ err `0.00e+00`, $|d\text{ETTR}/d\tau| = 0.00\text{e}+00$ |
| 4 | `exact_t24_mask` | `sparse-training-rigl-24` | All 90 doubly-2-regular $4\times 4$ masks, brute-force parity `<= 1e-14`, bit-exact 2:4 pack/unpack |
| 5 | `dp_cuda_graph_buckets` | `mpk-megakernel-sched` | $O(KM\log M)$ Quadrangle-Inequality D&C DP matches $O(KM^2)$ reference DP to `0.00e+00` |
| 6 | `gram_corrected_int8_envelope` | `hybrid-wand-bounds` | Certified $\gamma_B = 1/\lambda_{\max}(\tilde{G}_B)$ INT8 subspace bound: `0/512` violations |
| 7 | `kkt_error_budget_allocate` | `e2e-agentic-rag-stack-sim` | Closed-form parity `4.16e-17`, KKT residual `<= 1e-10`, saves `\$2.01/1K` vs equal split |
| 8 | `opt_bucket_fsdp` | `zero-fsdp-comm-overlap` | Closed-form $\alpha$-$\beta$ minimizer matches 20K-point dense grid search to `<= 1e-12` |
| 9 | `adastage_ring_depth` | `cuda-persistent-warp-spec` | Exact $S^* = 5$ achieves zero-stall `128.0 cyc` II while $S^*-1=4$ strictly stalls |
| 10 | `tiergate_kv_threshold` | `kv-tiering-cxl-nvme` | Exact breakeven $p^*_{\text{exact}} = 0.2353$ & conservative $p^*_{\text{cons}} = 0.3500$ (`<= 1e-15`) |

3. **Machine-Checked Lean 4 Proofs (`proofs.lean` + `PROOFS.md`):**
   - **8 public algebraic theorems** (9 total with helper) in pure **Lean 4.36.0 core (`Init`)**, `0 sorry`, `0 custom axioms`, zero `Mathlib`: `hadamard_2x2_involution`, `hadamard_2x2_parseval`, `opt_bucket_amgm_lower_bound`, `adastage_zero_stall_ring_bound`, `tiergate_kv_breakeven_exact_iff`, `tiergate_kv_conservative_sufficient`, `sparse_24_metadata_compression_ratio`, `sinkhorn_dual_bias_order_invariance`, and `kkt_equal_split_dominance`.

## Reproduction Commands

```bash
# 1. Regenerate master primitives catalog (primitives_catalog.json + PRIMITIVES.md)
python3 primitives-library-audit/extract_primitives.py

# 2. Run full deterministic verification (<2s on CPU, includes Lean 4 check)
python3 primitives-library-audit/verify.py

# 3. Run unit & numerical-parity test suite (11 tests)
pytest -v primitives-library-audit/tests

# 4. Standalone Lean 4 proof check
/usr/bin/lean primitives-library-audit/proofs.lean
```

> **Coordinator Note:** `primitives-library-audit/PRIMITIVES.md` is formatted to be copied directly to `knowledge/PRIMITIVES.md` during coordinator merge.
