# Ledger: INT8 Per-Token Asymmetric KV-Cache Quantization with Outlier Sink Preservation
- **Directory:** `int8-kv-per-token-asymmetric/`
- **Audit Section(s):** `Wave 72 — INT8 Per-Token Asymmetric KV-Cache Quantization with Outlier Sink Preservation`
- **Verification Contract:** `python3 int8-kv-per-token-asymmetric/verify.py` (`PASS`), `/usr/bin/lean int8-kv-per-token-asymmetric/proofs.lean` (`PASS`), `pytest -q int8-kv-per-token-asymmetric/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 72 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`INT8-AsymPerToken-SinkFP16`** | `[PROMISING]` | `79.16–84.60 dB` attention SQNR, `0.0` sink MSE, `100%` needle top-1 accuracy at `8.28` eff. bits/elem. | Exact FP16 sinks; lossy INT8 body | Zero-point affine grid captures shifted tokens while FP16 sinks prevent softmax distortion |
| **`INT8-HybridKChannelVToken-SinkPin`** | `[PROMISING]` | `87.11–90.65 dB` attention SQNR (`KL <= 5.4e-6`) at `8.17` eff. bits/elem (`1.96x` compression); `>= +6.05 dB` over A1, `>= +55.01 dB` over D2, `>= +59.65 dB` over D1, `>= +77.32 dB` over D3. | Exact FP16 sinks; lossy INT8 body | Aligns K per-channel with static key outliers and V per-token with dynamic value shifts |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving strict asymmetric step halving, `< 0.1%` sink overhead, `< 52%` FP16 memory, and `17x` INT8 vs INT4 resolution. | Exact (machine-checked) | Unconditional over exact arithmetic |
| **Dead End D1: `INT8-Symmetric-PerTensor-NoSink`** | `[NOT PROMISING]` | `20.00–27.98 dB` attention SQNR (`>= 59.65 dB` worse than HybridKChanVTok-Sink). | Lossy INT8 | Sink token norms (`16x–22x`) stretch global scale across all non-sink tokens |
| **Dead End D2: `INT8-Symmetric-PerToken-NoSink`** | `[NOT PROMISING]` | `21.26–32.42 dB` attention SQNR (`>= 55.01 dB` worse than HybridKChanVTok-Sink). | Lossy INT8 | Wastes 50% of range on shifted tokens and quantizes critical attention sinks |
| **Dead End D3: `INT4-Symmetric-PerToken-NoSink`** | `[NOT PROMISING]` | `5.66–13.33 dB` attention SQNR (`>= 77.32 dB` worse than HybridKChanVTok-Sink). | Lossy INT4 | `17x` coarser step size without sink pinning destroys attention weights |

## Reusable Verified Primitives (For Other Problems)
- **`_quant_asym_axis`** (`int8-kv-per-token-asymmetric/simulator.py`): Vectorized affine unsigned INT8 quantizer supporting per-token (`axis=1`) and per-channel (`axis=0`) layouts.
- **`run_alg2_int8_hybrid_kchan_vtok_sink`** (`int8-kv-per-token-asymmetric/simulator.py`): Anisotropy-matched KV quantizer (FP16 sinks + per-channel K + per-token V) achieving `> 87 dB` attention SQNR at `8.17` eff. bits/elem.
- **Lean 4.36.0 KV-Cache Theorems (`int8-kv-per-token-asymmetric/proofs.lean`)**: `asymmetric_strict_step_halving`, `int8_asym_sink_compression_below_52_pct`, `int8_vs_int4_17x_finer_grid`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Apply global per-tensor symmetric INT8 to KV caches to avoid per-token scale/zero-point metadata.
  - **`breaks_at`:** Attention-sink tokens with `>= 16x` norm inflate the global absmax across the entire sequence, dropping attention-output SQNR to `20.0–28.0 dB` (`>= 59.65 dB` below HybridKChanVTok-Sink).
  - **`salvage`:** Single-byte INT8 storage per element (`8 b`) is sound once sinks are pinned in FP16 and scales are scoped per-channel/per-token.
  - **`closeness`:** Works only when sink norms are `< 2x` body norms and distributions are zero-centered.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2/D3 — Use symmetric per-token INT8 or INT4 without zero-point or FP16 sink pinning.
  - **`breaks_at`:** Asymmetric post-SiLU/GeLU value shifts (`mean +1.8..3.5`) + unpinned sink tokens degrade attention SQNR by `>= 55.01 dB` (INT8) and `>= 77.32 dB` (INT4).
  - **`salvage`:** Per-token quantization axis is exact for Values (`V`) once upgraded to affine asymmetric with FP16 sinks.
  - **`closeness`:** Add 2-byte FP16 zero-point per token and pin the first `S = 4` sink tokens in FP16 (`< 0.1%` overhead at $L = 4096$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `INT8-HybridKChannelVToken-SinkPin` with paged KV-cache block tables (`paged-attention-v3-block-size-opt`) for streaming per-channel K scale updates during decode.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 72 (INT8 Per-Token Asymmetric KV-Cache + Sink Pinning):** `[Empirical Note — Promising]` `INT8-HybridKChannelVToken-SinkPin` achieves `87.11–90.65 dB` attention SQNR (`KL <= 5.4e-6`, `0.0` sink MSE, `100%` needle accuracy) at `8.17` eff. bits/elem (`1.96x` compression), beating symmetric baselines by `>= +55.01 dB`, backed by 10 Lean 4.36.0 proofs (`int8-kv-per-token-asymmetric/`).
- **Wave 72:** `[Empirical Note — Not Promising / Falsified]` Unpinned symmetric per-tensor INT8 (`>= 59.65 dB` loss), unpinned symmetric per-token INT8 (`>= 55.01 dB` loss), and unprotected INT4 (`>= 77.32 dB` loss) are falsified (`int8-kv-per-token-asymmetric/`).
