# Graveyard: Rejected Naive Linear + Cross-Entropy Implementations

All failure modes below are deterministically reproduced by `sim.py` (`BT = 16384`, `H = 4096`, `V = 32K..256K`, FP32 logits, BF16 weights) and asserted in `verify.py` / `test_liger_flce.py`.

---

## 1. `[NOT PROMISING]` Materialized Full `(BT, V)` Logits & `grad_logits` (`X @ W.T -> CE`)
- **Idea:** Compute `Z = X @ W.T` in full `(BT, V)` FP32 precision, save `Z` for backward, and materialize `(BT, V)` `dZ` during autograd backward.
- **Why it breaks (`breaks_at`):** Peak transient activation memory scales linearly with vocabulary size as `2 * BT * V * 4` bytes. For modern `128K–256K` LLM vocabularies (Llama-3 128K, Gemma-2 256K) at `BT = 16384`, the final LM head alone consumes `17.18 GB` (`V=128K`) to `34.36 GB` (`V=256K`) of HBM—causing immediate OOM on 24–40 GB GPUs and consuming >40% of an 80 GB H100 before counting transformer layers.
- **Verified quantitative failure:**
  - `V = 128K`: `17.180 GB` peak logit memory (`64.0x` worse than Liger FLCE's `0.268 GB`).
  - `V = 256K`: `34.360 GB` peak logit memory (`128.0x` worse than Liger FLCE's `0.268 GB`).

---

## 2. `[NOT PROMISING]` Naive Per-Token Micro-Chunking (`C = 1`)
- **Idea:** Minimize transient logit memory to the absolute theoretical floor (`1 * V * 4` bytes = `1.05 MB` at `V=256K`) by looping one token at a time (`chunk_size = 1`).
- **Why it breaks (`breaks_at`):** Every chunk must re-read the projection matrix `W` (`V x H`, `2.15 GB` in BF16 at `V=256K`) twice (for `Z_c = X_c W^T` and `dX_c = dZ_c W`). At `C = 1`, `num_chunks = BT = 16384`, turning compute-bound GEMMs into memory-bound GEMVs and reading `W` `32,768` times per step (formalized in `weight_read_amplification_bound`).
- **Verified quantitative failure:**
  - `V = 32K`: `8.8 TB` total HBM traffic (`762x` worse than materialized `11.54 GB`).
  - `V = 256K`: `70.4 TB` total HBM traffic (`762x` worse than materialized `92.34 GB`, `214x` worse than Liger FLCE `328.56 GB`).

---

## 3. `[NOT PROMISING]` Unshifted `log(sum(exp(z)))` Cross-Entropy (No Max-Shift)
- **Idea:** Compute `log(sum(exp(z)))` directly in FP32 without subtracting row-wise `m = max(z)`.
- **Why it breaks (`breaks_at`):** FP32 `exp(z)` overflows to `+inf` at `z > 88.72` (`FP16` overflows at `z > 11.09`). Any single outlier logit `z >= 95.0` produces `inf` loss and `inf / inf = NaN` softmax gradients, permanently corrupting `dW` across all subsequent chunks.
- **Verified quantitative failure:** `check_unshifted_lse_overflow_fp32(95.0) == True` (`inf`/`NaN`), whereas max-shifted FLCE (formalized in `lse_shift_invariance_exp_factor` & `softmax_prob_shift_invariance`) maintains `<1e-11` exact parity even at logit magnitudes `~500`.

---

## 4. `[NOT PROMISING]` Out-of-Place Per-Chunk `dZ_c` & `dW` Temporary Allocations
- **Idea:** Chunk over tokens (`C = 256`), but allocate a fresh `(C, V)` `dZ_c` tensor separate from `Z_c` and compute `dW = dW + (dZ_c.T @ X_c)` out-of-place instead of in-place `addmm(out=dW)`.
- **Why it breaks (`breaks_at`):** Doubles transient logit peak memory (`2 * C * V`) and allocates a full `(V, H)` FP32 temporary (`4.29 GB` at `V=256K, H=4096`) on every chunk—defeating the `0.268 GB` constant-memory guarantee that Liger-Kernel achieves via in-place logit overwrite + in-place `torch.addmm(..., out=grad_weight)`.
