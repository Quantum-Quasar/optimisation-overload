# Ledger: Confidential Computing GPU Inference & Training (`zero-overhead-privacy-teellm`)
- **Directory:** `zero-overhead-privacy-teellm/`
- **Audit Section(s):** `Section 5.4` (Confidential ML Systems Frontier)
- **Verification Contract:** `python3 zero-overhead-privacy-teellm/verify.py` (`PASS`) + `/usr/bin/lean zero-overhead-privacy-teellm/proofs.lean` (`PASS`, 8 theorems, 0 `sorry`, 0 custom axioms) + `pytest -q zero-overhead-privacy-teellm/` (`PASS`)
- **Last Updated:** Wave 18 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CoalescedPipe-TEE` + Blackwell NVLink-5 TEE-I/O** | `[PROMISING]` | B200 TP8 overhead: **`+1.63%`** (70B decode), **`+2.35%`** (671B decode), **`+0.77%`** (70B train), **`+0.80%`** (671B train); cuts H100 CC 70B decode blocking tax `+63.24%` -> `+14.45%` | Bitwise-exact (`0` numerical error; 128-bit AEAD + monotonic replay guard) | Requires slab $B \ge B^*(\varepsilon)$ and $K \ge 8$ double-buffered chunks; H100 CC multi-GPU TP8 hits `14%–29%` floor due to missing hardware NVLink-5 TEE-I/O |
| **`Q-EncKV` (Outlier-Protected INT4/FP8 Encrypted KV + Replay-Protected AEAD)** | `[PROMISING]` | **`3.63×`** real encrypted KV compression, **`4/4`** tamper/splice/swap/replay attacks rejected, **`0.9948`** attn cosine under `±12σ` outliers (`2.92×` lower rel-L2 than naive INT4); 16K PD TTFT `3.85×` faster on 100G GQA (`+10.67%` on 100G MLA, `+6.19%` on 400G IB) | Approximate KV (`0.9948` attn cos on `±12σ` outliers); cryptographically exact AEAD | Requires top-1% FP16 outlier preservation for GQA INT4; naive INT4 degrades to `0.2202` rel-L2 under `±12σ` outliers |
| **Session-Cached Attestation + Double-Buffered LoRA Preload** | `[PROMISING]` | Cuts 64 MB multi-tenant LoRA swap overhead from `+89.49%` -> **`+3.02%`** (H100 CC, `1.84×`) and `+72.87%` -> **`+1.45%`** (B200, `1.70×`) | Bitwise-exact | Requires session reuse $M \ge 16$ requests per tenant key-lease window |
| **Uncoalesced 4 KB Per-Token Encrypted PCIe Bounce Copies** | `[NOT PROMISING]` | **`25.09×`** decode blowup on H100 70B (`235.32` vs `9.38 ms`; `98.9×` PCIe), **`20.09×`** on B200 70B (`82.52` vs `4.11 ms`; `161.7×` PCIe) | Bitwise-exact | Fixed per-transfer AES-GCM/DMA setup (`24 µs` H100 / `8.5 µs` B200) dominates 4 KB payload (`0.22 µs`) |
| **Disaggregated PD Over 100G SW-AES-GCM Without MLA/`Q-EncKV`** | `[NOT PROMISING]` | **`+416.97%`** TTFT blowup on 16K GQA-70B (`1,079.6` vs `208.8 ms` prefill; `870.8 ms` transfer for `5.37 GB`) | Bitwise-exact | CPU software AES-GCM + bounce copy caps 100G NIC at `6.5 GB/s`, 4.2× slower than prefill compute |
| **Naive RNS-CKKS FHE for Full 70B LLM Decode** | `[NOT PROMISING]` | **`≥235.8 s/token`** (`56,813×` slower than B200 TEE-I/O, `22,063×` slower than H100 CC) | Approximate (poly nonlinearities) | `240` bootstrappings/token (`24 s`) + homomorphic GEMMs (`211.8 s`) make interactive 70B FHE infeasible |
| **Per-Request Remote Attestation & Uncoalesced Multi-Tenant LoRA Swaps** | `[NOT PROMISING]` | Adds **`+89.49%`** (`+22.37 ms`) on H100 CC and **`+72.87%`** (`+18.22 ms`) on B200 per 25 ms request | Bitwise-exact | `15 ms` SPDM/RIM attestation + `1.8 ms` sync Merkle verify + 80 uncoalesced layer DMAs per switch |

## Reusable Verified Primitives (For Other Problems)
- **`optimal_coalescing_slab_bytes` (`B* = ceil(L_fix * BW / eps_lat)`)**: Closed-form minimum slab size bounding fixed crypto/DMA setup overhead below `eps_lat` (proved in Lean 4 `coalescing_slab_overhead_bound`; `zero-overhead-privacy-teellm/tee_crypto_sim.py`).
- **`double_buffered_makespan_us` (`T_pipe(K) = max(T_comp, T_dma) + min(T_comp, T_dma) / K`)**: Exact $K$-chunk double-buffered overlap makespan and `<= 1/K` hiding bound (proved in Lean 4 `double_buffered_pipeline_beats_blocking` & `double_buffered_hiding_overhead_bound`; `zero-overhead-privacy-teellm/tee_crypto_sim.py`).
- **`q_enckv_pack_and_encrypt` / `q_enckv_decrypt_and_unpack` + `ReplayGuard`**: Composable outlier-protected INT4 + 128-bit AEAD KV-page wrapper binding `(tenant_id, seq_id, layer_id, page_idx, epoch)` into AAD with monotonic replay protection (`zero-overhead-privacy-teellm/tee_crypto_sim.py`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Uncoalesced 4 KB per-token encrypted PCIe bounce-buffer copies for KV-cache offloading in H100/B200 TEEs.
  - **`breaks_at`:** Chunk size $B \ll L_{\text{fix}} \cdot B_{\text{eff}}$ (`444 KB` on H100 CC, `782 KB` on B200). At `4 KB`, fixed setup (`24 µs` / `8.5 µs`) causes `98.9×–161.7×` PCIe transfer blowup and `20.09×–25.09×` 70B decode latency blowup.
  - **`salvage`:** The underlying AES-256-GCM bounce path achieves `18.5 GB/s` (H100) / `92.0 GB/s` (B200) once coalesced into `>=4 MB` slabs and double-buffered (`CoalescedPipe-TEE`).
  - **`closeness`:** Only viable if future PCIe7/CXL4 hardware-inline page-level encryption reduces $L_{\text{fix}} < 0.05\,\mu\text{s}$ per 4 KB cacheline.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Disaggregated Prefill-Decode KV transfers for Llama-3.1-70B (GQA-BF16) over un-attested software-encrypted 100G Ethernet NICs without compression.
  - **`breaks_at`:** `5.37 GB` KV payload (16K prompt) at `6.5 GB/s` software AES-GCM takes `870.8 ms` vs `208.8 ms` prefill (`+416.97%` TTFT blowup).
  - **`salvage`:** Layer-wise pipelining + `Q-EncKV` compresses GQA-70B `3.42×–3.63×` (and MLA-671B `9.33×`), bringing 100G MLA to `+10.67%` and 400G IB inline AES-GCM GQA-70B to `+6.19%`.
  - **`closeness`:** Viable on 100G only for MLA architectures (`<=35 KB/tok`) or short prompts (`<=2K` tokens); GQA-70B long-context PD requires `>=400G` inline-encrypted IB/RoCE + `Q-EncKV`.
- **`kind`:** `known_barrier`
  - **`strategy`:** Full 70B LLM autoregressive decode evaluated under RNS-CKKS Fully Homomorphic Encryption (FHE).
  - **`breaks_at`:** `80` layers require `>=240` ciphertext bootstrappings (`24.0 s` even at optimistic `100 ms`/bootstrap) plus `211.8 s` homomorphic GEMMs = `235.8 s/token` (`56,813×` slower than B200 TEE-I/O, Lean 4 `tee_dominates_fhe_throughput`).
  - **`salvage`:** Polynomial activation approximations and BSGS packed matmuls remain useful for single-layer private embedding retrieval or tiny `<10M`-param classifiers.
  - **`closeness`:** Requires `>10^4×` ASIC FHE speedup (e.g., sub-100 µs bootstrapping + TB/s NTT fabrics) to approach interactive LLM decode SLOs.
- **`kind`:** `false_step`
  - **`strategy`:** Ignoring remote hardware attestation and replay-protection latency by re-attesting and swapping uncoalesced per-layer LoRA weights on every multi-tenant request.
  - **`breaks_at`:** `15 ms` SPDM/RIM attestation + `1.8 ms` Merkle verify + 80 uncoalesced encrypted layer DMAs add `+22.37 ms` (`+89.49%`) on H100 CC and `+18.22 ms` (`+72.87%`) on B200 per 25 ms request.
  - **`salvage`:** Session-cached attestation (1× per `M=64` requests) + `O(1)` monotonic epoch counter + coalesced 4 MB double-buffered LoRA preload drops overhead to `+3.02%` (H100) / `+1.45%` (B200).
  - **`closeness`:** Per-request attestation is only tolerable for long-running batch jobs (`>5 s`/request) where `15 ms` is `<0.3%`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `CoalescedPipe-TEE` to multi-node 671B EP=64 All-to-All MoE routing over 400G/800G inline-encrypted RoCEv2/IB with token-drop-free encrypted expert dispatch.
- [ ] Formalize side-channel padding overhead (constant-length KV/MoE bucket padding) in Lean 4 to bound traffic-analysis leakage vs throughput tax.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.4:** `[Empirical Note — Promising]` `CoalescedPipe-TEE` + `Q-EncKV` + Blackwell NVLink-5 TEE-I/O reduces confidential computing overhead on TP=8 Llama-3.1-70B and DeepSeek-V3-671B to `+1.63%–2.35%` (decode) and `+0.77%–0.80%` (training) with 100% AEAD tamper/replay rejection (`zero-overhead-privacy-teellm/`, 8 Lean 4.36.0 core theorems).
- **Section 5.4:** `[Empirical Note — Not Promising / Falsified]` Uncoalesced 4 KB encrypted PCIe bounce copies (`20×–25×` decode blowup), uncompressed 100G SW-encrypted GQA-70B PD (`+417%` TTFT), full-70B RNS-CKKS FHE (`56,813×` slowdown), and per-request LoRA re-attestation (`+73%–89%` tax) are falsified (`knowledge/ledgers/zero-overhead-privacy-teellm.md`).
