# Ledger: Byte Latent Transformer (BLT) Entropy-Driven Dynamic Patching & Ragged Load Balancing
- **Directory:** `byte-latent-transformer-patcher/`
- **Audit Section(s):** Wave 46 — Byte Latent Transformer (BLT) Entropy-Driven Dynamic Patching & Ragged Load Balancing
- **Verification Contract:** `python3 byte-latent-transformer-patcher/verify.py` (`PASS`)
- **Last Updated:** Wave 46 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `EntropyDynamicPatcherLPTPacker`** | `[PROMISING]` | **0** recon errors, **0** UTF-8 splits, **0.00%** pad waste, **1.0060x** CTA balance, **0.7690** entropy recall | Bit-exact lossless byte round-trip | UTF-8 continuation guard + global surprisal threshold + LPT ragged `cu_seqlens` packing |
| **Algo 2: `MonotonicSpikeCappedRaggedScheduler`** | `[PROMISING]` | **0** recon errors, **0** UTF-8 splits, **0.00%** pad waste, **1.0057x** compute makespan, **5.607** bytes/patch | Bit-exact lossless byte round-trip | Monotonic delta $H_t - H_{t-1} > \theta_{\text{mono}}$ adapts across languages + quadratic-cost LPT scheduling |
| **F1: `FixedStrideBytePatching`** | `[NOT PROMISING]` | **1,915** UTF-8 mid-char splits, **0.2809** entropy recall | Lossless bytes, corrupts UTF-8 | Blind $P=4$ stride slices multi-byte CJK/Devanagari codepoints and misses information spikes |
| **F2: `NaiveMaxLenPaddedRaggedBatch`** | `[NOT PROMISING]` | **63.98%** wasted patch slots on padding | Exact output, severe waste | High variance in dynamic patch counts across mixed English/code/CJK/logs inflates $P_{\max}$ |
| **F3: `EnglishCentricStaticBPE`** | `[NOT PROMISING]` | **6.62x** multilingual fertility inflation on non-Latin scripts | Exact via byte fallback | Non-ASCII UTF-8 bytes fall back to 1 token/byte (3 tokens/CJK char) while English merges 3–4 bytes |

## Reusable Verified Primitives (For Other Problems)
- **`UTF8SafeEntropyDynamicPatcher`**: Exact byte-reversible dynamic patcher guarding `(byte & 0xC0) == 0x80` continuation bytes with `0` reconstruction errors and `0` UTF-8 codepoint splits. Lives in `byte-latent-transformer-patcher/simulator.py` (`patch_global_entropy_utf8_safe`, `patch_monotonic_spike_utf8_safe`) and `proofs.lean` (`utf8_safe_boundary_zero_splits`).
- **`ComputeWeightedLPTRaggedScheduler`**: Zero-padding `cu_seqlens` LPT makespan scheduler over quadratic attention + linear FFN patch costs achieving `1.0057x` CTA balance. Lives in `simulator.py` (`lpt_schedule_costs`) and `proofs.lean` (`zero_padding_ragged_exact_mass`, `lpt_makespan_lower_bound`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Fixed-stride ($P=4$) byte patching to avoid running a causal byte entropy model.
  - **`breaks_at`:** Any multilingual UTF-8 stream (2–4 byte codepoints): creates `1,915` mid-character splits and drops high-entropy boundary recall from `0.7690` to `0.2809`.
  - **`salvage`:** Fixed-stride patching works only as a byte-level convolutional stem when followed by cross-boundary attention.
  - **`closeness`:** Only clean on pure fixed-width ASCII/binary telemetry where every symbol is 1 byte and entropy is uniform.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Padding dynamically patched sequences to $P_{\max}$ inside a standard dense batched tensor.
  - **`breaks_at`:** Heterogeneous mixed-domain batches: `63.98%` of all patch slots (and even more quadratic attention FLOPs) are wasted on pad tokens.
  - **`salvage`:** Dynamic patch boundaries themselves remain valid once repacked into ragged `cu_seqlens` buffers (`Algo 1`/`Algo 2`).
  - **`closeness`:** Tolerable only when sequences are pre-bucketed into narrow length quantiles ($\max/\text{mean} \le 1.05$).
- **`kind`:** `known_barrier`
  - **`strategy`:** F3 — Static English-centric BPE tokenizer with UTF-8 byte fallback.
  - **`breaks_at`:** Non-Latin scripts (CJK, Devanagari, Cyrillic): `6.62x` token fertility inflation relative to English, inflating KV-cache and attention FLOPs quadratically.
  - **`salvage`:** Byte-fallback guarantees lossless encoding, motivating pure byte-level latent patching (`BLT`).
  - **`closeness`:** Requires massive $256\text{K}+$ multilingual vocabularies (hundreds of MB of embedding tables) to reduce fertility, still failing on unseen scripts/code.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse the 2-layer causal byte entropy model and `cu_seqlens` prefix-sum offset computation into a single persistent CUDA/Triton kernel.
- [ ] Compose `MonotonicSpikeCappedRaggedScheduler` with FlashAttention-3 varlen kernels for end-to-end multilingual prefill speedup.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 46 (BLT Dynamic Byte Patching):** `[Empirical Note — Promising]` `EntropyDynamicPatcherLPTPacker` (`0` UTF-8 splits, `0.00%` pad waste, `1.0060x` CTA balance, `0.7690` entropy recall) and `MonotonicSpikeCappedRaggedScheduler` (`1.0057x` compute makespan, `5.607` bytes/patch) eliminate fixed-stride UTF-8 corruption (`F1`, `1,915` splits), `63.98%` pad-to-max waste (`F2`), and `6.62x` BPE multilingual fertility inflation (`F3`) (`byte-latent-transformer-patcher/`, 10 Lean 4.36.0 theorems).
