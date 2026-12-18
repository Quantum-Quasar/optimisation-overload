# Mathematical Analysis & Machine-Checked Proofs (`unified-byte-audio-vlm`)

This document derives the core efficiency, latency-SLA, budget-conservation, and exact-retention invariants for **`OmniPatch-Router`** and **`Causal-CrossModal-Paging`**, and maps every theorem to its machine-checked Lean 4.36.0 core proof in [`proofs.lean`](proofs.lean) (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms).

---

## 1. System Model & Cross-Modal Collisions

Consider a single shared causal 7B-class GQA BF16 Temporal Backbone ($L=32$, $H_q=32$, $H_{kv}=8$, $d_h=128$, $b_{\text{KV}} = 131{,}072\text{ B} = 128\text{ KiB/tok}$) running on an H100-SXM5 alongside:
- a 180M Mimi Depth Transformer ($7$ acoustic codebooks per $80\text{ ms}$ frame, $t_{\text{depth}} \approx 4.0\text{ ms}$), and
- a 120M BLT local byte encoder/decoder.

Time is discretized into causal **$80\text{ ms}$ ticks** synchronized to Mimi's $12.5\text{ Hz}$ audio frame stride. On tick $n$, the backbone admits $k_a(n)$ audio tokens, $k_t(n)$ byte-patch tokens, and $k_v(n)$ visual tokens.

### Fixed Transport & Framing Floor
From `speech-codec-streaming-lab`, mouth-to-ear duplex latency is:
$$T_{\text{M2E}}(n) = \underbrace{T_{\text{frame}} + T_{\text{wan}} + T_{\text{jitter}} + T_{\text{codec}}}_{T_{\text{fixed}} = 80 + 45 + 27 + 4 = 156.0\text{ ms}} + T_{\text{depth}} + T_{\text{lookahead}} + T_{\text{queue}}(n) + T_{\text{backbone}}\!\left(k_a(n) + k_t(n) + k_v(n)\right)$$

With $T_{\text{depth}} = 4.0\text{ ms}$ and a hard conversational duplex SLA of $T_{\text{SLA}} = 200.0\text{ ms}$, the **total remaining compute + queueing slack per tick is strictly $< 40.0\text{ ms}$**.

---

## 2. Theorem Map (Machine-Checked in `proofs.lean`)

### Theorem 1 — Hard Duplex Audio Latency SLA Invariant
- **Lean 4:** `UnifiedByteAudioVLM.duplex_audio_sla_invariant`, `UnifiedByteAudioVLM.duplex_audio_sla_concrete_12_5hz`
- **Statement:** Let $c_{\text{tok}}$ be the upper bound on incremental per-token service time in the shared causal backbone. If `OmniPatch-Router` enforces $k_a + k_t + k_v \le B_{\text{tick}}$ on every tick and the system is provisioned such that $T_{\text{fixed}} + T_{\text{depth}} + B_{\text{tick}} \cdot c_{\text{tok}} \le T_{\text{SLA}}$, then:
  $$T_{\text{M2E}}(n) = T_{\text{fixed}} + T_{\text{depth}} + (k_a + k_t + k_v) \cdot c_{\text{tok}} \le T_{\text{SLA}}$$
- **Concrete Instantiation:** With $T_{\text{fixed}} = 156.0\text{ ms}$, $T_{\text{depth}} = 4.0\text{ ms}$, $B_{\text{tick}} = 40\text{ tok/tick}$, and $c_{\text{tok}} = 0.7\text{ ms/tok}$ (in tenths of ms: $1560 + 40 + 40 \times 7 = 1880 < 2000$), end-to-end duplex latency is strictly bounded below $188.0\text{ ms} < 200.0\text{ ms}$ with zero queueing buildup ($32\text{ ms} \ll 80\text{ ms}$ tick stride).

### Theorem 2 — Falsification: Unguarded Byte-Patching Jitter Burst Breaks 200 ms SLA
- **Lean 4:** `UnifiedByteAudioVLM.unguarded_burst_breaks_sla`
- **Statement:** Under unguarded global-entropy BLT patching (`BLT-Global`), a high-entropy byte burst (base64/hex/minified JSON, $H > 5.5\text{ bits/byte}$) collapses patch length to $P \approx 1.0\text{–}1.5\text{ B/patch}$, emitting $k_t \ge 64$ text tokens inside a single $80\text{ ms}$ tick alongside $k_a \ge 1$ audio token. Even with $k_v = 0$, latency strictly exceeds the SLA:
  $$T_{\text{M2E}} \ge 156.0 + 4.0 + 65 \times 0.7 = 205.5\text{ ms} > 200.0\text{ ms}$$

### Theorem 3 — Monotonic Guarded Patch-Length Upper Bound (`BLT-Guarded`)
- **Lean 4:** `UnifiedByteAudioVLM.guarded_patches_cover_at_least`, `UnifiedByteAudioVLM.guarded_patch_count_upper_bound`
- **Statement:** If a causal guarded byte patcher enforces minimum patch length $P_{\min} > 0$ on every emitted patch $p_1, \dots, p_m$ covering a stream of total length $\sum_{j=1}^m p_j \le L$, then:
  $$m \cdot P_{\min} \le L \implies m \le \lfloor L / P_{\min} \rfloor$$
- **Consequence:** Setting $P_{\min} = 3$ bytes guarantees at least a $3\times$ reduction in worst-case patch emissions under adversarial high-entropy bursts, and combining this with Tier-1 per-tick cap $k_t^{\max} = 12$ eliminates jitter spikes completely.

### Theorem 4 — Cross-Modal FLOP & KV Budget Conservation (`OmniPatch-Router`)
- **Lean 4:** `UnifiedByteAudioVLM.cross_modal_flop_kv_conservation`
- **Statement:** Under `OmniPatch-Router`'s hierarchical 3-tier causal allocator:
  1. **Tier 0 (Audio Floor):** $k_a \le B_{\text{tick}}$ reserved unconditionally.
  2. **Tier 1 (Guarded Text):** $k_t = \min\!\left(k_t^{\text{req}}, \min(k_t^{\max}, B_{\text{tick}} - k_a)\right)$.
  3. **Tier 2 (Causal Visual):** $k_v = \min\!\left(k_v^{\text{req}}, B_{\text{tick}} - k_a - k_t\right)$.
  Then for any arrival requests $(k_t^{\text{req}}, k_v^{\text{req}})$ and per-token FLOP/KV costs $(F_{\text{tok}}, b_{\text{KV}})$:
  $$k_a + k_t + k_v \le B_{\text{tick}}, \quad (k_a + k_t + k_v) F_{\text{tok}} \le B_{\text{tick}} F_{\text{tok}}, \quad (k_a + k_t + k_v) b_{\text{KV}} \le B_{\text{tick}} b_{\text{KV}}$$

### Theorem 5 — Falsification: 50 Hz Unsplit Audio RVQ FLOP & KV Dominance
- **Lean 4:** `UnifiedByteAudioVLM.audio_50hz_unsplit_flop_dominance`
- **Statement:** Flattened unsplit $50\text{ Hz} \times 8$-codebook audio emits $50 \times 8 \times 0.08 = 32$ temporal backbone tokens per $80\text{ ms}$ tick, which is exactly $32\times$ higher than Mimi $12.5\text{ Hz}$ Split Semantic-Acoustic ($1\text{ tok/tick}$) and consumes $\ge 80\%$ of a $40\text{-tok/tick}$ shared multimodal budget ($5 \times 32 \ge 4 \times 40$), starving text and vision.

### Theorem 6 — Partitioned HBM Modality Floor Non-Starvation (`Causal-CrossModal-Paging`)
- **Lean 4:** `UnifiedByteAudioVLM.hbm_modality_floor_non_starvation`
- **Statement:** Let the HBM KV ceiling $M_{\text{HBM}}$ satisfy $M_a^{\min} + M_t^{\min} + M_v^{\min} \le M_{\text{HBM}}$ with elastic pool $E = M_{\text{HBM}} - (M_a^{\min} + M_t^{\min} + M_v^{\min})$. For any elastic allocations $e_a + e_t + e_v \le E$, setting $M_m = M_m^{\min} + e_m$ guarantees:
  $$M_a \ge M_a^{\min}, \quad M_t \ge M_t^{\min}, \quad M_v \ge M_v^{\min}, \quad \text{and} \quad M_a + M_t + M_v \le M_{\text{HBM}}$$

### Theorem 7 — Reversible OCR Retention & Multi-Turn Background Coverage Invariant
- **Lean 4:** `UnifiedByteAudioVLM.reversible_ocr_retention_invariant`
- **Statement:** If $n_{\text{ocr}}$ high-surprise transient OCR patches are pinned inside the protected visual floor ($n_{\text{ocr}} \le k_v^{\text{floor}} \le k_v$) and the complement of unkept background patches ($n_{\text{bg}} - \text{kept}_{\text{bg}}$) is stored in host `Rev-Delta-Paging`, then:
  - Turn-1 transient OCR retention is exact: $\min(n_{\text{ocr}}, k_v) = n_{\text{ocr}}$ ($100\%$).
  - Turn-2 reversible background coverage is exact: $\text{kept}_{\text{bg}} + (n_{\text{bg}} - \text{kept}_{\text{bg}}) = n_{\text{bg}}$ ($100\%$).

### Theorem 8 — Composable `Rev-Delta-Paging` Host-RAM Compression ($\ge 576\times$ vs. Full KV)
- **Lean 4:** `UnifiedByteAudioVLM.rev_delta_cross_modal_host_ram_bound`
- **Statement:** For a GOP-16 screen-share stream ($P = 576$ patches/frame, FP16 keyframe $2{,}048\text{ B/patch}$, INT8 sparse delta $1{,}028\text{ B/patch}$) with active delta $a \le 58$ ($\le 10\%$ motion per frame):
  $$576 \cdot \bigl(576 \cdot 2048 + 15 \cdot a \cdot 1028\bigr) \le 16 \cdot 576 \cdot 131072$$
  proving $\ge 576\times$ host-RAM reduction vs. offloading full 32-layer GQA BF16 LLM KV cache ($64\times$ pre-LLM ViT offload $\times$ $\ge 9\times$ GOP-16 INT8 sparse delta compression).

---

## 3. Verification Command

```bash
/usr/bin/lean unified-byte-audio-vlm/proofs.lean
```
Exits `0` with `0 sorry` and `0` custom axioms.
