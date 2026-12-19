"""Modality-specific engines unified in UniDyn-TokenFree:
1. BLT guarded monotonic byte patching + closed-form crossover P*.
2. Mimi 12.5 Hz / Q=8 split semantic-acoustic RVQ + Depth Transformer.
3. ST-Submod-VLM + Rev-Delta-Paging reversible visual token store.
"""

import math
from typing import Dict, List, Tuple

from config import BACKBONE, MODALITY, BackboneSpec, ModalityConstants


def build_synthetic_byte_stream(
    length: int,
    entropy_bits: float,
    is_base64: bool = False,
    seed: int = 42,
) -> Tuple[bytes, List[float]]:
    """Generate a deterministic synthetic byte stream and per-byte entropy profile."""
    if is_base64:
        alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        raw = bytes(alphabet[(i * 37 + seed * 13 + (i // 7) * 5) % 64] for i in range(length))
        # High sustained entropy plateau (around 3.46 bits/byte) with small jitter
        ent = [entropy_bits + 0.18 * math.sin(i * 0.7 + seed) for i in range(length)]
        return raw, ent

    # Structured prose/code + UTF-8 multibyte pattern
    phrase = (
        "def compute_kkt(b, floors): return max(floors, b * 0.5) # 2026 \u0928\u092e\u0938\u094d\u0924\u0947\n"
    ).encode("utf-8")
    repeats = (length // len(phrase)) + 1
    raw = (phrase * repeats)[:length]
    ent: List[float] = []
    for i, b in enumerate(raw):
        # Simulate entropy spikes at word/code boundaries, low inside words/whitespace
        if b in (ord(" "), ord("\n")):
            e = 0.65
        elif b >= 0x80:
            e = entropy_bits + 0.55 if (i % 3 == 0) else 0.90
        elif i > 0 and raw[i - 1] in (ord(" "), ord("("), ord("\n"), ord("=")):
            e = entropy_bits + 1.15
        else:
            e = max(0.35, entropy_bits - 0.85)
        ent.append(e)
    return raw, ent


def patch_monotonic_relative(
    data: bytes,
    entropies: List[float],
    min_patch: int = MODALITY.blt_min_patch,
    max_patch: int = MODALITY.blt_max_patch,
    rel_threshold: float = MODALITY.blt_rel_threshold_bits,
) -> List[bytes]:
    """Guarded monotonic-relative entropy byte patcher (lossless round-trip).

    Guarantees min_patch <= len(p) <= max_patch for every non-final patch,
    so total patches <= ceil(len(data) / min_patch).
    """
    n = len(data)
    if n == 0:
        return []
    patches: List[bytes] = []
    start = 0
    for i in range(1, n):
        cur_len = i - start
        if cur_len < min_patch:
            continue
        delta_h = entropies[i] - entropies[i - 1]
        if cur_len >= max_patch or delta_h > rel_threshold:
            patches.append(data[start:i])
            start = i
    if start < n:
        patches.append(data[start:n])
    return patches


def patch_unguarded_global(
    data: bytes,
    entropies: List[float],
    global_threshold: float = MODALITY.blt_global_threshold_bits,
) -> List[bytes]:
    """Naive unguarded global-threshold BLT patcher (collapses on base64/hex)."""
    n = len(data)
    if n == 0:
        return []
    patches: List[bytes] = []
    start = 0
    for i in range(1, n):
        if entropies[i] > global_threshold:
            patches.append(data[start:i])
            start = i
    if start < n:
        patches.append(data[start:n])
    return patches


def patch_fixed_stride(data: bytes, stride: int = 6) -> Tuple[List[bytes], float]:
    """Fixed-stride byte patcher; also returns fraction of patches with broken UTF-8."""
    patches = [data[i : i + stride] for i in range(0, len(data), stride)]
    broken = 0
    for p in patches:
        try:
            p.decode("utf-8")
        except UnicodeDecodeError:
            broken += 1
    return patches, (broken / len(patches) if patches else 0.0)


def exact_blt_crossover_patch_size(
    backbone: BackboneSpec = BACKBONE,
    seq_bytes: int = 4096,
) -> float:
    """Closed-form P* where BLT FLOPs/byte equals BPE-128K FLOPs/byte.

    From byte-latent-tokenizer-lab:
      A * u^2 + F_lin * u - (F_bpe - F_local) = 0,  P* = 1 / u*.
    """
    f_lin = 2.0 * backbone.backbone_params
    a_quad = 4.0 * backbone.num_layers * backbone.d_model * seq_bytes
    f_local = backbone.local_enc_dec_flops_per_byte
    # BPE per-byte FLOPs (linear + quadratic + LM head)
    c = backbone.bpe_bytes_per_token
    f_lm_head = 2.0 * backbone.d_model * backbone.bpe_vocab_size
    f_bpe = (f_lin + f_lm_head) / c + a_quad / (c * c)
    rhs = f_bpe - f_local
    disc = f_lin * f_lin + 4.0 * a_quad * rhs
    return (2.0 * a_quad) / (-f_lin + math.sqrt(disc))


def audio_tokens_and_kv(
    seconds: float,
    hz: float,
    num_codebooks: int,
    use_depth_transformer: bool,
    backbone: BackboneSpec = BACKBONE,
) -> Dict[str, float]:
    """Compute global-backbone audio token count, KV cache (MiB), and phoneme acc proxy."""
    temporal_steps = int(round(seconds * hz))
    if use_depth_transformer:
        global_tokens = temporal_steps
    else:
        global_tokens = temporal_steps * num_codebooks

    kv_mib = (global_tokens * backbone.kv_bytes_per_token) / (1024.0 * 1024.0)
    # Semantic RVQ-1 phoneme probe accuracy curve grounded in speech-codec-streaming-lab
    if hz >= 12.0 and num_codebooks >= 4:
        phoneme_acc = MODALITY.mimi_semantic_acc
    elif hz >= 8.0:
        phoneme_acc = 0.90 + 0.06 * ((hz - 8.0) / 4.0)
    elif hz >= 4.0:
        phoneme_acc = 0.62 + 0.28 * ((hz - 4.0) / 4.0)
    else:
        phoneme_acc = max(0.20, 0.62 * (hz / 4.0))

    return {
        "global_tokens": float(global_tokens),
        "kv_mib": kv_mib,
        "phoneme_acc": phoneme_acc,
        "frame_stride_ms": 1000.0 / max(hz, 1e-6),
    }


def rev_delta_paging_dram_mb(
    video_frames: int,
    patches_per_frame: int = BACKBONE.vit_patches_per_frame,
    gop_size: int = BACKBONE.gop_size,
    rho_delta: float = MODALITY.st_submod_delta_density,
    int8_deltas: bool = True,
    backbone: BackboneSpec = BACKBONE,
) -> Dict[str, float]:
    """Compute host DRAM for Rev-Delta-Paging vs raw ViT offload vs full LLM KV."""
    total_patches = video_frames * patches_per_frame
    raw_vit_mb = (total_patches * backbone.vit_raw_bytes_per_token) / (1024.0 * 1024.0)
    full_kv_mb = (total_patches * backbone.kv_bytes_per_token) / (1024.0 * 1024.0)

    num_keyframes = math.ceil(video_frames / gop_size)
    num_delta_frames = max(0, video_frames - num_keyframes)
    b_k = backbone.vit_raw_bytes_per_token
    b_delta = backbone.vit_dim * (MODALITY.st_submod_int8_bytes if int8_deltas else MODALITY.st_submod_fp16_bytes)
    delta_bytes = num_delta_frames * patches_per_frame * rho_delta * b_delta
    paged_mb = (num_keyframes * patches_per_frame * b_k + delta_bytes) / (1024.0 * 1024.0)

    return {
        "paged_dram_mb": paged_mb,
        "raw_vit_mb": raw_vit_mb,
        "full_kv_mb": full_kv_mb,
        "cr_vs_raw_vit": raw_vit_mb / max(paged_mb, 1e-9),
        "cr_vs_full_kv": full_kv_mb / max(paged_mb, 1e-9),
    }


def st_submod_peak_sim_mb(
    total_patches: int,
    window_t: int = MODALITY.st_submod_window_t,
    landmarks: int = MODALITY.st_submod_landmarks,
    patches_per_frame: int = BACKBONE.vit_patches_per_frame,
) -> Dict[str, float]:
    """Peak similarity matrix RAM for block-local ST-Submod-VLM vs exact O(N^2)."""
    exact_mb = (total_patches * total_patches * 4.0) / (1024.0 * 1024.0)
    block_n = min(total_patches, window_t * patches_per_frame)
    local_mb = (block_n * landmarks * 4.0) / (1024.0 * 1024.0)
    return {
        "exact_n2_mb": exact_mb,
        "block_local_mb": local_mb,
        "mem_reduction_x": exact_mb / max(local_mb, 1e-9),
    }
