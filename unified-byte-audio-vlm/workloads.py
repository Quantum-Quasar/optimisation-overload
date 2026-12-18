"""Deterministic multimodal streaming workload generator for Frontier #10.

Simulates real-time 80 ms ticks (12.5 Hz) combining:
  1. Continuous duplex speech audio frames (24 kHz -> 12.5 Hz Mimi or 50 Hz unsplit RVQ).
  2. Screen-share visual frames (1 FPS = every 12-13 ticks, 24x24 = 576 ViT patches/frame)
     with transient 1-frame OCR events (stack traces, error codes) and persistent
     multi-turn background UI regions needed for Turn-2 queries.
  3. Interleaved text/code/log byte streams with realistic next-byte entropy profiles:
     - Normal prose / Python code (entropy 1.2 - 3.8 bits/byte)
     - High-entropy bursts (base64 tokens, SHA-256 hex hashes, minified JSON logs;
       entropy 5.8 - 7.6 bits/byte) that trigger unguarded BLT 1-byte collapse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass
class VisualFrame:
    """One screen-share frame with 576 patches (24x24 grid)."""
    frame_id: int
    tick_idx: int
    n_patches: int
    # Per-patch normalized visual features (n_patches, d_feat) for submodular diversity
    features: np.ndarray
    # Per-patch information-theoretic surprise / high-frequency OCR score
    surprise: np.ndarray
    # Boolean masks for ground-truth evaluation
    ocr_mask: np.ndarray          # Transient 1-frame OCR patches (e.g., error code / stack trace)
    bg_needle_mask: np.ndarray    # Persistent background UI patches queried in Turn-2
    delta_active_mask: np.ndarray # Patches that changed vs. GOP keyframe (for Rev-Delta-Paging)


@dataclass
class ByteChunk:
    """Raw UTF-8 byte stream arriving during a single 80 ms tick."""
    tick_idx: int
    raw_bytes: bytes
    byte_entropies: np.ndarray    # Next-byte Shannon entropy H(b_i | b_<i) in bits
    is_high_entropy_burst: bool
    is_code_syntax_critical: bool # High-entropy identifiers / punctuation in code


@dataclass
class TickEvent:
    """All multimodal inputs arriving at 80 ms tick `tick_idx`."""
    tick_idx: int
    has_audio: bool
    jitter_ms: float              # Simulated network jitter realization for this tick
    byte_chunk: ByteChunk
    visual_frame: VisualFrame | None = None


@dataclass
class MultimodalWorkload:
    """A complete deterministic multimodal streaming session."""
    name: str
    description: str
    n_ticks: int
    ticks: List[TickEvent]
    turn2_query_frames: List[int] = field(default_factory=list)


def _make_byte_chunk(
    rng: np.random.Generator,
    tick_idx: int,
    n_bytes: int,
    mode: str,
) -> ByteChunk:
    """Generate realistic UTF-8 bytes and calibrated next-byte entropy profile."""
    if n_bytes == 0:
        return ByteChunk(
            tick_idx=tick_idx,
            raw_bytes=b"",
            byte_entropies=np.zeros(0, dtype=np.float64),
            is_high_entropy_burst=False,
            is_code_syntax_critical=False,
        )

    if mode == "high_entropy_burst":
        # Base64 / SHA-256 hex / minified JSON payload: nearly every byte has H > 5.5 bits
        alphabet = b"0123456789abcdefABCDEFGHIJKLMNOPQRSTUVWXYZ+/="
        idx = rng.integers(0, len(alphabet), size=n_bytes)
        raw = bytes(alphabet[i] for i in idx)
        ent = rng.uniform(5.6, 7.6, size=n_bytes)
        return ByteChunk(
            tick_idx=tick_idx,
            raw_bytes=raw,
            byte_entropies=ent,
            is_high_entropy_burst=True,
            is_code_syntax_critical=False,
        )
    elif mode == "code":
        # Python/C++ code: periodic entropy spikes at identifier starts & operators (~every 5-7 B)
        snippet = b"def route_tick(k_a, k_t, k_v): return min(k_a+k_t+k_v, 40)\n"
        reps = (n_bytes // len(snippet)) + 1
        raw = (snippet * reps)[:n_bytes]
        ent = rng.uniform(0.9, 2.4, size=n_bytes)
        # Entropy spikes at word/symbol boundaries
        for i in range(n_bytes):
            if i == 0 or raw[i - 1] in b" (,_:=+\n":
                ent[i] = float(rng.uniform(4.2, 5.8))
        return ByteChunk(
            tick_idx=tick_idx,
            raw_bytes=raw,
            byte_entropies=ent,
            is_high_entropy_burst=False,
            is_code_syntax_critical=True,
        )
    else:
        # Conversational prose / transcript
        snippet = b"the streaming audio and screen share stay synchronized under two hundred ms "
        reps = (n_bytes // len(snippet)) + 1
        raw = (snippet * reps)[:n_bytes]
        ent = rng.uniform(0.8, 2.2, size=n_bytes)
        for i in range(n_bytes):
            if i == 0 or raw[i - 1] == ord(" "):
                ent[i] = float(rng.uniform(3.8, 5.2))
        return ByteChunk(
            tick_idx=tick_idx,
            raw_bytes=raw,
            byte_entropies=ent,
            is_high_entropy_burst=False,
            is_code_syntax_critical=False,
        )


def _make_visual_frame(
    rng: np.random.Generator,
    frame_id: int,
    tick_idx: int,
    base_bg_features: np.ndarray,
    has_transient_ocr: bool,
    n_patches: int = 576,
    d_feat: int = 16,
) -> VisualFrame:
    """Generate a 24x24 screen-share frame with transient OCR and persistent UI background."""
    # Start from persistent GOP background + tiny sensor noise
    features = base_bg_features.copy() + rng.normal(0.0, 0.02, size=(n_patches, d_feat))
    surprise = rng.uniform(0.05, 0.25, size=n_patches)

    ocr_mask = np.zeros(n_patches, dtype=bool)
    bg_needle_mask = np.zeros(n_patches, dtype=bool)
    delta_active_mask = np.zeros(n_patches, dtype=bool)

    # Persistent Turn-2 background UI needle (8 patches in left sidebar)
    bg_indices = np.arange(24, 32)
    bg_needle_mask[bg_indices] = True

    # Static low-surprise UI chrome (e.g., toolbar icons) that fools naive frame-independent saliency
    chrome_indices = np.arange(0, 20)
    surprise[chrome_indices] = rng.uniform(0.30, 0.45, size=len(chrome_indices))

    # Active delta region (~7-9% of frame changes on typical screen-share tick, <= 50 patches)
    active_count = 36
    active_start = 200 + (frame_id % 5) * 10
    active_indices = np.arange(active_start, active_start + active_count)
    features[active_indices] += rng.normal(0.0, 0.45, size=(active_count, d_feat))
    delta_active_mask[active_indices] = True
    surprise[active_indices] = rng.uniform(0.35, 0.60, size=active_count)

    if has_transient_ocr:
        # 10 transient 1-frame OCR patches (terminal stack trace / error dialog)
        ocr_indices = np.arange(310, 320)
        ocr_mask[ocr_indices] = True
        delta_active_mask[ocr_indices] = True
        # Distinct high-frequency visual signature + high spatio-temporal surprise
        features[ocr_indices] = rng.normal(2.5, 0.3, size=(len(ocr_indices), d_feat))
        surprise[ocr_indices] = rng.uniform(0.88, 0.99, size=len(ocr_indices))

    # L2-normalize features for cosine similarity in ST-Submod-VLM
    norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-8
    features = features / norms

    return VisualFrame(
        frame_id=frame_id,
        tick_idx=tick_idx,
        n_patches=n_patches,
        features=features,
        surprise=surprise,
        ocr_mask=ocr_mask,
        bg_needle_mask=bg_needle_mask,
        delta_active_mask=delta_active_mask,
    )


def build_workloads(seed: int = 2026) -> List[MultimodalWorkload]:
    """Build 3 deterministic multimodal streaming workloads for Wave 16 Frontier #10."""
    rng = np.random.default_rng(seed)
    workloads: List[MultimodalWorkload] = []

    # Shared base background features (24x24 = 576 patches, d=16)
    base_bg = rng.normal(0.0, 1.0, size=(576, 16))
    # Cluster background into 6 smooth UI regions
    for c in range(6):
        center = rng.normal(0.0, 1.0, size=(1, 16))
        base_bg[c * 96 : (c + 1) * 96] = center + rng.normal(0.0, 0.08, size=(96, 16))

    # Workload 1: Mixed Voice + Live Coding + Screen-Share OCR (10 seconds = 125 ticks)
    ticks_w1: List[TickEvent] = []
    frame_id = 0
    for t in range(125):
        jitter = float(np.clip(rng.gamma(shape=2.25, scale=12.0 / 2.25), 2.0, 32.0))
        mode = "code" if (t % 3 != 0) else "prose"
        n_bytes = int(rng.integers(24, 48))
        bc = _make_byte_chunk(rng, t, n_bytes, mode)
        vf = None
        if t % 12 == 0:  # ~1 FPS screen share (11 frames)
            has_ocr = (frame_id in {2, 5, 8})
            vf = _make_visual_frame(rng, frame_id, t, base_bg, has_transient_ocr=has_ocr)
            frame_id += 1
        ticks_w1.append(TickEvent(tick_idx=t, has_audio=True, jitter_ms=jitter, byte_chunk=bc, visual_frame=vf))
    workloads.append(
        MultimodalWorkload(
            name="mixed_voice_code_screenshare",
            description="10s live pair-programming: 12.5Hz duplex voice + 1 FPS screen-share OCR + Python code",
            n_ticks=125,
            ticks=ticks_w1,
            turn2_query_frames=[0, 4, 9],
        )
    )

    # Workload 2: Adversarial High-Entropy Log Burst + Voice + Transient OCR (10s = 125 ticks)
    ticks_w2: List[TickEvent] = []
    frame_id = 0
    for t in range(125):
        jitter = float(np.clip(rng.gamma(shape=2.25, scale=12.0 / 2.25), 2.0, 32.0))
        # Periodic base64/hex compiler/trace bursts (72-96 bytes in a single 80 ms tick)
        if 20 <= t < 35 or 70 <= t < 85:
            mode = "high_entropy_burst"
            n_bytes = int(rng.integers(76, 96))
        else:
            mode = "code"
            n_bytes = int(rng.integers(20, 40))
        bc = _make_byte_chunk(rng, t, n_bytes, mode)
        vf = None
        if t % 12 == 0:
            has_ocr = (frame_id in {1, 3, 6, 9})
            vf = _make_visual_frame(rng, frame_id, t, base_bg, has_transient_ocr=has_ocr)
            frame_id += 1
        ticks_w2.append(TickEvent(tick_idx=t, has_audio=True, jitter_ms=jitter, byte_chunk=bc, visual_frame=vf))
    workloads.append(
        MultimodalWorkload(
            name="high_entropy_burst_duplex_ocr",
            description="10s adversarial trace/base64 burst + duplex voice + transient 1-frame OCR",
            n_ticks=125,
            ticks=ticks_w2,
            turn2_query_frames=[1, 5, 8],
        )
    )

    # Workload 3: Long Multi-Turn Screen-Share Session (20s = 250 ticks, 20 frames)
    ticks_w3: List[TickEvent] = []
    frame_id = 0
    for t in range(250):
        jitter = float(np.clip(rng.gamma(shape=2.25, scale=12.0 / 2.25), 2.0, 32.0))
        mode = "code" if (t % 2 == 0) else "prose"
        n_bytes = int(rng.integers(28, 52))
        bc = _make_byte_chunk(rng, t, n_bytes, mode)
        vf = None
        if t % 12 == 0:
            has_ocr = (frame_id in {3, 7, 11, 15, 19})
            vf = _make_visual_frame(rng, frame_id, t, base_bg, has_transient_ocr=has_ocr)
            frame_id += 1
        ticks_w3.append(TickEvent(tick_idx=t, has_audio=True, jitter_ms=jitter, byte_chunk=bc, visual_frame=vf))
    workloads.append(
        MultimodalWorkload(
            name="long_multiturn_screenshare",
            description="20s multi-turn screen-share + voice + code testing HBM paging & Turn-2 rehydration",
            n_ticks=250,
            ticks=ticks_w3,
            turn2_query_frames=[0, 5, 10, 15, 18],
        )
    )

    return workloads
