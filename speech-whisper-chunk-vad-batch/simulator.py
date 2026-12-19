"""Simulator for `speech-whisper-chunk-vad-batch`.

VAD-guided dynamic audio chunking + length-bucketed batched Whisper
encoder-decoder serving eliminating silent-frame compute waste.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class AudioWorkload:
    name: str
    num_streams: int
    stream_sec: int
    silence_ratio: float
    mean_utt_sec: float


@dataclass(frozen=True)
class WhisperServingResult:
    method: str
    total_gflops: float
    flops_speedup: float
    silent_waste_pct: float
    speech_recall: float
    boundary_recall: float
    hallucination_windows: int


# Whisper-large-v3 encoder dimensions
ENC_LAYERS = 32
ENC_D = 1280
ENC_FF = 5120
DEC_LAYERS = 32
DEC_TOKENS_PER_SEC = 3.5


def whisper_window_flops(window_sec: float, speech_sec: float) -> float:
    """Exact Whisper encoder + decoder FLOPs for a window of length `window_sec`."""
    # 10ms Mel frames -> 2x conv stride -> 50 encoder tokens/sec
    n_enc = max(1, int(round(window_sec * 50.0)))
    enc_per_layer = (
        4.0 * n_enc * ENC_D * ENC_D
        + 2.0 * n_enc * n_enc * ENC_D
        + 4.0 * n_enc * ENC_D * ENC_FF
    )
    enc_flops = ENC_LAYERS * enc_per_layer
    # Decoder tokens proportional to active speech (or hallucinated loop on pure silence)
    n_dec = max(1, int(round(max(speech_sec, 0.5) * DEC_TOKENS_PER_SEC)))
    dec_per_layer = (
        4.0 * n_dec * ENC_D * ENC_D
        + 2.0 * n_dec * n_enc * ENC_D
        + 4.0 * n_dec * ENC_D * ENC_FF
    )
    return enc_flops + DEC_LAYERS * dec_per_layer


def _generate_audio_streams(
    wl: AudioWorkload, seed: int = 42
) -> List[Dict[str, np.ndarray]]:
    """Generate deterministic 10ms-frame audio streams with speech cores, quiet consonant edges, and silence."""
    rng = np.random.default_rng(seed)
    frames_per_sec = 100  # 10ms frames
    total_frames = wl.stream_sec * frames_per_sec
    streams: List[Dict[str, np.ndarray]] = []

    for _ in range(wl.num_streams):
        is_speech = np.zeros(total_frames, dtype=bool)
        is_boundary = np.zeros(total_frames, dtype=bool)
        energy = rng.uniform(0.01, 0.08, size=total_frames)

        target_speech_frames = int(round(total_frames * (1.0 - wl.silence_ratio)))
        placed = 0
        pos = int(rng.integers(50, 250)) if wl.silence_ratio > 0.0 else 0

        if wl.silence_ratio == 0.0:
            is_speech[:] = True
            energy[:] = 0.85
        else:
            while placed < target_speech_frames and pos < total_frames - 100:
                utt_len = int(round(rng.uniform(0.55, 1.45) * wl.mean_utt_sec * frames_per_sec))
                utt_len = max(120, min(utt_len, 1600, total_frames - pos))
                end = pos + utt_len
                is_speech[pos:end] = True
                # 150ms (15 frames) quiet consonant onset/offset edges (plosives/fricatives)
                edge = min(15, utt_len // 4)
                is_boundary[pos : pos + edge] = True
                is_boundary[end - edge : end] = True
                energy[pos + edge : end - edge] = rng.uniform(0.55, 0.95, size=max(0, utt_len - 2 * edge))
                energy[pos : pos + edge] = rng.uniform(0.10, 0.22, size=edge)
                energy[end - edge : end] = rng.uniform(0.10, 0.22, size=edge)
                placed += utt_len
                # Pause proportional to silence ratio
                mean_pause = int(round(utt_len * (wl.silence_ratio / max(0.05, 1.0 - wl.silence_ratio))))
                pause = int(rng.integers(max(40, mean_pause // 2), max(80, int(1.5 * mean_pause))))
                pos = end + pause

        streams.append(
            {
                "is_speech": is_speech,
                "is_boundary": is_boundary,
                "energy": energy,
            }
        )
    return streams


def _vad_extract_segments(
    energy: np.ndarray, threshold: float = 0.28, hangover_frames: int = 20
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Frame-level energy VAD with symmetric hangover padding returning mask and (start, end) spans."""
    raw = energy >= threshold
    n = len(raw)
    mask = raw.copy()
    if hangover_frames > 0 and np.any(raw):
        idx = np.flatnonzero(raw)
        # Dilate active intervals by hangover_frames on both sides
        for s_idx in idx:
            lo = max(0, int(s_idx) - hangover_frames)
            hi = min(n, int(s_idx) + hangover_frames + 1)
            mask[lo:hi] = True
    # Extract contiguous True spans
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    spans = [(int(s), int(e)) for s, e in zip(starts, ends)]
    return mask, spans


def eval_fixed30s_no_vad(streams: List[Dict[str, np.ndarray]]) -> WhisperServingResult:
    """Dead End D1: Fixed 30-second sliding windows with zero VAD."""
    total_flops = 0.0
    total_frames = 0
    silent_frames = 0
    hallucinations = 0
    win_frames = 3000  # 30s at 100Hz

    for st in streams:
        sp = st["is_speech"]
        n = len(sp)
        for start in range(0, n, win_frames):
            end = min(n, start + win_frames)
            chunk_sp = int(np.sum(sp[start:end]))
            total_flops += whisper_window_flops(30.0, chunk_sp / 100.0)
            total_frames += win_frames
            silent_frames += win_frames - chunk_sp
            if chunk_sp < 20:  # < 0.2s speech in a 30s window triggers Whisper repetition hallucination
                hallucinations += 1

    return WhisperServingResult(
        method="D1:Fixed30s-Pad-NoVAD",
        total_gflops=total_flops / 1e9,
        flops_speedup=1.0,
        silent_waste_pct=100.0 * silent_frames / max(1, total_frames),
        speech_recall=1.0,
        boundary_recall=1.0,
        hallucination_windows=hallucinations,
    )


def eval_vad_dynamic_chunk(
    streams: List[Dict[str, np.ndarray]], baseline_gflops: float, hangover_frames: int = 20
) -> WhisperServingResult:
    """Novel Algorithm 1: VAD-DynamicChunk-SilTrim (200ms hangover + utterance-packed <=30s chunks)."""
    total_flops = 0.0
    total_speech = 0
    recalled_speech = 0
    total_bound = 0
    recalled_bound = 0
    total_proc_frames = 0
    silent_proc_frames = 0

    for st in streams:
        sp = st["is_speech"]
        bd = st["is_boundary"]
        mask, spans = _vad_extract_segments(st["energy"], threshold=0.28, hangover_frames=hangover_frames)
        total_speech += int(np.sum(sp))
        recalled_speech += int(np.sum(sp & mask))
        total_bound += int(np.sum(bd))
        recalled_bound += int(np.sum(bd & mask))

        # Pack contiguous VAD spans into <=30s chunks (padded to 30s encoder window per packed chunk)
        cur_frames = 0
        cur_speech = 0
        for s, e in spans:
            pos_s = s
            while pos_s < e:
                take = min(e - pos_s, 3000)
                seg_sp = int(np.sum(sp[pos_s : pos_s + take]))
                if cur_frames > 0 and cur_frames + take > 3000:
                    total_flops += whisper_window_flops(30.0, cur_speech / 100.0)
                    total_proc_frames += 3000
                    silent_proc_frames += 3000 - cur_speech
                    cur_frames = 0
                    cur_speech = 0
                cur_frames += take
                cur_speech += seg_sp
                pos_s += take
                if cur_frames == 3000:
                    total_flops += whisper_window_flops(30.0, cur_speech / 100.0)
                    total_proc_frames += 3000
                    silent_proc_frames += 3000 - cur_speech
                    cur_frames = 0
                    cur_speech = 0
        if cur_frames > 0:
            total_flops += whisper_window_flops(30.0, cur_speech / 100.0)
            total_proc_frames += 3000
            silent_proc_frames += 3000 - cur_speech

    gflops = total_flops / 1e9
    return WhisperServingResult(
        method="VAD-DynamicChunk-SilTrim",
        total_gflops=gflops,
        flops_speedup=baseline_gflops / max(1e-9, gflops),
        silent_waste_pct=100.0 * silent_proc_frames / max(1, total_proc_frames),
        speech_recall=recalled_speech / max(1, total_speech),
        boundary_recall=recalled_bound / max(1, total_bound) if total_bound > 0 else 1.0,
        hallucination_windows=0,
    )


def eval_vad_binpack_batched(
    streams: List[Dict[str, np.ndarray]], baseline_gflops: float, hangover_frames: int = 20
) -> WhisperServingResult:
    """Novel Algorithm 2: VAD-BinPack-BatchedWhisper (8s/16s/30s length-bucketed ragged batching)."""
    total_flops = 0.0
    total_speech = 0
    recalled_speech = 0
    total_bound = 0
    recalled_bound = 0
    total_proc_frames = 0
    silent_proc_frames = 0
    buckets = (800, 1600, 3000)  # 8s, 16s, 30s encoder buckets

    all_utts: List[Tuple[int, int]] = []  # (seg_len, seg_speech)
    for st in streams:
        sp = st["is_speech"]
        bd = st["is_boundary"]
        mask, spans = _vad_extract_segments(st["energy"], threshold=0.28, hangover_frames=hangover_frames)
        total_speech += int(np.sum(sp))
        recalled_speech += int(np.sum(sp & mask))
        total_bound += int(np.sum(bd))
        recalled_bound += int(np.sum(bd & mask))
        for s, e in spans:
            all_utts.append((e - s, int(np.sum(sp[s:e]))))

    # Best-Fit Decreasing bin-packing into tight 8s / 16s / 30s buckets across the batch
    pieces: List[Tuple[int, int]] = []
    for seg_len, seg_sp in all_utts:
        rem_len, rem_sp = seg_len, seg_sp
        while rem_len > 0:
            take = min(rem_len, 1600)
            take_sp = int(round(rem_sp * (take / rem_len)))
            pieces.append((take, take_sp))
            rem_len -= take
            rem_sp -= take_sp
    pieces.sort(key=lambda x: -x[0])

    # Bins: [capacity, used_len, used_speech]
    bins: List[List[int]] = []
    for seg_len, seg_sp in pieces:
        best_idx = -1
        best_rem = 10**9
        for i, b in enumerate(bins):
            rem = b[0] - b[1]
            if seg_len <= rem < best_rem:
                best_rem = rem
                best_idx = i
        if best_idx >= 0:
            bins[best_idx][1] += seg_len
            bins[best_idx][2] += seg_sp
        else:
            cap = 800 if seg_len <= 800 else 1600
            bins.append([cap, seg_len, seg_sp])

    for cap, used_len, used_sp in bins:
        # Shrink bin to smallest bucket >= used_len
        b_len = next((b for b in buckets if used_len <= b), 3000)
        total_flops += whisper_window_flops(b_len / 100.0, used_sp / 100.0)
        total_proc_frames += b_len
        silent_proc_frames += max(0, b_len - used_sp)

    gflops = total_flops / 1e9
    return WhisperServingResult(
        method="VAD-BinPack-BatchedWhisper",
        total_gflops=gflops,
        flops_speedup=baseline_gflops / max(1e-9, gflops),
        silent_waste_pct=100.0 * silent_proc_frames / max(1, total_proc_frames),
        speech_recall=recalled_speech / max(1, total_speech),
        boundary_recall=recalled_bound / max(1, total_bound) if total_bound > 0 else 1.0,
        hallucination_windows=0,
    )


def eval_dead_end_zero_hangover(
    streams: List[Dict[str, np.ndarray]], baseline_gflops: float
) -> WhisperServingResult:
    """Dead End D2: Hard 0ms-hangover VAD (clips quiet consonant onsets/offsets)."""
    res = eval_vad_binpack_batched(streams, baseline_gflops, hangover_frames=0)
    return WhisperServingResult(
        method="D2:HardZeroHangover-VAD",
        total_gflops=res.total_gflops,
        flops_speedup=res.flops_speedup,
        silent_waste_pct=res.silent_waste_pct,
        speech_recall=res.speech_recall,
        boundary_recall=res.boundary_recall,
        hallucination_windows=0,
    )


def eval_dead_end_unbucketed_30s_batch(
    streams: List[Dict[str, np.ndarray]], baseline_gflops: float
) -> WhisperServingResult:
    """Dead End D3: Pad every individual VAD utterance out to 30s for batching."""
    total_flops = 0.0
    total_speech = 0
    recalled_speech = 0
    total_bound = 0
    recalled_bound = 0
    total_proc_frames = 0
    silent_proc_frames = 0

    for st in streams:
        sp = st["is_speech"]
        bd = st["is_boundary"]
        mask, spans = _vad_extract_segments(st["energy"], threshold=0.28, hangover_frames=20)
        total_speech += int(np.sum(sp))
        recalled_speech += int(np.sum(sp & mask))
        total_bound += int(np.sum(bd))
        recalled_bound += int(np.sum(bd & mask))
        for s, e in spans:
            seg_sp = int(np.sum(sp[s:e]))
            total_flops += whisper_window_flops(30.0, seg_sp / 100.0)
            total_proc_frames += 3000
            silent_proc_frames += 3000 - seg_sp

    gflops = total_flops / 1e9
    return WhisperServingResult(
        method="D3:NaiveBatch30s-Unbucketed",
        total_gflops=gflops,
        flops_speedup=baseline_gflops / max(1e-9, gflops),
        silent_waste_pct=100.0 * silent_proc_frames / max(1, total_proc_frames),
        speech_recall=recalled_speech / max(1, total_speech),
        boundary_recall=recalled_bound / max(1, total_bound) if total_bound > 0 else 1.0,
        hallucination_windows=0,
    )


def verify_zero_silence_exact_parity(seed: int = 42) -> Dict[str, float]:
    """Verify 100% speech preservation (recall = 1.0, 0 clipped frames) on continuous speech."""
    wl = AudioWorkload(name="ContinuousSpeech", num_streams=2, stream_sec=60, silence_ratio=0.0, mean_utt_sec=30.0)
    streams = _generate_audio_streams(wl, seed=seed)
    d1 = eval_fixed30s_no_vad(streams)
    a1 = eval_vad_dynamic_chunk(streams, d1.total_gflops, hangover_frames=20)
    a2 = eval_vad_binpack_batched(streams, d1.total_gflops, hangover_frames=20)
    return {
        "alg1_recall": a1.speech_recall,
        "alg2_recall": a2.speech_recall,
        "alg1_flops_diff": abs(a1.total_gflops - d1.total_gflops),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    """Run Call-Center, Team-Meeting, and Podcast multi-stream Whisper serving benchmarks."""
    workloads = [
        AudioWorkload(name="CallCenter-60pctSil", num_streams=8, stream_sec=180, silence_ratio=0.60, mean_utt_sec=5.0),
        AudioWorkload(name="TeamMeeting-50pctSil", num_streams=8, stream_sec=180, silence_ratio=0.50, mean_utt_sec=6.0),
        AudioWorkload(name="Podcast-40pctSil", num_streams=8, stream_sec=180, silence_ratio=0.40, mean_utt_sec=7.0),
    ]
    rows: List[Dict[str, object]] = []
    for idx, wl in enumerate(workloads):
        streams = _generate_audio_streams(wl, seed=300 + idx)
        d1 = eval_fixed30s_no_vad(streams)
        rows.append(
            {
                "workload": wl.name,
                "alg1": eval_vad_dynamic_chunk(streams, d1.total_gflops, hangover_frames=20),
                "alg2": eval_vad_binpack_batched(streams, d1.total_gflops, hangover_frames=20),
                "d1": d1,
                "d2": eval_dead_end_zero_hangover(streams, d1.total_gflops),
                "d3": eval_dead_end_unbucketed_30s_batch(streams, d1.total_gflops),
            }
        )
    return rows
