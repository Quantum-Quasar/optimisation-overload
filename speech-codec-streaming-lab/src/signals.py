"""Synthetic 24 kHz speech-like waveforms and spectral/distortion metrics.

Provides deterministic, reproducible test signals:
1. Clean multi-harmonic formant speech with ground-truth phoneme class labels
   (for evaluating RVQ reconstruction AND RVQ-1 semantic separability).
2. Rapid phonetic transients (plosive bursts + rapid formant transitions).
3. Overlapping multi-speaker + polyphonic/broadband non-speech mixtures
   (for testing sub-1 kbps acoustic degradation).

And exact signal-processing metrics:
- SI-SDR (Scale-Invariant Signal-to-Distortion Ratio, dB)
- Mel-Spectral Log-Spectral Distance (Mel-LSD, dB)
- Linear STFT Log-Spectral Distance (LSD, dB)
- Codebook utilization (%) and normalized perplexity
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import stft


SR = 24000  # Standard neural audio codec sample rate (Mimi / EnCodec / DAC-24k)

# 8 synthetic vowel/consonant phoneme classes with distinct formant profiles (F1, F2, F3 Hz)
# and voiced/unvoiced mix ratios so semantic structure is well-defined and separable.
PHONEME_PROFILES = [
    # (name, f1_hz, f2_hz, f3_hz, bw_hz, noise_mix, f0_scale)
    ("aa", 730.0, 1090.0, 2440.0, 90.0, 0.03, 1.00),
    ("iy", 270.0, 2290.0, 3010.0, 80.0, 0.03, 1.05),
    ("uw", 300.0, 870.0, 2240.0, 85.0, 0.03, 0.96),
    ("eh", 530.0, 1840.0, 2480.0, 95.0, 0.04, 1.02),
    ("ao", 570.0, 840.0, 2410.0, 90.0, 0.03, 0.98),
    ("er", 490.0, 1350.0, 1690.0, 100.0, 0.05, 1.00),
    ("sh", 420.0, 2600.0, 3800.0, 260.0, 0.55, 1.00),
    ("s_", 380.0, 4200.0, 5800.0, 320.0, 0.65, 1.00),
]


@dataclass
class AudioDataset:
    """Container for synthetic audio waveforms and ground-truth labels."""
    waveform: np.ndarray          # float64, shape (N,)
    sample_rate: int
    phoneme_ids_sample: np.ndarray  # int32, shape (N,), phoneme index per sample
    regime: str


def _formant_harmonic_segment(
    n_samples: int,
    sr: int,
    f0_base: float,
    f1: float,
    f2: float,
    f3: float,
    bw: float,
    noise_mix: float,
    rng: np.random.Generator,
    n_harmonics: int = 24,
) -> np.ndarray:
    """Synthesize a voiced/fricative multi-harmonic speech-like segment."""
    t = np.arange(n_samples, dtype=np.float64) / sr
    # Slight pitch vibrato / prosodic contour
    f0_contour = f0_base * (1.0 + 0.03 * np.sin(2.0 * np.pi * 4.5 * t + rng.uniform(0, 2 * np.pi)))
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / sr

    sig = np.zeros(n_samples, dtype=np.float64)
    formants = [(f1, 1.0), (f2, 0.72), (f3, 0.45)]

    for k in range(1, n_harmonics + 1):
        fk = k * f0_base
        if fk >= 0.48 * sr:
            break
        # Sum of Lorentzian formant resonances
        amp = 0.0
        for fm, w in formants:
            amp += w / (1.0 + ((fk - fm) / (1.5 * bw)) ** 2)
        # Glottal spectral tilt ~ 1/k^0.6
        amp *= (1.0 / (k ** 0.6))
        sig += amp * np.sin(k * phase)

    if noise_mix > 0.0:
        # Band-shaped fricative noise around F2/F3 via FFT shaping
        white = rng.standard_normal(n_samples)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
        spec = np.fft.rfft(white)
        filt = (
            0.7 / (1.0 + ((freqs - f2) / (2.5 * bw)) ** 2)
            + 0.5 / (1.0 + ((freqs - f3) / (2.5 * bw)) ** 2)
        )
        shaped = np.fft.irfft(spec * filt, n=n_samples)
        shaped /= (np.std(shaped) + 1e-8)
        sig_std = np.std(sig) + 1e-8
        sig = (1.0 - noise_mix) * (sig / sig_std) + noise_mix * shaped
    else:
        sig /= (np.std(sig) + 1e-8)

    # Smooth syllable envelope (raised cosine edges)
    fade = min(int(0.012 * sr), n_samples // 4)
    if fade > 0:
        win = np.ones(n_samples, dtype=np.float64)
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        win[:fade] = ramp
        win[-fade:] = ramp[::-1]
        sig *= win
    return sig


def generate_clean_speech(
    duration_s: float = 4.0,
    sr: int = SR,
    seed: int = 2026,
    seg_ms: float = 160.0,
) -> AudioDataset:
    """Generate clean multi-harmonic formant speech with phoneme labels."""
    rng = np.random.default_rng(seed)
    total_samples = int(round(duration_s * sr))
    seg_samples = int(round(seg_ms * sr / 1000.0))
    n_segs = int(np.ceil(total_samples / seg_samples))

    wav = np.zeros(n_segs * seg_samples, dtype=np.float64)
    labels = np.zeros(n_segs * seg_samples, dtype=np.int32)

    # Speaker base pitch varies mildly across utterances/segments
    speaker_f0 = 135.0
    for i in range(n_segs):
        p_idx = int(rng.integers(0, len(PHONEME_PROFILES)))
        _, f1, f2, f3, bw, nmix, f0_s = PHONEME_PROFILES[p_idx]
        # Small natural speaker/coarticulation jitter
        f0 = speaker_f0 * f0_s * rng.uniform(0.92, 1.08)
        seg = _formant_harmonic_segment(
            seg_samples, sr, f0,
            f1 * rng.uniform(0.96, 1.04),
            f2 * rng.uniform(0.96, 1.04),
            f3 * rng.uniform(0.96, 1.04),
            bw, nmix, rng,
        )
        start = i * seg_samples
        wav[start:start + seg_samples] = seg * rng.uniform(0.75, 1.0)
        labels[start:start + seg_samples] = p_idx

    wav = wav[:total_samples]
    labels = labels[:total_samples]
    wav = wav / (np.max(np.abs(wav)) + 1e-8) * 0.9
    return AudioDataset(wav, sr, labels, regime="clean_speech")


def generate_rapid_transients(
    duration_s: float = 4.0,
    sr: int = SR,
    seed: int = 2027,
) -> AudioDataset:
    """Generate speech with rapid plosive bursts (5-15 ms) and fast glides."""
    base = generate_clean_speech(duration_s=duration_s, sr=sr, seed=seed, seg_ms=80.0)
    rng = np.random.default_rng(seed + 100)
    wav = base.waveform.copy()
    n = len(wav)

    # Inject sharp plosive impulses + high-frequency chirp bursts every ~60-110 ms
    pos = int(0.03 * sr)
    while pos < n - int(0.02 * sr):
        burst_len = int(rng.integers(int(0.005 * sr), int(0.015 * sr)))
        t = np.arange(burst_len, dtype=np.float64) / sr
        env = np.exp(-t / 0.003)
        f_start = rng.uniform(1800.0, 3500.0)
        f_end = rng.uniform(5500.0, 9000.0)
        chirp = np.sin(2.0 * np.pi * (f_start * t + 0.5 * (f_end - f_start) * t * t / (burst_len / sr)))
        click = rng.standard_normal(burst_len) * 0.6 + chirp * 0.8
        wav[pos:pos + burst_len] += 0.95 * env * click
        pos += int(rng.integers(int(0.055 * sr), int(0.110 * sr)))

    wav = wav / (np.max(np.abs(wav)) + 1e-8) * 0.9
    return AudioDataset(wav, sr, base.phoneme_ids_sample, regime="rapid_transients")


def generate_multispeaker_nonspeech(
    duration_s: float = 4.0,
    sr: int = SR,
    seed: int = 2028,
) -> AudioDataset:
    """Generate overlapping 2-speaker speech + polyphonic music/noise stress signal."""
    spk1 = generate_clean_speech(duration_s=duration_s, sr=sr, seed=seed, seg_ms=120.0)
    spk2 = generate_clean_speech(duration_s=duration_s, sr=sr, seed=seed + 77, seg_ms=100.0)
    rng = np.random.default_rng(seed + 300)
    n = len(spk1.waveform)
    t = np.arange(n, dtype=np.float64) / sr

    # Polyphonic chordal accompaniment (inharmonic/dense upper partials) + pink-like noise
    chord_freqs = [220.0, 277.18, 329.63, 440.0, 554.37, 659.25, 1318.5, 2637.0, 4186.0]
    music = np.zeros(n, dtype=np.float64)
    for cf in chord_freqs:
        mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * rng.uniform(1.5, 5.0) * t + rng.uniform(0, 6.28))
        music += mod * np.sin(2.0 * np.pi * cf * t + rng.uniform(0, 6.28))
    music /= (np.std(music) + 1e-8)

    # Colored broadband noise
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(freqs + 80.0), n=n)
    pink /= (np.std(pink) + 1e-8)

    mix = 0.45 * spk1.waveform + 0.40 * spk2.waveform + 0.35 * music + 0.25 * pink
    mix = mix / (np.max(np.abs(mix)) + 1e-8) * 0.9
    return AudioDataset(mix, sr, spk1.phoneme_ids_sample, regime="multispeaker_nonspeech")


def compute_si_sdr(ref: np.ndarray, est: np.ndarray, eps: float = 1e-8) -> float:
    """Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB."""
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float64) - np.mean(ref[:n])
    e = est[:n].astype(np.float64) - np.mean(est[:n])
    r_energy = np.dot(r, r) + eps
    alpha = np.dot(e, r) / r_energy
    s_target = alpha * r
    e_noise = e - s_target
    ratio = (np.dot(s_target, s_target) + eps) / (np.dot(e_noise, e_noise) + eps)
    return float(10.0 * np.log10(ratio))


def _mel_filterbank(n_fft: int, sr: int, n_mels: int = 80, fmin: float = 40.0, fmax: float | None = None) -> np.ndarray:
    """Triangular mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0

    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(np.array(fmin)), hz_to_mel(np.array(fmax)), n_mels + 2)
    hz_pts = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    # Area normalize
    row_sums = np.sum(fb, axis=1, keepdims=True)
    fb = np.divide(fb, np.maximum(row_sums, 1e-8))
    return fb


def compute_mel_lsd(ref: np.ndarray, est: np.ndarray, sr: int = SR, n_fft: int = 1024, hop: int = 256) -> float:
    """Mel-weighted Log-Spectral Distance (Mel-LSD) in dB (lower is better)."""
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float64)
    e = est[:n].astype(np.float64)
    _, _, Zr = stft(r, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, Ze = stft(e, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)

    fb = _mel_filterbank(n_fft, sr, n_mels=80)
    Pr = fb @ (np.abs(Zr) ** 2) + 1e-10
    Pe = fb @ (np.abs(Ze) ** 2) + 1e-10

    log_diff = 10.0 * (np.log10(Pr) - np.log10(Pe))
    frame_lsd = np.sqrt(np.mean(log_diff ** 2, axis=0))
    return float(np.mean(frame_lsd))


def compute_codebook_stats(indices: np.ndarray, codebook_size: int) -> tuple[float, float]:
    """Return (utilization_pct, normalized_perplexity_pct) for an index array."""
    flat = indices.reshape(-1)
    counts = np.bincount(flat, minlength=codebook_size).astype(np.float64)
    used = np.count_nonzero(counts > 0)
    util_pct = 100.0 * used / codebook_size
    probs = counts / (np.sum(counts) + 1e-12)
    nz = probs[probs > 0]
    entropy = -np.sum(nz * np.log(nz))
    perplexity = float(np.exp(entropy))
    norm_perp_pct = 100.0 * perplexity / codebook_size
    return float(util_pct), float(norm_perp_pct)
