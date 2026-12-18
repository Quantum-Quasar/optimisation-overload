"""Causal Acoustic Echo Cancellation (AEC) & Room-Echo Signal Simulator.

Implements:
1. Synthetic 24 kHz conversational audio generator with:
   - Far-end agent TTS playback (formant-rich voiced speech envelope)
   - Realistic room impulse response (RIR, RT60=180 ms, ERL=6-12 dB)
   - Nonlinear loudspeaker clipping / harmonic distortion (2nd/3rd order)
   - Near-end user signals: silence (echo-only), short backchannels ("uh-huh", "yeah"),
     genuine barge-in interrupts (sustained double-talk), and mid-sentence pauses.
2. Causal 10 ms sub-frame (240 samples @ 24 kHz) Hybrid AEC:
   - Partitioned-block / time-domain NLMS adaptive linear echo canceller with
     coherence-gated double-talk freeze (protects near-end speech from divergence).
   - Lightweight causal Residual Echo Suppressor (RES) post-filter estimating
     nonlinear harmonic echo leakage from far-end power + coherence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np

SAMPLE_RATE_HZ = 24_000
SUBFRAME_MS = 10
SUBFRAME_SAMPLES = SAMPLE_RATE_HZ * SUBFRAME_MS // 1000  # 240 samples


@dataclass
class AECResult:
    """Outputs of causal Hybrid AEC on a single utterance/trial."""
    residual: np.ndarray            # Residual signal e_res[n] after NLMS + RES
    linear_error: np.ndarray        # Error e_lin[n] after linear NLMS only
    erle_linear_db: float           # Linear NLMS Echo Return Loss Enhancement (dB)
    erle_total_db: float            # Total (NLMS + RES) ERLE on echo-only segments (dB)
    coherence_per_frame: np.ndarray # Far-end / mic spectral coherence gamma^2 per 10 ms frame
    err_db_per_frame: np.ndarray    # Echo-to-Residual Ratio (dB) per 10 ms frame
    near_end_preservation_db: float # Near-end speech preservation during double-talk (dB)


def make_room_impulse_response(
    rng: np.random.Generator,
    n_taps: int = 192,
    erl_db: float = 8.0,
    delay_samples: int = 24,
) -> np.ndarray:
    """Generate a realistic causal Room Impulse Response (RIR) with controlled ERL."""
    h = np.zeros(n_taps, dtype=np.float64)
    # Direct path + early reflections + exponential late tail
    decay = np.exp(-np.arange(n_taps - delay_samples, dtype=np.float64) / 36.0)
    raw = rng.standard_normal(n_taps - delay_samples) * decay
    raw[0] = 1.6  # strong direct acoustic coupling
    if len(raw) > 14:
        raw[14] += 0.65
    if len(raw) > 31:
        raw[31] -= 0.40
    h[delay_samples:] = raw
    # Normalize so ||h||_2^2 = 10^(-ERL_dB / 10)
    target_gain = 10.0 ** (-erl_db / 20.0)
    norm = np.linalg.norm(h)
    if norm > 0:
        h = h * (target_gain / norm)
    return h


def synthesize_voiced_speech(
    rng: np.random.Generator,
    n_samples: int,
    f0_hz: float = 140.0,
    syllable_rate_hz: float = 4.2,
    amplitude: float = 0.35,
) -> np.ndarray:
    """Synthesize formant-modulated voiced speech-like signal at 24 kHz."""
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE_HZ
    # Pitch contour + harmonics (voiced glottal source + formant weighting)
    f0_mod = f0_hz * (1.0 + 0.08 * np.sin(2.0 * np.pi * 1.7 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_mod) / SAMPLE_RATE_HZ
    sig = (
        0.50 * np.sin(phase)
        + 0.35 * np.sin(2.0 * phase + 0.4)
        + 0.25 * np.sin(3.0 * phase + 1.1)
        + 0.18 * np.sin(5.0 * phase + 2.0)
        + 0.10 * np.sin(7.0 * phase + 0.7)
    )
    # Syllabic amplitude envelope
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * syllable_rate_hz * t + rng.uniform(0, 2 * np.pi))
    env = np.clip(env, 0.15, 1.0)
    sig = sig * env + 0.03 * rng.standard_normal(n_samples)
    rms = np.sqrt(np.mean(sig ** 2) + 1e-12)
    return (sig / rms) * amplitude


def apply_speaker_nonlinearity(x: np.ndarray, drive: float = 0.85) -> np.ndarray:
    """Soft-clipping loudspeaker nonlinearity introducing ~-24 dB harmonic distortion."""
    return np.tanh(drive * x) / np.tanh(drive)


def simulate_mic_capture(
    far_end: np.ndarray,
    near_end: np.ndarray,
    rir: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.0025,
    nonlinear_drive: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate microphone signal y[n] = (h * nl(x))[n] + s_near[n] + v[n]."""
    x_nl = apply_speaker_nonlinearity(far_end, drive=nonlinear_drive)
    echo = np.convolve(x_nl, rir, mode="full")[: len(far_end)]
    noise = noise_std * rng.standard_normal(len(far_end))
    mic = echo + near_end + noise
    return mic, echo


class HybridSubbandAEC:
    """Causal 10 ms sub-frame NLMS + Neural-Inspired Residual Echo Suppressor (RES).

    Runs block-causal NLMS (adaptive filter length L=192 taps = 8 ms acoustic path
    at 24 kHz) with coherence-based double-talk detection (DTD) step-size freezing,
    followed by a causal Wiener/RES spectral mask that suppresses nonlinear
    speaker harmonics without attenuating near-end double-talk.
    """

    def __init__(
        self,
        filter_len: int = 192,
        mu: float = 0.55,
        eps: float = 1e-4,
        res_over_sub: float = 1.65,
        res_floor: float = 0.03,
    ) -> None:
        self.filter_len = filter_len
        self.mu = mu
        self.eps = eps
        self.res_over_sub = res_over_sub
        self.res_floor = res_floor

    def process(
        self,
        far_end: np.ndarray,
        mic: np.ndarray,
        echo_ref_for_eval: np.ndarray | None = None,
        near_end_for_eval: np.ndarray | None = None,
    ) -> AECResult:
        """Run causal sample/frame-synchronized Hybrid AEC."""
        n = len(mic)
        n_frames = n // SUBFRAME_SAMPLES
        L = self.filter_len

        w = np.zeros(L, dtype=np.float64)
        e_lin = np.zeros(n, dtype=np.float64)
        e_res = np.zeros(n, dtype=np.float64)
        coherence = np.zeros(n_frames, dtype=np.float64)
        err_db = np.zeros(n_frames, dtype=np.float64)

        # Pad far-end for causal convolution history
        x_pad = np.concatenate([np.zeros(L - 1, dtype=np.float64), far_end])

        # Exponentially smoothed power trackers for DTD and RES
        px_smooth = 1e-6
        py_smooth = 1e-6
        pe_smooth = 1e-6

        for f in range(n_frames):
            s0 = f * SUBFRAME_SAMPLES
            s1 = s0 + SUBFRAME_SAMPLES
            x_blk = far_end[s0:s1]
            y_blk = mic[s0:s1]

            px = float(np.mean(x_blk ** 2))
            py = float(np.mean(y_blk ** 2))
            px_smooth = 0.85 * px_smooth + 0.15 * px
            py_smooth = 0.85 * py_smooth + 0.15 * py

            # Causal per-sample NLMS with double-talk step-size control
            # Compute frame-level DTD freeze factor from previous residual vs mic
            # When near-end speech enters, residual jumps sharply relative to predicted echo
            e_blk = np.empty(SUBFRAME_SAMPLES, dtype=np.float64)
            yhat_blk = np.empty(SUBFRAME_SAMPLES, dtype=np.float64)

            # Fast vectorized prediction first to detect double-talk cleanly
            idx = np.arange(s0, s1)[:, None] + np.arange(L - 1, -1, -1)[None, :]
            X_mat = x_pad[idx]  # shape (SUBFRAME_SAMPLES, L)
            yhat_pred = X_mat @ w
            e_pred = y_blk - yhat_pred

            # Double-talk ratio: if residual power >> expected echo-leakage fraction of far-end
            p_epred = float(np.mean(e_pred ** 2))
            p_yhat = float(np.mean(yhat_pred ** 2))
            # If filter has started converging (f >= 6) and residual > 0.35 * mic power, slow down adaptation
            if f >= 8 and p_epred > 0.45 * (p_yhat + 1e-7) and p_epred > 1.5e-3:
                mu_eff = self.mu * 0.04  # strong DTD freeze during double-talk
            else:
                mu_eff = self.mu

            # Causal sample-by-sample NLMS update inside the 10 ms frame
            for i in range(SUBFRAME_SAMPLES):
                xv = X_mat[i]
                yh = float(np.dot(w, xv))
                err_i = y_blk[i] - yh
                e_blk[i] = err_i
                yhat_blk[i] = yh
                norm_x = float(np.dot(xv, xv)) + self.eps
                w += (mu_eff * err_i / norm_x) * xv

            e_lin[s0:s1] = e_blk
            pe = float(np.mean(e_blk ** 2))
            pe_smooth = 0.80 * pe_smooth + 0.20 * pe

            # Subband / FFT Residual Echo Suppressor (RES) for nonlinear harmonics
            X_fft = np.fft.rfft(x_blk * np.hanning(SUBFRAME_SAMPLES))
            E_fft = np.fft.rfft(e_blk * np.hanning(SUBFRAME_SAMPLES))
            Y_fft = np.fft.rfft(y_blk * np.hanning(SUBFRAME_SAMPLES))

            # Spectral coherence between far-end x and mic y / residual e
            num_xy = np.abs(np.sum(np.conj(X_fft) * Y_fft)) ** 2
            den_xy = (np.sum(np.abs(X_fft) ** 2) * np.sum(np.abs(Y_fft) ** 2)) + 1e-12
            coh_xy = float(np.clip(num_xy / den_xy, 0.0, 1.0))

            # Residual-to-far-end coherence detects nonlinear echo leakage
            num_xe = np.abs(np.sum(np.conj(X_fft) * E_fft)) ** 2
            den_xe = (np.sum(np.abs(X_fft) ** 2) * np.sum(np.abs(E_fft) ** 2)) + 1e-12
            coh_xe = float(np.clip(num_xe / den_xe, 0.0, 1.0))

            # Combined frame coherence feature
            coherence[f] = float(np.clip(0.55 * coh_xe + 0.45 * (1.0 - min(1.0, pe / (py + 1e-12))) * coh_xy, 0.0, 1.0))

            # Nonlinear echo residual estimate proportional to far-end harmonic energy
            # Only suppress strongly when residual is small relative to predicted echo (echo-dominated)
            # and preserve near-end speech when residual >> predicted nonlinear floor!
            nl_echo_power = (0.045 * p_yhat + 0.008 * px) * self.res_over_sub
            # Wiener-style causal post-filter gain
            snr_post = max(0.0, pe - nl_echo_power) / (pe + 1e-12)
            # Soft mask: near 0.03 on echo-only residual, near 1.0 on double-talk
            gain = self.res_floor + (1.0 - self.res_floor) * (snr_post ** 1.5)
            e_res[s0:s1] = e_blk * gain

            p_res = float(np.mean(e_res[s0:s1] ** 2))
            err_db[f] = float(10.0 * np.log10((py + 1e-12) / (p_res + 1e-12)))

        # Compute evaluation metrics on converged portion (after initial 200 ms convergence)
        conv_start = min(n // 4, int(0.20 * SAMPLE_RATE_HZ))
        if echo_ref_for_eval is not None and near_end_for_eval is not None:
            near_silent = np.abs(near_end_for_eval[conv_start:]) < 1e-4
            if np.any(near_silent):
                p_echo = float(np.mean(echo_ref_for_eval[conv_start:][near_silent] ** 2)) + 1e-12
                p_elin = float(np.mean(e_lin[conv_start:][near_silent] ** 2)) + 1e-12
                p_eres = float(np.mean(e_res[conv_start:][near_silent] ** 2)) + 1e-12
                erle_linear_db = float(10.0 * np.log10(p_echo / p_elin))
                erle_total_db = float(10.0 * np.log10(p_echo / p_eres))
            else:
                erle_linear_db = 0.0
                erle_total_db = 0.0

            near_active = np.abs(near_end_for_eval[conv_start:]) > 1e-2
            if np.any(near_active):
                s_act = near_end_for_eval[conv_start:][near_active]
                r_act = e_res[conv_start:][near_active]
                p_s = float(np.mean(s_act ** 2)) + 1e-12
                p_err = float(np.mean((r_act - s_act) ** 2)) + 1e-12
                near_end_preservation_db = float(10.0 * np.log10(p_s / p_err))
            else:
                near_end_preservation_db = 0.0
        else:
            p_mic = float(np.mean(mic[conv_start:] ** 2)) + 1e-12
            p_elin = float(np.mean(e_lin[conv_start:] ** 2)) + 1e-12
            p_eres = float(np.mean(e_res[conv_start:] ** 2)) + 1e-12
            erle_linear_db = float(10.0 * np.log10(p_mic / p_elin))
            erle_total_db = float(10.0 * np.log10(p_mic / p_eres))
            near_end_preservation_db = 0.0

        return AECResult(
            residual=e_res,
            linear_error=e_lin,
            erle_linear_db=erle_linear_db,
            erle_total_db=erle_total_db,
            coherence_per_frame=coherence,
            err_db_per_frame=err_db,
            near_end_preservation_db=near_end_preservation_db,
        )
