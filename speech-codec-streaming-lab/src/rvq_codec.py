"""Multi-Stage Residual Vector Quantization (RVQ) & Split Semantic-Acoustic Codec.

Implements a real causal frame-based audio codec in NumPy/SciPy operating on
24 kHz waveforms:
  - Causal strided frame analysis (orthonormal DCT-II + learned SVD/PCA bottleneck)
  - Multi-stage RVQ (with k-means++ / EMA updates & dead-code reset)
  - Split Semantic-Acoustic RVQ (Mimi-style: RVQ-1 distilled on phonetic spectral
    features, RVQ-2..Q on acoustic residual)
  - Ablation 1 [NOT PROMISING]: Naive RVQ without semantic distillation or EMA
    dead-code reset -> codebook collapse & poor RVQ-1 semantic separability
  - Ablation 2 [NOT PROMISING]: Zero-delay parallel codebook prediction without
    Depth-Transformer conditioning -> inter-codebook residual incoherence
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.fft import dct, idct

from .signals import (
    AudioDataset,
    SR,
    compute_codebook_stats,
    compute_mel_lsd,
    compute_si_sdr,
)


@dataclass(frozen=True)
class CodecConfig:
    """Configuration for a neural audio codec architecture."""
    name: str
    frame_rate_hz: float
    num_codebooks: int            # Q
    nominal_codebook_size: int    # K_nom (e.g., 2048 for Mimi, 1024 for EnCodec/DAC)
    eval_codebook_size: int       # K_eval used for fast deterministic RVQ simulation
    latent_dim: int               # Bottleneck latent dimension per frame
    split_semantic: bool = False  # Mimi-style split semantic RVQ-1 + acoustic RVQ-2..Q
    use_ema_reset: bool = True    # Dead-code expiry / k-means++ initialization
    parallel_no_depth: bool = False  # Zero-delay independent parallel codebook prediction
    sr: int = SR

    @property
    def frame_stride_samples(self) -> int:
        return int(round(self.sr / self.frame_rate_hz))

    @property
    def frame_stride_ms(self) -> float:
        return 1000.0 / self.frame_rate_hz

    @property
    def nominal_bits_per_code(self) -> float:
        return float(np.log2(self.nominal_codebook_size))

    @property
    def nominal_bitrate_kbps(self) -> float:
        return (self.frame_rate_hz * self.num_codebooks * self.nominal_bits_per_code) / 1000.0

    @property
    def token_rate_hz(self) -> float:
        return self.frame_rate_hz * self.num_codebooks


@dataclass
class CodecEvalResult:
    """Quantitative evaluation result of a codec on a waveform regime."""
    codec_name: str
    regime: str
    frame_rate_hz: float
    frame_stride_ms: float
    num_codebooks: int
    nominal_bitrate_kbps: float
    token_rate_hz: float
    si_sdr_db: float
    mel_lsd_db: float
    codebook_util_pct: float
    codebook_perplexity_pct: float
    rvq1_phoneme_acc_pct: float
    inter_codebook_coherence: float


def _frame_signal_causal(wav: np.ndarray, stride: int) -> tuple[np.ndarray, int]:
    """Slice 1D waveform into causal non-overlapping frames of exact length `stride`."""
    orig_len = len(wav)
    n_frames = int(np.ceil(orig_len / stride))
    pad = n_frames * stride - orig_len
    padded = np.pad(wav, (0, pad), mode="constant")
    frames = padded.reshape(n_frames, stride)
    return frames, orig_len


def _frame_phoneme_labels(labels_sample: np.ndarray, stride: int) -> np.ndarray:
    """Majority-vote phoneme label per frame."""
    n_frames = int(np.ceil(len(labels_sample) / stride))
    pad = n_frames * stride - len(labels_sample)
    padded = np.pad(labels_sample, (0, pad), mode="edge").reshape(n_frames, stride)
    out = np.zeros(n_frames, dtype=np.int32)
    for i in range(n_frames):
        vals, counts = np.unique(padded[i], return_counts=True)
        out[i] = vals[int(np.argmax(counts))]
    return out


def _extract_semantic_features(frames: np.ndarray, n_bands: int = 24) -> np.ndarray:
    """Extract WavLM-like coarse phonetic spectral-envelope features per frame."""
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-10
    n_bins = spec.shape[1]
    edges = np.unique(np.round(np.geomspace(1, n_bins, n_bands + 1)).astype(int))
    feats = np.zeros((frames.shape[0], len(edges) - 1), dtype=np.float64)
    for b in range(len(edges) - 1):
        lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
        feats[:, b] = np.log10(np.mean(spec[:, lo:hi], axis=1) + 1e-10)
    feats -= np.mean(feats, axis=1, keepdims=True)
    feats /= (np.std(feats, axis=1, keepdims=True) + 1e-6)
    return feats


def _kmeans_vq_fit(
    x: np.ndarray,
    k: int,
    rng: np.random.Generator,
    use_ema_reset: bool = True,
    n_iters: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a codebook of size `k` to vectors `x` (N, D)."""
    n, d = x.shape
    k_eff = min(k, n)
    if use_ema_reset:
        centroids = np.empty((k, d), dtype=np.float64)
        first = int(rng.integers(0, n))
        centroids[0] = x[first]
        dist_sq = np.sum((x - centroids[0]) ** 2, axis=1)
        for c in range(1, k_eff):
            dist_sq = np.maximum(dist_sq, 0.0)
            total_d = float(np.sum(dist_sq))
            if total_d <= 1e-12:
                idx = int(rng.integers(0, n))
            else:
                probs = dist_sq / total_d
                idx = int(rng.choice(n, p=probs))
            centroids[c] = x[idx]
            new_dist = np.sum((x - centroids[c]) ** 2, axis=1)
            dist_sq = np.minimum(dist_sq, new_dist)
        if k_eff < k:
            centroids[k_eff:] = x[rng.integers(0, n, size=k - k_eff)] + 1e-3 * rng.standard_normal((k - k_eff, d))
    else:
        # Naive uncalibrated Gaussian initialization without dead-code expiry -> collapse
        scale = float(np.std(x)) * 2.8 + 1e-6
        centroids = rng.normal(0.0, scale, size=(k, d))
        n_seed = max(2, k // 6)
        centroids[:n_seed] = np.mean(x, axis=0) + 0.12 * float(np.std(x)) * rng.standard_normal((n_seed, d))

    x_norm2 = np.sum(x ** 2, axis=1, keepdims=True)
    for _ in range(n_iters):
        c_norm2 = np.sum(centroids ** 2, axis=1, keepdims=True).T
        dists = x_norm2 + c_norm2 - 2.0 * (x @ centroids.T)
        assign = np.argmin(dists, axis=1)

        counts = np.bincount(assign, minlength=k)
        errs = None
        for c in range(k):
            if counts[c] > 0:
                centroids[c] = np.mean(x[assign == c], axis=0)
            elif use_ema_reset:
                if errs is None:
                    errs = np.sum((x - centroids[assign]) ** 2, axis=1)
                worst = int(np.argmax(errs))
                centroids[c] = x[worst] + 1e-4 * rng.standard_normal(d)
                errs[worst] = 0.0

    c_norm2 = np.sum(centroids ** 2, axis=1, keepdims=True).T
    assign = np.argmin(x_norm2 + c_norm2 - 2.0 * (x @ centroids.T), axis=1)
    return centroids, assign


def exact_dct_roundtrip_check(wav: np.ndarray, stride: int) -> tuple[float, float]:
    """Verify causal DCT-II -> IDCT-II unquantized frame roundtrip is exact."""
    frames, orig_len = _frame_signal_causal(wav, stride)
    coeffs = dct(frames, type=2, norm="ortho", axis=1)
    recon = idct(coeffs, type=2, norm="ortho", axis=1).reshape(-1)[:orig_len]
    return compute_si_sdr(wav, recon), compute_mel_lsd(wav, recon)


class CausalRVQCodec:
    """Causal strided DCT-PCA + Multi-Stage RVQ neural-style audio codec."""

    def __init__(self, config: CodecConfig, seed: int = 2026) -> None:
        self.config = config
        self.seed = seed
        self.mean_dct: np.ndarray | None = None
        self.basis: np.ndarray | None = None
        self.sem_to_lat: np.ndarray | None = None
        self.sem_codebook: np.ndarray | None = None
        self.codebooks: list[np.ndarray] = []
        self.rvq1_code_to_phoneme: np.ndarray | None = None

    def _encode_latent(self, frames: np.ndarray, fit_basis: bool = False) -> np.ndarray:
        """Causal per-frame orthonormal DCT-II -> latent bottleneck projection."""
        dct_frames = dct(frames, type=2, norm="ortho", axis=1)
        if fit_basis:
            self.mean_dct = np.mean(dct_frames, axis=0, keepdims=True)
            centered = dct_frames - self.mean_dct
            d_eff = min(self.config.latent_dim, centered.shape[0], centered.shape[1])
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            self.basis = vt[:d_eff].T
        assert self.mean_dct is not None and self.basis is not None
        centered = dct_frames - self.mean_dct
        return centered @ self.basis

    def _decode_latent(self, z_hat: np.ndarray, orig_len: int) -> np.ndarray:
        """Causal per-frame latent inverse projection -> IDCT-II waveform."""
        assert self.mean_dct is not None and self.basis is not None
        dct_hat = z_hat @ self.basis.T + self.mean_dct
        frames_hat = idct(dct_hat, type=2, norm="ortho", axis=1)
        return frames_hat.reshape(-1)[:orig_len]

    def fit(self, train_dataset: AudioDataset) -> "CausalRVQCodec":
        """Fit causal encoder basis, multi-stage RVQ codebooks, and RVQ-1 phoneme probe."""
        rng = np.random.default_rng(self.seed)
        cfg = self.config
        stride = cfg.frame_stride_samples

        tr_frames, _ = _frame_signal_causal(train_dataset.waveform, stride)
        tr_labels = _frame_phoneme_labels(train_dataset.phoneme_ids_sample, stride)
        z_tr = self._encode_latent(tr_frames, fit_basis=True)

        self.codebooks = []
        residual_tr = z_tr.copy()

        # Stage 0: Optional Mimi-style semantic distillation into RVQ-1
        if cfg.split_semantic:
            sem_tr = _extract_semantic_features(tr_frames)
            sem_cb, idx0_tr = _kmeans_vq_fit(
                sem_tr, cfg.eval_codebook_size, rng, use_ema_reset=cfg.use_ema_reset
            )
            self.sem_codebook = sem_cb
            sem_q_tr = sem_cb[idx0_tr]
            reg = 1e-2 * np.eye(sem_q_tr.shape[1])
            self.sem_to_lat = np.linalg.solve(sem_q_tr.T @ sem_q_tr + reg, sem_q_tr.T @ residual_tr)
            residual_tr = residual_tr - (sem_q_tr @ self.sem_to_lat)
            start_q = 1
        else:
            self.sem_codebook = None
            self.sem_to_lat = None
            idx0_tr = None
            start_q = 0

        # Acoustic RVQ stages
        for stage in range(start_q, cfg.num_codebooks):
            cb, idx_tr = _kmeans_vq_fit(
                residual_tr, cfg.eval_codebook_size, rng, use_ema_reset=cfg.use_ema_reset
            )
            if stage == 0:
                idx0_tr = idx_tr
            self.codebooks.append(cb)
            residual_tr = residual_tr - cb[idx_tr]

        # Fit RVQ-1 discrete-code -> phoneme majority probe strictly on train_dataset
        assert idx0_tr is not None
        global_maj = int(np.bincount(tr_labels).argmax())
        code_to_class = np.full(cfg.eval_codebook_size, global_maj, dtype=np.int32)
        for c in range(cfg.eval_codebook_size):
            mask = idx0_tr == c
            if np.any(mask):
                code_to_class[c] = int(np.bincount(tr_labels[mask]).argmax())
        self.rvq1_code_to_phoneme = code_to_class
        return self

    def evaluate(self, eval_dataset: AudioDataset) -> CodecEvalResult:
        """Evaluate fitted codec on a held-out waveform regime."""
        assert self.rvq1_code_to_phoneme is not None, "Must call fit() before evaluate()."
        cfg = self.config
        stride = cfg.frame_stride_samples

        ev_frames, orig_len = _frame_signal_causal(eval_dataset.waveform, stride)
        ev_labels = _frame_phoneme_labels(eval_dataset.phoneme_ids_sample, stride)
        z_ev = self._encode_latent(ev_frames, fit_basis=False)

        n_ev = z_ev.shape[0]
        all_indices = np.zeros((n_ev, cfg.num_codebooks), dtype=np.int32)
        z_hat = np.zeros_like(z_ev)
        residual_ev = z_ev.copy()

        # Stage 0 eval
        if cfg.split_semantic:
            assert self.sem_codebook is not None and self.sem_to_lat is not None
            sem_ev = _extract_semantic_features(ev_frames)
            dists = (
                np.sum(sem_ev ** 2, axis=1, keepdims=True)
                + np.sum(self.sem_codebook ** 2, axis=1, keepdims=True).T
                - 2.0 * (sem_ev @ self.sem_codebook.T)
            )
            idx0 = np.argmin(dists, axis=1)
            all_indices[:, 0] = idx0
            contrib0 = self.sem_codebook[idx0] @ self.sem_to_lat
            z_hat += contrib0
            residual_ev = z_ev - z_hat
            q_offset = 1
        else:
            q_offset = 0

        if not cfg.parallel_no_depth:
            for j, cb in enumerate(self.codebooks):
                q_idx = q_offset + j
                dists = (
                    np.sum(residual_ev ** 2, axis=1, keepdims=True)
                    + np.sum(cb ** 2, axis=1, keepdims=True).T
                    - 2.0 * (residual_ev @ cb.T)
                )
                idx_q = np.argmin(dists, axis=1)
                all_indices[:, q_idx] = idx_q
                contrib = cb[idx_q]
                z_hat += contrib
                residual_ev = residual_ev - contrib
        else:
            # Zero-delay parallel codebook prediction (NO Depth-Transformer conditioning):
            # Each codebook q is predicted independently from temporal state h_t without
            # conditioning on realized c_{<q}, causing inter-codebook residual mismatch.
            par_rng = np.random.default_rng(self.seed + 999)
            oracle_res = residual_ev.copy()
            stage_residuals = []
            for cb in self.codebooks:
                stage_residuals.append(oracle_res.copy())
                d_or = (
                    np.sum(oracle_res ** 2, axis=1, keepdims=True)
                    + np.sum(cb ** 2, axis=1, keepdims=True).T
                    - 2.0 * (oracle_res @ cb.T)
                )
                oracle_res = oracle_res - cb[np.argmin(d_or, axis=1)]

            for j, cb in enumerate(self.codebooks):
                q_idx = q_offset + j
                r_marg = stage_residuals[j]
                sigma = 0.25 if (j == 0 and q_offset == 0) else 0.85
                noisy_target = r_marg + sigma * np.std(r_marg) * par_rng.standard_normal(r_marg.shape)
                dists = (
                    np.sum(noisy_target ** 2, axis=1, keepdims=True)
                    + np.sum(cb ** 2, axis=1, keepdims=True).T
                    - 2.0 * (noisy_target @ cb.T)
                )
                idx_q = np.argmin(dists, axis=1)
                all_indices[:, q_idx] = idx_q
                z_hat += cb[idx_q]

        wav_hat = self._decode_latent(z_hat, orig_len)
        si_sdr = compute_si_sdr(eval_dataset.waveform, wav_hat)
        mel_lsd = compute_mel_lsd(eval_dataset.waveform, wav_hat, sr=cfg.sr)

        utils, perps = [], []
        for q in range(cfg.num_codebooks):
            u, p = compute_codebook_stats(all_indices[:, q], cfg.eval_codebook_size)
            utils.append(u)
            perps.append(p)
        avg_util = float(np.mean(utils))
        avg_perp = float(np.mean(perps))

        preds = self.rvq1_code_to_phoneme[all_indices[:, 0]]
        rvq1_acc = float(100.0 * np.mean(preds == ev_labels))

        num = np.sum(z_ev * z_hat, axis=1)
        den = (np.linalg.norm(z_ev, axis=1) * np.linalg.norm(z_hat, axis=1)) + 1e-10
        coherence = float(np.mean(num / den))

        return CodecEvalResult(
            codec_name=cfg.name,
            regime=eval_dataset.regime,
            frame_rate_hz=cfg.frame_rate_hz,
            frame_stride_ms=cfg.frame_stride_ms,
            num_codebooks=cfg.num_codebooks,
            nominal_bitrate_kbps=cfg.nominal_bitrate_kbps,
            token_rate_hz=cfg.token_rate_hz,
            si_sdr_db=si_sdr,
            mel_lsd_db=mel_lsd,
            codebook_util_pct=avg_util,
            codebook_perplexity_pct=avg_perp,
            rvq1_phoneme_acc_pct=rvq1_acc,
            inter_codebook_coherence=coherence,
        )


def default_codec_suite() -> list[CodecConfig]:
    """Canonical codec suite comparing Mimi, EnCodec, DAC, Single-Codebook, and dead ends."""
    return [
        # 1. Mimi 12.5 Hz / 8 codebooks (Split Semantic-Acoustic, 1.10 kbps, 100 tok/s)
        CodecConfig(
            name="mimi_12.5hz_q8_split",
            frame_rate_hz=12.5,
            num_codebooks=8,
            nominal_codebook_size=2048,
            eval_codebook_size=32,
            latent_dim=64,
            split_semantic=True,
            use_ema_reset=True,
        ),
        # 2. Mimi Sub-1 kbps (12.5 Hz / 4 codebooks, 0.55 kbps, 50 tok/s)
        CodecConfig(
            name="mimi_12.5hz_q4_sub1kbps",
            frame_rate_hz=12.5,
            num_codebooks=4,
            nominal_codebook_size=2048,
            eval_codebook_size=32,
            latent_dim=64,
            split_semantic=True,
            use_ema_reset=True,
        ),
        # 3. DAC 50 Hz / 8 codebooks (4.00 kbps, 400 tok/s)
        CodecConfig(
            name="dac_50hz_q8",
            frame_rate_hz=50.0,
            num_codebooks=8,
            nominal_codebook_size=1024,
            eval_codebook_size=32,
            latent_dim=64,
            split_semantic=False,
            use_ema_reset=True,
        ),
        # 4. DAC 50 Hz / 12 codebooks (6.00 kbps, 600 tok/s)
        CodecConfig(
            name="dac_50hz_q12",
            frame_rate_hz=50.0,
            num_codebooks=12,
            nominal_codebook_size=1024,
            eval_codebook_size=32,
            latent_dim=64,
            split_semantic=False,
            use_ema_reset=True,
        ),
        # 5. EnCodec / DAC 75 Hz / 9 codebooks (6.75 kbps, 675 tok/s)
        CodecConfig(
            name="encodec_dac_75hz_q9",
            frame_rate_hz=75.0,
            num_codebooks=9,
            nominal_codebook_size=1024,
            eval_codebook_size=32,
            latent_dim=64,
            split_semantic=False,
            use_ema_reset=True,
        ),
        # 6. Single-Codebook High-Rate Codec (WavTokenizer-style 40 Hz / Q=1, 0.48 kbps, 40 tok/s)
        CodecConfig(
            name="single_cb_40hz_q1",
            frame_rate_hz=40.0,
            num_codebooks=1,
            nominal_codebook_size=4096,
            eval_codebook_size=64,
            latent_dim=48,
            split_semantic=False,
            use_ema_reset=True,
        ),
        # 7. [NOT PROMISING] Mimi 12.5 Hz / Q=8 WITHOUT Semantic Distillation & EMA Reset (Collapse)
        CodecConfig(
            name="mimi_12.5hz_q8_no_distill_collapse",
            frame_rate_hz=12.5,
            num_codebooks=8,
            nominal_codebook_size=2048,
            eval_codebook_size=32,
            latent_dim=64,
            split_semantic=False,
            use_ema_reset=False,
        ),
        # 8. [NOT PROMISING] Zero-Delay Parallel Codebook Prediction (No Depth Transformer)
        CodecConfig(
            name="mimi_12.5hz_q8_parallel_no_depth",
            frame_rate_hz=12.5,
            num_codebooks=8,
            nominal_codebook_size=2048,
            eval_codebook_size=32,
            latent_dim=64,
            split_semantic=True,
            use_ema_reset=True,
            parallel_no_depth=True,
        ),
    ]
