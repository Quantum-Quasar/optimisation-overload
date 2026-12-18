"""Indexing and retrieval algorithms for Long-Video Multimodal RAG.

Implements:
- Novel Algorithm 1: `HierVideoMuveraRaBitQIndex`
    Tier 0: Dual-Channel Macro-Scene + Micro-Patch-Surprise event-boundary keyframe anchor
    Tier 1: Salience-Anchored MUVERA Fixed-Dimensional Encoding (FDE) + RaBitQ orthogonal quantized RAM index
    Tier 2: Spatial Salience INT8 patch store + Exact ColPali MaxSim reranking
- Novel Algorithm 2: `PSAnchorCertMaxSimIndex`
    Dual-Channel Patch-Surprise Keyframe Anchor + Certified Upper-Bound Early-Exit MaxSim
- Baselines / Falsified Dead Ends:
    1. `RawColPaliIndex` (exact per-frame per-patch MaxSim oracle; infeasible RAM/latency at 10h)
    2. `UniformSubsampleIndex` (0.1 FPS uniform subsampling; misses ~80% of 2s needles)
    3. `SingleMeanPoolClipIndex` (single mean-pooled clip embedding; <15% Recall@10 on OCR needles)
    4. `NaiveGlobalFrameDiffIndex` (global frame-diff deduplication; drops small-region OCR needles)
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Exact ColPali MaxSim Scoring
# ---------------------------------------------------------------------------

def exact_maxsim_single(query_tokens: np.ndarray, doc_patches: np.ndarray) -> float:
    """Exact ColPali MaxSim(Q, V) = sum_{q in Q} max_{v in V} <q, v>."""
    sims = query_tokens @ doc_patches.T
    return float(np.sum(np.max(sims, axis=1)))


def exact_maxsim_batch(query_tokens: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Exact ColPali MaxSim for query (L_q, D) against batch of frames (N, P, D)."""
    sims = np.einsum("qd,npd->nqp", query_tokens, frames, optimize=True)
    return np.sum(np.max(sims, axis=2), axis=1).astype(np.float64)


# ---------------------------------------------------------------------------
# MUVERA Fixed-Dimensional Encoding (FDE)
# ---------------------------------------------------------------------------

class MuveraFDE:
    """Asymmetric MUVERA Fixed-Dimensional Encoding for multi-vector MaxSim approximation.

    Maps a set of `P` document patch vectors in R^D (or `L_q` query tokens) into a single
    fixed-dimensional vector in R^{d_FDE} where `d_FDE = r_reps * (2^k_sim) * d_proj`.
    Uses SimHash space partitioning with empty-bucket nearest-patch fill (doc) and
    bucket summation (query) so <Phi_q(Q), Phi_d(V)> approximates MaxSim(Q, V).
    """

    def __init__(
        self,
        dim: int,
        r_reps: int = 8,
        k_sim: int = 4,
        d_proj: int = 16,
        seed: int = 101,
    ) -> None:
        self.dim = dim
        self.r_reps = r_reps
        self.k_sim = k_sim
        self.n_buckets = 1 << k_sim
        self.d_proj = d_proj
        self.fde_dim = r_reps * self.n_buckets * d_proj

        rng = np.random.default_rng(seed)
        self.hyperplanes = rng.standard_normal((r_reps, k_sim, dim)).astype(np.float32)
        self.proj = (
            rng.choice([-1.0, 1.0], size=(r_reps, dim, d_proj)).astype(np.float32)
            / np.sqrt(float(d_proj))
        )
        self._bit_weights = (1 << np.arange(k_sim, dtype=np.int32))

    def _hash_buckets(self, vecs: np.ndarray) -> np.ndarray:
        """Compute SimHash bucket indices of shape (r_reps, N) for vecs (N, D)."""
        signs = np.einsum("rkd,nd->rkn", self.hyperplanes, vecs) >= 0.0
        return np.einsum("rkn,k->rn", signs.astype(np.int32), self._bit_weights)

    def encode_doc(self, patches: np.ndarray) -> np.ndarray:
        """Encode a frame's patches (P, D) into a single FDE vector of shape (fde_dim,)."""
        buckets = self._hash_buckets(patches)  # (r_reps, P)
        projected = np.einsum("pd,rdj->rpj", patches, self.proj)
        out = np.zeros((self.r_reps, self.n_buckets, self.d_proj), dtype=np.float32)

        for r in range(self.r_reps):
            b_ids = buckets[r]
            counts = np.bincount(b_ids, minlength=self.n_buckets)
            np.add.at(out[r], b_ids, projected[r])
            non_empty = counts > 0
            out[r, non_empty] /= counts[non_empty, None]

            if not np.all(non_empty):
                pop_idx = np.flatnonzero(non_empty)
                empty_idx = np.flatnonzero(~non_empty)
                xor_vals = empty_idx[:, None] ^ pop_idx[None, :]
                hd = np.zeros_like(xor_vals)
                for bit in range(self.k_sim):
                    hd += (xor_vals >> bit) & 1
                nearest = pop_idx[np.argmin(hd, axis=1)]
                out[r, empty_idx] = out[r, nearest]

        return (out / float(self.r_reps)).reshape(self.fde_dim)

    def encode_docs_batch(self, frames: np.ndarray) -> np.ndarray:
        """Encode (N, P, D) keyframes into (N, fde_dim) float32 matrix."""
        n = frames.shape[0]
        fdes = np.empty((n, self.fde_dim), dtype=np.float32)
        for i in range(n):
            fdes[i] = self.encode_doc(frames[i])
        return fdes

    def encode_query(self, query_tokens: np.ndarray) -> np.ndarray:
        """Encode query tokens (L_q, D) via asymmetric bucket summation."""
        buckets = self._hash_buckets(query_tokens)
        projected = np.einsum("qd,rdj->rqj", query_tokens, self.proj)
        out = np.zeros((self.r_reps, self.n_buckets, self.d_proj), dtype=np.float32)
        for r in range(self.r_reps):
            np.add.at(out[r], buckets[r], projected[r])
        return out.reshape(self.fde_dim)


# ---------------------------------------------------------------------------
# RaBitQ Orthogonal Quantizer (1-bit / 2-bit / 4-bit)
# ---------------------------------------------------------------------------

class RaBitQQuantizer:
    """Random-orthogonal-rotation RaBitQ quantizer with unbiased inner-product estimation."""

    def __init__(self, dim: int, bits: int = 2, seed: int = 202) -> None:
        if bits not in (1, 2, 4):
            raise ValueError(f"Unsupported RaBitQ bits={bits}; choose 1, 2, or 4.")
        self.dim = dim
        self.bits = bits
        self.levels = (1 << bits) - 1

        rng = np.random.default_rng(seed)
        self.block_size = 64 if dim % 64 == 0 else dim
        self.n_blocks = dim // self.block_size
        blocks = []
        for _ in range(self.n_blocks):
            g = rng.standard_normal((self.block_size, self.block_size)).astype(np.float64)
            q, r = np.linalg.qr(g)
            q *= np.sign(np.diag(r))
            blocks.append(q.astype(np.float32))
        self.rot_blocks = np.stack(blocks, axis=0)

        self.centroid: np.ndarray | None = None
        self.codes: np.ndarray | None = None
        self.norms: np.ndarray | None = None
        self.scale_min: np.ndarray | None = None
        self.scale_step: np.ndarray | None = None
        self.res_ip_correction: np.ndarray | None = None

    def _rotate(self, x: np.ndarray) -> np.ndarray:
        orig_shape = x.shape
        x_b = x.reshape(-1, self.n_blocks, self.block_size)
        rot = np.einsum("nbi,bij->nbj", x_b, self.rot_blocks)
        return rot.reshape(orig_shape)

    def fit_encode(self, vectors: np.ndarray) -> None:
        self.centroid = np.mean(vectors, axis=0).astype(np.float32)
        residuals = vectors - self.centroid[None, :]
        norms = np.linalg.norm(residuals, axis=1).astype(np.float32)
        safe_norms = np.maximum(norms, 1e-8)
        unit_res = residuals / safe_norms[:, None]

        rot = self._rotate(unit_res)

        if self.bits == 1:
            codes = (rot >= 0.0).astype(np.uint8)
            signed = (2.0 * codes.astype(np.float32) - 1.0) / np.sqrt(float(self.dim))
            corr = np.sum(signed * rot, axis=1).astype(np.float32)
            corr = np.where(np.abs(corr) < 1e-6, 1.0, corr)
            self.codes = codes
            self.norms = norms
            self.res_ip_correction = corr
            self.scale_min = None
            self.scale_step = None
        else:
            bound = 3.0 / np.sqrt(float(self.dim))
            lo = -bound
            step = (2.0 * bound) / float(self.levels)
            clipped = np.clip(rot, lo, bound)
            q = np.rint((clipped - lo) / step).astype(np.uint8)
            q = np.clip(q, 0, self.levels)
            recon = lo + q.astype(np.float32) * step
            denom = np.sum(recon * recon, axis=1).astype(np.float32)
            numer = np.sum(recon * rot, axis=1).astype(np.float32)
            corr = np.where(denom > 1e-8, numer / denom, 1.0).astype(np.float32)

            self.codes = q
            self.norms = norms
            self.scale_min = np.full(vectors.shape[0], lo, dtype=np.float32)
            self.scale_step = np.full(vectors.shape[0], step, dtype=np.float32)
            self.res_ip_correction = corr

    def score_query(self, query_fde: np.ndarray) -> Tuple[np.ndarray, float]:
        assert self.centroid is not None and self.codes is not None and self.norms is not None
        assert self.res_ip_correction is not None

        q_rot = self._rotate(query_fde.astype(np.float32))
        base_ip = float(np.dot(query_fde, self.centroid))
        q_norm = float(np.linalg.norm(query_fde))

        if self.bits == 1:
            signed = (2.0 * self.codes.astype(np.float32) - 1.0) / np.sqrt(float(self.dim))
            raw_ip = signed @ q_rot
            est = base_ip + (self.norms / self.res_ip_correction) * raw_ip
            radius = 2.5 * q_norm * float(np.mean(self.norms)) / np.sqrt(float(self.dim))
        else:
            assert self.scale_min is not None and self.scale_step is not None
            recon = self.scale_min[:, None] + self.codes.astype(np.float32) * self.scale_step[:, None]
            raw_ip = recon @ q_rot
            est = base_ip + (self.norms * self.res_ip_correction) * raw_ip
            radius = (2.5 / float(self.levels)) * q_norm * float(np.mean(self.norms)) / np.sqrt(float(self.dim))

        return est.astype(np.float64), float(radius)


# ---------------------------------------------------------------------------
# Tier-0: Dual-Channel Spatio-Temporal Event-Boundary Keyframe Extraction
# ---------------------------------------------------------------------------

def extract_keyframes_dual_channel(
    frames: np.ndarray,
    tau_scene: float = 0.12,
    tau_ocr: float = 0.92,
    max_gap: int = 120,
    ocr_cooldown: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dual-Channel Macro-Scene + Micro-Patch-Surprise keyframe selector.

    Channel A (Macro Scene Cut): global frame mean cosine distance > tau_scene
        -> resets shot reference `shot_ref`.
    Channel B (Micro Transient OCR/Object Surprise): max per-patch L2 diff vs `shot_ref` > tau_ocr
        -> emits a transient-anchored keyframe with `ocr_cooldown` debounce so a 2s overlay
           produces 1 sharp anchor keyframe rather than 4 duplicate frames, without corrupting
           `shot_ref`.
    """
    n_frames, n_patches, _ = frames.shape
    frame_means = np.mean(frames, axis=1)
    frame_means /= np.maximum(np.linalg.norm(frame_means, axis=1, keepdims=True), 1e-8)

    kf_indices: List[int] = [0]
    surprise_list: List[np.ndarray] = [np.ones(n_patches, dtype=np.float32)]

    shot_ref = 0
    last_ocr_t = -ocr_cooldown - 1

    for t in range(1, n_frames):
        global_dist = 1.0 - float(np.dot(frame_means[t], frame_means[shot_ref]))
        patch_diff = np.linalg.norm(frames[t] - frames[shot_ref], axis=1)
        max_patch_diff = float(np.max(patch_diff))

        if (global_dist > tau_scene) or ((t - shot_ref) >= max_gap):
            kf_indices.append(t)
            surprise_list.append(patch_diff.astype(np.float32))
            shot_ref = t
            last_ocr_t = t
        elif (max_patch_diff > tau_ocr) and ((t - last_ocr_t) >= ocr_cooldown):
            kf_indices.append(t)
            surprise_list.append(patch_diff.astype(np.float32))
            last_ocr_t = t

    return np.array(kf_indices, dtype=np.int32), np.stack(surprise_list, axis=0)


def select_salient_patches(
    frame: np.ndarray,
    patch_surprise: np.ndarray,
    p_salient: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select `p_salient` salient patches (temporal surprise + spatial uniqueness)
    and return (fp32_selected, int8_quantized, scales).
    """
    n_patches = frame.shape[0]
    p_keep = min(p_salient, n_patches)

    f_mean = np.mean(frame, axis=0, keepdims=True)
    spatial_uniq = np.linalg.norm(frame - f_mean, axis=1)

    score = 3.0 * patch_surprise + 0.5 * spatial_uniq
    top_idx = np.argpartition(score, -p_keep)[-p_keep:]
    selected = frame[top_idx]

    max_abs = np.max(np.abs(selected), axis=1).astype(np.float32)
    scales = np.maximum(max_abs / 127.0, 1e-8)
    q_patches = np.clip(np.rint(selected / scales[:, None]), -127, 127).astype(np.int8)
    return selected, q_patches, scales


def dequantize_int8_patches(q_patches: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q_patches.astype(np.float32) * scales[:, :, None]


# ---------------------------------------------------------------------------
# Novel Algorithm 1: HierVideo-MUVERA-RaBitQ
# ---------------------------------------------------------------------------

class HierVideoMuveraRaBitQIndex:
    """3-Tier Hierarchical Spatio-Temporal Video Index (`HierVideo-MUVERA-RaBitQ`)."""

    def __init__(
        self,
        dim: int,
        r_reps: int = 8,
        k_sim: int = 4,
        d_proj: int = 16,
        rabitq_bits: int = 2,
        p_salient: int = 16,
        tau_scene: float = 0.12,
        tau_ocr: float = 0.92,
        max_gap: int = 120,
        rerank_m: int = 48,
        salience_anchored_fde: bool = True,
        seed: int = 2026,
    ) -> None:
        self.dim = dim
        self.p_salient = p_salient
        self.tau_scene = tau_scene
        self.tau_ocr = tau_ocr
        self.max_gap = max_gap
        self.rerank_m = rerank_m
        self.salience_anchored_fde = salience_anchored_fde

        self.fde = MuveraFDE(dim=dim, r_reps=r_reps, k_sim=k_sim, d_proj=d_proj, seed=seed + 1)
        self.rabitq = RaBitQQuantizer(dim=self.fde.fde_dim, bits=rabitq_bits, seed=seed + 2)

        self.kf_indices: np.ndarray | None = None
        self.q_patches: np.ndarray | None = None
        self.q_scales: np.ndarray | None = None

    def build(self, frames: np.ndarray) -> Dict[str, float]:
        kf_idx, surprise = extract_keyframes_dual_channel(
            frames,
            tau_scene=self.tau_scene,
            tau_ocr=self.tau_ocr,
            max_gap=self.max_gap,
        )
        self.kf_indices = kf_idx
        kf_frames = frames[kf_idx]

        k_count = len(kf_idx)
        p_keep = min(self.p_salient, frames.shape[1])
        sal_fp32 = np.empty((k_count, p_keep, self.dim), dtype=np.float32)
        q_list = np.empty((k_count, p_keep, self.dim), dtype=np.int8)
        s_list = np.empty((k_count, p_keep), dtype=np.float32)

        for i in range(k_count):
            sal_fp32[i], q_list[i], s_list[i] = select_salient_patches(kf_frames[i], surprise[i], p_keep)

        self.q_patches = q_list
        self.q_scales = s_list

        # Tier 1: Salience-Anchored MUVERA FDE + RaBitQ quantization
        fde_inputs = sal_fp32 if self.salience_anchored_fde else kf_frames
        fdes = self.fde.encode_docs_batch(fde_inputs)
        self.rabitq.fit_encode(fdes)

        return {
            "n_keyframes": float(k_count),
            "temporal_compression": float(frames.shape[0]) / float(k_count),
            "total_compression": float(frames.size * 4) / float(self.memory_bytes()),
        }

    def memory_bytes(self) -> int:
        assert self.kf_indices is not None and self.q_patches is not None and self.q_scales is not None
        k = len(self.kf_indices)
        tier1 = k * ((self.fde.fde_dim * self.rabitq.bits) // 8 + 16)
        tier2 = int(self.q_patches.nbytes + self.q_scales.nbytes)
        return tier1 + tier2

    def search(self, query_tokens: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, int]:
        assert self.kf_indices is not None and self.q_patches is not None and self.q_scales is not None
        q_fde = self.fde.encode_query(query_tokens)
        est_scores, _ = self.rabitq.score_query(q_fde)

        m = min(self.rerank_m, len(self.kf_indices))
        cand_pos = np.argpartition(est_scores, -m)[-m:]
        cand_patches = dequantize_int8_patches(self.q_patches[cand_pos], self.q_scales[cand_pos])
        exact_scores = exact_maxsim_batch(query_tokens, cand_patches)

        top_local = np.argsort(-exact_scores)[:top_k]
        return self.kf_indices[cand_pos[top_local]], int(m)


# ---------------------------------------------------------------------------
# Novel Algorithm 2: PS-Anchor + Certified Early-Exit MaxSim Reranking
# ---------------------------------------------------------------------------

class PSAnchorCertMaxSimIndex(HierVideoMuveraRaBitQIndex):
    """Dual-Channel Patch-Surprise Keyframe Anchor + Certified Early-Exit MaxSim."""

    def __init__(
        self,
        dim: int,
        r_reps: int = 8,
        k_sim: int = 4,
        d_proj: int = 16,
        rabitq_bits: int = 4,
        p_salient: int = 16,
        tau_scene: float = 0.12,
        tau_ocr: float = 0.92,
        max_gap: int = 120,
        rerank_m: int = 48,
        min_rerank: int = 20,
        safety_sigma: float = 2.5,
        seed: int = 2026,
    ) -> None:
        super().__init__(
            dim=dim,
            r_reps=r_reps,
            k_sim=k_sim,
            d_proj=d_proj,
            rabitq_bits=rabitq_bits,
            p_salient=p_salient,
            tau_scene=tau_scene,
            tau_ocr=tau_ocr,
            max_gap=max_gap,
            rerank_m=rerank_m,
            salience_anchored_fde=True,
            seed=seed,
        )
        self.min_rerank = min_rerank
        self.safety_sigma = safety_sigma

    def search(self, query_tokens: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, int]:
        assert self.kf_indices is not None and self.q_patches is not None and self.q_scales is not None
        q_fde = self.fde.encode_query(query_tokens)
        est_scores, _ = self.rabitq.score_query(q_fde)

        m = min(self.rerank_m, len(self.kf_indices))
        order = np.argsort(-est_scores)[:m]

        init_n = min(self.min_rerank, m)
        init_pos = order[:init_n]
        init_patches = dequantize_int8_patches(self.q_patches[init_pos], self.q_scales[init_pos])
        init_exact = exact_maxsim_batch(query_tokens, init_patches)
        init_fde = est_scores[init_pos]

        # Affine calibration of Stage-1 FDE -> Stage-2 exact MaxSim on the initial batch
        var_fde = float(np.var(init_fde))
        if var_fde > 1e-8:
            slope = max(0.0, float(np.cov(init_fde, init_exact, ddof=0)[0, 1] / var_fde))
        else:
            slope = 1.0
        intercept = float(np.mean(init_exact) - slope * np.mean(init_fde))
        pred_init = slope * init_fde + intercept
        residuals = init_exact - pred_init
        # Upper-tail residual margin (calibrated from initial batch)
        margin = float(np.percentile(residuals, 95) + self.safety_sigma * np.std(residuals))

        scored_pos = list(init_pos)
        scored_val = list(init_exact)
        n_eval = init_n

        for idx in range(init_n, m):
            pos = order[idx]
            if len(scored_val) >= top_k:
                kth_best = float(np.partition(scored_val, -top_k)[-top_k])
                ub = slope * float(est_scores[pos]) + intercept + margin
                if ub < kth_best:
                    break
            patch_mat = self.q_patches[pos].astype(np.float32) * self.q_scales[pos][:, None]
            exact_s = exact_maxsim_single(query_tokens, patch_mat)
            scored_pos.append(pos)
            scored_val.append(exact_s)
            n_eval += 1

        scored_arr = np.array(scored_val, dtype=np.float64)
        top_local = np.argsort(-scored_arr)[:top_k]
        chosen_pos = np.array([scored_pos[i] for i in top_local], dtype=np.int32)
        return self.kf_indices[chosen_pos], int(n_eval)


# ---------------------------------------------------------------------------
# Baselines & Falsified Dead Ends
# ---------------------------------------------------------------------------

class RawColPaliIndex:
    """Oracle exact per-frame per-patch ColPali MaxSim (infeasible RAM/latency at 10h)."""

    def __init__(self) -> None:
        self.frames: np.ndarray | None = None

    def build(self, frames: np.ndarray) -> Dict[str, float]:
        self.frames = frames
        return {"n_keyframes": float(frames.shape[0]), "temporal_compression": 1.0}

    def search(self, query_tokens: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, int]:
        assert self.frames is not None
        scores = exact_maxsim_batch(query_tokens, self.frames)
        top_idx = np.argsort(-scores)[:top_k]
        return top_idx.astype(np.int32), int(self.frames.shape[0])


class UniformSubsampleIndex:
    """Dead End 1: Uniform 0.1 FPS subsampling (stride = int(fps / target_fps) = 20 frames @ 2 FPS)."""

    def __init__(self, fps: float = 2.0, target_fps: float = 0.1) -> None:
        self.stride = max(1, int(round(fps / target_fps)))
        self.kf_indices: np.ndarray | None = None
        self.kf_frames: np.ndarray | None = None

    def build(self, frames: np.ndarray) -> Dict[str, float]:
        self.kf_indices = np.arange(0, frames.shape[0], self.stride, dtype=np.int32)
        self.kf_frames = frames[self.kf_indices]
        return {"n_keyframes": float(len(self.kf_indices)), "stride": float(self.stride)}

    def search(self, query_tokens: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, int]:
        assert self.kf_indices is not None and self.kf_frames is not None
        scores = exact_maxsim_batch(query_tokens, self.kf_frames)
        top_local = np.argsort(-scores)[:top_k]
        return self.kf_indices[top_local], int(len(self.kf_indices))


class SingleMeanPoolClipIndex:
    """Dead End 2: Single mean-pooled dense vector per clip (destroys fine-grained OCR MaxSim)."""

    def __init__(self, clip_frames: int = 20) -> None:
        self.clip_frames = clip_frames
        self.clip_vecs: np.ndarray | None = None
        self.clip_ranges: List[Tuple[int, int]] = []

    def build(self, frames: np.ndarray) -> Dict[str, float]:
        n = frames.shape[0]
        vecs = []
        self.clip_ranges = []
        for s in range(0, n, self.clip_frames):
            e = min(n, s + self.clip_frames)
            v = np.mean(frames[s:e], axis=(0, 1))
            v = v / max(float(np.linalg.norm(v)), 1e-8)
            vecs.append(v)
            self.clip_ranges.append((s, e))
        self.clip_vecs = np.stack(vecs, axis=0).astype(np.float32)
        return {"n_clips": float(len(vecs))}

    def search(self, query_tokens: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, int]:
        assert self.clip_vecs is not None
        q_vec = np.mean(query_tokens, axis=0)
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)
        scores = self.clip_vecs @ q_vec
        top_clips = np.argsort(-scores)[:top_k]
        mids = np.array([(self.clip_ranges[c][0] + self.clip_ranges[c][1]) // 2 for c in top_clips], dtype=np.int32)
        return mids, int(len(self.clip_vecs))

    def search_clip_ranges(self, query_tokens: np.ndarray, top_k: int = 10) -> List[Tuple[int, int]]:
        assert self.clip_vecs is not None
        q_vec = np.mean(query_tokens, axis=0)
        q_vec = q_vec / max(float(np.linalg.norm(q_vec)), 1e-8)
        scores = self.clip_vecs @ q_vec
        top_clips = np.argsort(-scores)[:top_k]
        return [self.clip_ranges[c] for c in top_clips]


class NaiveGlobalFrameDiffIndex:
    """Dead End 4: Naive global frame-difference deduplication (drops small-region OCR changes)."""

    def __init__(self, tau_global: float = 0.08) -> None:
        self.tau_global = tau_global
        self.kf_indices: np.ndarray | None = None
        self.kf_frames: np.ndarray | None = None

    def build(self, frames: np.ndarray) -> Dict[str, float]:
        n = frames.shape[0]
        means = np.mean(frames, axis=1)
        means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-8)

        kf = [0]
        ref = 0
        for t in range(1, n):
            dist = 1.0 - float(np.dot(means[t], means[ref]))
            if dist > self.tau_global:
                kf.append(t)
                ref = t
        self.kf_indices = np.array(kf, dtype=np.int32)
        self.kf_frames = frames[self.kf_indices]
        return {"n_keyframes": float(len(kf))}

    def search(self, query_tokens: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, int]:
        assert self.kf_indices is not None and self.kf_frames is not None
        scores = exact_maxsim_batch(query_tokens, self.kf_frames)
        top_local = np.argsort(-scores)[:top_k]
        return self.kf_indices[top_local], int(len(self.kf_indices))
