"""
Pathway D: Cross-Layer Online SVD (xKV) & Hybrid KIVI + Quest.

1. xKV: Concatenates adjacent-layer KV caches M = [K^(1), ..., K^(L)] in R^{N x (L*d)},
   computes truncated SVD M ~= A @ B (shared basis A in R^{N x r}, per-layer coeffs B_l in R^{r x d}),
   and maps exact accuracy across high vs. low cross-layer alignment and rare buried NIAH needles.
2. Hybrid KIVI + Quest: Stores non-sink, non-residual KV pages in KIVI 2-bit (or 3-bit)
   with page size P aligned to KIVI's per-channel Key group size G = P.
   Key architectural insight: KIVI's per-channel (k_min, scale) metadata ALREADY encodes
   Quest's exact per-page (k_min, k_max) upper-bound envelope with ZERO extra metadata bytes!
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Tuple
import numpy as np

from .harness import StressContext, cosine_sim, exact_attention, rel_l2_error
from .quantization import evaluate_passkey_accuracy, quantize_per_channel, quantize_per_token


@dataclass
class XKVResult:
    alignment: float
    rank: int
    compression_ratio: float
    hbm_capacity_saved_pct: float
    fused_bw_saved_pct: float
    unfused_per_layer_bw_saved_pct: float
    svd_time_ms: float
    local_rel_l2: float
    local_cosine: float
    niah_rel_l2: float
    niah_cosine: float
    niah_needle_mass_ratio: float


@dataclass
class HybridResult:
    method: str
    regime: str
    seq_len: int
    bits: int
    page_size: int
    budget: int
    compression_ratio: float
    hbm_capacity_saved_pct: float
    hbm_bandwidth_saved_pct: float
    rel_l2_error: float
    cosine_sim: float
    target_token_recall: float
    passkey_digit_acc: float
    passkey_exact_match: bool


def _fast_truncated_svd(M: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact truncated SVD for tall matrix M (N, C) where C <= N.
    Uses eigendecomposition of Gram matrix M^T M (C x C) for speed,
    returning A = U_r * S_r (N, r) and B = V_r^T (r, C).
    """
    N, C = M.shape
    r = min(rank, N, C)
    # Gram matrix in float64 for numerical stability
    M64 = M.astype(np.float64, copy=False)
    G = M64.T @ M64
    evals, evecs = np.linalg.eigh(G)
    # Descending order
    idx = np.argsort(evals)[::-1][:r]
    V_r = evecs[:, idx]                 # (C, r)
    A = (M64 @ V_r).astype(np.float32)  # (N, r) = U_r @ Sigma_r
    B = V_r.T.astype(np.float32)        # (r, C) = V_r^T
    return A, B


def evaluate_xkv(
    ml_data: Dict[str, np.ndarray],
    alignment: float,
    ranks: Tuple[int, ...] = (512, 256, 128, 64),
) -> List[XKVResult]:
    """
    Evaluate online cross-layer SVD (xKV) across target ranks on multi-layer KV data.
    """
    K_layers = ml_data["K"]  # (L, N, d)
    V_layers = ml_data["V"]  # (L, N, d)
    q_local = ml_data["q_local"]
    q_niah = ml_data["q_niah"]
    needle_idx = ml_data["needle_indices"]

    L, N, d = K_layers.shape
    # Concatenate across layers along feature axis: (N, L*d)
    M_K = np.transpose(K_layers, (1, 0, 2)).reshape(N, L * d)
    M_V = np.transpose(V_layers, (1, 0, 2)).reshape(N, L * d)

    # Exact per-layer baselines
    exact_loc = [exact_attention(q_local[l], K_layers[l], V_layers[l]) for l in range(L)]
    exact_niah = [exact_attention(q_niah[l], K_layers[l], V_layers[l]) for l in range(L)]

    results: List[XKVResult] = []
    full_elems = 2 * L * N * d

    for r in ranks:
        t0 = time.perf_counter()
        A_K, B_K = _fast_truncated_svd(M_K, r)
        A_V, B_V = _fast_truncated_svd(M_V, r)
        svd_ms = (time.perf_counter() - t0) * 1000.0

        # Storage: A_K (N, r) + B_K (r, L*d) + A_V (N, r) + B_V (r, L*d)
        comp_elems = 2 * (N * r + r * L * d)
        comp_ratio = full_elems / comp_elems
        cap_saved = 100.0 * (1.0 - comp_elems / full_elems)

        # Decode bandwidth:
        # - Fused across L layers (reads shared A_K, A_V once per group): reads comp_elems
        fused_bw_saved = cap_saved
        # - Unfused per-layer (each layer reads A_K (N,r) + B_{K,l} (r,d) independently):
        unfused_elems = 2 * L * (N * r + r * d)
        unfused_bw_saved = 100.0 * (1.0 - unfused_elems / full_elems)

        loc_l2s, loc_coss = [], []
        niah_l2s, niah_coss, mass_ratios = [], [], []

        for l in range(L):
            B_Kl = B_K[:, l * d : (l + 1) * d]  # (r, d)
            B_Vl = B_V[:, l * d : (l + 1) * d]  # (r, d)

            # MLA-style latent decode (mathematically identical to A @ B_l):
            # logits = (A_K @ (B_Kl @ q)) / sqrt(d); out = (w @ A_V) @ B_Vl
            def _latent_attn(q_vec: np.ndarray):
                q_lat = B_Kl @ q_vec
                logits = (A_K @ q_lat) / np.sqrt(d)
                mx = np.max(logits)
                e = np.exp(logits - mx)
                w = e / np.sum(e)
                out = (w @ A_V) @ B_Vl
                return out, w

            out_l, _ = _latent_attn(q_local[l])
            loc_l2s.append(rel_l2_error(out_l, exact_loc[l][0]))
            loc_coss.append(cosine_sim(out_l, exact_loc[l][0]))

            out_n, w_n = _latent_attn(q_niah[l])
            niah_l2s.append(rel_l2_error(out_n, exact_niah[l][0]))
            niah_coss.append(cosine_sim(out_n, exact_niah[l][0]))

            true_mass = float(np.sum(exact_niah[l][1][needle_idx]))
            approx_mass = float(np.sum(w_n[needle_idx]))
            mass_ratios.append(approx_mass / (true_mass + 1e-12))

        results.append(
            XKVResult(
                alignment=alignment,
                rank=r,
                compression_ratio=comp_ratio,
                hbm_capacity_saved_pct=cap_saved,
                fused_bw_saved_pct=fused_bw_saved,
                unfused_per_layer_bw_saved_pct=unfused_bw_saved,
                svd_time_ms=svd_ms,
                local_rel_l2=float(np.mean(loc_l2s)),
                local_cosine=float(np.mean(loc_coss)),
                niah_rel_l2=float(np.mean(niah_l2s)),
                niah_cosine=float(np.mean(niah_coss)),
                niah_needle_mass_ratio=float(np.mean(mass_ratios)),
            )
        )

    return results


class HybridKIVIQuestCache:
    """
    Hybrid KIVI + Quest Cache with Zero-Extra-Metadata Envelope Fusion.

    Layout:
      - First `n_sink` tokens: exact FP16 (always attended)
      - Last `residual_len` tokens: exact FP16 residual buffer (always attended)
      - Middle tokens partitioned into pages of size P:
          * K quantized per-channel with group_size = P (storing FP16 k_min & scale per page)
          * V quantized per-token with group_size = v_group_size
          * Because k_max = k_min + (2^b - 1) * scale is algebraically recovered from KIVI's
            existing per-channel metadata, Quest's upper-bound page index costs 0 EXTRA BYTES!
    """

    def __init__(
        self,
        K: np.ndarray,
        V: np.ndarray,
        bits: int = 2,
        page_size: int = 32,
        v_group_size: int = 64,
        n_sink: int = 4,
        residual_len: int = 128,
    ):
        self.N, self.d = K.shape
        self.bits = bits
        self.page_size = page_size
        self.v_group_size = min(v_group_size, self.d)
        self.n_sink = min(n_sink, self.N)
        self.residual_len = min(residual_len, max(0, self.N - self.n_sink))

        self.mid_start = self.n_sink
        self.mid_end = self.N - self.residual_len
        self.n_mid = self.mid_end - self.mid_start
        self.num_mid_pages = (self.n_mid + page_size - 1) // page_size if self.n_mid > 0 else 0

        # Store exact FP16 sinks and residual, and KIVI-quantized middle pages
        self.K_hat = K.copy()
        self.V_hat = V.copy()

        self.page_k_min = np.empty((self.num_mid_pages, self.d), dtype=np.float32)
        self.page_k_max = np.empty((self.num_mid_pages, self.d), dtype=np.float32)

        qmax = float((1 << bits) - 1)
        for p in range(self.num_mid_pages):
            s = self.mid_start + p * page_size
            e = min(self.mid_end, s + page_size)
            k_block = K[s:e]
            mn = np.min(k_block, axis=0)
            mx = np.max(k_block, axis=0)
            scale = (mx - mn) / qmax
            safe_scale = np.where(scale > 1e-12, scale, 1.0)
            q_k = np.clip(np.round((k_block - mn[None, :]) / safe_scale[None, :]), 0.0, qmax)
            self.K_hat[s:e] = (q_k * safe_scale[None, :] + mn[None, :]).astype(np.float32)
            # Exact envelope derived from the same KIVI per-channel (mn, scale) metadata!
            self.page_k_min[p] = mn
            self.page_k_max[p] = mn + qmax * scale

        if self.n_mid > 0:
            self.V_hat[self.mid_start : self.mid_end] = quantize_per_token(
                V[self.mid_start : self.mid_end], bits=bits, group_size=self.v_group_size
            )

    def select_indices(self, q: np.ndarray, budget: int) -> Tuple[np.ndarray, int]:
        """Select sink + residual (always kept in FP16) + top Quest pages from quantized middle."""
        sinks = np.arange(0, self.n_sink, dtype=np.int64)
        residual = np.arange(self.mid_end, self.N, dtype=np.int64)
        fixed_count = len(sinks) + len(residual)

        rem_tokens = max(0, budget - fixed_count)
        k_pages = min(self.num_mid_pages, max(1, rem_tokens // self.page_size)) if self.num_mid_pages > 0 else 0

        if k_pages == 0:
            return np.concatenate([sinks, residual]), 0

        prod_min = self.page_k_min * q[None, :]
        prod_max = self.page_k_max * q[None, :]
        scores = np.sum(np.maximum(prod_min, prod_max), axis=-1)

        if k_pages >= self.num_mid_pages:
            chosen_pages = np.arange(self.num_mid_pages, dtype=np.int64)
        else:
            chosen_pages = np.sort(np.argpartition(scores, -k_pages)[-k_pages:])

        parts = [sinks]
        for p in chosen_pages:
            s = self.mid_start + int(p) * self.page_size
            e = min(self.mid_end, s + self.page_size)
            parts.append(np.arange(s, e, dtype=np.int64))
        parts.append(residual)
        return np.concatenate(parts), len(chosen_pages)

    def memory_accounting(self, selected_mid_pages: int) -> Tuple[float, float, float]:
        """
        Exact HBM capacity & decode bandwidth accounting vs. FP16 Full-KV.
        Note: KIVI per-channel K metadata (k_min, scale) IS the Quest envelope (0 extra bytes!).
        """
        full_kv_bytes = 2 * self.N * self.d * 2.0
        n_fp16 = self.n_sink + self.residual_len
        fp16_bytes = 2 * n_fp16 * self.d * 2.0

        # Middle quantized storage
        mid_payload_bytes = 2 * self.n_mid * self.d * (self.bits / 8.0)
        k_meta_bytes = self.num_mid_pages * self.d * 4.0  # FP16 (k_min, scale) per page = Quest index!
        v_groups = (self.d + self.v_group_size - 1) // self.v_group_size
        v_meta_bytes = self.n_mid * v_groups * 4.0

        total_cap_bytes = fp16_bytes + mid_payload_bytes + k_meta_bytes + v_meta_bytes
        comp_ratio = full_kv_bytes / total_cap_bytes
        cap_saved_pct = 100.0 * (1.0 - total_cap_bytes / full_kv_bytes)

        # Decode bandwidth:
        # 1. Read all K page metadata (k_min, scale) for Quest scoring
        # 2. Read FP16 sinks + FP16 residual
        # 3. Read ONLY selected_mid_pages of quantized K & V (+ their V metadata)
        sel_mid_tokens = min(self.n_mid, selected_mid_pages * self.page_size)
        sel_payload_bytes = 2 * sel_mid_tokens * self.d * (self.bits / 8.0)
        sel_v_meta_bytes = sel_mid_tokens * v_groups * 4.0
        decode_read_bytes = k_meta_bytes + fp16_bytes + sel_payload_bytes + sel_v_meta_bytes
        bw_saved_pct = 100.0 * (1.0 - decode_read_bytes / full_kv_bytes)
        return comp_ratio, cap_saved_pct, bw_saved_pct

    def attend(self, q: np.ndarray, budget: int) -> Tuple[np.ndarray, np.ndarray, int]:
        sel_idx, n_pages = self.select_indices(q, budget)
        out, _, _ = exact_attention(q, self.K_hat, self.V_hat, indices=sel_idx)
        return out, sel_idx, n_pages


def evaluate_hybrid_suite(
    ctx: StressContext,
    budget: int = 1024,
    page_size: int = 32,
    bits_list: Tuple[int, ...] = (2, 3),
) -> List[HybridResult]:
    """Evaluate Hybrid KIVI+Quest (2-bit & 3-bit) across local_decay, niah, and topic_shift."""
    N = ctx.K.shape[0]
    regimes = [
        ("local_decay", ctx.q_local, np.arange(N - ctx.config.local_window, N)),
        ("niah", ctx.q_niah, ctx.needle_indices),
        ("topic_shift", ctx.q_topic_shift, ctx.topic_b_indices),
    ]

    out_results: List[HybridResult] = []
    for bits in bits_list:
        cache = HybridKIVIQuestCache(
            ctx.K,
            ctx.V,
            bits=bits,
            page_size=page_size,
            v_group_size=64,
            n_sink=ctx.config.n_sink,
            residual_len=128,
        )

        # Evaluate multi-digit passkey accuracy with Hybrid KIVI+Quest selection
        correct = 0
        for i in range(len(ctx.passkey_true_digits)):
            out_p, _, _ = cache.attend(ctx.passkey_queries[i], budget=budget)
            pred = int(np.argmax(ctx.digit_codebook @ out_p))
            if pred == int(ctx.passkey_true_digits[i]):
                correct += 1
        pk_acc = correct / len(ctx.passkey_true_digits)
        pk_exact = (correct == len(ctx.passkey_true_digits))

        for regime_name, q, target_idx in regimes:
            exact_out, _, _ = exact_attention(q, ctx.K, ctx.V)
            approx_out, sel_idx, n_pages = cache.attend(q, budget=budget)
            comp_ratio, cap_saved, bw_saved = cache.memory_accounting(n_pages)

            target_set = set(int(i) for i in target_idx)
            kept = sum(1 for i in sel_idx if int(i) in target_set)
            tok_recall = kept / max(len(target_set), 1)

            out_results.append(
                HybridResult(
                    method=f"Hybrid KIVI-{bits}b+Quest(P={page_size})",
                    regime=regime_name,
                    seq_len=N,
                    bits=bits,
                    page_size=page_size,
                    budget=budget,
                    compression_ratio=comp_ratio,
                    hbm_capacity_saved_pct=cap_saved,
                    hbm_bandwidth_saved_pct=bw_saved,
                    rel_l2_error=rel_l2_error(approx_out, exact_out),
                    cosine_sim=cosine_sim(approx_out, exact_out),
                    target_token_recall=tok_recall,
                    passkey_digit_acc=pk_acc,
                    passkey_exact_match=pk_exact,
                )
            )
    return out_results
