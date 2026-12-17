"""
Fused Sorting-Free Dual-Pivot Top-p + XGrammar Bitmask Sampling (Triton GPU Kernel).

Problem 2 from AI Compute Optimization Audit (Section 8):
Eliminates the extra HBM read/write pass of XGrammar's in-place bitmask kernel and
avoids materializing the FP32 probability tensor or running an O(V log V) sort.

Key algorithmic components:
1. Pass 1 (Fused Masked Online Softmax + Gumbel-Max Proposal + Tile-Max Recording):
   - Loads packed uint32 XGrammar bitmask words (32x smaller than FP32 logits).
   - CTA-uniform tile early-out: skips the entire HBM logit load when all bitmask
     words in a tile are zero (zero intra-warp divergence).
   - Branchless predication (`tl.where`) eliminates intra-warp divergence on mixed tiles.
   - Computes exact masked max `m_star`, exact partition sum `Z`, and top-1 token + tie count.
   - Simultaneously draws an exact candidate token `c0 ~ q` via Philox Gumbel-Max
     without needing `Z` beforehand.
   - Records per-tile max valid logit `tile_max[t]` in a tiny L1/L2-resident scratch
     buffer (1 KB/row for V=256K, BLOCK_SIZE=1024).
   - 1-Pass Early Exit (exact even under ties):
       (a) if `top_p >= 1.0`, return `c0` immediately;
       (b) if `1 / Z >= top_p` and `argmax_count == 1`, `S_p = {argmax_id}` uniquely -> return `argmax_id`;
       (c) if `cand_logit >= m_star`, then `S_{> m_star} = 0 < top_p * Z` -> return `c0` immediately.

2. Pass 2+ (Pipelined Dual-Pivot Rejection Verification with Tile-Max Pruning):
   - Verifies candidate pivot `theta_p = z[c]` by computing `S_gt_p = sum_{z_i > theta_p} exp(z_i - m_star)`.
   - Simultaneously evaluates a second upper probe pivot `theta_q = 0.5 * (theta_p + theta_h)`
     and draws independent Gumbel-Max candidates `(c_p, c_q)` on `{z_i > theta_p}` and `{z_i > theta_q}`.
   - Skips any tile `t` with `tile_max[t] <= theta_p` without touching HBM.
   - Accept iff `S_gt_p < top_p * Z` (exact theorem: TVD = 0).
   - Reject: jumps lower bound to `theta_q` if `S_gt_q >= top_p * Z`, else brackets `[theta_p, theta_q]`.

Note: This module can be imported on CPU-only machines to use the analytical HBM
traffic model (`estimate_hbm_traffic`) without requiring PyTorch or Triton.
"""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fused_mask_topp_kernel(
        logits_ptr,          # [B, V] fp16/bf16/fp32
        bitmask_ptr,         # [B, ceil(V / 32)] int32/uint32 packed XGrammar mask
        tile_max_ptr,        # [B, ceil(V / BLOCK_SIZE)] fp32 tiny L1/L2 scratchpad
        out_token_ptr,       # [B] int32 sampled token ID
        out_rounds_ptr,      # [B] int32 diagnostic: number of HBM passes executed
        stride_logits_b,
        stride_mask_b,
        stride_tmax_b,
        V: tl.constexpr,
        top_p,               # float32 scalar in (0, 1]
        inv_temp,            # float32 scalar = 1.0 / temperature
        seed,                # uint64/int64 PRNG seed
        MAX_ROUNDS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        One CTA (program) per batch row `b`.
        BLOCK_SIZE must be a multiple of 32 (recommended: 1024 = 32 uint32 mask words).
        """
        row_id = tl.program_id(0)
        row_logits_ptr = logits_ptr + row_id * stride_logits_b
        row_mask_ptr = bitmask_ptr + row_id * stride_mask_b
        row_tmax_ptr = tile_max_ptr + row_id * stride_tmax_b

        num_tiles = tl.cdiv(V, BLOCK_SIZE)
        WORDS_PER_TILE: tl.constexpr = BLOCK_SIZE // 32

        offs_in_tile = tl.arange(0, BLOCK_SIZE)
        word_offs = tl.arange(0, WORDS_PER_TILE)
        bit_word_idx = offs_in_tile >> 5          # offs // 32
        bit_shift = offs_in_tile & 31             # offs % 32
        neg_inf = -float("inf")

        # =====================================================================
        # PASS 1: Fused Bitmask + Online Softmax + Gumbel-Max Candidate c0
        # =====================================================================
        m_star = neg_inf
        z_sum = 0.0
        argmax_id = -1
        argmax_count = 0
        best_gumbel_score = neg_inf
        cand_id = -1
        cand_logit = neg_inf

        for t in range(0, num_tiles):
            tile_start = t * BLOCK_SIZE
            word_base = t * WORDS_PER_TILE
            w_idx = word_base + word_offs
            w_in_bounds = (w_idx * 32) < V

            # Load 32 uint32 bitmask words (128B = 1 cache line) BEFORE touching logits
            mask_words = tl.load(row_mask_ptr + w_idx, mask=w_in_bounds, other=0)

            # CTA-uniform early-out: skip HBM logit load entirely if tile is 100% masked
            tile_has_valid = tl.max(mask_words != 0, axis=0)
            if tile_has_valid:
                tok_idx = tile_start + offs_in_tile
                in_bounds = tok_idx < V

                # Unpack bitmask in registers (zero intra-warp divergence)
                elem_words = tl.load(
                    row_mask_ptr + word_base + bit_word_idx,
                    mask=in_bounds,
                    other=0,
                )
                is_valid = (((elem_words >> bit_shift) & 1) != 0) & in_bounds

                # Coalesced logit load + fused temperature scaling + branchless mask
                raw_z = tl.load(row_logits_ptr + tok_idx, mask=in_bounds, other=neg_inf).to(tl.float32)
                z = tl.where(is_valid, raw_z * inv_temp, neg_inf)

                # Tile max for online softmax AND Pass 2+ pruning
                t_max = tl.max(z, axis=0)
                tl.store(row_tmax_ptr + t, t_max)

                if t_max > neg_inf:
                    # Online softmax update
                    new_m = tl.maximum(m_star, t_max)
                    scale_old = tl.where(m_star > neg_inf, tl.exp(m_star - new_m), 0.0)
                    exp_tile = tl.where(is_valid, tl.exp(z - new_m), 0.0)
                    z_sum = z_sum * scale_old + tl.sum(exp_tile, axis=0)

                    # Track exact argmax token and tie count (for tie-safe 1-pass early exit)
                    is_tmax = (z == t_max) & is_valid
                    t_max_cnt = tl.sum(is_tmax.to(tl.int32), axis=0)
                    if t_max > m_star:
                        argmax_id = tl.min(tl.where(is_tmax, tok_idx, V), axis=0)
                        argmax_count = t_max_cnt
                    elif t_max == m_star:
                        argmax_count += t_max_cnt
                    m_star = new_m

                    # Simultaneous Gumbel-Max candidate draw c0 ~ q (exact, needs no Z)
                    u = tl.rand(seed, row_id * V + tok_idx)
                    u = tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)
                    g = -tl.log(-tl.log(u))
                    g_score = tl.where(is_valid, z + g, neg_inf)
                    t_best_g = tl.max(g_score, axis=0)
                    if t_best_g > best_gumbel_score:
                        best_gumbel_score = t_best_g
                        is_best = (g_score == t_best_g) & is_valid
                        cand_id = tl.min(tl.where(is_best, tok_idx, V), axis=0)
                        cand_logit = tl.max(tl.where(tok_idx == cand_id, z, neg_inf), axis=0)
            else:
                tl.store(row_tmax_ptr + t, neg_inf)

        # Edge case: all tokens masked out by grammar -> return sentinel -1
        if m_star == neg_inf or z_sum <= 0.0:
            tl.store(out_token_ptr + row_id, -1)
            tl.store(out_rounds_ptr + row_id, 1)
            return

        # 1-PASS EARLY EXITS (all mathematically exact, TVD = 0):
        # (a) top_p >= 1.0: c0 is already an exact draw from q over valid tokens
        if top_p >= 1.0:
            tl.store(out_token_ptr + row_id, cand_id)
            tl.store(out_rounds_ptr + row_id, 1)
            return

        # (b) Unique argmax with probability >= top_p: S_p = {argmax_id} uniquely
        if (1.0 / z_sum) >= top_p and argmax_count == 1:
            tl.store(out_token_ptr + row_id, argmax_id)
            tl.store(out_rounds_ptr + row_id, 1)
            return

        # (c) c0 drew an argmax-tied token: S_{> m_star} = 0 < top_p * Z -> exact accept
        if cand_logit >= m_star:
            tl.store(out_token_ptr + row_id, cand_id)
            tl.store(out_rounds_ptr + row_id, 1)
            return

        # =====================================================================
        # PASS 2+: Pipelined Dual-Pivot Rejection Verification + Tile-Max Pruning
        # =====================================================================
        theta_p = cand_logit
        theta_h = m_star
        target_mass = top_p * z_sum
        rounds_done = 1
        accepted = 0

        for r in range(1, MAX_ROUNDS + 1):
            if accepted == 0:
                rounds_done = r + 1
                # Secondary midpoint probe pivot in (theta_p, theta_h]
                theta_q = 0.5 * (theta_p + theta_h)

                s_gt_p = 0.0
                s_gt_q = 0.0

                best_gp = neg_inf
                next_id_p = argmax_id
                next_logit_p = m_star

                best_gq = neg_inf
                next_id_q = argmax_id
                next_logit_q = m_star

                round_seed = seed + r * 0x9E3779B9

                for t in range(0, num_tiles):
                    # TILE-MAX PRUNING: skip entire tile if no valid token exceeds theta_p!
                    t_max = tl.load(row_tmax_ptr + t)
                    if t_max > theta_p:
                        tile_start = t * BLOCK_SIZE
                        word_base = t * WORDS_PER_TILE
                        tok_idx = tile_start + offs_in_tile
                        in_bounds = tok_idx < V

                        elem_words = tl.load(
                            row_mask_ptr + word_base + bit_word_idx,
                            mask=in_bounds,
                            other=0,
                        )
                        is_valid = (((elem_words >> bit_shift) & 1) != 0) & in_bounds

                        raw_z = tl.load(row_logits_ptr + tok_idx, mask=in_bounds, other=neg_inf).to(tl.float32)
                        z = tl.where(is_valid, raw_z * inv_temp, neg_inf)

                        gt_p = is_valid & (z > theta_p)
                        gt_q = is_valid & (z > theta_q)

                        exp_z = tl.where(gt_p, tl.exp(z - m_star), 0.0)
                        s_gt_p += tl.sum(exp_z, axis=0)
                        s_gt_q += tl.sum(tl.where(gt_q, exp_z, 0.0), axis=0)

                        # Independent Gumbel noise for next candidate on {z > theta_p} and {z > theta_q}
                        u = tl.rand(round_seed, row_id * V + tok_idx)
                        u = tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)
                        g = -tl.log(-tl.log(u))

                        gp_score = tl.where(gt_p, z + g, neg_inf)
                        t_best_gp = tl.max(gp_score, axis=0)
                        if t_best_gp > best_gp:
                            best_gp = t_best_gp
                            is_bp = (gp_score == t_best_gp) & gt_p
                            next_id_p = tl.min(tl.where(is_bp, tok_idx, V), axis=0)
                            next_logit_p = tl.max(tl.where(tok_idx == next_id_p, z, neg_inf), axis=0)

                        gq_score = tl.where(gt_q, z + g, neg_inf)
                        t_best_gq = tl.max(gq_score, axis=0)
                        if t_best_gq > best_gq:
                            best_gq = t_best_gq
                            is_bq = (gq_score == t_best_gq) & gt_q
                            next_id_q = tl.min(tl.where(is_bq, tok_idx, V), axis=0)
                            next_logit_q = tl.max(tl.where(tok_idx == next_id_q, z, neg_inf), axis=0)

                # Exact acceptance test: cand_id in S_p iff S_{> theta_p} < top_p * Z
                if s_gt_p < target_mass:
                    accepted = 1
                else:
                    # Dual-pivot jump: if S_{> theta_q} >= top_p * Z, jump straight past theta_q
                    if s_gt_q >= target_mass:
                        cand_id = next_id_q
                        theta_p = next_logit_q
                    else:
                        cand_id = next_id_p
                        theta_p = next_logit_p
                        theta_h = theta_q

                    # Immediate accept if next candidate reached m_star
                    if theta_p >= m_star:
                        accepted = 1

        tl.store(out_token_ptr + row_id, cand_id)
        tl.store(out_rounds_ptr + row_id, rounds_done)


    def fused_topp_mask_sample(
        logits: "torch.Tensor",
        bitmask: "torch.Tensor",
        top_p: float = 0.9,
        temperature: float = 1.0,
        seed: int = 42,
        block_size: int = 1024,
        max_rounds: int = 16,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """
        Launch the fused XGrammar bitmask + sorting-free Dual-Pivot Top-p kernel.

        Args:
            logits: [B, V] tensor (float16, bfloat16, or float32) on CUDA.
            bitmask: [B, ceil(V/32)] int32/uint32 packed bitmask on CUDA.
            top_p: Nucleus probability threshold in (0, 1].
            temperature: Softmax temperature (> 0).
            seed: PRNG seed for Philox Gumbel-Max sampling.
            block_size: Tile size (multiple of 32; default 1024).
            max_rounds: Maximum rejection refinement rounds (safety cap).

        Returns:
            (sampled_tokens [B], rounds_executed [B])
        """
        assert logits.ndim == 2 and bitmask.ndim == 2
        B, V = logits.shape
        num_tiles = triton.cdiv(V, block_size)

        tile_max_buf = torch.empty((B, num_tiles), device=logits.device, dtype=torch.float32)
        out_tokens = torch.empty((B,), device=logits.device, dtype=torch.int32)
        out_rounds = torch.empty((B,), device=logits.device, dtype=torch.int32)

        inv_temp = 1.0 / float(temperature)
        grid = (B,)
        _fused_mask_topp_kernel[grid](
            logits,
            bitmask,
            tile_max_buf,
            out_tokens,
            out_rounds,
            logits.stride(0),
            bitmask.stride(0),
            tile_max_buf.stride(0),
            V=V,
            top_p=float(top_p),
            inv_temp=inv_temp,
            seed=int(seed),
            MAX_ROUNDS=max_rounds,
            BLOCK_SIZE=block_size,
            num_warps=4 if block_size <= 1024 else 8,
        )
        return out_tokens, out_rounds


# =============================================================================
# Analytical HBM Byte-Traffic & Roofline Latency Model (CPU-Runnable)
# =============================================================================

@dataclass(frozen=True)
class HBMTrafficBreakdown:
    vocab_size: int
    dtype_bytes: int
    unfused_full_bytes: float          # XGrammar (R+W) + Softmax (R+W) + FlashInfer Top-p (R)
    unfused_semi_fused_bytes: float    # XGrammar (R+W) + Fused Softmax/Top-p (R)
    fused_no_skip_bytes: float         # Our fused kernel without tile skipping
    fused_with_skip_bytes: float       # Our fused kernel with bitmask early-out + tile_max pruning
    reduction_vs_full: float           # unfused_full / fused_with_skip
    reduction_vs_semi: float           # unfused_semi / fused_with_skip


def estimate_hbm_traffic(
    vocab_size: int,
    dtype_bytes: int = 2,
    avg_pass1_tile_read_frac: float = 1.0,
    avg_pass2plus_tile_read_frac: float = 0.05,
    avg_extra_passes: float = 1.0,
    unfused_topp_passes: float = 1.15,
    l2_caches_probs_in_unfused: bool = True,
) -> HBMTrafficBreakdown:
    """
    Analytical per-row HBM byte-traffic model comparing separate vs. fused kernels.

    All quantities are in bytes per batch row (multiply by B for total batch HBM traffic).
    Bitmask size = V / 8 bytes (1 bit per token).

    Baselines:
    1. Unfused Full Pipeline (Standard vLLM/SGLang: XGrammar -> Softmax -> FlashInfer):
       - XGrammar apply_token_bitmask_inplace: reads logits (s*V) + mask (V/8), writes logits (s*V)
       - Softmax kernel: reads logits (s*V), writes FP32 probs (4*V)
       - FlashInfer top_p_sampling_from_probs: reads FP32 probs (4*V * passes; 1 pass if L2 hits)
    2. Unfused Semi-Fused Pipeline (XGrammar -> hypothetical Fused Softmax+Top-p):
       - XGrammar apply_token_bitmask_inplace: reads logits (s*V) + mask (V/8), writes logits (s*V)
       - Fused Softmax+Top-p: reads logits (s*V * (1 + extra))
    3. Our Fused Kernel (No Tile Skip):
       - Pass 1: reads logits (s*V) + mask (V/8)
       - Pass 2+: reads logits (s*V) + mask (V/8) per extra pass
    4. Our Fused Kernel (Bitmask Tile Early-Out + Tile-Max Pruning):
       - Pass 1: reads mask (V/8) + active_tile_frac * logits (s*V)
       - Pass 2+: reads only surviving tiles (pass2plus_tile_read_frac * (s*V + V/8))
         Note: tile_max buffer is 4 * ceil(V/1024) <= 1 KB/row (L1/L2 resident).
    """
    V = float(vocab_size)
    s = float(dtype_bytes)
    mask_bytes = V / 8.0

    # Baseline 1: XGrammar (R+W) + Softmax (R+W fp32) + FlashInfer Top-p (R fp32)
    xgrammar_bytes = 2.0 * s * V + mask_bytes
    softmax_bytes = s * V + 4.0 * V
    fi_passes = 1.0 if l2_caches_probs_in_unfused else unfused_topp_passes
    flashinfer_bytes = fi_passes * 4.0 * V
    unfused_full = xgrammar_bytes + softmax_bytes + flashinfer_bytes

    # Baseline 2: XGrammar (R+W) + Fused Softmax/Top-p (no intermediate probs write)
    unfused_semi = xgrammar_bytes + (1.0 + avg_extra_passes) * s * V

    # Ours (without tile skipping)
    fused_no_skip = (1.0 + avg_extra_passes) * (s * V + mask_bytes)

    # Ours (with Pass-1 bitmask tile early-out + Pass-2+ tile_max pruning)
    pass1_bytes = mask_bytes + avg_pass1_tile_read_frac * (s * V)
    pass2plus_bytes = avg_pass2plus_tile_read_frac * (s * V + mask_bytes)
    fused_with_skip = pass1_bytes + pass2plus_bytes

    return HBMTrafficBreakdown(
        vocab_size=vocab_size,
        dtype_bytes=dtype_bytes,
        unfused_full_bytes=unfused_full,
        unfused_semi_fused_bytes=unfused_semi,
        fused_no_skip_bytes=fused_no_skip,
        fused_with_skip_bytes=fused_with_skip,
        reduction_vs_full=unfused_full / max(fused_with_skip, 1.0),
        reduction_vs_semi=unfused_semi / max(fused_with_skip, 1.0),
    )


def project_gpu_latency_us(
    bytes_per_row: float,
    batch_size: int,
    hbm_bw_tb_s: float = 3.35,
    num_kernel_launches: int = 1,
    launch_overhead_us: float = 4.0,
) -> float:
    """
    First-order HBM-bound roofline latency model in microseconds:
        t_us = num_launches * launch_overhead_us + (B * bytes_per_row) / (BW * 1e6)
    Default BW = 3.35 TB/s (NVIDIA H100 SXM5). RTX 4090 = 1.008 TB/s.
    """
    transfer_us = (batch_size * bytes_per_row) / (hbm_bw_tb_s * 1e6)
    return num_kernel_launches * launch_overhead_us + transfer_us


if __name__ == "__main__":
    print(f"HAS_TRITON = {HAS_TRITON}")
    for V in (32768, 131072, 262144):
        b = estimate_hbm_traffic(
            vocab_size=V,
            dtype_bytes=2,
            avg_pass1_tile_read_frac=0.25,
            avg_pass2plus_tile_read_frac=0.04,
            avg_extra_passes=0.7,
        )
        print(
            f"V={V:>6d} (BF16): unfused_full={b.unfused_full_bytes/1024:.1f} KB, "
            f"fused_skip={b.fused_with_skip_bytes/1024:.1f} KB "
            f"({b.reduction_vs_full:.2f}x vs full, {b.reduction_vs_semi:.2f}x vs semi)"
        )
