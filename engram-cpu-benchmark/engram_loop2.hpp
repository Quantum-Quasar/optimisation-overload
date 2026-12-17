#pragma once

#include "engram_core.hpp"
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace engram {

// ============================================================================
// Aux precomputed constants for Pathway A (IFMA, AVX2, Lemire32, Pow2)
// ============================================================================
struct Loop2TableExt {
    alignas(64) uint64_t r2_32[TOTAL_HEADS];      // (2^32) % P_h
    alignas(64) uint64_t m52[TOTAL_HEADS];        // floor(2^52 / P_h)
    alignas(64) uint64_t mult_lo[MAX_NGRAM][TOTAL_HEADS];
    alignas(64) uint64_t mult_hi[MAX_NGRAM][TOTAL_HEADS];
    alignas(64) uint32_t pow2_mask[TOTAL_HEADS];  // largest (2^k - 1) < P_h
    bool ifma_eligible = true;                    // true iff all P_h < 2^20

    void init(const EngramTables& tbl) {
        ifma_eligible = true;
        for (int h = 0; h < TOTAL_HEADS; ++h) {
            uint64_t p = tbl.primes[h];
            if (p >= (1ULL << 20)) ifma_eligible = false;
            r2_32[h] = (1ULL << 32) % p;
            m52[h]   = (1ULL << 52) / p;
            uint32_t k = 1;
            while ((k << 1) <= p) k <<= 1;
            pow2_mask[h] = k - 1;
            for (int o = 0; o < MAX_NGRAM; ++o) {
                mult_lo[o][h] = tbl.mult[o][h] & 0xFFFFFFFFULL;
                mult_hi[o][h] = tbl.mult[o][h] >> 32;
            }
        }
    }
};

// ============================================================================
// PATHWAY A: Arithmetic / Bit-Level Hashing
// ============================================================================

#if defined(__AVX512F__) && defined(__AVX512IFMA__)
// Fast 32-bit x 64-bit -> 64-bit product across 8 lanes using 2 vpmuludq (faster than 3-uop vpmullq)
inline __m512i mul_u32_u64_avx512(__m512i vx32, __m512i m_lo, __m512i m_hi) {
    __m512i lo = _mm512_mul_epu32(vx32, m_lo);
    __m512i hi = _mm512_slli_epi64(_mm512_mul_epu32(vx32, m_hi), 32);
    return _mm512_add_epi64(lo, hi);
}

// EXACT 64-by-32 modular reduction via AVX-512 IFMA (vpmadd52luq / vpmadd52huq).
// Proof: For all x in [0, 2^64-1] and P < 2^20 (tables up to 12 GiB):
//   y = x_hi * (2^32 % P) + x_lo  <= (2^32 - 1) * P < 2^52  (exact in 52 bits!)
//   q = floor(y * floor(2^52 / P) / 2^52) in {floor(y/P)-1, floor(y/P)}
//   r = y - q * P in [0, 2P - 1], single mask-sub yields exact x % P!
inline __m512i avx512_ifma_mod_u64_u20(__m512i vx, __m512i vR, __m512i vM52, __m512i vP) {
    const __m512i mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i vzero  = _mm512_setzero_si512();
    __m512i x_lo = _mm512_and_si512(vx, mask32);
    __m512i x_hi = _mm512_srli_epi64(vx, 32);
    __m512i y    = _mm512_madd52lo_epu64(x_lo, x_hi, vR);
    __m512i q    = _mm512_madd52hi_epu64(vzero, y, vM52);
    __m512i qp   = _mm512_madd52lo_epu64(vzero, q, vP);
    __m512i r    = _mm512_sub_epi64(y, qp);
    __mmask8 ge  = _mm512_cmpge_epu64_mask(r, vP);
    return _mm512_mask_sub_epi64(r, ge, r, vP);
}

inline void compute_8heads_a1_ifma(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    int order_idx, int base_idx,
    uint32_t* __restrict dst_8
) {
    __m512i vx0 = _mm512_set1_epi64(static_cast<long long>(x0));
    __m512i vx1 = _mm512_set1_epi64(static_cast<long long>(x1));
    __m512i m0l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[0][base_idx]));
    __m512i m0h = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_hi[0][base_idx]));
    __m512i m1l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[1][base_idx]));
    __m512i m1h = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_hi[1][base_idx]));
    __m512i h = _mm512_xor_si512(mul_u32_u64_avx512(vx0, m0l, m0h),
                                 mul_u32_u64_avx512(vx1, m1l, m1h));
    if (order_idx >= 1) {
        __m512i vx2 = _mm512_set1_epi64(static_cast<long long>(x2));
        __m512i m2l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[2][base_idx]));
        __m512i m2h = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_hi[2][base_idx]));
        h = _mm512_xor_si512(h, mul_u32_u64_avx512(vx2, m2l, m2h));
    }
    if (order_idx >= 2) {
        __m512i vx3 = _mm512_set1_epi64(static_cast<long long>(x3));
        __m512i m3l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[3][base_idx]));
        __m512i m3h = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_hi[3][base_idx]));
        h = _mm512_xor_si512(h, mul_u32_u64_avx512(vx3, m3l, m3h));
    }
    __m512i vR   = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.r2_32[base_idx]));
    __m512i vM52 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.m52[base_idx]));
    __m512i vP   = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.primes_u64[base_idx]));
    __m512i rem  = avx512_ifma_mod_u64_u20(h, vR, vM52, vP);
    __m256i rem32 = _mm512_cvtepi64_epi32(rem);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_8), rem32);
}
#endif

// A1: Exact AVX-512 IFMA (100% bit-identical to V0 `% P`)
inline void compute_ids_a1_ifma_exact(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids
) {
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
    if (!ext.ifma_eligible) {
        compute_ids_v1_fastmod(tbl, batch, out_ids);
        return;
    }
    const int T = batch.num_tokens;
    for (int t = 0; t < T; ++t) {
        uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        if (!batch.valid[t]) {
            std::memset(ids_t, 0, TOTAL_HEADS * sizeof(uint32_t));
            continue;
        }
        const auto& w = batch.window[t];
        const uint64_t x0 = w[0], x1 = w[1], x2 = w[2], x3 = w[3];
        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                int base_idx = head_index(layer, ord, 0);
                compute_8heads_a1_ifma(tbl, ext, x0, x1, x2, x3, ord, base_idx, ids_t + base_idx);
            }
        }
    }
#else
    compute_ids_v1_fastmod(tbl, batch, out_ids);
#endif
}

// A2: Exact AVX2 4-lane Barrett (100% bit-identical to V0 `% P`, portable to non-AVX-512 CPUs)
#if defined(__AVX2__)
inline __m256i mul_u32_u64_avx2(__m256i vx32, __m256i m_lo, __m256i m_hi) {
    __m256i lo = _mm256_mul_epu32(vx32, m_lo);
    __m256i hi = _mm256_slli_epi64(_mm256_mul_epu32(vx32, m_hi), 32);
    return _mm256_add_epi64(lo, hi);
}

inline __m256i avx2_barrett_mod_u64_u32(__m256i vx, __m256i vm, __m256i vd) {
    const __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFFLL);
    __m256i vx_hi = _mm256_srli_epi64(vx, 32);
    __m256i vm_hi = _mm256_srli_epi64(vm, 32);

    __m256i p00 = _mm256_mul_epu32(vx, vm);
    __m256i p10 = _mm256_mul_epu32(vx_hi, vm);
    __m256i p01 = _mm256_mul_epu32(vx, vm_hi);
    __m256i p11 = _mm256_mul_epu32(vx_hi, vm_hi);

    __m256i mid = _mm256_add_epi64(
        _mm256_srli_epi64(p00, 32),
        _mm256_add_epi64(_mm256_and_si256(p10, mask32), _mm256_and_si256(p01, mask32))
    );
    __m256i q = _mm256_add_epi64(
        _mm256_add_epi64(p11, _mm256_srli_epi64(mid, 32)),
        _mm256_add_epi64(_mm256_srli_epi64(p10, 32), _mm256_srli_epi64(p01, 32))
    );

    // q * d (d < 2^32): (q_lo * d) + ((q_hi * d) << 32)
    __m256i qd = _mm256_add_epi64(
        _mm256_mul_epu32(q, vd),
        _mm256_slli_epi64(_mm256_mul_epu32(_mm256_srli_epi64(q, 32), vd), 32)
    );
    __m256i r = _mm256_sub_epi64(vx, qd);
    // Unsigned r >= d: since r < 2*d < 2^33, signed 64-bit compare is exact!
    __m256i lt = _mm256_cmpgt_epi64(vd, r);
    __m256i sub = _mm256_andnot_si256(lt, vd);
    return _mm256_sub_epi64(r, sub);
}
#endif

inline void compute_ids_a2_avx2_exact(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids
) {
#if defined(__AVX2__)
    const int T = batch.num_tokens;
    for (int t = 0; t < T; ++t) {
        uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        if (!batch.valid[t]) {
            std::memset(ids_t, 0, TOTAL_HEADS * sizeof(uint32_t));
            continue;
        }
        const auto& w = batch.window[t];
        const __m256i vx0 = _mm256_set1_epi64x(static_cast<long long>(w[0]));
        const __m256i vx1 = _mm256_set1_epi64x(static_cast<long long>(w[1]));
        const __m256i vx2 = _mm256_set1_epi64x(static_cast<long long>(w[2]));
        const __m256i vx3 = _mm256_set1_epi64x(static_cast<long long>(w[3]));

        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                for (int half = 0; half < 2; ++half) {
                    int base = head_index(layer, ord, half * 4);
                    __m256i m0l = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_lo[0][base]));
                    __m256i m0h = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_hi[0][base]));
                    __m256i m1l = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_lo[1][base]));
                    __m256i m1h = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_hi[1][base]));
                    __m256i h = _mm256_xor_si256(mul_u32_u64_avx2(vx0, m0l, m0h),
                                                 mul_u32_u64_avx2(vx1, m1l, m1h));
                    if (ord >= 1) {
                        __m256i m2l = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_lo[2][base]));
                        __m256i m2h = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_hi[2][base]));
                        h = _mm256_xor_si256(h, mul_u32_u64_avx2(vx2, m2l, m2h));
                    }
                    if (ord >= 2) {
                        __m256i m3l = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_lo[3][base]));
                        __m256i m3h = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ext.mult_hi[3][base]));
                        h = _mm256_xor_si256(h, mul_u32_u64_avx2(vx3, m3l, m3h));
                    }
                    __m256i vm  = _mm256_load_si256(reinterpret_cast<const __m256i*>(&tbl.barrett_m[base]));
                    __m256i vd  = _mm256_load_si256(reinterpret_cast<const __m256i*>(&tbl.primes_u64[base]));
                    __m256i rem = avx2_barrett_mod_u64_u32(h, vm, vd);
                    alignas(32) uint64_t tmp[4];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), rem);
                    for (int i = 0; i < 4; ++i) ids_t[base + i] = static_cast<uint32_t>(tmp[i]);
                }
            }
        }
    }
#else
    compute_ids_v1_fastmod(tbl, batch, out_ids);
#endif
}

// A3: HASH-CHANGING (NON-EXACT) 32-bit Folded Lemire Fastrange in AVX-512
// Computes ((uint64_t)(uint32_t)(h ^ (h >> 32)) * P) >> 32 across 8 heads in 1 vpmuludq + 1 shift!
// NOTE: Changes hash mapping (not drop-in bit-exact for `% P`; requires training with Lemire32).
inline void compute_ids_a3_lemire32_approx(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids
) {
#if defined(__AVX512F__)
    const int T = batch.num_tokens;
    for (int t = 0; t < T; ++t) {
        uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        if (!batch.valid[t]) {
            std::memset(ids_t, 0, TOTAL_HEADS * sizeof(uint32_t));
            continue;
        }
        const auto& w = batch.window[t];
        const __m512i vx0 = _mm512_set1_epi64(static_cast<long long>(w[0]));
        const __m512i vx1 = _mm512_set1_epi64(static_cast<long long>(w[1]));
        const __m512i vx2 = _mm512_set1_epi64(static_cast<long long>(w[2]));
        const __m512i vx3 = _mm512_set1_epi64(static_cast<long long>(w[3]));

        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                int base = head_index(layer, ord, 0);
                // 32-bit folded multiplicative-XOR hash (single vpmuludq per term!)
                __m512i m0l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[0][base]));
                __m512i m1l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[1][base]));
                __m512i h = _mm512_xor_si512(_mm512_mul_epu32(vx0, m0l), _mm512_mul_epu32(vx1, m1l));
                if (ord >= 1) {
                    __m512i m2l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[2][base]));
                    h = _mm512_xor_si512(h, _mm512_mul_epu32(vx2, m2l));
                }
                if (ord >= 2) {
                    __m512i m3l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[3][base]));
                    h = _mm512_xor_si512(h, _mm512_mul_epu32(vx3, m3l));
                }
                // Fold 64->32 and apply Lemire fastrange: (h32 * P) >> 32
                __m512i h32 = _mm512_xor_si512(h, _mm512_srli_epi64(h, 32));
                __m512i vP  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.primes_u64[base]));
                __m512i id  = _mm512_srli_epi64(_mm512_mul_epu32(h32, vP), 32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ids_t + base), _mm512_cvtepi64_epi32(id));
            }
        }
    }
#else
    (void)ext;
    compute_ids_v1_fastmod(tbl, batch, out_ids);
#endif
}

// A4: HASH-CHANGING (NON-EXACT) Power-of-Two Table Mask + Murmur3/SplitMix Finalizer
// Replaces prime modulo with bitmask `& pow2_mask[h]` (requires power-of-2 table sizing).
inline void compute_ids_a4_pow2_mixer_approx(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids
) {
#if defined(__AVX512F__)
    const int T = batch.num_tokens;
    const __m512i vmix = _mm512_set1_epi64(0x9e3779b1ULL);
    for (int t = 0; t < T; ++t) {
        uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        if (!batch.valid[t]) {
            std::memset(ids_t, 0, TOTAL_HEADS * sizeof(uint32_t));
            continue;
        }
        const auto& w = batch.window[t];
        const __m512i vx0 = _mm512_set1_epi64(static_cast<long long>(w[0]));
        const __m512i vx1 = _mm512_set1_epi64(static_cast<long long>(w[1]));
        const __m512i vx2 = _mm512_set1_epi64(static_cast<long long>(w[2]));
        const __m512i vx3 = _mm512_set1_epi64(static_cast<long long>(w[3]));

        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                int base = head_index(layer, ord, 0);
                __m512i m0l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[0][base]));
                __m512i m1l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[1][base]));
                __m512i h = _mm512_xor_si512(_mm512_mul_epu32(vx0, m0l), _mm512_mul_epu32(vx1, m1l));
                if (ord >= 1) {
                    __m512i m2l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[2][base]));
                    h = _mm512_xor_si512(h, _mm512_mul_epu32(vx2, m2l));
                }
                if (ord >= 2) {
                    __m512i m3l = _mm512_load_si512(reinterpret_cast<const __m512i*>(&ext.mult_lo[3][base]));
                    h = _mm512_xor_si512(h, _mm512_mul_epu32(vx3, m3l));
                }
                __m512i h32 = _mm512_xor_si512(h, _mm512_srli_epi64(h, 32));
                h32 = _mm512_mul_epu32(h32, vmix);
                __m256i id32 = _mm512_cvtepi64_epi32(_mm512_srli_epi64(h32, 16));
                __m256i vmask = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ext.pow2_mask[base]));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ids_t + base), _mm256_and_si256(id32, vmask));
            }
        }
    }
#else
    (void)tbl; (void)ext; (void)batch; (void)out_ids;
#endif
}

// ============================================================================
// PATHWAY B: Fused Downstream AVX-512 FP32 Gated Projection + Adaptive Gate
// ============================================================================
// Models DeepSeek V4.1's downstream Engram gated aggregation:
//   Y[t, layer, d] = sum_{ord=0..2} sum_{h=0..7} gate[t, layer, ord, h] * Row[id, d]
// Output per token is [NUM_LAYERS, D] = [2, 64] FP32 (512 B) instead of [48, 256 B] = 12,288 B.
// Accumulating in exact (ord, h) order guarantees 0-ULP bit-identical FP32 parity across B0..B4!

inline void init_float_tables(EngramTables& tbl) {
    // Re-initialize tbl.data as deterministic FP32 values in [-0.5, 0.5] so FMA never overflows/NaNs
    float* fptr = reinterpret_cast<float*>(tbl.data.ptr);
    size_t floats_per_row = tbl.row_width / sizeof(float);
    for (size_t r = 0; r < tbl.total_rows; ++r) {
        uint64_t h = (r + 1) * 0x9e3779b97f4a7c15ULL;
        for (size_t d = 0; d < floats_per_row; ++d) {
            uint32_t v = static_cast<uint32_t>((h ^ (d * 0xbf58476d1ce4e5b9ULL)) >> 40);
            fptr[r * floats_per_row + d] = (static_cast<float>(v) * (1.0f / 16777216.0f)) - 0.5f;
        }
    }
}

inline void fma_accum_row_fp32(float* __restrict acc, const float* __restrict row, float g, size_t D) {
#if defined(__AVX512F__)
    __m512 vg = _mm512_set1_ps(g);
    size_t d = 0;
    for (; d + 16 <= D; d += 16) {
        __m512 va = _mm512_loadu_ps(acc + d);
        __m512 vr = _mm512_loadu_ps(row + d);
        _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(vg, vr, va));
    }
    for (; d < D; ++d) acc[d] = std::fma(g, row[d], acc[d]);
#else
    for (size_t d = 0; d < D; ++d) acc[d] = std::fma(g, row[d], acc[d]);
#endif
}

// Fast specialized 64-float (256 B) register-resident FMA accumulator (4 ZMM registers!)
inline void fma_accum_64f_regs(
    __m512& a0, __m512& a1, __m512& a2, __m512& a3,
    const float* __restrict row, float g
) {
#if defined(__AVX512F__)
    __m512 vg = _mm512_set1_ps(g);
    a0 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(row +  0), a0);
    a1 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(row + 16), a1);
    a2 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(row + 32), a2);
    a3 = _mm512_fmadd_ps(vg, _mm512_loadu_ps(row + 48), a3);
#endif
}

// B0: Unfused V0 Baseline (V0 materialize [B, 48, W] -> separate FP32 gated reduction)
inline void run_b0_unfused_v0(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    const float* __restrict gates, // [B, 48]
    uint32_t* __restrict out_ids,
    uint8_t* __restrict scratch_embeds, // [B, 48, W]
    float* __restrict out_proj,         // [B, 2, W/4]
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const size_t D = W / sizeof(float);

    run_v0_baseline(tbl, batch, out_ids, scratch_embeds, metrics);

    auto t0 = __builtin_ia32_rdtsc();
    for (int t = 0; t < T; ++t) {
        float* y_t = out_proj + static_cast<size_t>(t) * NUM_LAYERS * D;
        std::memset(y_t, 0, NUM_LAYERS * D * sizeof(float));
        if (!batch.valid[t]) continue;
        const float* emb_t = reinterpret_cast<const float*>(scratch_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W);
        const float* g_t   = gates + static_cast<size_t>(t) * TOTAL_HEADS;
        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            float* acc = y_t + static_cast<size_t>(layer) * D;
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                for (int h = 0; h < NUM_HEADS; ++h) {
                    int idx = head_index(layer, ord, h);
                    fma_accum_row_fp32(acc, emb_t + idx * D, g_t[idx], D);
                }
            }
        }
    }
    auto t1 = __builtin_ia32_rdtsc();
    if (metrics) metrics->fetch_ns += static_cast<double>(t1 - t0);
}

// B2: Fused Direct Gather + AVX-512 FMA (ZERO [B, 48, W] materialization, A1_IFMA IDs)
inline void run_b2_fused_direct(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    const float* __restrict gates,
    uint32_t* __restrict out_ids,
    float* __restrict out_proj,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const size_t D = W / sizeof(float);
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    compute_ids_a1_ifma_exact(tbl, ext, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    size_t fetches = 0;
    constexpr int PF_DIST = 6;
    for (int t = 0; t < T; ++t) {
        float* y_t = out_proj + static_cast<size_t>(t) * NUM_LAYERS * D;
        if (!batch.valid[t]) {
            std::memset(y_t, 0, NUM_LAYERS * D * sizeof(float));
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        const float* g_t      = gates + static_cast<size_t>(t) * TOTAL_HEADS;

        for (int p = 0; p < PF_DIST && p < TOTAL_HEADS; ++p) {
            uint64_t prow = tbl.table_offsets[p] + ids_t[p];
            prefetch_row_lfb_friendly(base + prow * W, W);
        }

        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            float* acc = y_t + static_cast<size_t>(layer) * D;
#if defined(__AVX512F__)
            if (D == 64) {
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        int pf = idx + PF_DIST;
                        if (pf < TOTAL_HEADS) {
                            uint64_t prow = tbl.table_offsets[pf] + ids_t[pf];
                            prefetch_row_lfb_friendly(base + prow * W, W);
                        }
                        uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
                        const float* row = reinterpret_cast<const float*>(base + grow * W);
                        fma_accum_64f_regs(a0, a1, a2, a3, row, g_t[idx]);
                        ++fetches;
                    }
                }
                _mm512_storeu_ps(acc +  0, a0);
                _mm512_storeu_ps(acc + 16, a1);
                _mm512_storeu_ps(acc + 32, a2);
                _mm512_storeu_ps(acc + 48, a3);
            } else
#endif
            {
                std::memset(acc, 0, D * sizeof(float));
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
                        const float* row = reinterpret_cast<const float*>(base + grow * W);
                        fma_accum_row_fp32(acc, row, g_t[idx], D);
                        ++fetches;
                    }
                }
            }
        }
    }
    auto t2 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(t1 - t0);
        metrics->fetch_ns   += static_cast<double>(t2 - t1);
        metrics->total_fetches  += fetches;
        metrics->unique_fetches += fetches;
    }
}

// B3: Fused V5 Zero-Copy N-Gram Dedup + AVX-512 FMA
// Gathers each unique (order, n-gram)'s 16 head rows ONCE into compact L1/L2 buffer [U, W],
// then every token accumulates from compact [U, W] via inv_map in exact (ord, h) order!
inline void run_b3_fused_v5_zerocopy(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    const float* __restrict gates,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict compact_buf,
    float* __restrict out_proj,
    DedupScratch& scratch,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const size_t D = W / sizeof(float);
    const uint8_t* base = tbl.data.ptr;

    if (T <= 1) {
        run_b2_fused_direct(tbl, ext, batch, gates, out_ids, out_proj, metrics);
        return;
    }

    auto t0 = __builtin_ia32_rdtsc();
    scratch.tok_order_src.resize(static_cast<size_t>(T) * NUM_ORDERS);
    scratch.inv_map.resize(static_cast<size_t>(T) * TOTAL_HEADS);

    constexpr size_t MASK = DedupScratch::NGRAM_CAP - 1;
    for (int ord = 0; ord < NUM_ORDERS; ++ord) {
        scratch.order_uniqs[ord].clear();
        uint32_t g = scratch.next_ng_gen();
        for (int t = 0; t < T; ++t) {
            if (!batch.valid[t]) {
                scratch.tok_order_src[t * NUM_ORDERS + ord] = -1;
                continue;
            }
            const auto& w = batch.window[t];
            uint64_t klo = (static_cast<uint64_t>(w[0]) << 32) | w[1];
            uint64_t khi = (ord == 0) ? 0ULL
                         : (ord == 1) ? static_cast<uint64_t>(w[2])
                                      : ((static_cast<uint64_t>(w[2]) << 32) | w[3]);
            uint64_t hval = (klo * 0x9e3779b97f4a7c15ULL) ^ (khi * 0xbf58476d1ce4e5b9ULL);
            size_t slot = static_cast<size_t>((hval ^ (hval >> 32)) & MASK);
            while (true) {
                if (scratch.ng_gen[slot] != g) {
                    scratch.ng_gen[slot] = g;
                    scratch.ng_key_lo[slot] = klo;
                    scratch.ng_key_hi[slot] = khi;
                    scratch.ng_first_tok[slot] = t;
                    scratch.order_uniqs[ord].push_back(t);
                    scratch.tok_order_src[t * NUM_ORDERS + ord] = t;
                    break;
                }
                if (scratch.ng_key_lo[slot] == klo && scratch.ng_key_hi[slot] == khi) {
                    scratch.tok_order_src[t * NUM_ORDERS + ord] = scratch.ng_first_tok[slot];
                    break;
                }
                slot = (slot + 1) & MASK;
            }
        }
    }
    auto t1 = __builtin_ia32_rdtsc();

    // Compute IDs ONLY for unique (order, token) pairs using A1_IFMA_Exact!
    uint32_t compact_cursor = 0;
    for (int t = 0; t < T; ++t) {
        if (!batch.valid[t]) {
            std::memset(out_ids + static_cast<size_t>(t) * TOTAL_HEADS, 0, TOTAL_HEADS * sizeof(uint32_t));
        }
    }
    for (int ord = 0; ord < NUM_ORDERS; ++ord) {
        for (int ut : scratch.order_uniqs[ord]) {
            const auto& w = batch.window[ut];
            uint32_t* ids_u = out_ids + static_cast<size_t>(ut) * TOTAL_HEADS;
            for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                int base_idx = head_index(layer, ord, 0);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                if (ext.ifma_eligible) {
                    compute_8heads_a1_ifma(tbl, ext, w[0], w[1], w[2], w[3], ord, base_idx, ids_u + base_idx);
                } else
#endif
                {
                    compute_8heads_avx512(tbl, w[0], w[1], w[2], w[3], ord, base_idx, ids_u + base_idx);
                }
                for (int h = 0; h < NUM_HEADS; ++h) {
                    scratch.inv_map[static_cast<size_t>(ut) * TOTAL_HEADS + base_idx + h] = compact_cursor++;
                }
            }
        }
    }
    // Mirror IDs & inv_map for duplicates
    for (int t = 0; t < T; ++t) {
        if (!batch.valid[t]) continue;
        uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        for (int ord = 0; ord < NUM_ORDERS; ++ord) {
            int src_t = scratch.tok_order_src[t * NUM_ORDERS + ord];
            if (src_t != t) {
                const uint32_t* ids_s = out_ids + static_cast<size_t>(src_t) * TOTAL_HEADS;
                for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                    int base_idx = head_index(layer, ord, 0);
                    std::memcpy(ids_t + base_idx, ids_s + base_idx, NUM_HEADS * sizeof(uint32_t));
                    std::memcpy(
                        scratch.inv_map.data() + static_cast<size_t>(t) * TOTAL_HEADS + base_idx,
                        scratch.inv_map.data() + static_cast<size_t>(src_t) * TOTAL_HEADS + base_idx,
                        NUM_HEADS * sizeof(uint32_t)
                    );
                }
            }
        }
    }
    auto t2 = __builtin_ia32_rdtsc();

    // Stage 1: Gather ONLY unique rows into compact_buf [U, W] with LFB-friendly prefetch
    size_t unique_fetches = 0;
    constexpr int PF_DIST = 6;
    for (int ord = 0; ord < NUM_ORDERS; ++ord) {
        const auto& uniqs = scratch.order_uniqs[ord];
        for (int ut : uniqs) {
            const uint32_t* ids_u = out_ids + static_cast<size_t>(ut) * TOTAL_HEADS;
            for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                int base_idx = head_index(layer, ord, 0);
                for (int h = 0; h < NUM_HEADS; ++h) {
                    int idx = base_idx + h;
                    if (h + PF_DIST < NUM_HEADS) {
                        int pf_idx = base_idx + h + PF_DIST;
                        prefetch_row_lfb_friendly(base + (tbl.table_offsets[pf_idx] + ids_u[pf_idx]) * W, W);
                    }
                    uint32_t cslot = scratch.inv_map[static_cast<size_t>(ut) * TOTAL_HEADS + idx];
                    uint64_t grow = tbl.table_offsets[idx] + ids_u[idx];
                    fast_copy_row(compact_buf + static_cast<size_t>(cslot) * W, base + grow * W, W);
                    ++unique_fetches;
                }
            }
        }
    }

    // Stage 2: Accumulate per token from L1/L2-hot compact_buf via inv_map in exact (ord, h) order
    size_t total_fetches = 0;
    for (int t = 0; t < T; ++t) {
        float* y_t = out_proj + static_cast<size_t>(t) * NUM_LAYERS * D;
        if (!batch.valid[t]) {
            std::memset(y_t, 0, NUM_LAYERS * D * sizeof(float));
            continue;
        }
        const float* g_t = gates + static_cast<size_t>(t) * TOTAL_HEADS;
        const uint32_t* inv_t = scratch.inv_map.data() + static_cast<size_t>(t) * TOTAL_HEADS;

        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            float* acc = y_t + static_cast<size_t>(layer) * D;
#if defined(__AVX512F__)
            if (D == 64) {
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        const float* row = reinterpret_cast<const float*>(compact_buf + static_cast<size_t>(inv_t[idx]) * W);
                        fma_accum_64f_regs(a0, a1, a2, a3, row, g_t[idx]);
                        ++total_fetches;
                    }
                }
                _mm512_storeu_ps(acc +  0, a0);
                _mm512_storeu_ps(acc + 16, a1);
                _mm512_storeu_ps(acc + 32, a2);
                _mm512_storeu_ps(acc + 48, a3);
            } else
#endif
            {
                std::memset(acc, 0, D * sizeof(float));
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        const float* row = reinterpret_cast<const float*>(compact_buf + static_cast<size_t>(inv_t[idx]) * W);
                        fma_accum_row_fp32(acc, row, g_t[idx], D);
                        ++total_fetches;
                    }
                }
            }
        }
    }
    auto t3 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->dedup_ns   += static_cast<double>(t1 - t0);
        metrics->id_calc_ns += static_cast<double>(t2 - t1);
        metrics->fetch_ns   += static_cast<double>(t3 - t2);
        metrics->total_fetches  += total_fetches;
        metrics->unique_fetches += unique_fetches;
    }
}

// B4: Adaptive Locality-Gated Fused Pipeline
// Online EWMA unique-ratio estimator switches seamlessly between B3 (V5-Fused) and B2 (Direct-Fused)
// when unique_ratio > threshold (default 0.85), periodically re-probing every 16 steps for regime shifts.
struct AdaptiveLocalityGate {
    double ema_unique = 0.50; // start optimistic to probe first batch
    double threshold  = 0.85;
    double alpha      = 0.25;
    int probe_interval = 16;
    int step_counter   = 0;
    size_t v5_steps    = 0;
    size_t direct_steps = 0;

    void reset() {
        ema_unique = 0.50;
        step_counter = 0;
        v5_steps = 0;
        direct_steps = 0;
    }
};

inline void run_b4_adaptive_gate(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    const float* __restrict gates,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict compact_buf,
    float* __restrict out_proj,
    DedupScratch& scratch,
    AdaptiveLocalityGate& gate,
    StepMetrics* metrics = nullptr
) {
    bool use_v5 = (batch.num_tokens > 1) &&
                  (gate.ema_unique <= gate.threshold || (gate.step_counter % gate.probe_interval == 0));
    ++gate.step_counter;

    if (use_v5) {
        ++gate.v5_steps;
        StepMetrics local_m;
        run_b3_fused_v5_zerocopy(tbl, ext, batch, gates, out_ids, compact_buf, out_proj, scratch, &local_m);
        if (local_m.total_fetches > 0) {
            double uniq_ratio = static_cast<double>(local_m.unique_fetches) / static_cast<double>(local_m.total_fetches);
            gate.ema_unique = gate.alpha * uniq_ratio + (1.0 - gate.alpha) * gate.ema_unique;
        }
        if (metrics) {
            metrics->id_calc_ns += local_m.id_calc_ns;
            metrics->dedup_ns   += local_m.dedup_ns;
            metrics->fetch_ns   += local_m.fetch_ns;
            metrics->total_fetches  += local_m.total_fetches;
            metrics->unique_fetches += local_m.unique_fetches;
        }
    } else {
        ++gate.direct_steps;
        run_b2_fused_direct(tbl, ext, batch, gates, out_ids, out_proj, metrics);
    }
}

// ============================================================================
// PATHWAY C: Memory-Hierarchy & Parallelism
//   C1: 2 MiB HugePages (MADV_HUGEPAGE vs MADV_NOHUGEPAGE) + /proc/self/smaps check
//   C2: Layer-Interleaved Depth-Aware Prefetch Scheduling (Layer 0 <-> Layer 1)
//   C3: 2-Pass LSD Radix-Sort Batch Gather (sort by global_row_id)
//   C4: OpenMP Multi-Threaded Batch Parallelism
// ============================================================================

inline size_t query_anon_hugepages_kb(const void* addr) {
    std::ifstream f("/proc/self/smaps");
    if (!f) return 0;
    uintptr_t target = reinterpret_cast<uintptr_t>(addr);
    std::string line;
    bool in_vma = false;
    while (std::getline(f, line)) {
        if (line.find('-') != std::string::npos && line.find("rw") != std::string::npos) {
            uintptr_t start = 0, end = 0;
            char dash = 0;
            std::istringstream iss(line);
            iss >> std::hex >> start >> dash >> end;
            in_vma = (target >= start && target < end);
        } else if (in_vma && line.rfind("AnonHugePages:", 0) == 0) {
            std::istringstream iss(line.substr(14));
            size_t kb = 0;
            iss >> kb;
            return kb;
        }
    }
    return 0;
}

inline size_t apply_hugepage_advice(EngramTables& tbl, bool enable_huge) {
    // Reallocate with 2 MiB alignment and explicit madvise so THP comparison is clean
    constexpr size_t TWO_MB = 2ULL * 1024 * 1024;
    size_t bytes = tbl.total_rows * tbl.row_width;
    size_t padded = ((bytes + TWO_MB - 1) / TWO_MB) * TWO_MB;

    uint8_t* new_ptr = static_cast<uint8_t*>(std::aligned_alloc(TWO_MB, padded));
    if (!new_ptr) throw std::bad_alloc();
    madvise(new_ptr, padded, enable_huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    // Touch pages via memcpy from existing table so kernel faults them in with the requested page size
    std::memcpy(new_ptr, tbl.data.ptr, bytes);
    tbl.data.free_buf();
    tbl.data.ptr = new_ptr;
    tbl.data.size_bytes = padded;
    return query_anon_hugepages_kb(new_ptr);
}

// C2: Layer-Interleaved Depth-Aware Prefetch Scheduling (100% bit-exact)
// Prefetches Layer 1's 24 heads while copying Layer 0's 24 heads (and token t+1 Layer 0 while copying Layer 1)
inline void run_c2_layer_interleaved(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    compute_ids_a1_ifma_exact(tbl, ext, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    constexpr int HALF = TOTAL_HEADS / 2; // 24 heads per layer
    constexpr int PF_STRIDE = 4;          // stay well inside 16-entry LFB
    size_t fetches = 0;

    for (int t = 0; t < T; ++t) {
        uint8_t* dst_t = out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W;
        if (!batch.valid[t]) {
            std::memset(dst_t, 0, TOTAL_HEADS * W);
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;

        // Prime first PF_STRIDE heads of Layer 0
        for (int h = 0; h < PF_STRIDE; ++h) {
            prefetch_row_lfb_friendly(base + (tbl.table_offsets[h] + ids_t[h]) * W, W);
        }

        // Copy Layer 0 [0..23] while interleaving prefetches for Layer 0 ahead + Layer 1
        for (int h = 0; h < HALF; ++h) {
            int pf = h + PF_STRIDE;
            int pf_idx = (pf < HALF) ? pf : (HALF + (pf - HALF));
            prefetch_row_lfb_friendly(base + (tbl.table_offsets[pf_idx] + ids_t[pf_idx]) * W, W);

            uint64_t grow = tbl.table_offsets[h] + ids_t[h];
            fast_copy_row(dst_t + h * W, base + grow * W, W);
            ++fetches;
        }

        // Copy Layer 1 [24..47] while prefetching remaining Layer 1 + next token's Layer 0
        const uint32_t* ids_next = (t + 1 < T && batch.valid[t + 1])
                                   ? (out_ids + static_cast<size_t>(t + 1) * TOTAL_HEADS)
                                   : nullptr;
        for (int h = 0; h < HALF; ++h) {
            int idx = HALF + h;
            if (h + PF_STRIDE < HALF) {
                int pf_idx = HALF + h + PF_STRIDE;
                prefetch_row_lfb_friendly(base + (tbl.table_offsets[pf_idx] + ids_t[pf_idx]) * W, W);
            } else if (ids_next) {
                int pf_next = (h + PF_STRIDE) - HALF;
                prefetch_row_lfb_friendly(base + (tbl.table_offsets[pf_next] + ids_next[pf_next]) * W, W);
            }
            uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
            fast_copy_row(dst_t + idx * W, base + grow * W, W);
            ++fetches;
        }
    }
    auto t2 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(t1 - t0);
        metrics->fetch_ns   += static_cast<double>(t2 - t1);
        metrics->total_fetches  += fetches;
        metrics->unique_fetches += fetches;
    }
}

// C3: 2-Pass LSD Radix-Sort Batch Gather (sort by global_row_id for DRAM row-buffer locality)
struct RadixSortScratch {
    struct Entry {
        uint32_t global_row;
        uint32_t out_slot;
    };
    std::vector<Entry> a;
    std::vector<Entry> b;
    uint32_t hist0[2048];
    uint32_t hist1[2048];

    RadixSortScratch() {
        a.reserve(4096);
        b.reserve(4096);
    }
};

inline void run_c3_radix_sort_gather(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    RadixSortScratch& rs,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    compute_ids_a1_ifma_exact(tbl, ext, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    // Build (global_row, out_slot) list + 11-bit histograms
    rs.a.clear();
    std::memset(rs.hist0, 0, sizeof(rs.hist0));
    std::memset(rs.hist1, 0, sizeof(rs.hist1));
    for (int t = 0; t < T; ++t) {
        if (!batch.valid[t]) {
            std::memset(out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W, 0, TOTAL_HEADS * W);
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        uint32_t base_slot = static_cast<uint32_t>(t) * TOTAL_HEADS;
        for (int idx = 0; idx < TOTAL_HEADS; ++idx) {
            uint32_t grow = static_cast<uint32_t>(tbl.table_offsets[idx] + ids_t[idx]);
            rs.a.push_back({grow, base_slot + idx});
            ++rs.hist0[grow & 2047u];
            ++rs.hist1[(grow >> 11) & 2047u];
        }
    }
    const size_t N = rs.a.size();
    rs.b.resize(N);

    // Prefix sums
    uint32_t sum0 = 0, sum1 = 0;
    for (int i = 0; i < 2048; ++i) {
        uint32_t c0 = rs.hist0[i]; rs.hist0[i] = sum0; sum0 += c0;
        uint32_t c1 = rs.hist1[i]; rs.hist1[i] = sum1; sum1 += c1;
    }
    // Pass 0 (bits 0..10)
    for (size_t i = 0; i < N; ++i) {
        uint32_t k = rs.a[i].global_row & 2047u;
        rs.b[rs.hist0[k]++] = rs.a[i];
    }
    // Pass 1 (bits 11..21; covers up to 4.19M rows, sufficient for 1024 MiB @ 256B = 4.2M; top bit is table_47)
    for (size_t i = 0; i < N; ++i) {
        uint32_t k = (rs.b[i].global_row >> 11) & 2047u;
        rs.a[rs.hist1[k]++] = rs.b[i];
    }
    auto t2 = __builtin_ia32_rdtsc();

    // Sorted gather with LFB-friendly prefetch
    constexpr size_t PF_DIST = 6;
    for (size_t i = 0; i < N; ++i) {
        if (i + PF_DIST < N) {
            prefetch_row_lfb_friendly(base + static_cast<size_t>(rs.a[i + PF_DIST].global_row) * W, W);
        }
        fast_copy_row(
            out_embeds + static_cast<size_t>(rs.a[i].out_slot) * W,
            base + static_cast<size_t>(rs.a[i].global_row) * W,
            W
        );
    }
    auto t3 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(t1 - t0);
        metrics->dedup_ns   += static_cast<double>(t2 - t1); // sort overhead recorded in dedup_ns
        metrics->fetch_ns   += static_cast<double>(t3 - t2);
        metrics->total_fetches  += N;
        metrics->unique_fetches += N;
    }
}

// C4: OpenMP Multi-Threaded Fused Direct Gather (1 vs N threads)
inline void run_c4_openmp_fused(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    const float* __restrict gates,
    uint32_t* __restrict out_ids,
    float* __restrict out_proj,
    int num_threads,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const size_t D = W / sizeof(float);
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    size_t fetches = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(num_threads) reduction(+:fetches)
#endif
    for (int t = 0; t < T; ++t) {
        uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        float* y_t = out_proj + static_cast<size_t>(t) * NUM_LAYERS * D;
        if (!batch.valid[t]) {
            std::memset(ids_t, 0, TOTAL_HEADS * sizeof(uint32_t));
            std::memset(y_t, 0, NUM_LAYERS * D * sizeof(float));
            continue;
        }
        const auto& w = batch.window[t];
        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                int base_idx = head_index(layer, ord, 0);
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
                if (ext.ifma_eligible) {
                    compute_8heads_a1_ifma(tbl, ext, w[0], w[1], w[2], w[3], ord, base_idx, ids_t + base_idx);
                } else
#endif
                {
                    compute_8heads_avx512(tbl, w[0], w[1], w[2], w[3], ord, base_idx, ids_t + base_idx);
                }
            }
        }
        const float* g_t = gates + static_cast<size_t>(t) * TOTAL_HEADS;
        constexpr int PF_DIST = 6;
        for (int p = 0; p < PF_DIST; ++p) {
            prefetch_row_lfb_friendly(base + (tbl.table_offsets[p] + ids_t[p]) * W, W);
        }
        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            float* acc = y_t + static_cast<size_t>(layer) * D;
#if defined(__AVX512F__)
            if (D == 64) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        if (idx + PF_DIST < TOTAL_HEADS) {
                            int pf = idx + PF_DIST;
                            prefetch_row_lfb_friendly(base + (tbl.table_offsets[pf] + ids_t[pf]) * W, W);
                        }
                        uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
                        fma_accum_64f_regs(a0, a1, a2, a3, reinterpret_cast<const float*>(base + grow * W), g_t[idx]);
                        ++fetches;
                    }
                }
                _mm512_storeu_ps(acc +  0, a0);
                _mm512_storeu_ps(acc + 16, a1);
                _mm512_storeu_ps(acc + 32, a2);
                _mm512_storeu_ps(acc + 48, a3);
            } else
#endif
            {
                std::memset(acc, 0, D * sizeof(float));
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
                        fma_accum_row_fp32(acc, reinterpret_cast<const float*>(base + grow * W), g_t[idx], D);
                        ++fetches;
                    }
                }
            }
        }
    }
    auto t1 = __builtin_ia32_rdtsc();
    if (metrics) {
        metrics->fetch_ns += static_cast<double>(t1 - t0);
        metrics->total_fetches += fetches;
        metrics->unique_fetches += fetches;
    }
}

// ============================================================================
// PATHWAY D: Count-Min Sketch + Tiny L1/L2 Exact Hot-Row Software Cache
// ============================================================================
// 100% bit-exact (tagged by exact 64-bit global_row_id).
// CMS (2 x 2048 uint16_t = 8 KiB) filters out one-hit wonders; only rows with
// CMS estimated frequency >= admit_threshold are admitted into the K-slot software cache.
template <size_t NUM_SLOTS>
struct CMSHotRowCache {
    static_assert((NUM_SLOTS & (NUM_SLOTS - 1)) == 0, "NUM_SLOTS must be power of 2");
    static constexpr size_t CMS_W = 2048;
    static constexpr size_t CMS_MASK = CMS_W - 1;
    static constexpr size_t SLOT_MASK = NUM_SLOTS - 1;
    static constexpr uint64_t EMPTY_TAG = 0xFFFFFFFFFFFFFFFFULL;

    alignas(64) uint16_t cms0[CMS_W];
    alignas(64) uint16_t cms1[CMS_W];
    alignas(64) uint64_t tags[NUM_SLOTS];
    AlignedBuffer rows;
    size_t row_width = 256;
    uint32_t admit_threshold = 3;
    uint64_t inserts = 0;
    size_t hits = 0;
    size_t lookups = 0;

    void init(size_t W, uint32_t thresh = 3) {
        row_width = W;
        admit_threshold = thresh;
        rows.allocate(NUM_SLOTS * W, 64);
        reset();
    }

    void reset() {
        std::memset(cms0, 0, sizeof(cms0));
        std::memset(cms1, 0, sizeof(cms1));
        for (size_t i = 0; i < NUM_SLOTS; ++i) tags[i] = EMPTY_TAG;
        inserts = 0;
        hits = 0;
        lookups = 0;
    }

    inline uint16_t cms_update(uint64_t key) {
        if ((++inserts & 65535ULL) == 0) {
            for (size_t i = 0; i < CMS_W; ++i) {
                cms0[i] >>= 1;
                cms1[i] >>= 1;
            }
        }
        size_t i0 = static_cast<size_t>((key * 0x9e3779b97f4a7c15ULL) >> 53) & CMS_MASK;
        size_t i1 = static_cast<size_t>((key * 0xbf58476d1ce4e5b9ULL) >> 53) & CMS_MASK;
        uint16_t c0 = (cms0[i0] < 65535) ? ++cms0[i0] : 65535;
        uint16_t c1 = (cms1[i1] < 65535) ? ++cms1[i1] : 65535;
        return (c0 < c1) ? c0 : c1;
    }

    inline const uint8_t* fetch_exact(uint64_t grow, const uint8_t* dram_base) {
        ++lookups;
        size_t slot = static_cast<size_t>((grow * 0x9e3779b97f4a7c15ULL) >> 48) & SLOT_MASK;
        if (tags[slot] == grow) {
            ++hits;
            return rows.ptr + slot * row_width;
        }
        const uint8_t* src = dram_base + grow * row_width;
        if (cms_update(grow) >= admit_threshold) {
            tags[slot] = grow;
            fast_copy_row(rows.ptr + slot * row_width, src, row_width);
        }
        return src;
    }
};

template <size_t NUM_SLOTS>
inline void run_d_cms_hot_cache_fused(
    const EngramTables& tbl,
    const Loop2TableExt& ext,
    const TokenWindowBatch& batch,
    const float* __restrict gates,
    uint32_t* __restrict out_ids,
    float* __restrict out_proj,
    CMSHotRowCache<NUM_SLOTS>& cache,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const size_t D = W / sizeof(float);
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    compute_ids_a1_ifma_exact(tbl, ext, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    size_t fetches = 0;
    for (int t = 0; t < T; ++t) {
        float* y_t = out_proj + static_cast<size_t>(t) * NUM_LAYERS * D;
        if (!batch.valid[t]) {
            std::memset(y_t, 0, NUM_LAYERS * D * sizeof(float));
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        const float* g_t      = gates + static_cast<size_t>(t) * TOTAL_HEADS;

        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            float* acc = y_t + static_cast<size_t>(layer) * D;
#if defined(__AVX512F__)
            if (D == 64) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
                        const uint8_t* row_ptr = cache.fetch_exact(grow, base);
                        fma_accum_64f_regs(a0, a1, a2, a3, reinterpret_cast<const float*>(row_ptr), g_t[idx]);
                        ++fetches;
                    }
                }
                _mm512_storeu_ps(acc +  0, a0);
                _mm512_storeu_ps(acc + 16, a1);
                _mm512_storeu_ps(acc + 32, a2);
                _mm512_storeu_ps(acc + 48, a3);
            } else
#endif
            {
                std::memset(acc, 0, D * sizeof(float));
                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = head_index(layer, ord, h);
                        uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
                        const uint8_t* row_ptr = cache.fetch_exact(grow, base);
                        fma_accum_row_fp32(acc, reinterpret_cast<const float*>(row_ptr), g_t[idx], D);
                        ++fetches;
                    }
                }
            }
        }
    }
    auto t2 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(t1 - t0);
        metrics->fetch_ns   += static_cast<double>(t2 - t1);
        metrics->total_fetches += fetches;
        metrics->unique_fetches += fetches;
    }
}

} // namespace engram
