#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace tmac {

// ============================================================================
// Hardware ISA Detection Helpers
// ============================================================================
inline const char* active_simd_isa() {
#if defined(__AVX512BW__) && defined(__AVX512F__)
    return "AVX-512BW+FMA";
#elif defined(__AVX2__)
    return "AVX2+FMA";
#else
    return "Scalar";
#endif
}

// ============================================================================
// 1. Reference Oracles (Scalar FP32 & Exact Scalar INT32)
// ============================================================================

// Exact scalar FP32 GEMM/GEMV: Y[b, m] = sum_k W_f32[m, k] * X_f32[b, k]
inline void gemm_fp32_scalar(
    int B, int M, int K,
    const float* W, // [M, K]
    const float* X, // [B, K]
    float* Y        // [B, M]
) {
    for (int b = 0; b < B; ++b) {
        const float* xb = X + (size_t)b * K;
        float* yb = Y + (size_t)b * M;
        for (int m = 0; m < M; ++m) {
            const float* wm = W + (size_t)m * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += (double)wm[k] * (double)xb[k];
            }
            yb[m] = (float)acc;
        }
    }
}

// Exact integer oracle: Y[b, m] = sum_k W_i8[m, k] * X_i8[b, k]
inline void gemm_int32_scalar(
    int B, int M, int K,
    const int8_t* W, // [M, K]
    const int8_t* X, // [B, K]
    int32_t* Y       // [B, M]
) {
    for (int b = 0; b < B; ++b) {
        const int8_t* xb = X + (size_t)b * K;
        int32_t* yb = Y + (size_t)b * M;
        for (int m = 0; m < M; ++m) {
            const int8_t* wm = W + (size_t)m * K;
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += (int32_t)wm[k] * (int32_t)xb[k];
            }
            yb[m] = acc;
        }
    }
}

// ============================================================================
// 2. SIMD FP32 Baseline GEMM/GEMV (AVX-512 / AVX2 FMA)
// ============================================================================
inline void gemm_fp32_simd(
    int B, int M, int K,
    const float* W, // [M, K]
    const float* X, // [B, K]
    float* Y        // [B, M]
) {
#if defined(__AVX512F__)
    for (int m = 0; m < M; ++m) {
        const float* wm = W + (size_t)m * K;
        int b = 0;
        for (; b + 3 < B; b += 4) {
            const float* x0 = X + (size_t)(b + 0) * K;
            const float* x1 = X + (size_t)(b + 1) * K;
            const float* x2 = X + (size_t)(b + 2) * K;
            const float* x3 = X + (size_t)(b + 3) * K;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) {
                __m512 wv = _mm512_loadu_ps(wm + k);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
            }
            float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
            for (; k < K; ++k) {
                float w = wm[k];
                s0 += w * x0[k]; s1 += w * x1[k]; s2 += w * x2[k]; s3 += w * x3[k];
            }
            Y[(size_t)(b + 0) * M + m] = s0;
            Y[(size_t)(b + 1) * M + m] = s1;
            Y[(size_t)(b + 2) * M + m] = s2;
            Y[(size_t)(b + 3) * M + m] = s3;
        }
        for (; b < B; ++b) {
            const float* xb = X + (size_t)b * K;
            __m512 acc = _mm512_setzero_ps();
            int k = 0;
            for (; k + 15 < K; k += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(wm + k), _mm512_loadu_ps(xb + k), acc);
            }
            float s = _mm512_reduce_add_ps(acc);
            for (; k < K; ++k) s += wm[k] * xb[k];
            Y[(size_t)b * M + m] = s;
        }
    }
#else
    gemm_fp32_scalar(B, M, K, W, X, Y);
#endif
}

// ============================================================================
// 3. Weight Packing Formats
// ============================================================================

// Standard row-major packed weights for Dequant-then-FMA:
// - 1-bit: 8 weights/byte (bit j -> w = 2*b - 1)
// - 2-bit (INT2 or Ternary): 4 weights/byte (2 bits each, low bits first)
// - 4-bit (INT4): 2 weights/byte (low nibble = k, high nibble = k+1, signed offset +8)
// - Base-3 1.58-bit ternary: 5 trits/byte (3^5 = 243 <= 256), values in {-1, 0, +1} -> {0, 1, 2}

inline std::vector<uint8_t> pack_rowmajor_1bit(int M, int K, const int8_t* W) {
    int kb = K / 8;
    std::vector<uint8_t> out((size_t)M * kb, 0);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; k += 8) {
            uint8_t byte = 0;
            for (int j = 0; j < 8; ++j) {
                if (W[(size_t)m * K + k + j] > 0) byte |= (1u << j);
            }
            out[(size_t)m * kb + (k >> 3)] = byte;
        }
    }
    return out;
}

inline std::vector<uint8_t> pack_rowmajor_2bit(int M, int K, const int8_t* W, bool is_ternary) {
    int kb = K / 4;
    std::vector<uint8_t> out((size_t)M * kb, 0);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; k += 4) {
            uint8_t byte = 0;
            for (int j = 0; j < 4; ++j) {
                int8_t w = W[(size_t)m * K + k + j];
                // Ternary {-1, 0, +1} -> {0, 1, 2} (w + 1)
                // INT2 {-2, -1, 0, +1} -> {0, 1, 2, 3} (w + 2)
                uint8_t code = is_ternary ? (uint8_t)(w + 1) : (uint8_t)(w + 2);
                byte |= (code & 0x3u) << (2 * j);
            }
            out[(size_t)m * kb + (k >> 2)] = byte;
        }
    }
    return out;
}

inline std::vector<uint8_t> pack_rowmajor_4bit(int M, int K, const int8_t* W) {
    int kb = K / 2;
    std::vector<uint8_t> out((size_t)M * kb, 0);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; k += 2) {
            uint8_t lo = (uint8_t)(W[(size_t)m * K + k] + 8) & 0xFu;
            uint8_t hi = (uint8_t)(W[(size_t)m * K + k + 1] + 8) & 0xFu;
            out[(size_t)m * kb + (k >> 1)] = lo | (hi << 4);
        }
    }
    return out;
}

// 1.58-bit Base-3 packing: 5 ternary weights {-1, 0, +1} per byte (1.60 bits/weight)
inline std::vector<uint8_t> pack_base3_5trits(int M, int K, const int8_t* W) {
    int kb = (K + 4) / 5;
    std::vector<uint8_t> out((size_t)M * kb, 0);
    static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < kb; ++g) {
            uint8_t code = 0;
            for (int j = 0; j < 5; ++j) {
                int k = g * 5 + j;
                uint8_t t = (k < K) ? (uint8_t)(W[(size_t)m * K + k] + 1) : 1u;
                code += t * pow3[j];
            }
            out[(size_t)m * kb + g] = code;
        }
    }
    return out;
}

// ============================================================================
// 4. Dequant-then-FMA SIMD Microkernels (AVX-512 / AVX2, Batched B-tiled)
// ============================================================================
// These unpack low-bit weights in registers to FP32 and reuse them across up to
// 4 (or 8) batch tokens per register tile, modeling real Dequant-FMA GEMV/GEMM.

inline void dequant_fma_1bit_batched(
    int B, int M, int K,
    const uint8_t* W_packed, // [M, K/8]
    const float* X,          // [B, K]
    float* Y                 // [B, M]
) {
    int kb = K / 8;
#if defined(__AVX512F__)
    const __m512 v_neg1 = _mm512_set1_ps(-1.0f);
    const __m512 v_pos1 = _mm512_set1_ps(1.0f);
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = W_packed + (size_t)m * kb;
        int b = 0;
        for (; b + 3 < B; b += 4) {
            const float* x0 = X + (size_t)(b + 0) * K;
            const float* x1 = X + (size_t)(b + 1) * K;
            const float* x2 = X + (size_t)(b + 2) * K;
            const float* x3 = X + (size_t)(b + 3) * K;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint16_t mask = (uint16_t)wm[k >> 3] | ((uint16_t)wm[(k >> 3) + 1] << 8);
                __m512 wv = _mm512_mask_blend_ps((__mmask16)mask, v_neg1, v_pos1);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
            }
            Y[(size_t)(b + 0) * M + m] = _mm512_reduce_add_ps(a0);
            Y[(size_t)(b + 1) * M + m] = _mm512_reduce_add_ps(a1);
            Y[(size_t)(b + 2) * M + m] = _mm512_reduce_add_ps(a2);
            Y[(size_t)(b + 3) * M + m] = _mm512_reduce_add_ps(a3);
        }
        for (; b < B; ++b) {
            const float* xb = X + (size_t)b * K;
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint16_t mask = (uint16_t)wm[k >> 3] | ((uint16_t)wm[(k >> 3) + 1] << 8);
                __m512 wv = _mm512_mask_blend_ps((__mmask16)mask, v_neg1, v_pos1);
                acc = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xb + k), acc);
            }
            Y[(size_t)b * M + m] = _mm512_reduce_add_ps(acc);
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        const float* xb = X + (size_t)b * K;
        for (int m = 0; m < M; ++m) {
            const uint8_t* wm = W_packed + (size_t)m * kb;
            float acc = 0.0f;
            for (int k = 0; k < K; k += 8) {
                uint8_t byte = wm[k >> 3];
                for (int j = 0; j < 8; ++j) {
                    float w = ((byte >> j) & 1u) ? 1.0f : -1.0f;
                    acc += w * xb[k + j];
                }
            }
            Y[(size_t)b * M + m] = acc;
        }
    }
#endif
}

inline void dequant_fma_2bit_batched(
    int B, int M, int K,
    const uint8_t* W_packed, // [M, K/4]
    const float* X,          // [B, K]
    float* Y,                // [B, M]
    float zero_offset        // 1.0f for ternary {-1,0,1}, 2.0f for INT2 {-2,-1,0,1}
) {
    int kb = K / 4;
#if defined(__AVX512F__)
    const __m512i v_shifts = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i v_mask3 = _mm512_set1_epi32(3);
    const __m512 v_zp = _mm512_set1_ps(zero_offset);
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = W_packed + (size_t)m * kb;
        int b = 0;
        for (; b + 7 < B; b += 8) {
            const float* x0 = X + (size_t)(b + 0) * K;
            const float* x1 = X + (size_t)(b + 1) * K;
            const float* x2 = X + (size_t)(b + 2) * K;
            const float* x3 = X + (size_t)(b + 3) * K;
            const float* x4 = X + (size_t)(b + 4) * K;
            const float* x5 = X + (size_t)(b + 5) * K;
            const float* x6 = X + (size_t)(b + 6) * K;
            const float* x7 = X + (size_t)(b + 7) * K;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
            __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint32_t packed32;
                std::memcpy(&packed32, wm + (k >> 2), 4);
                __m512i q = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)packed32), v_shifts), v_mask3);
                __m512 wv = _mm512_sub_ps(_mm512_cvtepi32_ps(q), v_zp);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
                a4 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x4 + k), a4);
                a5 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x5 + k), a5);
                a6 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x6 + k), a6);
                a7 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x7 + k), a7);
            }
            Y[(size_t)(b + 0) * M + m] = _mm512_reduce_add_ps(a0);
            Y[(size_t)(b + 1) * M + m] = _mm512_reduce_add_ps(a1);
            Y[(size_t)(b + 2) * M + m] = _mm512_reduce_add_ps(a2);
            Y[(size_t)(b + 3) * M + m] = _mm512_reduce_add_ps(a3);
            Y[(size_t)(b + 4) * M + m] = _mm512_reduce_add_ps(a4);
            Y[(size_t)(b + 5) * M + m] = _mm512_reduce_add_ps(a5);
            Y[(size_t)(b + 6) * M + m] = _mm512_reduce_add_ps(a6);
            Y[(size_t)(b + 7) * M + m] = _mm512_reduce_add_ps(a7);
        }
        for (; b + 3 < B; b += 4) {
            const float* x0 = X + (size_t)(b + 0) * K;
            const float* x1 = X + (size_t)(b + 1) * K;
            const float* x2 = X + (size_t)(b + 2) * K;
            const float* x3 = X + (size_t)(b + 3) * K;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint32_t packed32;
                std::memcpy(&packed32, wm + (k >> 2), 4);
                __m512i q = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)packed32), v_shifts), v_mask3);
                __m512 wv = _mm512_sub_ps(_mm512_cvtepi32_ps(q), v_zp);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
            }
            Y[(size_t)(b + 0) * M + m] = _mm512_reduce_add_ps(a0);
            Y[(size_t)(b + 1) * M + m] = _mm512_reduce_add_ps(a1);
            Y[(size_t)(b + 2) * M + m] = _mm512_reduce_add_ps(a2);
            Y[(size_t)(b + 3) * M + m] = _mm512_reduce_add_ps(a3);
        }
        for (; b < B; ++b) {
            const float* xb = X + (size_t)b * K;
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint32_t packed32;
                std::memcpy(&packed32, wm + (k >> 2), 4);
                __m512i q = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)packed32), v_shifts), v_mask3);
                __m512 wv = _mm512_sub_ps(_mm512_cvtepi32_ps(q), v_zp);
                acc = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xb + k), acc);
            }
            Y[(size_t)b * M + m] = _mm512_reduce_add_ps(acc);
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        const float* xb = X + (size_t)b * K;
        for (int m = 0; m < M; ++m) {
            const uint8_t* wm = W_packed + (size_t)m * kb;
            float acc = 0.0f;
            for (int k = 0; k < K; k += 4) {
                uint8_t byte = wm[k >> 2];
                for (int j = 0; j < 4; ++j) {
                    float w = (float)((byte >> (2 * j)) & 3u) - zero_offset;
                    acc += w * xb[k + j];
                }
            }
            Y[(size_t)b * M + m] = acc;
        }
    }
#endif
}

inline void dequant_fma_4bit_batched(
    int B, int M, int K,
    const uint8_t* W_packed, // [M, K/2]
    const float* X,          // [B, K]
    float* Y                 // [B, M]
) {
    int kb = K / 2;
#if defined(__AVX512F__)
    const __m512i v_shifts = _mm512_setr_epi32(
        0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
    const __m512i v_mask15 = _mm512_set1_epi32(15);
    const __m512 v_zp = _mm512_set1_ps(8.0f);
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = W_packed + (size_t)m * kb;
        int b = 0;
        for (; b + 7 < B; b += 8) {
            const float* x0 = X + (size_t)(b + 0) * K;
            const float* x1 = X + (size_t)(b + 1) * K;
            const float* x2 = X + (size_t)(b + 2) * K;
            const float* x3 = X + (size_t)(b + 3) * K;
            const float* x4 = X + (size_t)(b + 4) * K;
            const float* x5 = X + (size_t)(b + 5) * K;
            const float* x6 = X + (size_t)(b + 6) * K;
            const float* x7 = X + (size_t)(b + 7) * K;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
            __m512 a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint32_t lo32, hi32;
                std::memcpy(&lo32, wm + (k >> 1), 4);
                std::memcpy(&hi32, wm + (k >> 1) + 4, 4);
                __m256i vlo = _mm256_set1_epi32((int)lo32);
                __m256i vhi = _mm256_set1_epi32((int)hi32);
                __m512i vboth = _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
                __m512i q = _mm512_and_si512(_mm512_srlv_epi32(vboth, v_shifts), v_mask15);
                __m512 wv = _mm512_sub_ps(_mm512_cvtepi32_ps(q), v_zp);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
                a4 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x4 + k), a4);
                a5 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x5 + k), a5);
                a6 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x6 + k), a6);
                a7 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x7 + k), a7);
            }
            Y[(size_t)(b + 0) * M + m] = _mm512_reduce_add_ps(a0);
            Y[(size_t)(b + 1) * M + m] = _mm512_reduce_add_ps(a1);
            Y[(size_t)(b + 2) * M + m] = _mm512_reduce_add_ps(a2);
            Y[(size_t)(b + 3) * M + m] = _mm512_reduce_add_ps(a3);
            Y[(size_t)(b + 4) * M + m] = _mm512_reduce_add_ps(a4);
            Y[(size_t)(b + 5) * M + m] = _mm512_reduce_add_ps(a5);
            Y[(size_t)(b + 6) * M + m] = _mm512_reduce_add_ps(a6);
            Y[(size_t)(b + 7) * M + m] = _mm512_reduce_add_ps(a7);
        }
        for (; b + 3 < B; b += 4) {
            const float* x0 = X + (size_t)(b + 0) * K;
            const float* x1 = X + (size_t)(b + 1) * K;
            const float* x2 = X + (size_t)(b + 2) * K;
            const float* x3 = X + (size_t)(b + 3) * K;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint32_t lo32, hi32;
                std::memcpy(&lo32, wm + (k >> 1), 4);
                std::memcpy(&hi32, wm + (k >> 1) + 4, 4);
                __m256i vlo = _mm256_set1_epi32((int)lo32);
                __m256i vhi = _mm256_set1_epi32((int)hi32);
                __m512i vboth = _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
                __m512i q = _mm512_and_si512(_mm512_srlv_epi32(vboth, v_shifts), v_mask15);
                __m512 wv = _mm512_sub_ps(_mm512_cvtepi32_ps(q), v_zp);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
            }
            Y[(size_t)(b + 0) * M + m] = _mm512_reduce_add_ps(a0);
            Y[(size_t)(b + 1) * M + m] = _mm512_reduce_add_ps(a1);
            Y[(size_t)(b + 2) * M + m] = _mm512_reduce_add_ps(a2);
            Y[(size_t)(b + 3) * M + m] = _mm512_reduce_add_ps(a3);
        }
        for (; b < B; ++b) {
            const float* xb = X + (size_t)b * K;
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                uint32_t lo32, hi32;
                std::memcpy(&lo32, wm + (k >> 1), 4);
                std::memcpy(&hi32, wm + (k >> 1) + 4, 4);
                __m256i vlo = _mm256_set1_epi32((int)lo32);
                __m256i vhi = _mm256_set1_epi32((int)hi32);
                __m512i vboth = _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
                __m512i q = _mm512_and_si512(_mm512_srlv_epi32(vboth, v_shifts), v_mask15);
                __m512 wv = _mm512_sub_ps(_mm512_cvtepi32_ps(q), v_zp);
                acc = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xb + k), acc);
            }
            Y[(size_t)b * M + m] = _mm512_reduce_add_ps(acc);
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        const float* xb = X + (size_t)b * K;
        for (int m = 0; m < M; ++m) {
            const uint8_t* wm = W_packed + (size_t)m * kb;
            float acc = 0.0f;
            for (int k = 0; k < K; k += 2) {
                uint8_t byte = wm[k >> 1];
                acc += ((float)(byte & 0xFu) - 8.0f) * xb[k];
                acc += ((float)((byte >> 4) & 0xFu) - 8.0f) * xb[k + 1];
            }
            Y[(size_t)b * M + m] = acc;
        }
    }
#endif
}

// Dead-End Pathway: 1.58-bit Base-3 (5 trits/byte) Unpack-then-FMA
// Uses multiply-shift magic constants to extract base-3 digits (0..2) -> {-1,0,+1}
inline void dequant_fma_ternary_base3_batched(
    int B, int M, int K,
    const uint8_t* W_base3, // [M, ceil(K/5)]
    const float* X,         // [B, K]
    float* Y                // [B, M]
) {
    int kb = (K + 4) / 5;
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = W_base3 + (size_t)m * kb;
        for (int b = 0; b < B; ++b) {
            const float* xb = X + (size_t)b * K;
            float acc = 0.0f;
            int g = 0;
            int full_groups = K / 5;
            for (; g < full_groups; ++g) {
                uint32_t c = wm[g];
                // Base-3 radix extraction (div by 3 = (c * 171) >> 9 for c < 256)
                uint32_t q0 = (c * 171u) >> 9;
                int d0 = (int)(c - q0 * 3u) - 1;
                uint32_t q1 = (q0 * 171u) >> 9;
                int d1 = (int)(q0 - q1 * 3u) - 1;
                uint32_t q2 = (q1 * 171u) >> 9;
                int d2 = (int)(q1 - q2 * 3u) - 1;
                uint32_t q3 = (q2 * 171u) >> 9;
                int d3 = (int)(q2 - q3 * 3u) - 1;
                int d4 = (int)q3 - 1;
                int k = g * 5;
                acc += d0 * xb[k + 0] + d1 * xb[k + 1] + d2 * xb[k + 2] + d3 * xb[k + 3] + d4 * xb[k + 4];
            }
            if (g < kb) {
                uint32_t c = wm[g];
                for (int j = 0; g * 5 + j < K; ++j) {
                    uint32_t q = (c * 171u) >> 9;
                    int d = (int)(c - q * 3u) - 1;
                    acc += d * xb[g * 5 + j];
                    c = q;
                }
            }
            Y[(size_t)b * M + m] = acc;
        }
    }
}

// ============================================================================
// 5. T-MAC Bit-Serial Transposed Bitplane Layout & SIMD LUT Microkernels
// ============================================================================
//
// Layout for AVX-512BW (BM = 128 rows per tile, 64 bytes per K-group per bitplane):
//   For each M-tile mt in [0, M/128):
//     For each bitplane p in [0, num_planes):
//       For each K-group g in [0, K/4):
//         64 bytes: byte[L*16 + j] (L in 0..3, j in 0..15):
//           For Split-INT16 lane-contiguous unpack:
//             If j < 8:
//               low nibble  = row (mt*128 +  0 + L*8 + j)
//               high nibble = row (mt*128 + 64 + L*8 + j)
//             Else (j in 8..15):
//               low nibble  = row (mt*128 + 32 + L*8 + (j - 8))
//               high nibble = row (mt*128 + 96 + L*8 + (j - 8))
//         Result: _mm512_unpacklo_epi8 -> rows 0..31 contiguous!
//                 _mm512_unpackhi_epi8 -> rows 32..63 contiguous!
//                 (and same for high nibble -> rows 64..95, 96..127!)
//
// Layout for AVX2 fallback (BM = 64 rows per tile, 32 bytes per K-group per bitplane).

struct TMacPackedWeights {
    int M = 0;
    int K = 0;
    int num_planes = 0; // 1 (binary), 2 (ternary/INT2), 4 (INT4)
    int tile_m = 128;   // 128 for AVX-512BW, 64 for AVX2
    // Signs/weights of each bitplane:
    //   1-bit:   plane_scales = {+1} with signed {-1,+1} LUT
    //   ternary: plane_scales = {+1, -1} with {0,1} LUT
    //   INT2:    plane_scales = {+1, -2} with {0,1} LUT
    //   INT4:    plane_scales = {+1, +2, +4, -8} with {0,1} LUT
    bool signed_binary_lut = false;
    int plane_scales[4] = {1, 0, 0, 0};
    // Stored as [M / tile_m][num_planes][K / 4][tile_m / 2] bytes
    std::vector<uint8_t> data;
};

enum class WeightFormat {
    BINARY_1BIT,
    TERNARY_158_AS_2BIT,
    INT2,
    INT4
};

inline TMacPackedWeights pack_tmac_bitplanes(
    int M, int K, const int8_t* W, WeightFormat fmt
) {
    TMacPackedWeights pw;
    pw.M = M;
    pw.K = K;
#if defined(__AVX512BW__) && defined(__AVX512F__)
    pw.tile_m = 128;
#else
    pw.tile_m = 64;
#endif
    switch (fmt) {
        case WeightFormat::BINARY_1BIT:
            pw.num_planes = 1;
            pw.signed_binary_lut = true;
            pw.plane_scales[0] = 1;
            break;
        case WeightFormat::TERNARY_158_AS_2BIT:
            pw.num_planes = 2;
            pw.signed_binary_lut = false;
            pw.plane_scales[0] = 1;
            pw.plane_scales[1] = -1;
            break;
        case WeightFormat::INT2:
            pw.num_planes = 2;
            pw.signed_binary_lut = false;
            pw.plane_scales[0] = 1;
            pw.plane_scales[1] = -2;
            break;
        case WeightFormat::INT4:
            pw.num_planes = 4;
            pw.signed_binary_lut = false;
            pw.plane_scales[0] = 1;
            pw.plane_scales[1] = 2;
            pw.plane_scales[2] = 4;
            pw.plane_scales[3] = -8;
            break;
    }

    int num_tiles = M / pw.tile_m;
    int k_groups = K / 4;
    int bytes_per_group = pw.tile_m / 2; // 64 (AVX-512) or 32 (AVX2)
    int num_lanes = bytes_per_group / 16; // 4 (AVX-512) or 2 (AVX2)
    int quarter = pw.tile_m / 4; // 32 (AVX-512) or 16 (AVX2)

    pw.data.assign((size_t)num_tiles * pw.num_planes * k_groups * bytes_per_group, 0);

    auto get_bit = [&](int m, int k, int plane) -> uint8_t {
        int8_t w = W[(size_t)m * K + k];
        switch (fmt) {
            case WeightFormat::BINARY_1BIT:
                return (w > 0) ? 1u : 0u;
            case WeightFormat::TERNARY_158_AS_2BIT:
                return (plane == 0) ? ((w == 1) ? 1u : 0u) : ((w == -1) ? 1u : 0u);
            case WeightFormat::INT2: {
                uint8_t u = (uint8_t)w & 0x3u;
                return (u >> plane) & 1u;
            }
            case WeightFormat::INT4: {
                uint8_t u = (uint8_t)w & 0xFu;
                return (u >> plane) & 1u;
            }
        }
        return 0;
    };

    auto get_nibble = [&](int m, int g, int plane) -> uint8_t {
        int k0 = g * 4;
        return (uint8_t)(
            (get_bit(m, k0 + 0, plane) << 0) |
            (get_bit(m, k0 + 1, plane) << 1) |
            (get_bit(m, k0 + 2, plane) << 2) |
            (get_bit(m, k0 + 3, plane) << 3)
        );
    };

    for (int mt = 0; mt < num_tiles; ++mt) {
        int m_base = mt * pw.tile_m;
        for (int p = 0; p < pw.num_planes; ++p) {
            uint8_t* dst_plane = pw.data.data() +
                ((size_t)mt * pw.num_planes + p) * k_groups * bytes_per_group;
            for (int g = 0; g < k_groups; ++g) {
                uint8_t* dst_g = dst_plane + (size_t)g * bytes_per_group;
                for (int L = 0; L < num_lanes; ++L) {
                    for (int j = 0; j < 8; ++j) {
                        int r_a0 = m_base + 0 * quarter + L * 8 + j;
                        int r_b0 = m_base + 2 * quarter + L * 8 + j;
                        dst_g[L * 16 + j] = get_nibble(r_a0, g, p) | (get_nibble(r_b0, g, p) << 4);

                        int r_a1 = m_base + 1 * quarter + L * 8 + j;
                        int r_b1 = m_base + 3 * quarter + L * 8 + j;
                        dst_g[L * 16 + 8 + j] = get_nibble(r_a1, g, p) | (get_nibble(r_b1, g, p) << 4);
                    }
                }
            }
        }
    }
    return pw;
}

// ============================================================================
// 5A. Exact Split-Byte INT16 LUT Builder & T-MAC Bit-Serial Kernel
//     Guarantees 0 exact integer error vs gemm_int32_scalar!
// ============================================================================
struct SplitI16LUT {
    int K_groups = 0;
    // Aligned to 16 bytes per group: [K/4 * 16]
    std::vector<uint8_t> lo;
    std::vector<uint8_t> hi;
};

inline void build_lut_i16_split(
    int K, const int8_t* x_i8, bool signed_binary_lut, SplitI16LUT& lut
) {
    int k_groups = K / 4;
    lut.K_groups = k_groups;
    lut.lo.resize((size_t)k_groups * 16);
    lut.hi.resize((size_t)k_groups * 16);

    for (int g = 0; g < k_groups; ++g) {
        int16_t x0 = x_i8[4 * g + 0];
        int16_t x1 = x_i8[4 * g + 1];
        int16_t x2 = x_i8[4 * g + 2];
        int16_t x3 = x_i8[4 * g + 3];
        int16_t tbl[16];
        if (signed_binary_lut) {
            // idx bit j == 1 -> +x_j, bit j == 0 -> -x_j
            int16_t s01_00 = -x0 - x1;
            int16_t s01_01 =  x0 - x1;
            int16_t s01_10 = -x0 + x1;
            int16_t s01_11 =  x0 + x1;
            int16_t s23_00 = -x2 - x3;
            int16_t s23_01 =  x2 - x3;
            int16_t s23_10 = -x2 + x3;
            int16_t s23_11 =  x2 + x3;
            tbl[0]  = s01_00 + s23_00; tbl[1]  = s01_01 + s23_00;
            tbl[2]  = s01_10 + s23_00; tbl[3]  = s01_11 + s23_00;
            tbl[4]  = s01_00 + s23_01; tbl[5]  = s01_01 + s23_01;
            tbl[6]  = s01_10 + s23_01; tbl[7]  = s01_11 + s23_01;
            tbl[8]  = s01_00 + s23_10; tbl[9]  = s01_01 + s23_10;
            tbl[10] = s01_10 + s23_10; tbl[11] = s01_11 + s23_10;
            tbl[12] = s01_00 + s23_11; tbl[13] = s01_01 + s23_11;
            tbl[14] = s01_10 + s23_11; tbl[15] = s01_11 + s23_11;
        } else {
            // idx bit j == 1 -> +x_j, bit j == 0 -> 0
            int16_t s01_0 = 0;
            int16_t s01_1 = x0;
            int16_t s01_2 = x1;
            int16_t s01_3 = x0 + x1;
            int16_t s23_0 = 0;
            int16_t s23_1 = x2;
            int16_t s23_2 = x3;
            int16_t s23_3 = x2 + x3;
            tbl[0]  = s01_0 + s23_0; tbl[1]  = s01_1 + s23_0;
            tbl[2]  = s01_2 + s23_0; tbl[3]  = s01_3 + s23_0;
            tbl[4]  = s01_0 + s23_1; tbl[5]  = s01_1 + s23_1;
            tbl[6]  = s01_2 + s23_1; tbl[7]  = s01_3 + s23_1;
            tbl[8]  = s01_0 + s23_2; tbl[9]  = s01_1 + s23_2;
            tbl[10] = s01_2 + s23_2; tbl[11] = s01_3 + s23_2;
            tbl[12] = s01_0 + s23_3; tbl[13] = s01_1 + s23_3;
            tbl[14] = s01_2 + s23_3; tbl[15] = s01_3 + s23_3;
        }
        uint8_t* dlo = lut.lo.data() + (size_t)g * 16;
        uint8_t* dhi = lut.hi.data() + (size_t)g * 16;
        for (int i = 0; i < 16; ++i) {
            uint16_t u = (uint16_t)tbl[i];
            dlo[i] = (uint8_t)(u & 0xFFu);
            dhi[i] = (uint8_t)((u >> 8) & 0xFFu);
        }
    }
}

// Accumulates exact INT32 output Y[b, m] for prebuilt LUTs across B tokens
inline void tmac_lut_i16_exec_prebuilt(
    int B,
    const TMacPackedWeights& pw,
    const std::vector<SplitI16LUT>& luts, // size B
    int32_t* Y                            // [B, M]
) {
    const int M = pw.M;
    const int k_groups = pw.K / 4;
    const int tile_m = pw.tile_m;
    const int num_tiles = M / tile_m;
    const int bytes_per_group = tile_m / 2;

#if defined(__AVX512BW__) && defined(__AVX512F__)
    const __m512i v_mask0f = _mm512_set1_epi8(0x0F);

    for (int b = 0; b < B; ++b) {
        const uint8_t* lut_lo_base = luts[b].lo.data();
        const uint8_t* lut_hi_base = luts[b].hi.data();
        int32_t* yb = Y + (size_t)b * M;

        for (int mt = 0; mt < num_tiles; ++mt) {
            __m512i tot0 = _mm512_setzero_si512();
            __m512i tot1 = _mm512_setzero_si512();
            __m512i tot2 = _mm512_setzero_si512();
            __m512i tot3 = _mm512_setzero_si512();
            __m512i tot4 = _mm512_setzero_si512();
            __m512i tot5 = _mm512_setzero_si512();
            __m512i tot6 = _mm512_setzero_si512();
            __m512i tot7 = _mm512_setzero_si512();

            for (int p = 0; p < pw.num_planes; ++p) {
                const uint8_t* wp = pw.data.data() +
                    ((size_t)mt * pw.num_planes + p) * k_groups * bytes_per_group;
                __m512i p0 = _mm512_setzero_si512();
                __m512i p1 = _mm512_setzero_si512();
                __m512i p2 = _mm512_setzero_si512();
                __m512i p3 = _mm512_setzero_si512();
                __m512i p4 = _mm512_setzero_si512();
                __m512i p5 = _mm512_setzero_si512();
                __m512i p6 = _mm512_setzero_si512();
                __m512i p7 = _mm512_setzero_si512();

                // Process in chunks of 64 K-groups (max |sum| <= 64*508 = 32512 < INT16_MAX)
                for (int g0 = 0; g0 < k_groups; g0 += 64) {
                    int g_end = std::min(g0 + 64, k_groups);
                    __m512i a0 = _mm512_setzero_si512();
                    __m512i a1 = _mm512_setzero_si512();
                    __m512i b0 = _mm512_setzero_si512();
                    __m512i b1 = _mm512_setzero_si512();

                    for (int g = g0; g < g_end; ++g) {
                        __m128i llo128 = _mm_loadu_si128((const __m128i*)(lut_lo_base + (size_t)g * 16));
                        __m128i lhi128 = _mm_loadu_si128((const __m128i*)(lut_hi_base + (size_t)g * 16));
                        __m512i llo = _mm512_broadcast_i32x4(llo128);
                        __m512i lhi = _mm512_broadcast_i32x4(lhi128);

                        __m512i w = _mm512_loadu_si512((const void*)(wp + (size_t)g * 64));
                        __m512i idx_a = _mm512_and_si512(w, v_mask0f);
                        __m512i idx_b = _mm512_and_si512(_mm512_srli_epi16(w, 4), v_mask0f);

                        __m512i r_alo = _mm512_shuffle_epi8(llo, idx_a);
                        __m512i r_ahi = _mm512_shuffle_epi8(lhi, idx_a);
                        a0 = _mm512_add_epi16(a0, _mm512_unpacklo_epi8(r_alo, r_ahi));
                        a1 = _mm512_add_epi16(a1, _mm512_unpackhi_epi8(r_alo, r_ahi));

                        __m512i r_blo = _mm512_shuffle_epi8(llo, idx_b);
                        __m512i r_bhi = _mm512_shuffle_epi8(lhi, idx_b);
                        b0 = _mm512_add_epi16(b0, _mm512_unpacklo_epi8(r_blo, r_bhi));
                        b1 = _mm512_add_epi16(b1, _mm512_unpackhi_epi8(r_blo, r_bhi));
                    }

                    // Widen int16 -> int32 (each __m512i holds 32 int16 -> two 16xint32)
                    p0 = _mm512_add_epi32(p0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a0)));
                    p1 = _mm512_add_epi32(p1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a0, 1)));
                    p2 = _mm512_add_epi32(p2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a1)));
                    p3 = _mm512_add_epi32(p3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a1, 1)));
                    p4 = _mm512_add_epi32(p4, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(b0)));
                    p5 = _mm512_add_epi32(p5, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(b0, 1)));
                    p6 = _mm512_add_epi32(p6, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(b1)));
                    p7 = _mm512_add_epi32(p7, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(b1, 1)));
                }

                // Bit-serial shift-accumulate into total
                int sc = pw.plane_scales[p];
                if (sc == 1) {
                    tot0 = _mm512_add_epi32(tot0, p0); tot1 = _mm512_add_epi32(tot1, p1);
                    tot2 = _mm512_add_epi32(tot2, p2); tot3 = _mm512_add_epi32(tot3, p3);
                    tot4 = _mm512_add_epi32(tot4, p4); tot5 = _mm512_add_epi32(tot5, p5);
                    tot6 = _mm512_add_epi32(tot6, p6); tot7 = _mm512_add_epi32(tot7, p7);
                } else if (sc == -1) {
                    tot0 = _mm512_sub_epi32(tot0, p0); tot1 = _mm512_sub_epi32(tot1, p1);
                    tot2 = _mm512_sub_epi32(tot2, p2); tot3 = _mm512_sub_epi32(tot3, p3);
                    tot4 = _mm512_sub_epi32(tot4, p4); tot5 = _mm512_sub_epi32(tot5, p5);
                    tot6 = _mm512_sub_epi32(tot6, p6); tot7 = _mm512_sub_epi32(tot7, p7);
                } else if (sc == 2) {
                    tot0 = _mm512_add_epi32(tot0, _mm512_slli_epi32(p0, 1));
                    tot1 = _mm512_add_epi32(tot1, _mm512_slli_epi32(p1, 1));
                    tot2 = _mm512_add_epi32(tot2, _mm512_slli_epi32(p2, 1));
                    tot3 = _mm512_add_epi32(tot3, _mm512_slli_epi32(p3, 1));
                    tot4 = _mm512_add_epi32(tot4, _mm512_slli_epi32(p4, 1));
                    tot5 = _mm512_add_epi32(tot5, _mm512_slli_epi32(p5, 1));
                    tot6 = _mm512_add_epi32(tot6, _mm512_slli_epi32(p6, 1));
                    tot7 = _mm512_add_epi32(tot7, _mm512_slli_epi32(p7, 1));
                } else if (sc == -2) {
                    tot0 = _mm512_sub_epi32(tot0, _mm512_slli_epi32(p0, 1));
                    tot1 = _mm512_sub_epi32(tot1, _mm512_slli_epi32(p1, 1));
                    tot2 = _mm512_sub_epi32(tot2, _mm512_slli_epi32(p2, 1));
                    tot3 = _mm512_sub_epi32(tot3, _mm512_slli_epi32(p3, 1));
                    tot4 = _mm512_sub_epi32(tot4, _mm512_slli_epi32(p4, 1));
                    tot5 = _mm512_sub_epi32(tot5, _mm512_slli_epi32(p5, 1));
                    tot6 = _mm512_sub_epi32(tot6, _mm512_slli_epi32(p6, 1));
                    tot7 = _mm512_sub_epi32(tot7, _mm512_slli_epi32(p7, 1));
                } else if (sc == 4) {
                    tot0 = _mm512_add_epi32(tot0, _mm512_slli_epi32(p0, 2));
                    tot1 = _mm512_add_epi32(tot1, _mm512_slli_epi32(p1, 2));
                    tot2 = _mm512_add_epi32(tot2, _mm512_slli_epi32(p2, 2));
                    tot3 = _mm512_add_epi32(tot3, _mm512_slli_epi32(p3, 2));
                    tot4 = _mm512_add_epi32(tot4, _mm512_slli_epi32(p4, 2));
                    tot5 = _mm512_add_epi32(tot5, _mm512_slli_epi32(p5, 2));
                    tot6 = _mm512_add_epi32(tot6, _mm512_slli_epi32(p6, 2));
                    tot7 = _mm512_add_epi32(tot7, _mm512_slli_epi32(p7, 2));
                } else if (sc == -8) {
                    tot0 = _mm512_sub_epi32(tot0, _mm512_slli_epi32(p0, 3));
                    tot1 = _mm512_sub_epi32(tot1, _mm512_slli_epi32(p1, 3));
                    tot2 = _mm512_sub_epi32(tot2, _mm512_slli_epi32(p2, 3));
                    tot3 = _mm512_sub_epi32(tot3, _mm512_slli_epi32(p3, 3));
                    tot4 = _mm512_sub_epi32(tot4, _mm512_slli_epi32(p4, 3));
                    tot5 = _mm512_sub_epi32(tot5, _mm512_slli_epi32(p5, 3));
                    tot6 = _mm512_sub_epi32(tot6, _mm512_slli_epi32(p6, 3));
                    tot7 = _mm512_sub_epi32(tot7, _mm512_slli_epi32(p7, 3));
                }
            }

            int m_base = mt * 128;
            _mm512_storeu_si512((void*)(yb + m_base +   0), tot0);
            _mm512_storeu_si512((void*)(yb + m_base +  16), tot1);
            _mm512_storeu_si512((void*)(yb + m_base +  32), tot2);
            _mm512_storeu_si512((void*)(yb + m_base +  48), tot3);
            _mm512_storeu_si512((void*)(yb + m_base +  64), tot4);
            _mm512_storeu_si512((void*)(yb + m_base +  80), tot5);
            _mm512_storeu_si512((void*)(yb + m_base +  96), tot6);
            _mm512_storeu_si512((void*)(yb + m_base + 112), tot7);
        }
    }
#else
    // Portable fallback for non-AVX512 hosts
    int num_lanes = bytes_per_group / 16;
    int quarter = tile_m / 4;
    for (int b = 0; b < B; ++b) {
        const uint8_t* lut_lo_base = luts[b].lo.data();
        const uint8_t* lut_hi_base = luts[b].hi.data();
        int32_t* yb = Y + (size_t)b * M;
        std::memset(yb, 0, sizeof(int32_t) * M);
        for (int mt = 0; mt < num_tiles; ++mt) {
            int m_base = mt * tile_m;
            for (int p = 0; p < pw.num_planes; ++p) {
                int sc = pw.plane_scales[p];
                const uint8_t* wp = pw.data.data() +
                    ((size_t)mt * pw.num_planes + p) * k_groups * bytes_per_group;
                for (int g = 0; g < k_groups; ++g) {
                    const uint8_t* dlo = lut_lo_base + (size_t)g * 16;
                    const uint8_t* dhi = lut_hi_base + (size_t)g * 16;
                    const uint8_t* wg = wp + (size_t)g * bytes_per_group;
                    for (int L = 0; L < num_lanes; ++L) {
                        for (int j = 0; j < 8; ++j) {
                            uint8_t b0 = wg[L * 16 + j];
                            uint8_t b1 = wg[L * 16 + 8 + j];
                            int16_t v_a0 = (int16_t)((uint16_t)dlo[b0 & 0xF] | ((uint16_t)dhi[b0 & 0xF] << 8));
                            int16_t v_b0 = (int16_t)((uint16_t)dlo[b0 >> 4] | ((uint16_t)dhi[b0 >> 4] << 8));
                            int16_t v_a1 = (int16_t)((uint16_t)dlo[b1 & 0xF] | ((uint16_t)dhi[b1 & 0xF] << 8));
                            int16_t v_b1 = (int16_t)((uint16_t)dlo[b1 >> 4] | ((uint16_t)dhi[b1 >> 4] << 8));
                            yb[m_base + 0 * quarter + L * 8 + j] += sc * (int32_t)v_a0;
                            yb[m_base + 2 * quarter + L * 8 + j] += sc * (int32_t)v_b0;
                            yb[m_base + 1 * quarter + L * 8 + j] += sc * (int32_t)v_a1;
                            yb[m_base + 3 * quarter + L * 8 + j] += sc * (int32_t)v_b1;
                        }
                    }
                }
            }
        }
    }
#endif
}

// ============================================================================
// 5B. Fast Single-Byte INT8 Quantized LUT (1x vpshufb per 64 rows!)
//     Halves LUT size and shuffle instructions; per-token LUT scale s_lut.
// ============================================================================
struct FastI8LUT {
    int K_groups = 0;
    float lut_scale = 1.0f;
    std::vector<int8_t> table; // [K/4 * 16]
};

inline void build_lut_i8_fast(
    int K, const float* x_f32, bool signed_binary_lut, FastI8LUT& lut
) {
    int k_groups = K / 4;
    lut.K_groups = k_groups;
    lut.table.resize((size_t)k_groups * 16);

    float max_abs_sum = 1e-8f;
    for (int g = 0; g < k_groups; ++g) {
        float s = std::fabs(x_f32[4 * g + 0]) + std::fabs(x_f32[4 * g + 1]) +
                  std::fabs(x_f32[4 * g + 2]) + std::fabs(x_f32[4 * g + 3]);
        if (s > max_abs_sum) max_abs_sum = s;
    }
    lut.lut_scale = max_abs_sum / 127.0f;
    float inv_scale = 127.0f / max_abs_sum;

    for (int g = 0; g < k_groups; ++g) {
        float x0 = x_f32[4 * g + 0] * inv_scale;
        float x1 = x_f32[4 * g + 1] * inv_scale;
        float x2 = x_f32[4 * g + 2] * inv_scale;
        float x3 = x_f32[4 * g + 3] * inv_scale;
        int8_t* dst = lut.table.data() + (size_t)g * 16;
        if (signed_binary_lut) {
            float s01[4] = {-x0 - x1, x0 - x1, -x0 + x1, x0 + x1};
            float s23[4] = {-x2 - x3, x2 - x3, -x2 + x3, x2 + x3};
            for (int hi = 0; hi < 4; ++hi) {
                for (int lo = 0; lo < 4; ++lo) {
                    int v = (int)std::lrintf(s01[lo] + s23[hi]);
                    dst[hi * 4 + lo] = (int8_t)std::clamp(v, -127, 127);
                }
            }
        } else {
            float s01[4] = {0.0f, x0, x1, x0 + x1};
            float s23[4] = {0.0f, x2, x3, x2 + x3};
            for (int hi = 0; hi < 4; ++hi) {
                for (int lo = 0; lo < 4; ++lo) {
                    int v = (int)std::lrintf(s01[lo] + s23[hi]);
                    dst[hi * 4 + lo] = (int8_t)std::clamp(v, -127, 127);
                }
            }
        }
    }
}

// Fast single-byte vpshufb T-MAC kernel (uses linear packing layout: byte j -> low=row j, high=row j+64)
struct TMacFastPackedWeights {
    int M = 0;
    int K = 0;
    int num_planes = 0;
    int tile_m = 128;
    bool signed_binary_lut = false;
    int plane_scales[4] = {1, 0, 0, 0};
    std::vector<uint8_t> data;
};

inline TMacFastPackedWeights pack_tmac_fast_i8(
    int M, int K, const int8_t* W, WeightFormat fmt
) {
    TMacFastPackedWeights pw;
    pw.M = M;
    pw.K = K;
#if defined(__AVX512BW__) && defined(__AVX512F__)
    pw.tile_m = 128;
#else
    pw.tile_m = 64;
#endif
    switch (fmt) {
        case WeightFormat::BINARY_1BIT:
            pw.num_planes = 1; pw.signed_binary_lut = true; pw.plane_scales[0] = 1; break;
        case WeightFormat::TERNARY_158_AS_2BIT:
            pw.num_planes = 2; pw.signed_binary_lut = false;
            pw.plane_scales[0] = 1; pw.plane_scales[1] = -1; break;
        case WeightFormat::INT2:
            pw.num_planes = 2; pw.signed_binary_lut = false;
            pw.plane_scales[0] = 1; pw.plane_scales[1] = -2; break;
        case WeightFormat::INT4:
            pw.num_planes = 4; pw.signed_binary_lut = false;
            pw.plane_scales[0] = 1; pw.plane_scales[1] = 2;
            pw.plane_scales[2] = 4; pw.plane_scales[3] = -8; break;
    }

    int num_tiles = M / pw.tile_m;
    int k_groups = K / 4;
    int bytes_per_group = pw.tile_m / 2;
    pw.data.assign((size_t)num_tiles * pw.num_planes * k_groups * bytes_per_group, 0);

    auto get_bit = [&](int m, int k, int plane) -> uint8_t {
        int8_t w = W[(size_t)m * K + k];
        if (fmt == WeightFormat::BINARY_1BIT) return (w > 0) ? 1u : 0u;
        if (fmt == WeightFormat::TERNARY_158_AS_2BIT)
            return (plane == 0) ? ((w == 1) ? 1u : 0u) : ((w == -1) ? 1u : 0u);
        uint8_t u = (uint8_t)w & ((fmt == WeightFormat::INT2) ? 0x3u : 0xFu);
        return (u >> plane) & 1u;
    };
    auto get_nibble = [&](int m, int g, int plane) -> uint8_t {
        int k0 = g * 4;
        return (uint8_t)(
            (get_bit(m, k0 + 0, plane) << 0) |
            (get_bit(m, k0 + 1, plane) << 1) |
            (get_bit(m, k0 + 2, plane) << 2) |
            (get_bit(m, k0 + 3, plane) << 3)
        );
    };

    for (int mt = 0; mt < num_tiles; ++mt) {
        int m_base = mt * pw.tile_m;
        for (int p = 0; p < pw.num_planes; ++p) {
            uint8_t* dst_plane = pw.data.data() +
                ((size_t)mt * pw.num_planes + p) * k_groups * bytes_per_group;
            for (int g = 0; g < k_groups; ++g) {
                uint8_t* dst_g = dst_plane + (size_t)g * bytes_per_group;
                for (int j = 0; j < bytes_per_group; ++j) {
                    dst_g[j] = get_nibble(m_base + j, g, p) |
                               (get_nibble(m_base + bytes_per_group + j, g, p) << 4);
                }
            }
        }
    }
    return pw;
}

inline void tmac_lut_i8_exec_prebuilt(
    int B,
    const TMacFastPackedWeights& pw,
    const std::vector<FastI8LUT>& luts,
    float* Y // [B, M]
) {
    const int M = pw.M;
    const int k_groups = pw.K / 4;
    const int tile_m = pw.tile_m;
    const int num_tiles = M / tile_m;
    const int bytes_per_group = tile_m / 2;

#if defined(__AVX512BW__) && defined(__AVX512F__)
    const __m512i v_mask0f = _mm512_set1_epi8(0x0F);

    for (int b = 0; b < B; ++b) {
        const int8_t* lut_base = luts[b].table.data();
        const __m512 v_scale = _mm512_set1_ps(luts[b].lut_scale);
        float* yb = Y + (size_t)b * M;

        for (int mt = 0; mt < num_tiles; ++mt) {
            __m512i tot0 = _mm512_setzero_si512();
            __m512i tot1 = _mm512_setzero_si512();
            __m512i tot2 = _mm512_setzero_si512();
            __m512i tot3 = _mm512_setzero_si512();
            __m512i tot4 = _mm512_setzero_si512();
            __m512i tot5 = _mm512_setzero_si512();
            __m512i tot6 = _mm512_setzero_si512();
            __m512i tot7 = _mm512_setzero_si512();

            for (int p = 0; p < pw.num_planes; ++p) {
                const uint8_t* wp = pw.data.data() +
                    ((size_t)mt * pw.num_planes + p) * k_groups * bytes_per_group;
                __m512i p0 = _mm512_setzero_si512(), p1 = _mm512_setzero_si512();
                __m512i p2 = _mm512_setzero_si512(), p3 = _mm512_setzero_si512();
                __m512i p4 = _mm512_setzero_si512(), p5 = _mm512_setzero_si512();
                __m512i p6 = _mm512_setzero_si512(), p7 = _mm512_setzero_si512();

                // Max |sum| per 256 groups = 256 * 127 = 32512 < INT16_MAX!
                for (int g0 = 0; g0 < k_groups; g0 += 256) {
                    int g_end = std::min(g0 + 256, k_groups);
                    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                    __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();

                    for (int g = g0; g < g_end; ++g) {
                        __m128i l128 = _mm_loadu_si128((const __m128i*)(lut_base + (size_t)g * 16));
                        __m512i lv = _mm512_broadcast_i32x4(l128);

                        __m512i w = _mm512_loadu_si512((const void*)(wp + (size_t)g * 64));
                        __m512i idx_a = _mm512_and_si512(w, v_mask0f);
                        __m512i idx_b = _mm512_and_si512(_mm512_srli_epi16(w, 4), v_mask0f);

                        __m512i ra = _mm512_shuffle_epi8(lv, idx_a);
                        a0 = _mm512_add_epi16(a0, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(ra)));
                        a1 = _mm512_add_epi16(a1, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(ra, 1)));

                        __m512i rb = _mm512_shuffle_epi8(lv, idx_b);
                        b0 = _mm512_add_epi16(b0, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(rb)));
                        b1 = _mm512_add_epi16(b1, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(rb, 1)));
                    }

                    p0 = _mm512_add_epi32(p0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a0)));
                    p1 = _mm512_add_epi32(p1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a0, 1)));
                    p2 = _mm512_add_epi32(p2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a1)));
                    p3 = _mm512_add_epi32(p3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a1, 1)));
                    p4 = _mm512_add_epi32(p4, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(b0)));
                    p5 = _mm512_add_epi32(p5, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(b0, 1)));
                    p6 = _mm512_add_epi32(p6, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(b1)));
                    p7 = _mm512_add_epi32(p7, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(b1, 1)));
                }

                int sc = pw.plane_scales[p];
                if (sc == 1) {
                    tot0 = _mm512_add_epi32(tot0, p0); tot1 = _mm512_add_epi32(tot1, p1);
                    tot2 = _mm512_add_epi32(tot2, p2); tot3 = _mm512_add_epi32(tot3, p3);
                    tot4 = _mm512_add_epi32(tot4, p4); tot5 = _mm512_add_epi32(tot5, p5);
                    tot6 = _mm512_add_epi32(tot6, p6); tot7 = _mm512_add_epi32(tot7, p7);
                } else if (sc == -1) {
                    tot0 = _mm512_sub_epi32(tot0, p0); tot1 = _mm512_sub_epi32(tot1, p1);
                    tot2 = _mm512_sub_epi32(tot2, p2); tot3 = _mm512_sub_epi32(tot3, p3);
                    tot4 = _mm512_sub_epi32(tot4, p4); tot5 = _mm512_sub_epi32(tot5, p5);
                    tot6 = _mm512_sub_epi32(tot6, p6); tot7 = _mm512_sub_epi32(tot7, p7);
                } else if (sc == 2) {
                    tot0 = _mm512_add_epi32(tot0, _mm512_slli_epi32(p0, 1));
                    tot1 = _mm512_add_epi32(tot1, _mm512_slli_epi32(p1, 1));
                    tot2 = _mm512_add_epi32(tot2, _mm512_slli_epi32(p2, 1));
                    tot3 = _mm512_add_epi32(tot3, _mm512_slli_epi32(p3, 1));
                    tot4 = _mm512_add_epi32(tot4, _mm512_slli_epi32(p4, 1));
                    tot5 = _mm512_add_epi32(tot5, _mm512_slli_epi32(p5, 1));
                    tot6 = _mm512_add_epi32(tot6, _mm512_slli_epi32(p6, 1));
                    tot7 = _mm512_add_epi32(tot7, _mm512_slli_epi32(p7, 1));
                } else if (sc == -2) {
                    tot0 = _mm512_sub_epi32(tot0, _mm512_slli_epi32(p0, 1));
                    tot1 = _mm512_sub_epi32(tot1, _mm512_slli_epi32(p1, 1));
                    tot2 = _mm512_sub_epi32(tot2, _mm512_slli_epi32(p2, 1));
                    tot3 = _mm512_sub_epi32(tot3, _mm512_slli_epi32(p3, 1));
                    tot4 = _mm512_sub_epi32(tot4, _mm512_slli_epi32(p4, 1));
                    tot5 = _mm512_sub_epi32(tot5, _mm512_slli_epi32(p5, 1));
                    tot6 = _mm512_sub_epi32(tot6, _mm512_slli_epi32(p6, 1));
                    tot7 = _mm512_sub_epi32(tot7, _mm512_slli_epi32(p7, 1));
                } else if (sc == 4) {
                    tot0 = _mm512_add_epi32(tot0, _mm512_slli_epi32(p0, 2));
                    tot1 = _mm512_add_epi32(tot1, _mm512_slli_epi32(p1, 2));
                    tot2 = _mm512_add_epi32(tot2, _mm512_slli_epi32(p2, 2));
                    tot3 = _mm512_add_epi32(tot3, _mm512_slli_epi32(p3, 2));
                    tot4 = _mm512_add_epi32(tot4, _mm512_slli_epi32(p4, 2));
                    tot5 = _mm512_add_epi32(tot5, _mm512_slli_epi32(p5, 2));
                    tot6 = _mm512_add_epi32(tot6, _mm512_slli_epi32(p6, 2));
                    tot7 = _mm512_add_epi32(tot7, _mm512_slli_epi32(p7, 2));
                } else if (sc == -8) {
                    tot0 = _mm512_sub_epi32(tot0, _mm512_slli_epi32(p0, 3));
                    tot1 = _mm512_sub_epi32(tot1, _mm512_slli_epi32(p1, 3));
                    tot2 = _mm512_sub_epi32(tot2, _mm512_slli_epi32(p2, 3));
                    tot3 = _mm512_sub_epi32(tot3, _mm512_slli_epi32(p3, 3));
                    tot4 = _mm512_sub_epi32(tot4, _mm512_slli_epi32(p4, 3));
                    tot5 = _mm512_sub_epi32(tot5, _mm512_slli_epi32(p5, 3));
                    tot6 = _mm512_sub_epi32(tot6, _mm512_slli_epi32(p6, 3));
                    tot7 = _mm512_sub_epi32(tot7, _mm512_slli_epi32(p7, 3));
                }
            }

            int m_base = mt * 128;
            _mm512_storeu_ps(yb + m_base +   0, _mm512_mul_ps(_mm512_cvtepi32_ps(tot0), v_scale));
            _mm512_storeu_ps(yb + m_base +  16, _mm512_mul_ps(_mm512_cvtepi32_ps(tot1), v_scale));
            _mm512_storeu_ps(yb + m_base +  32, _mm512_mul_ps(_mm512_cvtepi32_ps(tot2), v_scale));
            _mm512_storeu_ps(yb + m_base +  48, _mm512_mul_ps(_mm512_cvtepi32_ps(tot3), v_scale));
            _mm512_storeu_ps(yb + m_base +  64, _mm512_mul_ps(_mm512_cvtepi32_ps(tot4), v_scale));
            _mm512_storeu_ps(yb + m_base +  80, _mm512_mul_ps(_mm512_cvtepi32_ps(tot5), v_scale));
            _mm512_storeu_ps(yb + m_base +  96, _mm512_mul_ps(_mm512_cvtepi32_ps(tot6), v_scale));
            _mm512_storeu_ps(yb + m_base + 112, _mm512_mul_ps(_mm512_cvtepi32_ps(tot7), v_scale));
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        const int8_t* lut_base = luts[b].table.data();
        float sc_lut = luts[b].lut_scale;
        float* yb = Y + (size_t)b * M;
        for (int mt = 0; mt < num_tiles; ++mt) {
            int m_base = mt * tile_m;
            std::vector<int32_t> acc(tile_m, 0);
            for (int p = 0; p < pw.num_planes; ++p) {
                int sc = pw.plane_scales[p];
                const uint8_t* wp = pw.data.data() +
                    ((size_t)mt * pw.num_planes + p) * k_groups * bytes_per_group;
                for (int g = 0; g < k_groups; ++g) {
                    const int8_t* lg = lut_base + (size_t)g * 16;
                    const uint8_t* wg = wp + (size_t)g * bytes_per_group;
                    for (int j = 0; j < bytes_per_group; ++j) {
                        acc[j] += sc * lg[wg[j] & 0xF];
                        acc[bytes_per_group + j] += sc * lg[wg[j] >> 4];
                    }
                }
            }
            for (int j = 0; j < tile_m; ++j) yb[m_base + j] = acc[j] * sc_lut;
        }
    }
#endif
}

// ============================================================================
// 6. Dead-End Kernels (Real Benchmarks to Prove [NOT PROMISING] Pathways)
// ============================================================================

// Dead End A: Naive Un-Transposed Row-Major LUT GEMV
// Weights are packed row-major along K (each byte has 2 consecutive K-group nibbles
// for the SAME row m). Cannot broadcast a single LUT across M rows -> scattered
// scalar/L1 lookups per K-group!
inline void tmac_lut_naive_rowmajor_1bit(
    int M, int K,
    const uint8_t* W_rowmajor_1bit, // [M, K/8] (each byte = 2 K-groups of 4 bits)
    const FastI8LUT& lut,
    float* Y
) {
    int kb = K / 8;
    const int8_t* tbl = lut.table.data();
    float sc = lut.lut_scale;
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = W_rowmajor_1bit + (size_t)m * kb;
        int32_t acc = 0;
        for (int b = 0; b < kb; ++b) {
            uint8_t byte = wm[b];
            acc += tbl[(size_t)(2 * b + 0) * 16 + (byte & 0x0Fu)];
            acc += tbl[(size_t)(2 * b + 1) * 16 + ((byte >> 4) & 0x0Fu)];
        }
        Y[m] = acc * sc;
    }
}

// Dead End B: 8-Bit Weight LUT Explosion (256-entry LUT per K=1 weight)
// Cannot fit in 16-entry vpshufb register! Must index 256-entry table in L1/L2
// (256 * K * 4 = 4 MiB for K=4096 -> spills L1d AND L2!).
inline void lut_8bit_256entry_gemv(
    int M, int K,
    const uint8_t* W_u8, // [M, K] (w + 128)
    const float* X,      // [K]
    float* Y             // [M]
) {
    // Build 256-entry FP32 LUT per K coordinate (4 MiB for K=4096)
    std::vector<float> lut((size_t)K * 256);
    for (int k = 0; k < K; ++k) {
        float xk = X[k];
        float* lk = lut.data() + (size_t)k * 256;
        for (int v = 0; v < 256; ++v) {
            lk[v] = (float)(v - 128) * xk;
        }
    }
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = W_u8 + (size_t)m * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += lut[(size_t)k * 256 + wm[k]];
        }
        Y[m] = acc;
    }
}

// Dead End C: 1.58-bit Base-3 243-Entry L1-Gather LUT GEMV (5 trits/byte)
// 243 entries exceeds 16-entry vpshufb register capacity by 15.2x, forcing
// scalar/gather L1/L2 lookups (243 * (K/5) * 4 bytes ~ 796 KiB for K=4096 -> spills L1d!).
inline void lut_ternary_base3_243_gemv(
    int M, int K,
    const uint8_t* W_base3, // [M, K/5]
    const float* X,         // [K]
    float* Y                // [M]
) {
    int kb = K / 5;
    std::vector<float> lut((size_t)kb * 243);
    for (int g = 0; g < kb; ++g) {
        float x0 = X[g * 5 + 0], x1 = X[g * 5 + 1], x2 = X[g * 5 + 2],
              x3 = X[g * 5 + 3], x4 = X[g * 5 + 4];
        float* lg = lut.data() + (size_t)g * 243;
        int idx = 0;
        for (int d4 = -1; d4 <= 1; ++d4)
        for (int d3 = -1; d3 <= 1; ++d3)
        for (int d2 = -1; d2 <= 1; ++d2)
        for (int d1 = -1; d1 <= 1; ++d1)
        for (int d0 = -1; d0 <= 1; ++d0) {
            lg[idx++] = d0 * x0 + d1 * x1 + d2 * x2 + d3 * x3 + d4 * x4;
        }
    }
    for (int m = 0; m < M; ++m) {
        const uint8_t* wm = W_base3 + (size_t)m * kb;
        float acc = 0.0f;
        for (int g = 0; g < kb; ++g) {
            acc += lut[(size_t)g * 243 + wm[g]];
        }
        Y[m] = acc;
    }
}


// AVX-512 VNNI / FMA INT8 GEMV baseline (for 8-bit LUT vs INT8 SIMD comparison)
inline void gemv_int8_simd(
    int M, int K,
    const int8_t* W_i8,  // [M, K]
    const int8_t* X_i8,  // [K]
    int32_t* Y_i32       // [M]
) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // Offset X_i8 by +128 to unsigned u8: dot(W, X) = dot(W, X+128) - 128*sum(W)
    const __m512i v_ones = _mm512_set1_epi8(1);
    std::vector<uint8_t> xu8(K);
    for (int k = 0; k < K; ++k) xu8[k] = (uint8_t)((int)X_i8[k] + 128);
    for (int m = 0; m < M; ++m) {
        const int8_t* wm = W_i8 + (size_t)m * K;
        __m512i acc = _mm512_setzero_si512();
        __m512i wsum = _mm512_setzero_si512();
        int k = 0;
        for (; k + 63 < K; k += 64) {
            __m512i xv = _mm512_loadu_si512((const void*)(xu8.data() + k));
            __m512i wv = _mm512_loadu_si512((const void*)(wm + k));
            acc = _mm512_dpbusd_epi32(acc, xv, wv);
            wsum = _mm512_dpbusd_epi32(wsum, v_ones, wv);
        }
        int32_t s = _mm512_reduce_add_epi32(acc) - 128 * _mm512_reduce_add_epi32(wsum);
        for (; k < K; ++k) s += (int32_t)wm[k] * (int32_t)X_i8[k];
        Y_i32[m] = s;
    }
#else
    gemm_int32_scalar(1, M, K, W_i8, X_i8, Y_i32);
#endif
}


// ============================================================================
// 4B. 2D-Tiled Dequant-to-INT8 + AVX-512 VNNI GEMM (Exact INT32)
//     Unpacks low-bit weights to INT8 once per (BM=64, BK=256) L1d tile, then
//     reuses across all B tokens with 4x4 register-tiled vpdpbusd (64 MACs/op).
// ============================================================================
inline void dequant_vnni_gemm_batched(
    int B, int M, int K,
    const uint8_t* W_packed,
    WeightFormat fmt,
    const int8_t* X_i8, // [B, K]
    int32_t* Y_i32      // [B, M]
) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    std::memset(Y_i32, 0, sizeof(int32_t) * (size_t)B * M);
    // Offset X_i8 by +128 to uint8_t once
    std::vector<uint8_t> X_u8((size_t)B * K);
    for (size_t i = 0; i < (size_t)B * K; ++i) {
        X_u8[i] = (uint8_t)((int)X_i8[i] + 128);
    }

    constexpr int BM = 64;
    constexpr int BK = 256;
    alignas(64) int8_t W_tile[BM * BK];
    int32_t w_sum[BM];
    const __m512i v_ones = _mm512_set1_epi8(1);

    for (int m0 = 0; m0 < M; m0 += BM) {
        int mb = std::min(BM, M - m0);
        for (int k0 = 0; k0 < K; k0 += BK) {
            int kb = std::min(BK, K - k0);
            // 1. Unpack BM x BK low-bit tile to INT8 once & compute row sums
            for (int mi = 0; mi < mb; ++mi) {
                int m = m0 + mi;
                int8_t* dst = W_tile + mi * BK;
                if (fmt == WeightFormat::BINARY_1BIT) {
                    const uint8_t* src_row = W_packed + (size_t)m * (K / 8) + (k0 >> 3);
                    for (int ki = 0; ki < kb; ki += 8) {
                        uint8_t byte = src_row[ki >> 3];
                        for (int j = 0; j < 8; ++j)
                            dst[ki + j] = ((byte >> j) & 1u) ? 1 : -1;
                    }
                } else if (fmt == WeightFormat::TERNARY_158_AS_2BIT || fmt == WeightFormat::INT2) {
                    int zp = (fmt == WeightFormat::TERNARY_158_AS_2BIT) ? 1 : 2;
                    const uint8_t* src_row = W_packed + (size_t)m * (K / 4) + (k0 >> 2);
                    for (int ki = 0; ki < kb; ki += 4) {
                        uint8_t byte = src_row[ki >> 2];
                        dst[ki + 0] = (int8_t)((int)(byte & 3u) - zp);
                        dst[ki + 1] = (int8_t)((int)((byte >> 2) & 3u) - zp);
                        dst[ki + 2] = (int8_t)((int)((byte >> 4) & 3u) - zp);
                        dst[ki + 3] = (int8_t)((int)((byte >> 6) & 3u) - zp);
                    }
                } else { // INT4
                    const uint8_t* src_row = W_packed + (size_t)m * (K / 2) + (k0 >> 1);
                    for (int ki = 0; ki < kb; ki += 2) {
                        uint8_t byte = src_row[ki >> 1];
                        dst[ki + 0] = (int8_t)((int)(byte & 0xFu) - 8);
                        dst[ki + 1] = (int8_t)((int)((byte >> 4) & 0xFu) - 8);
                    }
                }
                __m512i ws = _mm512_setzero_si512();
                for (int ki = 0; ki < kb; ki += 64) {
                    ws = _mm512_dpbusd_epi32(ws, v_ones, _mm512_load_si512((const void*)(dst + ki)));
                }
                w_sum[mi] = _mm512_reduce_add_epi32(ws);
            }

            // 2. 4x4 register-tiled VNNI GEMM reusing W_tile across all B tokens
            int b = 0;
            for (; b + 3 < B; b += 4) {
                const uint8_t* x0 = X_u8.data() + (size_t)(b + 0) * K + k0;
                const uint8_t* x1 = X_u8.data() + (size_t)(b + 1) * K + k0;
                const uint8_t* x2 = X_u8.data() + (size_t)(b + 2) * K + k0;
                const uint8_t* x3 = X_u8.data() + (size_t)(b + 3) * K + k0;
                for (int mi = 0; mi < mb; mi += 4) {
                    const int8_t* w0 = W_tile + (mi + 0) * BK;
                    const int8_t* w1 = W_tile + (mi + 1) * BK;
                    const int8_t* w2 = W_tile + (mi + 2) * BK;
                    const int8_t* w3 = W_tile + (mi + 3) * BK;
                    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512(), c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
                    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512(), c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
                    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512(), c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
                    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512(), c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();
                    for (int ki = 0; ki < kb; ki += 64) {
                        __m512i xv0 = _mm512_loadu_si512((const void*)(x0 + ki));
                        __m512i xv1 = _mm512_loadu_si512((const void*)(x1 + ki));
                        __m512i xv2 = _mm512_loadu_si512((const void*)(x2 + ki));
                        __m512i xv3 = _mm512_loadu_si512((const void*)(x3 + ki));
                        __m512i wv0 = _mm512_load_si512((const void*)(w0 + ki));
                        c00 = _mm512_dpbusd_epi32(c00, xv0, wv0); c01 = _mm512_dpbusd_epi32(c01, xv1, wv0);
                        c02 = _mm512_dpbusd_epi32(c02, xv2, wv0); c03 = _mm512_dpbusd_epi32(c03, xv3, wv0);
                        __m512i wv1 = _mm512_load_si512((const void*)(w1 + ki));
                        c10 = _mm512_dpbusd_epi32(c10, xv0, wv1); c11 = _mm512_dpbusd_epi32(c11, xv1, wv1);
                        c12 = _mm512_dpbusd_epi32(c12, xv2, wv1); c13 = _mm512_dpbusd_epi32(c13, xv3, wv1);
                        __m512i wv2 = _mm512_load_si512((const void*)(w2 + ki));
                        c20 = _mm512_dpbusd_epi32(c20, xv0, wv2); c21 = _mm512_dpbusd_epi32(c21, xv1, wv2);
                        c22 = _mm512_dpbusd_epi32(c22, xv2, wv2); c23 = _mm512_dpbusd_epi32(c23, xv3, wv2);
                        __m512i wv3 = _mm512_load_si512((const void*)(w3 + ki));
                        c30 = _mm512_dpbusd_epi32(c30, xv0, wv3); c31 = _mm512_dpbusd_epi32(c31, xv1, wv3);
                        c32 = _mm512_dpbusd_epi32(c32, xv2, wv3); c33 = _mm512_dpbusd_epi32(c33, xv3, wv3);
                    }
                    int32_t o0 = 128 * w_sum[mi + 0], o1 = 128 * w_sum[mi + 1],
                            o2 = 128 * w_sum[mi + 2], o3 = 128 * w_sum[mi + 3];
                    Y_i32[(size_t)(b + 0) * M + m0 + mi + 0] += _mm512_reduce_add_epi32(c00) - o0;
                    Y_i32[(size_t)(b + 1) * M + m0 + mi + 0] += _mm512_reduce_add_epi32(c01) - o0;
                    Y_i32[(size_t)(b + 2) * M + m0 + mi + 0] += _mm512_reduce_add_epi32(c02) - o0;
                    Y_i32[(size_t)(b + 3) * M + m0 + mi + 0] += _mm512_reduce_add_epi32(c03) - o0;
                    Y_i32[(size_t)(b + 0) * M + m0 + mi + 1] += _mm512_reduce_add_epi32(c10) - o1;
                    Y_i32[(size_t)(b + 1) * M + m0 + mi + 1] += _mm512_reduce_add_epi32(c11) - o1;
                    Y_i32[(size_t)(b + 2) * M + m0 + mi + 1] += _mm512_reduce_add_epi32(c12) - o1;
                    Y_i32[(size_t)(b + 3) * M + m0 + mi + 1] += _mm512_reduce_add_epi32(c13) - o1;
                    Y_i32[(size_t)(b + 0) * M + m0 + mi + 2] += _mm512_reduce_add_epi32(c20) - o2;
                    Y_i32[(size_t)(b + 1) * M + m0 + mi + 2] += _mm512_reduce_add_epi32(c21) - o2;
                    Y_i32[(size_t)(b + 2) * M + m0 + mi + 2] += _mm512_reduce_add_epi32(c22) - o2;
                    Y_i32[(size_t)(b + 3) * M + m0 + mi + 2] += _mm512_reduce_add_epi32(c23) - o2;
                    Y_i32[(size_t)(b + 0) * M + m0 + mi + 3] += _mm512_reduce_add_epi32(c30) - o3;
                    Y_i32[(size_t)(b + 1) * M + m0 + mi + 3] += _mm512_reduce_add_epi32(c31) - o3;
                    Y_i32[(size_t)(b + 2) * M + m0 + mi + 3] += _mm512_reduce_add_epi32(c32) - o3;
                    Y_i32[(size_t)(b + 3) * M + m0 + mi + 3] += _mm512_reduce_add_epi32(c33) - o3;
                }
            }
            for (; b < B; ++b) {
                const uint8_t* xb = X_u8.data() + (size_t)b * K + k0;
                for (int mi = 0; mi < mb; ++mi) {
                    const int8_t* wm = W_tile + mi * BK;
                    __m512i acc = _mm512_setzero_si512();
                    for (int ki = 0; ki < kb; ki += 64) {
                        acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const void*)(xb + ki)),
                                                       _mm512_load_si512((const void*)(wm + ki)));
                    }
                    Y_i32[(size_t)b * M + m0 + mi] += _mm512_reduce_add_epi32(acc) - 128 * w_sum[mi];
                }
            }
        }
    }
#else
    (void)W_packed; (void)fmt; (void)X_i8;
    std::memset(Y_i32, 0, sizeof(int32_t) * (size_t)B * M);
#endif
}

} // namespace tmac
