// C++20 AVX-512 SIMD Kernels for RaBitQ FastScan (1-bit & 4-bit),
// FP32 Brute-Force, IVF-PQ ADC, Seismic Inverted-Block Scoring,
// and Certified Joint Seismic-RaBitQ Hybrid Retrieval.
//
// Compiled on-the-fly into /tmp by simd_bridge.py / verify.py.

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <utility>
#include <vector>

namespace {

inline float hsum512_ps(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

inline float avx512_dot_fp32(const float* __restrict__ a,
                             const float* __restrict__ b,
                             int32_t dim) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    int32_t j = 0;
    for (; j + 64 <= dim; j += 64) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 16), _mm512_loadu_ps(b + j + 16), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 32), _mm512_loadu_ps(b + j + 32), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 48), _mm512_loadu_ps(b + j + 48), acc3);
    }
    acc0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    for (; j + 16 <= dim; j += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j), acc0);
    }
    float sum = hsum512_ps(acc0);
    for (; j < dim; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}

inline float avx512_sparse_dot_denseq(const int32_t* __restrict__ terms,
                                      const float* __restrict__ weights,
                                      int32_t len,
                                      const float* __restrict__ q_dense) {
    __m512 acc = _mm512_setzero_ps();
    int32_t j = 0;
    for (; j + 16 <= len; j += 16) {
        __m512i idx = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(terms + j));
        __m512 qw = _mm512_i32gather_ps(idx, q_dense, 4);
        __m512 dw = _mm512_loadu_ps(weights + j);
        acc = _mm512_fmadd_ps(qw, dw, acc);
    }
    float sum = hsum512_ps(acc);
    for (; j < len; ++j) {
        sum += q_dense[terms[j]] * weights[j];
    }
    return sum;
}

}  // namespace

extern "C" {

// 1. AVX-512 FP32 Brute-Force Inner Product (N docs x D dim, single query -> out_scores[N])
void avx512_fp32_ip(const float* __restrict__ docs,
                    const float* __restrict__ query,
                    int32_t n_docs,
                    int32_t dim,
                    float* __restrict__ out_scores) {
    for (int32_t i = 0; i < n_docs; ++i) {
        out_scores[i] = avx512_dot_fp32(docs + static_cast<size_t>(i) * dim, query, dim);
    }
}

// 2. AVX-512 FP32 Rerank on a Candidate Subset (K random indices)
void avx512_fp32_rerank_subset(const float* __restrict__ docs,
                               const float* __restrict__ query,
                               const int32_t* __restrict__ cand_ids,
                               int32_t n_cand,
                               int32_t dim,
                               float* __restrict__ out_scores) {
    for (int32_t c = 0; c < n_cand; ++c) {
        int32_t id = cand_ids[c];
        out_scores[c] = avx512_dot_fp32(docs + static_cast<size_t>(id) * dim, query, dim);
    }
}

// 3. AVX-512 RaBitQ 1-Bit FastScan (VPSHUFB over interleaved blocks of 64 docs).
// packed_blocks layout:
//   n_blocks = (n_docs + 63) / 64
//   m_pairs  = m_nibbles / 2   (2 nibbles packed per byte: low 4 bits = 2*p, high 4 bits = 2*p+1)
//   For block b in [0, n_blocks), pair p in [0, m_pairs):
//     64 bytes at offset (b * m_pairs + p) * 64 hold doc j in [0, 63].
// lut_u8 layout: (m_nibbles, 16) uint8_t
// Output: out_est_ip[n_docs] (exact RaBitQ affine-rescaled inner product estimate).
void avx512_rabitq_1bit_fastscan(const uint8_t* __restrict__ packed_blocks,
                                 const uint8_t* __restrict__ lut_u8,
                                 const float* __restrict__ dot_oc,
                                 const float* __restrict__ res_norms,
                                 const float* __restrict__ dot_xo_1,
                                 int32_t n_docs,
                                 int32_t m_nibbles,
                                 float q_c_dot,
                                 float q_norm,
                                 float lut_scale,
                                 float lut_lo_sum,
                                 float inv_sqrt_d,
                                 float* __restrict__ out_est_ip) {
    const int32_t n_blocks = (n_docs + 63) / 64;
    const int32_t m_pairs = m_nibbles / 2;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);

    const __m512 v_qc = _mm512_set1_ps(q_c_dot);
    const __m512 v_qnorm = _mm512_set1_ps(q_norm);
    const __m512 v_scale = _mm512_set1_ps(lut_scale);
    const __m512 v_losum = _mm512_set1_ps(lut_lo_sum);
    const __m512 v_invsqd = _mm512_set1_ps(inv_sqrt_d);

    alignas(64) uint16_t acc_buf[64];

    for (int32_t b = 0; b < n_blocks; ++b) {
        __m512i acc_lo32 = _mm512_setzero_si512();  // 32 x uint16 for docs 0..31
        __m512i acc_hi32 = _mm512_setzero_si512();  // 32 x uint16 for docs 32..63

        const uint8_t* blk_ptr = packed_blocks + static_cast<size_t>(b) * m_pairs * 64;
        for (int32_t p = 0; p < m_pairs; ++p) {
            __m512i packed = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(blk_ptr + p * 64));
            __m512i idx0 = _mm512_and_si512(packed, mask_0f);
            __m512i idx1 = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask_0f);

            __m128i lut0_128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_u8 + (2 * p) * 16));
            __m128i lut1_128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_u8 + (2 * p + 1) * 16));
            __m512i lut0 = _mm512_broadcast_i32x4(lut0_128);
            __m512i lut1 = _mm512_broadcast_i32x4(lut1_128);

            __m512i v0 = _mm512_shuffle_epi8(lut0, idx0);
            __m512i v1 = _mm512_shuffle_epi8(lut1, idx1);

            // Widen 64 uint8 -> two 32 x uint16 vectors and accumulate (no overflow: 192*255 < 65535)
            acc_lo32 = _mm512_add_epi16(acc_lo32, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v0)));
            acc_lo32 = _mm512_add_epi16(acc_lo32, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v1)));

            acc_hi32 = _mm512_add_epi16(acc_hi32, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(v0, 1)));
            acc_hi32 = _mm512_add_epi16(acc_hi32, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(v1, 1)));
        }

        _mm512_store_si512(reinterpret_cast<__m512i*>(acc_buf), acc_lo32);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc_buf + 32), acc_hi32);

        const int32_t base = b * 64;
        const int32_t rem = std::min(64, n_docs - base);
        int32_t j = 0;
        for (; j + 16 <= rem; j += 16) {
            __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_buf + j));
            __m512 f_acc = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(u16));
            __m512 raw_dot = _mm512_mul_ps(_mm512_fmadd_ps(f_acc, v_scale, v_losum), v_invsqd);
            __m512 dxo = _mm512_loadu_ps(dot_xo_1 + base + j);
            __m512 rnorm = _mm512_loadu_ps(res_norms + base + j);
            __m512 doc = _mm512_loadu_ps(dot_oc + base + j);
            __m512 est_cos = _mm512_div_ps(raw_dot, dxo);
            __m512 est_ip = _mm512_add_ps(
                _mm512_add_ps(v_qc, doc),
                _mm512_mul_ps(_mm512_mul_ps(rnorm, v_qnorm), est_cos));
            _mm512_storeu_ps(out_est_ip + base + j, est_ip);
        }
        for (; j < rem; ++j) {
            float raw_dot = (static_cast<float>(acc_buf[j]) * lut_scale + lut_lo_sum) * inv_sqrt_d;
            float est_cos = raw_dot / dot_xo_1[base + j];
            out_est_ip[base + j] = q_c_dot + dot_oc[base + j] + (res_norms[base + j] * q_norm) * est_cos;
        }
    }
}

// 4. AVX-512 Extended 4-Bit RaBitQ Refinement Kernel on Candidate Subset
// packed_4bit layout: (n_docs, dim / 2) uint8_t
//   low nibble  = code for dim 2*k in [0..15] -> signed odd integer {-15,-13,...,-1,+1,...,+15}
//   high nibble = code for dim 2*k+1 in [0..15]
void avx512_rabitq_4bit_subset(const uint8_t* __restrict__ packed_4bit,
                               const float* __restrict__ q_rot,
                               const float* __restrict__ dot_oc,
                               const float* __restrict__ res_norms,
                               const float* __restrict__ dot_xhat_o,
                               const int32_t* __restrict__ cand_ids,
                               int32_t n_cand,
                               int32_t dim,
                               float q_c_dot,
                               float q_norm,
                               float* __restrict__ out_est_ip) {
    alignas(16) static constexpr int8_t kDecode4Bit[16] = {
        -15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15
    };
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kDecode4Bit));
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const int32_t half_dim = dim / 2;

    for (int32_t c = 0; c < n_cand; ++c) {
        const int32_t id = cand_ids[c];
        const uint8_t* code_ptr = packed_4bit + static_cast<size_t>(id) * half_dim;

        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int32_t k = 0;
        // Process 16 packed bytes -> 32 dimensions per iteration
        for (; k + 16 <= half_dim; k += 16) {
            __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_ptr + k));
            __m128i lo_idx = _mm_and_si128(pk, _mm_set1_epi8(0x0F));
            __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(pk, 4), _mm_set1_epi8(0x0F));
            __m128i lo_i8 = _mm_shuffle_epi8(lut128, lo_idx);
            __m128i hi_i8 = _mm_shuffle_epi8(lut128, hi_idx);
            // Interleave lo_i8 and hi_i8 so dims are in order [2k, 2k+1, 2k+2, 2k+3, ...]
            __m128i inter_lo = _mm_unpacklo_epi8(lo_i8, hi_i8);  // 16 int8 for dims 2k .. 2k+15
            __m128i inter_hi = _mm_unpackhi_epi8(lo_i8, hi_i8);  // 16 int8 for dims 2k+16 .. 2k+31

            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(inter_lo));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(inter_hi));
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(q_rot + 2 * k), acc0);
            acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(q_rot + 2 * k + 16), acc1);
        }
        float raw_dot = hsum512_ps(_mm512_add_ps(acc0, acc1));
        for (; k < half_dim; ++k) {
            uint8_t pk = code_ptr[k];
            raw_dot += static_cast<float>(kDecode4Bit[pk & 0x0F]) * q_rot[2 * k];
            raw_dot += static_cast<float>(kDecode4Bit[(pk >> 4) & 0x0F]) * q_rot[2 * k + 1];
        }
        float est_cos = raw_dot / dot_xhat_o[id];
        out_est_ip[c] = q_c_dot + dot_oc[id] + (res_norms[id] * q_norm) * est_cos;
    }
    (void)mask_0f;
}

// 5. AVX-512 IVF-PQ 4-bit FastScan ADC Baseline (interleaved 64-doc blocks, uint8 LUT)
void avx512_ivfpq_4bit_fastscan(const uint8_t* __restrict__ packed_blocks,
                                const uint8_t* __restrict__ lut_u8,
                                int32_t n_docs,
                                int32_t m_subspaces,
                                float lut_scale,
                                float lut_lo_sum,
                                float* __restrict__ out_scores) {
    const int32_t n_blocks = (n_docs + 63) / 64;
    const int32_t m_pairs = m_subspaces / 2;
    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
    const __m512 v_scale = _mm512_set1_ps(lut_scale);
    const __m512 v_losum = _mm512_set1_ps(lut_lo_sum);
    alignas(64) uint16_t acc_buf[64];

    for (int32_t b = 0; b < n_blocks; ++b) {
        __m512i acc_lo32 = _mm512_setzero_si512();
        __m512i acc_hi32 = _mm512_setzero_si512();
        const uint8_t* blk_ptr = packed_blocks + static_cast<size_t>(b) * m_pairs * 64;

        for (int32_t p = 0; p < m_pairs; ++p) {
            __m512i packed = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(blk_ptr + p * 64));
            __m512i idx0 = _mm512_and_si512(packed, mask_0f);
            __m512i idx1 = _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask_0f);
            __m512i lut0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_u8 + (2 * p) * 16)));
            __m512i lut1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lut_u8 + (2 * p + 1) * 16)));
            __m512i v0 = _mm512_shuffle_epi8(lut0, idx0);
            __m512i v1 = _mm512_shuffle_epi8(lut1, idx1);
            acc_lo32 = _mm512_add_epi16(acc_lo32, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v0)));
            acc_lo32 = _mm512_add_epi16(acc_lo32, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v1)));
            acc_hi32 = _mm512_add_epi16(acc_hi32, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(v0, 1)));
            acc_hi32 = _mm512_add_epi16(acc_hi32, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(v1, 1)));
        }
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc_buf), acc_lo32);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc_buf + 32), acc_hi32);

        const int32_t base = b * 64;
        const int32_t rem = std::min(64, n_docs - base);
        int32_t j = 0;
        for (; j + 16 <= rem; j += 16) {
            __m256i u16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_buf + j));
            __m512 f_acc = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(u16));
            _mm512_storeu_ps(out_scores + base + j, _mm512_fmadd_ps(f_acc, v_scale, v_losum));
        }
        for (; j < rem; ++j) {
            out_scores[base + j] = static_cast<float>(acc_buf[j]) * lut_scale + lut_lo_sum;
        }
    }
}

// 6. AVX-512 Seismic Inverted-Block Scorer (single query)
// Flattened CSR/block layout for zero Python loop overhead:
//   term_blk_ptr[V+1]: block index range per term
//   blk_doc_ptr[n_blocks+1], blk_doc_ids[total_blk_docs]
//   blk_sum_ptr[n_blocks+1], blk_sum_terms[total_sum], blk_sum_w[total_sum]
//   fwd_ptr[n_docs+1], fwd_terms[total_fwd], fwd_w[total_fwd]
void avx512_seismic_search_query(const int32_t* __restrict__ q_cut_terms,
                                 int32_t n_q_cut,
                                 const float* __restrict__ q_dense,
                                 const int32_t* __restrict__ term_blk_ptr,
                                 const int32_t* __restrict__ blk_doc_ptr,
                                 const int32_t* __restrict__ blk_doc_ids,
                                 const int32_t* __restrict__ blk_sum_ptr,
                                 const int32_t* __restrict__ blk_sum_terms,
                                 const float* __restrict__ blk_sum_w,
                                 const int32_t* __restrict__ fwd_ptr,
                                 const int32_t* __restrict__ fwd_terms,
                                 const float* __restrict__ fwd_w,
                                 int32_t n_docs,
                                 int32_t k,
                                 float heap_factor,
                                 int32_t* __restrict__ out_topk_ids,
                                 float* __restrict__ out_topk_scores,
                                 int32_t* __restrict__ out_stats) {
    // out_stats: [0]=blocks_seen, [1]=blocks_skipped, [2]=docs_scored
    std::vector<uint8_t> visited(static_cast<size_t>(n_docs), 0);
    using Pair = std::pair<float, int32_t>;
    auto cmp = [](const Pair& a, const Pair& b) {
        if (a.first != b.first) return a.first > b.first;  // min-heap by score
        return a.second < b.second;
    };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);
    float theta = -1e30f;

    int32_t blocks_seen = 0;
    int32_t blocks_skipped = 0;
    int32_t docs_scored = 0;

    for (int32_t qi = 0; qi < n_q_cut; ++qi) {
        int32_t tid = q_cut_terms[qi];
        int32_t b_start = term_blk_ptr[tid];
        int32_t b_end = term_blk_ptr[tid + 1];
        for (int32_t b = b_start; b < b_end; ++b) {
            ++blocks_seen;
            if (static_cast<int32_t>(heap.size()) == k) {
                int32_t ss = blk_sum_ptr[b];
                int32_t se = blk_sum_ptr[b + 1];
                float s_ub = avx512_sparse_dot_denseq(
                    blk_sum_terms + ss, blk_sum_w + ss, se - ss, q_dense);
                if (s_ub * heap_factor < theta) {
                    ++blocks_skipped;
                    continue;
                }
            }
            int32_t ds = blk_doc_ptr[b];
            int32_t de = blk_doc_ptr[b + 1];
            for (int32_t dpos = ds; dpos < de; ++dpos) {
                int32_t doc_id = blk_doc_ids[dpos];
                if (visited[doc_id]) continue;
                visited[doc_id] = 1;
                ++docs_scored;
                int32_t fs = fwd_ptr[doc_id];
                int32_t fe = fwd_ptr[doc_id + 1];
                float sc = avx512_sparse_dot_denseq(
                    fwd_terms + fs, fwd_w + fs, fe - fs, q_dense);
                if (static_cast<int32_t>(heap.size()) < k) {
                    heap.emplace(sc, doc_id);
                    if (static_cast<int32_t>(heap.size()) == k) theta = heap.top().first;
                } else if (sc > theta) {
                    heap.pop();
                    heap.emplace(sc, doc_id);
                    theta = heap.top().first;
                }
            }
        }
    }

    std::vector<Pair> res;
    res.reserve(heap.size());
    while (!heap.empty()) {
        res.push_back(heap.top());
        heap.pop();
    }
    std::sort(res.begin(), res.end(), [](const Pair& a, const Pair& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (int32_t i = 0; i < k; ++i) {
        if (i < static_cast<int32_t>(res.size())) {
            out_topk_ids[i] = res[i].second;
            out_topk_scores[i] = res[i].first;
        } else {
            out_topk_ids[i] = -1;
            out_topk_scores[i] = -1e30f;
        }
    }
    out_stats[0] = blocks_seen;
    out_stats[1] = blocks_skipped;
    out_stats[2] = docs_scored;
}

// 7. AVX-512 Certified Joint Seismic-RaBitQ Hybrid Search (Two-Stage Upper-Bound Pruning)
// Stage 1: Block-level skip if lambda_s * U_sparse(B, q) * heap_factor + lambda_d * U_dense_blk(B, q) < theta
// Stage 2: Doc-level certified FP32 skip if lambda_s * s_sparse(x, q) + lambda_d * (s_hat_rabitq[x] + eps_rabitq[x]) < theta
// Only surviving docs read raw FP32 dense vectors via AVX-512!
void avx512_hybrid_seismic_rabitq_query(const int32_t* __restrict__ q_cut_terms,
                                        int32_t n_q_cut,
                                        const float* __restrict__ q_dense_sparse_w,
                                        const float* __restrict__ q_dense_vec,
                                        const int32_t* __restrict__ term_blk_ptr,
                                        const int32_t* __restrict__ blk_doc_ptr,
                                        const int32_t* __restrict__ blk_doc_ids,
                                        const int32_t* __restrict__ blk_sum_ptr,
                                        const int32_t* __restrict__ blk_sum_terms,
                                        const float* __restrict__ blk_sum_w,
                                        const float* __restrict__ blk_dense_ub,
                                        const int32_t* __restrict__ fwd_ptr,
                                        const int32_t* __restrict__ fwd_terms,
                                        const float* __restrict__ fwd_w,
                                        const float* __restrict__ rabitq_est_ip,
                                        const float* __restrict__ rabitq_eps,
                                        const float* __restrict__ raw_dense_docs,
                                        int32_t n_docs,
                                        int32_t dim,
                                        int32_t k,
                                        float lambda_s,
                                        float lambda_d,
                                        float heap_factor,
                                        int32_t* __restrict__ out_topk_ids,
                                        float* __restrict__ out_topk_scores,
                                        int32_t* __restrict__ out_stats) {
    // out_stats: [0]=blocks_seen, [1]=blocks_skipped, [2]=docs_sparse_scored, [3]=docs_fp32_read, [4]=docs_pruned_by_rabitq
    std::vector<uint8_t> visited(static_cast<size_t>(n_docs), 0);
    using Pair = std::pair<float, int32_t>;
    auto cmp = [](const Pair& a, const Pair& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    std::priority_queue<Pair, std::vector<Pair>, decltype(cmp)> heap(cmp);
    float theta = -1e30f;

    int32_t blocks_seen = 0;
    int32_t blocks_skipped = 0;
    int32_t docs_sparse_scored = 0;
    int32_t docs_fp32_read = 0;
    int32_t docs_pruned_rabitq = 0;

    for (int32_t qi = 0; qi < n_q_cut; ++qi) {
        int32_t tid = q_cut_terms[qi];
        int32_t b_start = term_blk_ptr[tid];
        int32_t b_end = term_blk_ptr[tid + 1];
        for (int32_t b = b_start; b < b_end; ++b) {
            ++blocks_seen;
            if (static_cast<int32_t>(heap.size()) == k) {
                int32_t ss = blk_sum_ptr[b];
                int32_t se = blk_sum_ptr[b + 1];
                float s_ub = avx512_sparse_dot_denseq(
                    blk_sum_terms + ss, blk_sum_w + ss, se - ss, q_dense_sparse_w);
                float joint_blk_ub = lambda_s * (s_ub * heap_factor) + lambda_d * blk_dense_ub[b];
                if (joint_blk_ub < theta) {
                    ++blocks_skipped;
                    continue;
                }
            }
            int32_t ds = blk_doc_ptr[b];
            int32_t de = blk_doc_ptr[b + 1];
            for (int32_t dpos = ds; dpos < de; ++dpos) {
                int32_t doc_id = blk_doc_ids[dpos];
                if (visited[doc_id]) continue;
                visited[doc_id] = 1;
                ++docs_sparse_scored;

                int32_t fs = fwd_ptr[doc_id];
                int32_t fe = fwd_ptr[doc_id + 1];
                float s_sparse = avx512_sparse_dot_denseq(
                    fwd_terms + fs, fwd_w + fs, fe - fs, q_dense_sparse_w);

                // Stage 2: Certified RaBitQ dense upper-bound pruning BEFORE reading FP32 dense vector
                if (static_cast<int32_t>(heap.size()) == k) {
                    float joint_doc_ub = lambda_s * s_sparse + lambda_d * (rabitq_est_ip[doc_id] + rabitq_eps[doc_id]);
                    if (joint_doc_ub < theta) {
                        ++docs_pruned_rabitq;
                        continue;
                    }
                }

                // Exact FP32 dense dot product only for surviving candidates
                ++docs_fp32_read;
                float s_dense = avx512_dot_fp32(
                    raw_dense_docs + static_cast<size_t>(doc_id) * dim, q_dense_vec, dim);
                float sc = lambda_s * s_sparse + lambda_d * s_dense;

                if (static_cast<int32_t>(heap.size()) < k) {
                    heap.emplace(sc, doc_id);
                    if (static_cast<int32_t>(heap.size()) == k) theta = heap.top().first;
                } else if (sc > theta) {
                    heap.pop();
                    heap.emplace(sc, doc_id);
                    theta = heap.top().first;
                }
            }
        }
    }

    std::vector<Pair> res;
    res.reserve(heap.size());
    while (!heap.empty()) {
        res.push_back(heap.top());
        heap.pop();
    }
    std::sort(res.begin(), res.end(), [](const Pair& a, const Pair& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (int32_t i = 0; i < k; ++i) {
        if (i < static_cast<int32_t>(res.size())) {
            out_topk_ids[i] = res[i].second;
            out_topk_scores[i] = res[i].first;
        } else {
            out_topk_ids[i] = -1;
            out_topk_scores[i] = -1e30f;
        }
    }
    out_stats[0] = blocks_seen;
    out_stats[1] = blocks_skipped;
    out_stats[2] = docs_sparse_scored;
    out_stats[3] = docs_fp32_read;
    out_stats[4] = docs_pruned_rabitq;
}

}  // extern "C"
