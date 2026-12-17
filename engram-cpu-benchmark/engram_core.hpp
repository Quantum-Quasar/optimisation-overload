#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

namespace engram {

// DeepSeek V4.1 Engram geometry: 2 layers x 3 n-gram orders {2, 3, 4} x 8 hash heads = 48 IDs/token
constexpr int NUM_LAYERS = 2;
constexpr int NUM_ORDERS = 3; // n in {2, 3, 4}
constexpr int NUM_HEADS  = 8;
constexpr int TOTAL_HEADS = NUM_LAYERS * NUM_ORDERS * NUM_HEADS; // 48
constexpr int MAX_NGRAM = 4;
constexpr uint32_t PAD_TOKEN_ID = 0xFFFFFFFFu;

inline constexpr int head_index(int layer, int order_idx, int head) {
    return (layer * NUM_ORDERS + order_idx) * NUM_HEADS + head;
}

inline bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    if (n % 3 == 0) return n == 3;
    for (uint64_t i = 5; i * i <= n; i += 6) {
        if (n % i == 0 || n % (i + 2) == 0) return false;
    }
    return true;
}

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// 64-by-32 exact Barrett reciprocal: m = floor(2^64 / d), valid for all d in [2, 2^32 - 1]
inline uint64_t compute_barrett_m(uint32_t d) {
    unsigned __int128 num = static_cast<unsigned __int128>(1) << 64;
    return static_cast<uint64_t>(num / d);
}

// Exact bit-identical replacement for (x % d) for all uint64_t x and uint32_t d >= 2
inline uint32_t barrett_mod_u64_u32(uint64_t x, uint64_t m, uint32_t d) {
    uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * m) >> 64);
    uint64_t r = x - q * static_cast<uint64_t>(d);
    if (r >= d) r -= d;
    return static_cast<uint32_t>(r);
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
// Exact AVX-512 8-lane 64-by-32 Barrett reduction: bit-identical to (vx[i] % vd[i])
inline __m512i avx512_barrett_mod_u64_u32(__m512i vx, __m512i vm, __m512i vd) {
    const __m512i mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    __m512i vx_hi = _mm512_srli_epi64(vx, 32);
    __m512i vm_hi = _mm512_srli_epi64(vm, 32);

    __m512i p00 = _mm512_mul_epu32(vx, vm);
    __m512i p10 = _mm512_mul_epu32(vx_hi, vm);
    __m512i p01 = _mm512_mul_epu32(vx, vm_hi);
    __m512i p11 = _mm512_mul_epu32(vx_hi, vm_hi);

    __m512i mid = _mm512_add_epi64(
        _mm512_srli_epi64(p00, 32),
        _mm512_add_epi64(_mm512_and_si512(p10, mask32), _mm512_and_si512(p01, mask32))
    );

    __m512i q = _mm512_add_epi64(
        _mm512_add_epi64(p11, _mm512_srli_epi64(mid, 32)),
        _mm512_add_epi64(_mm512_srli_epi64(p10, 32), _mm512_srli_epi64(p01, 32))
    );

    __m512i qd = _mm512_mullo_epi64(q, vd);
    __m512i r  = _mm512_sub_epi64(vx, qd);
    __mmask8 ge = _mm512_cmpge_epu64_mask(r, vd);
    return _mm512_mask_sub_epi64(r, ge, r, vd);
}
#endif

struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t size_bytes = 0;

    AlignedBuffer() = default;
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    void allocate(size_t bytes, size_t alignment = 64) {
        free_buf();
        size_t padded = ((bytes + alignment - 1) / alignment) * alignment;
        if (padded == 0) padded = alignment;
        ptr = static_cast<uint8_t*>(std::aligned_alloc(alignment, padded));
        if (!ptr) throw std::bad_alloc();
        size_bytes = padded;
    }

    void free_buf() {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
            size_bytes = 0;
        }
    }

    ~AlignedBuffer() { free_buf(); }
};

struct EngramTables {
    size_t row_width = 256;
    size_t total_rows = 0;

    alignas(64) uint32_t primes[TOTAL_HEADS];
    alignas(64) uint64_t primes_u64[TOTAL_HEADS];
    alignas(64) uint64_t barrett_m[TOTAL_HEADS];
    alignas(64) uint64_t table_offsets[TOTAL_HEADS];
    alignas(64) uint64_t mult[MAX_NGRAM][TOTAL_HEADS];

    AlignedBuffer data;

    void init(size_t target_total_bytes, size_t width_bytes, uint64_t seed = 42) {
        row_width = width_bytes;
        size_t target_rows_per_table = std::max<size_t>(1009, target_total_bytes / (TOTAL_HEADS * row_width));

        uint64_t cand = target_rows_per_table | 1ULL;
        total_rows = 0;
        for (int h = 0; h < TOTAL_HEADS; ++h) {
            while (!is_prime_u64(cand)) cand += 2;
            primes[h] = static_cast<uint32_t>(cand);
            primes_u64[h] = cand;
            barrett_m[h] = compute_barrett_m(primes[h]);
            table_offsets[h] = total_rows;
            total_rows += cand;
            cand += 2;
        }

        uint64_t rng = seed ^ 0xCAFEBABE12345678ULL;
        for (int h = 0; h < TOTAL_HEADS; ++h) {
            for (int k = 0; k < MAX_NGRAM; ++k) {
                mult[k][h] = splitmix64(rng) | 1ULL;
            }
        }

        size_t total_bytes = total_rows * row_width;
        data.allocate(total_bytes, 64);

        uint64_t* words = reinterpret_cast<uint64_t*>(data.ptr);
        size_t words_per_row = row_width / sizeof(uint64_t);
        for (size_t r = 0; r < total_rows; ++r) {
            uint64_t base = (r + 1) * 0x9e3779b97f4a7c15ULL;
            for (size_t w = 0; w < words_per_row; ++w) {
                words[r * words_per_row + w] = base ^ (w * 0xbf58476d1ce4e5b9ULL);
            }
        }
    }
};

struct TokenWindowBatch {
    int num_tokens = 0;
    std::vector<std::array<uint32_t, MAX_NGRAM>> window;
    std::vector<uint8_t> valid;
};

inline TokenWindowBatch extract_windows(
    const uint32_t* tokens,
    const uint8_t* valid_mask,
    const uint32_t* seq_ids,
    int num_tokens,
    const uint32_t* prev_tokens = nullptr,
    const uint8_t* prev_valid = nullptr,
    const uint32_t* prev_seq_ids = nullptr,
    int num_prev = 0
) {
    TokenWindowBatch batch;
    batch.num_tokens = num_tokens;
    batch.window.resize(num_tokens);
    batch.valid.resize(num_tokens);

    for (int i = 0; i < num_tokens; ++i) {
        batch.valid[i] = valid_mask[i];
        uint32_t cur_seq = seq_ids[i];
        if (!valid_mask[i]) {
            batch.window[i] = {PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID};
            continue;
        }
        for (int k = 0; k < MAX_NGRAM; ++k) {
            int pos = i - k;
            if (pos >= 0) {
                if (seq_ids[pos] == cur_seq && valid_mask[pos]) {
                    batch.window[i][k] = tokens[pos];
                } else {
                    batch.window[i][k] = PAD_TOKEN_ID;
                }
            } else {
                int p_idx = num_prev + pos;
                if (prev_tokens && p_idx >= 0 && prev_seq_ids[p_idx] == cur_seq && prev_valid[p_idx]) {
                    batch.window[i][k] = prev_tokens[p_idx];
                } else {
                    batch.window[i][k] = PAD_TOKEN_ID;
                }
            }
        }
    }
    return batch;
}

inline void fast_copy_row(uint8_t* __restrict dst, const uint8_t* __restrict src, size_t width) {
#if defined(__AVX512F__)
    size_t off = 0;
    for (; off + 64 <= width; off += 64) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + off));
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + off), v);
    }
    if (off < width) {
        std::memcpy(dst + off, src + off, width - off);
    }
#else
    std::memcpy(dst, src, width);
#endif
}

// LFB-friendly prefetch: touch only line 0 (and midpoint for >=256B) so hardware spatial
// prefetcher handles adjacent lines without overflowing Sapphire Rapids' 16-entry LFB.
inline void prefetch_row_lfb_friendly(const uint8_t* paddr, size_t W) {
    __builtin_prefetch(paddr, 0, 1);
    if (W >= 256) {
        __builtin_prefetch(paddr + 128, 0, 1);
    }
}

struct StepMetrics {
    double id_calc_ns = 0.0;
    double dedup_ns   = 0.0;
    double fetch_ns   = 0.0;
    size_t total_fetches = 0;
    size_t unique_fetches = 0;
};

struct DedupScratch {
    static constexpr size_t MAX_TABLE_CAP = 4096;
    uint64_t keys[MAX_TABLE_CAP];
    uint32_t first_out_idx[MAX_TABLE_CAP];
    uint32_t gen[MAX_TABLE_CAP];
    uint32_t cur_gen = 1;

    static constexpr size_t NGRAM_CAP = 512;
    uint64_t ng_key_lo[NGRAM_CAP];
    uint64_t ng_key_hi[NGRAM_CAP];
    int32_t  ng_first_tok[NGRAM_CAP];
    uint32_t ng_gen[NGRAM_CAP];
    uint32_t cur_ng_gen = 1;

    struct UniqueJob {
        uint64_t global_row;
        uint32_t out_slot;
    };
    struct DupCopy {
        uint32_t dst_slot;
        uint32_t src_slot;
    };

    std::vector<UniqueJob> unique_jobs;
    std::vector<DupCopy> dup_copies;
    std::array<std::vector<int32_t>, NUM_ORDERS> order_uniqs;
    std::array<std::vector<std::pair<int32_t, int32_t>>, NUM_ORDERS> order_dups;
    // Per-(token, order) source token index: src_tok[t * 3 + ord] == t if unique, else first_tok
    std::vector<int32_t> tok_order_src;
    // Inverse map for zero-copy coalesced gather (V5): maps [t * 48 + h] -> compact unique slot [0..U)
    std::vector<uint32_t> inv_map;

    DedupScratch() {
        std::memset(gen, 0, sizeof(gen));
        std::memset(ng_gen, 0, sizeof(ng_gen));
        unique_jobs.reserve(8192);
        dup_copies.reserve(8192);
        tok_order_src.reserve(1024);
        inv_map.reserve(8192);
        for (int o = 0; o < NUM_ORDERS; ++o) {
            order_uniqs[o].reserve(512);
            order_dups[o].reserve(512);
        }
    }

    inline uint32_t next_gen() {
        if (++cur_gen == 0) {
            std::memset(gen, 0, sizeof(gen));
            cur_gen = 1;
        }
        return cur_gen;
    }

    inline uint32_t next_ng_gen() {
        if (++cur_ng_gen == 0) {
            std::memset(ng_gen, 0, sizeof(ng_gen));
            cur_ng_gen = 1;
        }
        return cur_ng_gen;
    }
};

// ============================================================================
// V0: Strong Baseline (naive runtime `% P_h` + uncoalesced memcpy gather)
// ============================================================================
inline void compute_ids_v0_baseline(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids
) {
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
            for (int h = 0; h < NUM_HEADS; ++h) {
                int idx = head_index(layer, 0, h);
                uint64_t hash = (x0 * tbl.mult[0][idx]) ^ (x1 * tbl.mult[1][idx]);
                uint32_t p = *const_cast<const volatile uint32_t*>(&tbl.primes[idx]);
                ids_t[idx] = static_cast<uint32_t>(hash % p);
            }
            for (int h = 0; h < NUM_HEADS; ++h) {
                int idx = head_index(layer, 1, h);
                uint64_t hash = (x0 * tbl.mult[0][idx]) ^ (x1 * tbl.mult[1][idx]) ^ (x2 * tbl.mult[2][idx]);
                uint32_t p = *const_cast<const volatile uint32_t*>(&tbl.primes[idx]);
                ids_t[idx] = static_cast<uint32_t>(hash % p);
            }
            for (int h = 0; h < NUM_HEADS; ++h) {
                int idx = head_index(layer, 2, h);
                uint64_t hash = (x0 * tbl.mult[0][idx]) ^ (x1 * tbl.mult[1][idx]) ^ (x2 * tbl.mult[2][idx]) ^ (x3 * tbl.mult[3][idx]);
                uint32_t p = *const_cast<const volatile uint32_t*>(&tbl.primes[idx]);
                ids_t[idx] = static_cast<uint32_t>(hash % p);
            }
        }
    }
}

inline void run_v0_baseline(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    compute_ids_v0_baseline(tbl, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    size_t fetches = 0;
    for (int t = 0; t < T; ++t) {
        uint8_t* dst_t = out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W;
        if (!batch.valid[t]) {
            std::memset(dst_t, 0, TOTAL_HEADS * W);
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        for (int idx = 0; idx < TOTAL_HEADS; ++idx) {
            uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
            std::memcpy(dst_t + idx * W, base + grow * W, W);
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

// ============================================================================
// V1: Scalar Barrett Reciprocal Reduction Only
// ============================================================================
inline void compute_ids_v1_fastmod(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids
) {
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
            for (int h = 0; h < NUM_HEADS; ++h) {
                int idx = head_index(layer, 0, h);
                uint64_t hash = (x0 * tbl.mult[0][idx]) ^ (x1 * tbl.mult[1][idx]);
                ids_t[idx] = barrett_mod_u64_u32(hash, tbl.barrett_m[idx], tbl.primes[idx]);
            }
            for (int h = 0; h < NUM_HEADS; ++h) {
                int idx = head_index(layer, 1, h);
                uint64_t hash = (x0 * tbl.mult[0][idx]) ^ (x1 * tbl.mult[1][idx]) ^ (x2 * tbl.mult[2][idx]);
                ids_t[idx] = barrett_mod_u64_u32(hash, tbl.barrett_m[idx], tbl.primes[idx]);
            }
            for (int h = 0; h < NUM_HEADS; ++h) {
                int idx = head_index(layer, 2, h);
                uint64_t hash = (x0 * tbl.mult[0][idx]) ^ (x1 * tbl.mult[1][idx]) ^ (x2 * tbl.mult[2][idx]) ^ (x3 * tbl.mult[3][idx]);
                ids_t[idx] = barrett_mod_u64_u32(hash, tbl.barrett_m[idx], tbl.primes[idx]);
            }
        }
    }
}

inline void run_v1_fastmod(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    compute_ids_v1_fastmod(tbl, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    size_t fetches = 0;
    for (int t = 0; t < T; ++t) {
        uint8_t* dst_t = out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W;
        if (!batch.valid[t]) {
            std::memset(dst_t, 0, TOTAL_HEADS * W);
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        for (int idx = 0; idx < TOTAL_HEADS; ++idx) {
            uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
            std::memcpy(dst_t + idx * W, base + grow * W, W);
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

// ============================================================================
// V2: AVX-512 8-Head Vectorized Hashing + Barrett Reduction
// ============================================================================
inline void compute_8heads_avx512(
    const EngramTables& tbl,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    int order_idx, int base_idx,
    uint32_t* __restrict dst_8
) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512i vx0 = _mm512_set1_epi64(static_cast<long long>(x0));
    __m512i vx1 = _mm512_set1_epi64(static_cast<long long>(x1));
    __m512i m0  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.mult[0][base_idx]));
    __m512i m1  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.mult[1][base_idx]));
    __m512i h   = _mm512_xor_si512(_mm512_mullo_epi64(vx0, m0), _mm512_mullo_epi64(vx1, m1));
    if (order_idx >= 1) {
        __m512i vx2 = _mm512_set1_epi64(static_cast<long long>(x2));
        __m512i m2  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.mult[2][base_idx]));
        h = _mm512_xor_si512(h, _mm512_mullo_epi64(vx2, m2));
    }
    if (order_idx >= 2) {
        __m512i vx3 = _mm512_set1_epi64(static_cast<long long>(x3));
        __m512i m3  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.mult[3][base_idx]));
        h = _mm512_xor_si512(h, _mm512_mullo_epi64(vx3, m3));
    }
    __m512i vm = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.barrett_m[base_idx]));
    __m512i vd = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.primes_u64[base_idx]));
    __m512i r  = avx512_barrett_mod_u64_u32(h, vm, vd);
    __m256i r32 = _mm512_cvtepi64_epi32(r);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_8), r32);
#else
    for (int i = 0; i < NUM_HEADS; ++i) {
        int idx = base_idx + i;
        uint64_t hash = (x0 * tbl.mult[0][idx]) ^ (x1 * tbl.mult[1][idx]);
        if (order_idx >= 1) hash ^= (x2 * tbl.mult[2][idx]);
        if (order_idx >= 2) hash ^= (x3 * tbl.mult[3][idx]);
        dst_8[i] = barrett_mod_u64_u32(hash, tbl.barrett_m[idx], tbl.primes[idx]);
    }
#endif
}

inline void compute_all_ids_avx512(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids
) {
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
                compute_8heads_avx512(tbl, x0, x1, x2, x3, ord, base_idx, ids_t + base_idx);
            }
        }
    }
}

inline void run_v2_simd_fastmod(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    auto t0 = __builtin_ia32_rdtsc();
    compute_all_ids_avx512(tbl, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    size_t fetches = 0;
    for (int t = 0; t < T; ++t) {
        uint8_t* dst_t = out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W;
        if (!batch.valid[t]) {
            std::memset(dst_t, 0, TOTAL_HEADS * W);
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        for (int idx = 0; idx < TOTAL_HEADS; ++idx) {
            uint64_t grow = tbl.table_offsets[idx] + ids_t[idx];
            std::memcpy(dst_t + idx * W, base + grow * W, W);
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

// ============================================================================
// V3: V2 + LFB-Friendly Software Prefetching (PF_DIST=6, zero divisions) +
//     AVX-512 Aligned Row Copy (No Dedup)
// ============================================================================
inline void run_v3_prefetch_aligned(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;
    constexpr int PF_DIST = 6;

    auto t0 = __builtin_ia32_rdtsc();
    compute_all_ids_avx512(tbl, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    size_t fetches = 0;
    for (int t = 0; t < T; ++t) {
        uint8_t* dst_t = out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W;
        if (!batch.valid[t]) {
            std::memset(dst_t, 0, TOTAL_HEADS * W);
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;

        // Prime prefetch within current token's 48 heads (zero division!)
        for (int p = 0; p < PF_DIST; ++p) {
            prefetch_row_lfb_friendly(base + (tbl.table_offsets[p] + ids_t[p]) * W, W);
        }
        for (int idx = 0; idx < TOTAL_HEADS - PF_DIST; ++idx) {
            int pf_idx = idx + PF_DIST;
            prefetch_row_lfb_friendly(base + (tbl.table_offsets[pf_idx] + ids_t[pf_idx]) * W, W);
            fast_copy_row(dst_t + idx * W, base + (tbl.table_offsets[idx] + ids_t[idx]) * W, W);
        }
        // Drain last PF_DIST heads while priming next valid token if any
        int next_t = t + 1;
        bool has_next = (next_t < T && batch.valid[next_t]);
        const uint32_t* next_ids = has_next ? (out_ids + static_cast<size_t>(next_t) * TOTAL_HEADS) : nullptr;
        for (int idx = TOTAL_HEADS - PF_DIST; idx < TOTAL_HEADS; ++idx) {
            if (has_next) {
                int np = idx - (TOTAL_HEADS - PF_DIST);
                prefetch_row_lfb_friendly(base + (tbl.table_offsets[np] + next_ids[np]) * W, W);
            }
            fast_copy_row(dst_t + idx * W, base + (tbl.table_offsets[idx] + ids_t[idx]) * W, W);
        }
        fetches += TOTAL_HEADS;
    }
    auto t2 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(t1 - t0);
        metrics->fetch_ns   += static_cast<double>(t2 - t1);
        metrics->total_fetches  += fetches;
        metrics->unique_fetches += fetches;
    }
}

// ============================================================================
// V4a: V3 + Per-Table Row-ID Deduplication (demonstrates per-row hash table cost)
// ============================================================================
inline void run_v4a_row_dedup(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    DedupScratch& scratch,
    StepMetrics* metrics = nullptr,
    bool force_dedup_at_b1 = false
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    if (T == 1 && !force_dedup_at_b1) {
        run_v3_prefetch_aligned(tbl, batch, out_ids, out_embeds, metrics);
        return;
    }

    auto t0 = __builtin_ia32_rdtsc();
    compute_all_ids_avx512(tbl, batch, out_ids);
    auto t1 = __builtin_ia32_rdtsc();

    for (int t = 0; t < T; ++t) {
        if (!batch.valid[t]) {
            std::memset(out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W, 0, TOTAL_HEADS * W);
        }
    }

    size_t cap = 16;
    while (cap < static_cast<size_t>(T) * 2) cap <<= 1;
    if (cap > DedupScratch::MAX_TABLE_CAP) cap = DedupScratch::MAX_TABLE_CAP;
    const size_t mask = cap - 1;
    const unsigned shift = 64 - __builtin_ctzll(cap);

    scratch.unique_jobs.clear();
    scratch.dup_copies.clear();
    size_t total_fetches = 0;

    for (int h = 0; h < TOTAL_HEADS; ++h) {
        const uint32_t g = scratch.next_gen();
        const uint64_t tbl_off = tbl.table_offsets[h];
        for (int t = 0; t < T; ++t) {
            if (!batch.valid[t]) continue;
            ++total_fetches;
            uint32_t out_slot = static_cast<uint32_t>(t * TOTAL_HEADS + h);
            uint32_t local_id = out_ids[out_slot];
            size_t slot = (static_cast<uint64_t>(local_id) * 11400714819323198485ULL) >> shift;
            bool found = false;
            while (scratch.gen[slot] == g) {
                if (scratch.keys[slot] == local_id) {
                    scratch.dup_copies.push_back({out_slot, scratch.first_out_idx[slot]});
                    found = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if (!found) {
                scratch.gen[slot] = g;
                scratch.keys[slot] = local_id;
                scratch.first_out_idx[slot] = out_slot;
                scratch.unique_jobs.push_back({tbl_off + local_id, out_slot});
            }
        }
    }
    auto t2 = __builtin_ia32_rdtsc();

    constexpr int PF_DIST = 6;
    const size_t n_uniq = scratch.unique_jobs.size();
    const auto* jobs = scratch.unique_jobs.data();

    for (size_t p = 0; p < std::min<size_t>(PF_DIST, n_uniq); ++p) {
        prefetch_row_lfb_friendly(base + jobs[p].global_row * W, W);
    }
    for (size_t u = 0; u < n_uniq; ++u) {
        if (u + PF_DIST < n_uniq) {
            prefetch_row_lfb_friendly(base + jobs[u + PF_DIST].global_row * W, W);
        }
        fast_copy_row(
            out_embeds + static_cast<size_t>(jobs[u].out_slot) * W,
            base + jobs[u].global_row * W,
            W
        );
    }

    for (const auto& dc : scratch.dup_copies) {
        fast_copy_row(
            out_embeds + static_cast<size_t>(dc.dst_slot) * W,
            out_embeds + static_cast<size_t>(dc.src_slot) * W,
            W
        );
    }
    auto t3 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(t1 - t0);
        metrics->dedup_ns   += static_cast<double>(t2 - t1);
        metrics->fetch_ns   += static_cast<double>(t3 - t2);
        metrics->total_fetches  += total_fetches;
        metrics->unique_fetches += n_uniq;
    }
}

// ============================================================================
// V4b: N-Gram-Level Deduplication + Token-Major Sequential Write Gather
//      (Materializes full bit-identical [B, 48, W] output)
// ============================================================================
inline void run_v4b_ngram_dedup(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict out_embeds,
    DedupScratch& scratch,
    StepMetrics* metrics = nullptr,
    bool force_dedup_at_b1 = false
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    if (T == 1 && !force_dedup_at_b1) {
        run_v3_prefetch_aligned(tbl, batch, out_ids, out_embeds, metrics);
        return;
    }

    size_t cap = 16;
    while (cap < static_cast<size_t>(T) * 2) cap <<= 1;
    if (cap > DedupScratch::NGRAM_CAP) cap = DedupScratch::NGRAM_CAP;
    const size_t mask = cap - 1;
    const unsigned shift = 64 - __builtin_ctzll(cap);

    scratch.tok_order_src.resize(static_cast<size_t>(T) * NUM_ORDERS);
    auto& order_uniqs = scratch.order_uniqs;
    auto& order_dups  = scratch.order_dups;

    size_t total_fetches = 0;
    size_t unique_fetches = 0;
    uint64_t cyc_dedup = 0, cyc_id = 0, cyc_fetch = 0;

    // 1. N-gram deduplication (3*T probes total, 100% L1 resident)
    auto td0 = __builtin_ia32_rdtsc();
    for (int ord = 0; ord < NUM_ORDERS; ++ord) {
        order_uniqs[ord].clear();
        order_dups[ord].clear();
        const uint32_t g = scratch.next_ng_gen();
        for (int t = 0; t < T; ++t) {
            if (!batch.valid[t]) {
                scratch.tok_order_src[t * NUM_ORDERS + ord] = -1;
                continue;
            }
            total_fetches += (NUM_LAYERS * NUM_HEADS);
            const auto& w = batch.window[t];
            uint64_t k_lo = (static_cast<uint64_t>(w[1]) << 32) | w[0];
            uint64_t k_hi = (ord == 0) ? 0ULL : (ord == 1 ? static_cast<uint64_t>(w[2]) : ((static_cast<uint64_t>(w[3]) << 32) | w[2]));

            uint64_t hkey = (k_lo ^ (k_hi * 0x9e3779b97f4a7c15ULL)) * 11400714819323198485ULL;
            size_t slot = hkey >> shift;
            bool found = false;
            while (scratch.ng_gen[slot] == g) {
                if (scratch.ng_key_lo[slot] == k_lo && scratch.ng_key_hi[slot] == k_hi) {
                    int first_t = scratch.ng_first_tok[slot];
                    scratch.tok_order_src[t * NUM_ORDERS + ord] = first_t;
                    order_dups[ord].push_back({t, first_t});
                    found = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if (!found) {
                scratch.ng_gen[slot] = g;
                scratch.ng_key_lo[slot] = k_lo;
                scratch.ng_key_hi[slot] = k_hi;
                scratch.ng_first_tok[slot] = t;
                scratch.tok_order_src[t * NUM_ORDERS + ord] = t;
                order_uniqs[ord].push_back(t);
            }
        }
        unique_fetches += order_uniqs[ord].size() * (NUM_LAYERS * NUM_HEADS);
    }
    auto td1 = __builtin_ia32_rdtsc();
    cyc_dedup = td1 - td0;

    // 2. AVX-512 hash + Barrett ONLY for unique n-grams, then propagate IDs to duplicates
    auto ti0 = __builtin_ia32_rdtsc();
    for (int t = 0; t < T; ++t) {
        if (!batch.valid[t]) {
            std::memset(out_ids + static_cast<size_t>(t) * TOTAL_HEADS, 0, TOTAL_HEADS * sizeof(uint32_t));
        }
    }
    for (int ord = 0; ord < NUM_ORDERS; ++ord) {
        for (int t : order_uniqs[ord]) {
            const auto& w = batch.window[t];
            const uint64_t x0 = w[0], x1 = w[1], x2 = w[2], x3 = w[3];
            uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
            for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                int base_idx = head_index(layer, ord, 0);
                compute_8heads_avx512(tbl, x0, x1, x2, x3, ord, base_idx, ids_t + base_idx);
            }
        }
        for (const auto& [dst_t, src_t] : order_dups[ord]) {
            const uint32_t* src_ids = out_ids + static_cast<size_t>(src_t) * TOTAL_HEADS;
            uint32_t* dst_ids = out_ids + static_cast<size_t>(dst_t) * TOTAL_HEADS;
            for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                int base_idx = head_index(layer, ord, 0);
                std::memcpy(dst_ids + base_idx, src_ids + base_idx, NUM_HEADS * sizeof(uint32_t));
            }
        }
    }
    auto ti1 = __builtin_ia32_rdtsc();
    cyc_id = ti1 - ti0;

    // 3. Token-major sequential-write gather (avoids 12KiB L1d conflict misses!)
    auto tf0 = __builtin_ia32_rdtsc();
    constexpr int PF_DIST = 6;
    for (int t = 0; t < T; ++t) {
        uint8_t* dst_t = out_embeds + static_cast<size_t>(t) * TOTAL_HEADS * W;
        if (!batch.valid[t]) {
            std::memset(dst_t, 0, TOTAL_HEADS * W);
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                int src_t = scratch.tok_order_src[t * NUM_ORDERS + ord];
                int base_idx = head_index(layer, ord, 0);
                if (src_t == t) {
                    // Unique n-gram: prefetched DRAM gather for 8 heads
                    for (int h = 0; h < std::min(PF_DIST, NUM_HEADS); ++h) {
                        int idx = base_idx + h;
                        prefetch_row_lfb_friendly(base + (tbl.table_offsets[idx] + ids_t[idx]) * W, W);
                    }
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = base_idx + h;
                        if (h + PF_DIST < NUM_HEADS) {
                            int pf_idx = base_idx + h + PF_DIST;
                            prefetch_row_lfb_friendly(base + (tbl.table_offsets[pf_idx] + ids_t[pf_idx]) * W, W);
                        }
                        fast_copy_row(dst_t + idx * W, base + (tbl.table_offsets[idx] + ids_t[idx]) * W, W);
                    }
                } else {
                    // Duplicate n-gram: fast L2-hot contiguous 8-head copy from first occurrence
                    const uint8_t* src_blk = out_embeds + (static_cast<size_t>(src_t) * TOTAL_HEADS + base_idx) * W;
                    fast_copy_row(dst_t + base_idx * W, src_blk, NUM_HEADS * W);
                }
            }
        }
    }
    auto tf1 = __builtin_ia32_rdtsc();
    cyc_fetch = tf1 - tf0;

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(cyc_id);
        metrics->dedup_ns   += static_cast<double>(cyc_dedup);
        metrics->fetch_ns   += static_cast<double>(cyc_fetch);
        metrics->total_fetches  += total_fetches;
        metrics->unique_fetches += unique_fetches;
    }
}

// ============================================================================
// V5: Zero-Copy Coalesced N-Gram Gather (returns compact [U, W] unique rows +
//     inverse index map [B, 48] -> [0..U); avoids redundant duplicate writes!
//     100% mathematically & bit-identically equivalent when downstream gating/
//     projection indexes via inv_map.)
// ============================================================================
inline size_t run_v5_zerocopy_dedup(
    const EngramTables& tbl,
    const TokenWindowBatch& batch,
    uint32_t* __restrict out_ids,
    uint8_t* __restrict compact_embeds, // [U * W], slot 0 reserved for zero/pad if needed
    DedupScratch& scratch,
    StepMetrics* metrics = nullptr
) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    const uint8_t* base = tbl.data.ptr;

    size_t cap = 16;
    while (cap < static_cast<size_t>(T) * 2) cap <<= 1;
    if (cap > DedupScratch::NGRAM_CAP) cap = DedupScratch::NGRAM_CAP;
    const size_t mask = cap - 1;
    const unsigned shift = 64 - __builtin_ctzll(cap);

    scratch.tok_order_src.resize(static_cast<size_t>(T) * NUM_ORDERS);
    scratch.inv_map.resize(static_cast<size_t>(T) * TOTAL_HEADS);
    auto& order_uniqs = scratch.order_uniqs;
    auto& order_dups  = scratch.order_dups;

    size_t total_fetches = 0;
    size_t unique_fetches = 0;

    // 1. N-gram dedup
    auto td0 = __builtin_ia32_rdtsc();
    for (int ord = 0; ord < NUM_ORDERS; ++ord) {
        order_uniqs[ord].clear();
        order_dups[ord].clear();
        const uint32_t g = scratch.next_ng_gen();
        for (int t = 0; t < T; ++t) {
            if (!batch.valid[t]) {
                scratch.tok_order_src[t * NUM_ORDERS + ord] = -1;
                continue;
            }
            total_fetches += (NUM_LAYERS * NUM_HEADS);
            const auto& w = batch.window[t];
            uint64_t k_lo = (static_cast<uint64_t>(w[1]) << 32) | w[0];
            uint64_t k_hi = (ord == 0) ? 0ULL : (ord == 1 ? static_cast<uint64_t>(w[2]) : ((static_cast<uint64_t>(w[3]) << 32) | w[2]));

            uint64_t hkey = (k_lo ^ (k_hi * 0x9e3779b97f4a7c15ULL)) * 11400714819323198485ULL;
            size_t slot = hkey >> shift;
            bool found = false;
            while (scratch.ng_gen[slot] == g) {
                if (scratch.ng_key_lo[slot] == k_lo && scratch.ng_key_hi[slot] == k_hi) {
                    int first_t = scratch.ng_first_tok[slot];
                    scratch.tok_order_src[t * NUM_ORDERS + ord] = first_t;
                    order_dups[ord].push_back({t, first_t});
                    found = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if (!found) {
                scratch.ng_gen[slot] = g;
                scratch.ng_key_lo[slot] = k_lo;
                scratch.ng_key_hi[slot] = k_hi;
                scratch.ng_first_tok[slot] = t;
                scratch.tok_order_src[t * NUM_ORDERS + ord] = t;
                order_uniqs[ord].push_back(t);
            }
        }
        unique_fetches += order_uniqs[ord].size() * (NUM_LAYERS * NUM_HEADS);
    }
    auto td1 = __builtin_ia32_rdtsc();

    // 2. AVX-512 hash + Barrett ONLY for unique n-grams
    auto ti0 = __builtin_ia32_rdtsc();
    for (int t = 0; t < T; ++t) {
        if (!batch.valid[t]) {
            std::memset(out_ids + static_cast<size_t>(t) * TOTAL_HEADS, 0, TOTAL_HEADS * sizeof(uint32_t));
        }
    }
    for (int ord = 0; ord < NUM_ORDERS; ++ord) {
        for (int t : order_uniqs[ord]) {
            const auto& w = batch.window[t];
            const uint64_t x0 = w[0], x1 = w[1], x2 = w[2], x3 = w[3];
            uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
            for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                int base_idx = head_index(layer, ord, 0);
                compute_8heads_avx512(tbl, x0, x1, x2, x3, ord, base_idx, ids_t + base_idx);
            }
        }
        for (const auto& [dst_t, src_t] : order_dups[ord]) {
            const uint32_t* src_ids = out_ids + static_cast<size_t>(src_t) * TOTAL_HEADS;
            uint32_t* dst_ids = out_ids + static_cast<size_t>(dst_t) * TOTAL_HEADS;
            for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                int base_idx = head_index(layer, ord, 0);
                std::memcpy(dst_ids + base_idx, src_ids + base_idx, NUM_HEADS * sizeof(uint32_t));
            }
        }
    }
    auto ti1 = __builtin_ia32_rdtsc();

    // 3. Compact zero-copy gather: slot 0 = all-zero pad row; slots 1..U = unique fetched rows
    auto tf0 = __builtin_ia32_rdtsc();
    std::memset(compact_embeds, 0, W);
    uint32_t next_slot = 1;
    scratch.unique_jobs.clear();

    for (int t = 0; t < T; ++t) {
        if (!batch.valid[t]) {
            std::memset(scratch.inv_map.data() + static_cast<size_t>(t) * TOTAL_HEADS, 0, TOTAL_HEADS * sizeof(uint32_t));
            continue;
        }
        const uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        uint32_t* map_t = scratch.inv_map.data() + static_cast<size_t>(t) * TOTAL_HEADS;
        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                int src_t = scratch.tok_order_src[t * NUM_ORDERS + ord];
                int base_idx = head_index(layer, ord, 0);
                if (src_t == t) {
                    for (int h = 0; h < NUM_HEADS; ++h) {
                        int idx = base_idx + h;
                        map_t[idx] = next_slot;
                        scratch.unique_jobs.push_back({tbl.table_offsets[idx] + ids_t[idx], next_slot});
                        ++next_slot;
                    }
                } else {
                    const uint32_t* src_map = scratch.inv_map.data() + static_cast<size_t>(src_t) * TOTAL_HEADS + base_idx;
                    std::memcpy(map_t + base_idx, src_map, NUM_HEADS * sizeof(uint32_t));
                }
            }
        }
    }

    constexpr int PF_DIST = 6;
    const size_t n_uniq = scratch.unique_jobs.size();
    const auto* jobs = scratch.unique_jobs.data();
    for (size_t p = 0; p < std::min<size_t>(PF_DIST, n_uniq); ++p) {
        prefetch_row_lfb_friendly(base + jobs[p].global_row * W, W);
    }
    for (size_t u = 0; u < n_uniq; ++u) {
        if (u + PF_DIST < n_uniq) {
            prefetch_row_lfb_friendly(base + jobs[u + PF_DIST].global_row * W, W);
        }
        fast_copy_row(
            compact_embeds + static_cast<size_t>(jobs[u].out_slot) * W,
            base + jobs[u].global_row * W,
            W
        );
    }
    auto tf1 = __builtin_ia32_rdtsc();

    if (metrics) {
        metrics->id_calc_ns += static_cast<double>(ti1 - ti0);
        metrics->dedup_ns   += static_cast<double>(td1 - td0);
        metrics->fetch_ns   += static_cast<double>(tf1 - tf0);
        metrics->total_fetches  += total_fetches;
        metrics->unique_fetches += unique_fetches;
    }
    return next_slot;
}

} // namespace engram
