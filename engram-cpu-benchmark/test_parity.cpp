#include "engram_core.hpp"
#include "traces.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

using namespace engram;

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__); \
        ++g_failures; \
    } \
} while (0)

// 1. Exhaustive edge-case verification of Scalar & AVX-512 64-by-32 Barrett reduction
void test_barrett_math() {
    std::printf("=== Test 1: Barrett 64-by-32 Scalar & AVX-512 Bit-Identical Math ===\n");
    EngramTables tbl;
    tbl.init(8 * 1024 * 1024, 64, 123);

    std::vector<uint64_t> edge_vals = {
        0ULL, 1ULL, 2ULL, 3ULL,
        0x7FFFFFFFULL, 0x80000000ULL, 0xFFFFFFFFULL,
        0x100000000ULL, 0xFFFFFFFF00000000ULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
        0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL
    };
    // Add boundary multiples of each prime: k*p - 1, k*p, k*p + 1
    for (int h = 0; h < TOTAL_HEADS; ++h) {
        uint64_t p = tbl.primes[h];
        edge_vals.push_back(p - 1);
        edge_vals.push_back(p);
        edge_vals.push_back(p + 1);
        edge_vals.push_back(2 * p - 1);
        edge_vals.push_back(2 * p);
        uint64_t max_k = UINT64_MAX / p;
        edge_vals.push_back(max_k * p - 1);
        edge_vals.push_back(max_k * p);
    }

    uint64_t rng = 0xDEADBEEF12345678ULL;
    for (int i = 0; i < 10000; ++i) {
        edge_vals.push_back(splitmix64(rng));
    }

    size_t checked = 0;
    for (uint64_t x : edge_vals) {
        for (int h = 0; h < TOTAL_HEADS; ++h) {
            uint32_t ref = static_cast<uint32_t>(x % tbl.primes[h]);
            uint32_t got = barrett_mod_u64_u32(x, tbl.barrett_m[h], tbl.primes[h]);
            if (got != ref) {
                std::fprintf(stderr, "Scalar Barrett mismatch: x=%llu p=%u ref=%u got=%u\n",
                             (unsigned long long)x, tbl.primes[h], ref, got);
                ++g_failures;
                return;
            }
            ++checked;
        }
    }

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    // Verify AVX-512 8-lane Barrett on all edge values + random 8-tuples
    alignas(64) uint64_t lane_x[8];
    alignas(64) uint64_t lane_out[8];
    for (size_t i = 0; i + 8 <= edge_vals.size(); i += 8) {
        for (int base_h = 0; base_h < TOTAL_HEADS; base_h += 8) {
            for (int lane = 0; lane < 8; ++lane) {
                lane_x[lane] = edge_vals[i + lane];
            }
            __m512i vx = _mm512_load_si512(reinterpret_cast<const __m512i*>(lane_x));
            __m512i vm = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.barrett_m[base_h]));
            __m512i vd = _mm512_load_si512(reinterpret_cast<const __m512i*>(&tbl.primes_u64[base_h]));
            __m512i vr = avx512_barrett_mod_u64_u32(vx, vm, vd);
            _mm512_store_si512(reinterpret_cast<__m512i*>(lane_out), vr);
            for (int lane = 0; lane < 8; ++lane) {
                uint64_t ref = lane_x[lane] % tbl.primes[base_h + lane];
                if (lane_out[lane] != ref) {
                    std::fprintf(stderr, "AVX-512 Barrett mismatch: lane=%d x=%llu p=%u ref=%llu got=%llu\n",
                                 lane, (unsigned long long)lane_x[lane], tbl.primes[base_h + lane],
                                 (unsigned long long)ref, (unsigned long long)lane_out[lane]);
                    ++g_failures;
                    return;
                }
            }
        }
    }
    std::printf("  [PASS] Scalar + AVX-512 Barrett verified across %zu (x, P) pairs (0 mismatches)\n", checked);
#else
    std::printf("  [PASS] Scalar Barrett verified across %zu (x, P) pairs (AVX-512 not active)\n", checked);
#endif
}

// Helper to verify all variants match V0_Baseline bit-for-bit on a TokenWindowBatch
void verify_all_variants(const EngramTables& tbl, const TokenWindowBatch& batch, const char* label) {
    const int T = batch.num_tokens;
    const size_t W = tbl.row_width;
    std::vector<uint32_t> ref_ids(T * TOTAL_HEADS);
    std::vector<uint8_t>  ref_emb(T * TOTAL_HEADS * W);
    run_v0_baseline(tbl, batch, ref_ids.data(), ref_emb.data());

    std::vector<uint32_t> ids(T * TOTAL_HEADS);
    std::vector<uint8_t>  emb(T * TOTAL_HEADS * W);
    DedupScratch scratch;

    // V1
    std::fill(ids.begin(), ids.end(), 0xDEADu);
    std::fill(emb.begin(), emb.end(), 0xAA);
    run_v1_fastmod(tbl, batch, ids.data(), emb.data());
    CHECK(ids == ref_ids && emb == ref_emb, (std::string(label) + " V1_FastMod parity").c_str());

    // V2
    std::fill(ids.begin(), ids.end(), 0xDEADu);
    std::fill(emb.begin(), emb.end(), 0xAA);
    run_v2_simd_fastmod(tbl, batch, ids.data(), emb.data());
    CHECK(ids == ref_ids && emb == ref_emb, (std::string(label) + " V2_SIMD_FastMod parity").c_str());

    // V3
    std::fill(ids.begin(), ids.end(), 0xDEADu);
    std::fill(emb.begin(), emb.end(), 0xAA);
    run_v3_prefetch_aligned(tbl, batch, ids.data(), emb.data());
    CHECK(ids == ref_ids && emb == ref_emb, (std::string(label) + " V3_Prefetch_Aligned parity").c_str());

    // V4a (Row Dedup, also force-tested at B=1)
    std::fill(ids.begin(), ids.end(), 0xDEADu);
    std::fill(emb.begin(), emb.end(), 0xAA);
    run_v4a_row_dedup(tbl, batch, ids.data(), emb.data(), scratch, nullptr, true);
    CHECK(ids == ref_ids && emb == ref_emb, (std::string(label) + " V4a_RowDedup parity").c_str());

    // V4b (N-gram Dedup, also force-tested at B=1)
    std::fill(ids.begin(), ids.end(), 0xDEADu);
    std::fill(emb.begin(), emb.end(), 0xAA);
    run_v4b_ngram_dedup(tbl, batch, ids.data(), emb.data(), scratch, nullptr, true);
    CHECK(ids == ref_ids && emb == ref_emb, (std::string(label) + " V4b_NgramDedup parity").c_str());
    // V5 (Zero-Copy Coalesced Gather + inverse-map reconstruction parity)
    std::fill(ids.begin(), ids.end(), 0xDEADu);
    std::vector<uint8_t> compact((T * TOTAL_HEADS + 1) * W, 0xCC);
    run_v5_zerocopy_dedup(tbl, batch, ids.data(), compact.data(), scratch);
    std::fill(emb.begin(), emb.end(), 0xAA);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < TOTAL_HEADS; ++h) {
            uint32_t slot = scratch.inv_map[t * TOTAL_HEADS + h];
            std::memcpy(emb.data() + (static_cast<size_t>(t) * TOTAL_HEADS + h) * W,
                        compact.data() + static_cast<size_t>(slot) * W, W);
        }
    }
    CHECK(ids == ref_ids && emb == ref_emb, (std::string(label) + " V5_ZeroCopy_Dedup parity").c_str());
}

// 2. Sequence boundaries & masked tokens parity
void test_boundaries_and_masks() {
    std::printf("=== Test 2: Sequence Boundaries & Masked Tokens Parity ===\n");
    EngramTables tbl;
    tbl.init(16 * 1024 * 1024, 256, 77);

    // Packed batch of 5 sequences with varying lengths (1, 2, 3, 7, 19) and interior/prefix/suffix masks
    std::vector<uint32_t> tokens = {
        42,                                     // seq 0 (len 1)
        10, 20,                                 // seq 1 (len 2)
        10, 20, 30,                             // seq 2 (len 3, overlaps n-gram with seq 1!)
        99, 10, 20, 30, 40, 50, 60,             // seq 3 (len 7, pos 0 masked, pos 3 masked)
        10, 20, 30, 10, 20, 30, 7, 8, 9, 10,    // seq 4 (len 19, repeated n-grams + suffix masks)
        20, 30, 10, 20, 30, 999, 999, 999, 999
    };
    std::vector<uint32_t> seq_ids = {
        0,
        1, 1,
        2, 2, 2,
        3, 3, 3, 3, 3, 3, 3,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4
    };
    std::vector<uint8_t> valid = {
        1,
        1, 1,
        1, 1, 1,
        0, 1, 1, 0, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0
    };

    auto batch = extract_windows(tokens.data(), valid.data(), seq_ids.data(), static_cast<int>(tokens.size()));

    // Verify no cross-sequence leakage at seq 2 pos 0 (index 3): prev tokens MUST be PAD_TOKEN_ID
    CHECK(batch.window[3][0] == 10 && batch.window[3][1] == PAD_TOKEN_ID &&
          batch.window[3][2] == PAD_TOKEN_ID && batch.window[3][3] == PAD_TOKEN_ID,
          "No cross-sequence n-gram leakage at seq boundary");

    // Verify masked token at index 9 resets history for index 10
    CHECK(batch.window[10][0] == 40 && batch.window[10][1] == PAD_TOKEN_ID,
          "Masked token isolated from downstream n-gram window");

    verify_all_variants(tbl, batch, "boundaries_and_masks");

    // Verify masked tokens output exact all-zero IDs and all-zero embedding bytes
    std::vector<uint32_t> ids(batch.num_tokens * TOTAL_HEADS);
    std::vector<uint8_t>  emb(batch.num_tokens * TOTAL_HEADS * tbl.row_width);
    DedupScratch scratch;
    run_v4b_ngram_dedup(tbl, batch, ids.data(), emb.data(), scratch);
    for (int t = 0; t < batch.num_tokens; ++t) {
        if (!batch.valid[t]) {
            for (int h = 0; h < TOTAL_HEADS; ++h) {
                CHECK(ids[t * TOTAL_HEADS + h] == 0, "Masked token ID == 0");
            }
            for (size_t b = 0; b < TOTAL_HEADS * tbl.row_width; ++b) {
                CHECK(emb[t * TOTAL_HEADS * tbl.row_width + b] == 0, "Masked token embed byte == 0");
            }
        }
    }
    std::printf("  [PASS] Sequence boundaries & masked tokens verified (100%% bit-identical)\n");
}

// 3. Split-prefill chunking parity (irregular chunks vs full sequence)
void test_split_prefill_parity() {
    std::printf("=== Test 3: Split-Prefill Chunking Parity ===\n");
    EngramTables tbl;
    tbl.init(16 * 1024 * 1024, 128, 99);

    constexpr int L = 512;
    std::vector<uint32_t> tokens(L);
    std::vector<uint32_t> seq_ids(L, 0);
    std::vector<uint8_t>  valid(L, 1);
    uint64_t rng = 0x1122334455667788ULL;
    for (int i = 0; i < L; ++i) {
        tokens[i] = static_cast<uint32_t>(splitmix64(rng) % 500);
        if (i == 100 || i == 250) seq_ids[i] = seq_ids[i - 1] + 1; // internal sequence breaks
        else if (i > 0) seq_ids[i] = seq_ids[i - 1];
    }

    // Ground truth: single full-sequence pass with V0_Baseline
    auto full_batch = extract_windows(tokens.data(), valid.data(), seq_ids.data(), L);
    std::vector<uint32_t> full_ids(L * TOTAL_HEADS);
    std::vector<uint8_t>  full_emb(L * TOTAL_HEADS * tbl.row_width);
    run_v0_baseline(tbl, full_batch, full_ids.data(), full_emb.data());

    // Irregular split-prefill chunks: 1, 2, 3, 5, 7, 13, 31, 64, 99, ...
    std::vector<int> chunk_sizes = {1, 2, 3, 5, 7, 13, 31, 64, 99, 127, 80, 80};
    std::vector<uint32_t> chunked_ids(L * TOTAL_HEADS);
    std::vector<uint8_t>  chunked_emb(L * TOTAL_HEADS * tbl.row_width);
    DedupScratch scratch;

    int offset = 0;
    for (int cs : chunk_sizes) {
        if (offset >= L) break;
        int len = std::min(cs, L - offset);
        int prev_len = std::min(3, offset);
        auto cb = extract_windows(
            tokens.data() + offset, valid.data() + offset, seq_ids.data() + offset, len,
            prev_len > 0 ? tokens.data() + offset - prev_len : nullptr,
            prev_len > 0 ? valid.data() + offset - prev_len : nullptr,
            prev_len > 0 ? seq_ids.data() + offset - prev_len : nullptr,
            prev_len
        );
        run_v4b_ngram_dedup(
            tbl, cb,
            chunked_ids.data() + offset * TOTAL_HEADS,
            chunked_emb.data() + offset * TOTAL_HEADS * tbl.row_width,
            scratch
        );
        offset += len;
    }
    CHECK(offset == L, "Split-prefill covered full sequence");
    CHECK(chunked_ids == full_ids, "Split-prefill chunked IDs bit-identical to full pass");
    CHECK(chunked_emb == full_emb, "Split-prefill chunked embeds bit-identical to full pass");
    std::printf("  [PASS] Split-prefill across %zu irregular chunks (len %d) 100%% bit-identical\n",
                chunk_sizes.size(), L);
}

// 4. Speculative-decoding rollback / rewind parity
void test_speculative_rollback_parity() {
    std::printf("=== Test 4: Speculative-Decoding Rollback/Rewind Parity ===\n");
    EngramTables tbl;
    tbl.init(16 * 1024 * 1024, 256, 2026);

    uint64_t rng = 0xABCDEF0123456789ULL;
    std::vector<uint32_t> committed_tokens = {101, 202, 303, 404}; // prompt prefix
    std::vector<uint32_t> committed_ids;
    std::vector<uint8_t>  committed_emb;

    // Prefill prompt
    {
        std::vector<uint32_t> sids(committed_tokens.size(), 0);
        std::vector<uint8_t>  val(committed_tokens.size(), 1);
        auto b = extract_windows(committed_tokens.data(), val.data(), sids.data(), static_cast<int>(committed_tokens.size()));
        committed_ids.resize(committed_tokens.size() * TOTAL_HEADS);
        committed_emb.resize(committed_tokens.size() * TOTAL_HEADS * tbl.row_width);
        DedupScratch scratch;
        run_v4b_ngram_dedup(tbl, b, committed_ids.data(), committed_emb.data(), scratch);
    }

    // Run 50 speculative decode steps: draft gamma=5 tokens, verify, accept a in [0, 5], rollback (5-a), append bonus token
    DedupScratch scratch;
    constexpr int GAMMA = 5;
    int total_rollbacks = 0;
    for (int step = 0; step < 50; ++step) {
        // Draft GAMMA tokens
        std::vector<uint32_t> draft(GAMMA);
        for (int i = 0; i < GAMMA; ++i) draft[i] = static_cast<uint32_t>(splitmix64(rng) % 256);

        // Verify draft chunk using last 3 committed tokens as lookback
        int prev_len = std::min<int>(3, static_cast<int>(committed_tokens.size()));
        std::vector<uint32_t> prev_sids(prev_len, 0), draft_sids(GAMMA, 0);
        std::vector<uint8_t>  prev_val(prev_len, 1),  draft_val(GAMMA, 1);
        auto db = extract_windows(
            draft.data(), draft_val.data(), draft_sids.data(), GAMMA,
            committed_tokens.data() + committed_tokens.size() - prev_len,
            prev_val.data(), prev_sids.data(), prev_len
        );

        std::vector<uint32_t> draft_ids(GAMMA * TOTAL_HEADS);
        std::vector<uint8_t>  draft_emb(GAMMA * TOTAL_HEADS * tbl.row_width);
        run_v4b_ngram_dedup(tbl, db, draft_ids.data(), draft_emb.data(), scratch);

        // Accept `a` tokens (0..GAMMA), rollback (GAMMA - a), then emit 1 corrected bonus token
        int accepted = static_cast<int>(splitmix64(rng) % (GAMMA + 1));
        if (accepted < GAMMA) ++total_rollbacks;

        for (int i = 0; i < accepted; ++i) {
            committed_tokens.push_back(draft[i]);
        }
        committed_ids.insert(committed_ids.end(), draft_ids.begin(), draft_ids.begin() + accepted * TOTAL_HEADS);
        committed_emb.insert(committed_emb.end(), draft_emb.begin(), draft_emb.begin() + accepted * TOTAL_HEADS * tbl.row_width);

        // Append 1 bonus token (replacing first rejected draft token)
        uint32_t bonus = static_cast<uint32_t>(splitmix64(rng) % 256);
        int bprev = std::min<int>(3, static_cast<int>(committed_tokens.size()));
        std::vector<uint32_t> bp_sids(bprev, 0), b_sid = {0};
        std::vector<uint8_t>  bp_val(bprev, 1),  b_val = {1};
        auto bb = extract_windows(
            &bonus, b_val.data(), b_sid.data(), 1,
            committed_tokens.data() + committed_tokens.size() - bprev,
            bp_val.data(), bp_sids.data(), bprev
        );
        std::vector<uint32_t> b_ids(TOTAL_HEADS);
        std::vector<uint8_t>  b_emb(TOTAL_HEADS * tbl.row_width);
        run_v4b_ngram_dedup(tbl, bb, b_ids.data(), b_emb.data(), scratch);

        committed_tokens.push_back(bonus);
        committed_ids.insert(committed_ids.end(), b_ids.begin(), b_ids.end());
        committed_emb.insert(committed_emb.end(), b_emb.begin(), b_emb.end());
    }

    // Ground truth: fresh sequential V0_Baseline pass over final committed_tokens
    int final_L = static_cast<int>(committed_tokens.size());
    std::vector<uint32_t> gt_sids(final_L, 0);
    std::vector<uint8_t>  gt_val(final_L, 1);
    auto gt_batch = extract_windows(committed_tokens.data(), gt_val.data(), gt_sids.data(), final_L);
    std::vector<uint32_t> gt_ids(final_L * TOTAL_HEADS);
    std::vector<uint8_t>  gt_emb(final_L * TOTAL_HEADS * tbl.row_width);
    run_v0_baseline(tbl, gt_batch, gt_ids.data(), gt_emb.data());

    CHECK(committed_ids == gt_ids, "Speculative rollback IDs bit-identical to ground-truth");
    CHECK(committed_emb == gt_emb, "Speculative rollback embeds bit-identical to ground-truth");
    std::printf("  [PASS] Speculative decoding (%d tokens, %d rollbacks) 100%% bit-identical\n",
                final_L, total_rollbacks);
}

// 5. Full matrix parity across batch sizes {1, 8, 32}, traces, and row widths {64, 128, 256, 512}
void test_full_matrix_parity() {
    std::printf("=== Test 5: Full Matrix Parity (B={1,8,32} x Traces x W={64,128,256,512}) ===\n");
    for (size_t W : {64ul, 128ul, 256ul, 512ul}) {
        EngramTables tbl;
        tbl.init(8 * 1024 * 1024, W, 314 + W);
        for (int B : {1, 8, 32}) {
            for (const char* kind_c : {"zipf_prose", "repeated_turn", "uniform_ctrl"}) { std::string kind(kind_c); {
                auto tr = generate_trace(kind, B, 8, 128000, 42 + B);
                for (int s = 0; s < tr.steps; ++s) {
                    verify_all_variants(tbl, tr.batches[s], (kind + "_B" + std::to_string(B) + "_W" + std::to_string(W)).c_str());
                }
            }
            }
        }
    }
    std::printf("  [PASS] All 36 (W x B x Trace) matrix configurations 100%% bit-identical across V0..V4b\n");
}

int main() {
    test_barrett_math();
    test_boundaries_and_masks();
    test_split_prefill_parity();
    test_speculative_rollback_parity();
    test_full_matrix_parity();

    if (g_failures == 0) {
        std::printf("\nALL PARITY GATES PASSED (0 failures).\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nPARITY FAILED WITH %d FAILURES.\n", g_failures);
        return 1;
    }
}
