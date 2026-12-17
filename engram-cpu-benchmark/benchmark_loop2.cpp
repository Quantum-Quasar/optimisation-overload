#include "engram_loop2.hpp"
#include "traces.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace engram;

static double calibrate_tsc_ghz() {
    auto w0 = std::chrono::steady_clock::now();
    uint64_t t0 = __builtin_ia32_rdtsc();
    volatile uint64_t sink = 0;
    for (int i = 0; i < 40000000; ++i) sink = sink + i;
    uint64_t t1 = __builtin_ia32_rdtsc();
    auto w1 = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(w1 - w0).count();
    return static_cast<double>(t1 - t0) / ns;
}

static std::vector<uint8_t> g_flush_buf(160ULL * 1024 * 1024, 1);
static volatile uint64_t g_sink = 0;
static inline void sink_add(uint64_t v) { g_sink = g_sink + v; }

static inline void compute_ids_v2_simd_fastmod(
    const EngramTables& tbl, const TokenWindowBatch& batch, uint32_t* __restrict out_ids
) {
    const int T = batch.num_tokens;
    for (int t = 0; t < T; ++t) {
        uint32_t* ids_t = out_ids + static_cast<size_t>(t) * TOTAL_HEADS;
        if (!batch.valid[t]) { std::memset(ids_t, 0, TOTAL_HEADS * sizeof(uint32_t)); continue; }
        const auto& w = batch.window[t];
        for (int layer = 0; layer < NUM_LAYERS; ++layer)
            for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                int base = head_index(layer, ord, 0);
                compute_8heads_avx512(tbl, w[0], w[1], w[2], w[3], ord, base, ids_t + base);
            }
    }
}


static void flush_l3_cache() {
    uint64_t acc = 0;
    for (size_t i = 0; i < g_flush_buf.size(); i += 64) {
        g_flush_buf[i] ^= 1;
        acc += g_flush_buf[i];
    }
    sink_add(acc);
}

template <typename Fn>
static double median_ns_per_tok(int trials, size_t total_tokens, double tsc_ghz, bool flush_l3, Fn&& fn) {
    std::vector<double> vals;
    vals.reserve(trials);
    for (int r = 0; r < trials; ++r) {
        if (flush_l3) flush_l3_cache();
        uint64_t t0 = __builtin_ia32_rdtsc();
        fn();
        uint64_t t1 = __builtin_ia32_rdtsc();
        double ns = static_cast<double>(t1 - t0) / tsc_ghz;
        vals.push_back(ns / static_cast<double>(total_tokens));
    }
    std::sort(vals.begin(), vals.end());
    return vals[vals.size() / 2];
}

struct CsvRow {
    std::string pathway;
    std::string exactness;
    std::string regime;
    std::string trace;
    int batch_size;
    std::string variant;
    double us_per_tok;
    double speedup;
    std::string note;
};

int main() {
    double tsc_ghz = calibrate_tsc_ghz();
    std::printf("Calibrated TSC: %.3f GHz\n\n", tsc_ghz);
    std::vector<CsvRow> rows;

    // ========================================================================
    // PATHWAY A: Pure ID-Calculation Microbenchmark (131,072 tokens, median of 7)
    // ========================================================================
    {
        std::printf("=== PATHWAY A: Pure ID-Calculation Microbenchmark (48 IDs/tok, 131,072 tokens) ===\n");
        EngramTables tbl;
        tbl.init(1024ULL * 1024 * 1024, 256, 42); // 1024 MiB -> primes ~87383 < 2^20
        Loop2TableExt ext;
        ext.init(tbl);

        const int N = 131072;
        TraceData td = generate_trace("zipf_prose", 1, N);
        TokenWindowBatch flat;
        flat.num_tokens = N;
        flat.window.resize(N);
        flat.valid.assign(N, 1);
        for (int i = 0; i < N; ++i) flat.window[i] = td.batches[i].window[0];

        std::vector<uint32_t> out_ids(static_cast<size_t>(N) * TOTAL_HEADS);

        // Warmup CPU frequency & branch predictors
        for (int w = 0; w < 3; ++w) {
            compute_ids_v0_baseline(tbl, flat, out_ids.data());
            compute_ids_v1_fastmod(tbl, flat, out_ids.data());
            compute_ids_a1_ifma_exact(tbl, ext, flat, out_ids.data());
        }

        double v0 = median_ns_per_tok(11, N, tsc_ghz, false, [&]{ compute_ids_v0_baseline(tbl, flat, out_ids.data()); sink_add(out_ids[0]); });
        double v1 = median_ns_per_tok(11, N, tsc_ghz, false, [&]{ compute_ids_v1_fastmod(tbl, flat, out_ids.data()); sink_add(out_ids[0]); });
        double v2 = median_ns_per_tok(11, N, tsc_ghz, false, [&]{ compute_ids_v2_simd_fastmod(tbl, flat, out_ids.data()); sink_add(out_ids[0]); });
        double a1 = median_ns_per_tok(11, N, tsc_ghz, false, [&]{ compute_ids_a1_ifma_exact(tbl, ext, flat, out_ids.data()); sink_add(out_ids[0]); });
        double a2 = median_ns_per_tok(11, N, tsc_ghz, false, [&]{ compute_ids_a2_avx2_exact(tbl, ext, flat, out_ids.data()); sink_add(out_ids[0]); });
        double a3 = median_ns_per_tok(11, N, tsc_ghz, false, [&]{ compute_ids_a3_lemire32_approx(tbl, ext, flat, out_ids.data()); sink_add(out_ids[0]); });
        double a4 = median_ns_per_tok(11, N, tsc_ghz, false, [&]{ compute_ids_a4_pow2_mixer_approx(tbl, ext, flat, out_ids.data()); sink_add(out_ids[0]); });

        auto log_a = [&](const char* name, const char* ex, double ns, const char* note) {
            std::printf("  %-24s [%s] : %6.2f ns/tok (%4.2f ns/head)  %.2fx vs V0  (%s)\n",
                        name, ex, ns, ns / 48.0, v0 / ns, note);
            rows.push_back({"Pathway_A", ex, "ID-Microbench", "zipf_prose", 1, name, ns / 1000.0, v0 / ns, note});
        };
        log_a("V0_Baseline_Div",      "EXACT",         v0, "64-by-32 divq");
        log_a("V1_Scalar_Barrett",    "EXACT",         v1, "scalar mulq");
        log_a("V2_AVX512_Barrett",    "EXACT",         v2, "4-vpmuludq mulhi");
        log_a("A1_AVX512_IFMA",       "EXACT",         a1, "vpmadd52 P<2^20");
        log_a("A2_AVX2_Barrett",      "EXACT",         a2, "4-lane AVX2");
        log_a("A3_Lemire32_Fold",     "HASH_CHANGING", a3, "32b folded Lemire");
        log_a("A4_Pow2_Mixer",        "HASH_CHANGING", a4, "pow2 bitmask");
        std::printf("\n");
    }

    // ========================================================================
    // Shared 1024 MiB Float Tables for Pathways B, C, D
    // ========================================================================
    EngramTables tbl_dram;
    tbl_dram.init(1024ULL * 1024 * 1024, 256, 42);
    init_float_tables(tbl_dram);
    Loop2TableExt ext_dram;
    ext_dram.init(tbl_dram);

    // ========================================================================
    // PATHWAY B: Fused Downstream FP32 Projection + Adaptive Locality Gate
    // ========================================================================
    {
        std::printf("=== PATHWAY B: Fused Downstream AVX-512 FP32 Projection + Adaptive Gate (1024 MiB DRAM-cold, W=256B) ===\n");
        const size_t W = 256, D = 64;
        std::vector<float> gates(32 * TOTAL_HEADS);
        uint64_t rng = 0xABC123ULL;
        for (size_t i = 0; i < gates.size(); ++i) gates[i] = static_cast<float>(splitmix64(rng) % 1000) * 0.001f - 0.5f;

        std::vector<uint32_t> out_ids(32 * TOTAL_HEADS);
        std::vector<uint8_t> scratch_emb(32 * TOTAL_HEADS * W), compact_buf(32 * TOTAL_HEADS * W);
        std::vector<float> out_proj(32 * NUM_LAYERS * D);
        DedupScratch scratch;
        AdaptiveLocalityGate gate;

        for (const char* kind : {"repeated_turn", "zipf_prose", "uniform_ctrl"}) {
            for (int B : {8, 32}) {
                int steps = (B == 8) ? 256 : 128; // 2048 or 4096 tokens per trial
                TraceData td = generate_trace(kind, B, steps);
                size_t total_toks = static_cast<size_t>(B) * steps;

                double b0 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                    for (int s = 0; s < steps; ++s)
                        run_b0_unfused_v0(tbl_dram, td.batches[s], gates.data(), out_ids.data(), scratch_emb.data(), out_proj.data());
                    sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
                }) / 1000.0;

                double b2 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                    for (int s = 0; s < steps; ++s)
                        run_b2_fused_direct(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), out_proj.data());
                    sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
                }) / 1000.0;

                double b3 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                    for (int s = 0; s < steps; ++s)
                        run_b3_fused_v5_zerocopy(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), compact_buf.data(), out_proj.data(), scratch);
                    sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
                }) / 1000.0;

                size_t last_v5 = 0, last_dir = 0;
                double b4 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                    gate.reset();
                    for (int s = 0; s < steps; ++s)
                        run_b4_adaptive_gate(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), compact_buf.data(), out_proj.data(), scratch, gate);
                    last_v5 = gate.v5_steps; last_dir = gate.direct_steps;
                    sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
                }) / 1000.0;

                std::printf("  %-14s B=%2d | B0_Unfused: %5.3f us | B2_FusedDir: %5.3f us (%.2fx) | B3_FusedV5: %5.3f us (%.2fx) | B4_Adaptive: %5.3f us (%.2fx) [v5=%zu,dir=%zu]\n",
                            kind, B, b0, b2, b0/b2, b3, b0/b3, b4, b0/b4, last_v5, last_dir);
                rows.push_back({"Pathway_B", "EXACT", "DRAM-cold-1024M", kind, B, "B0_Unfused_V0",      b0, 1.0,    "materialize+FMA"});
                rows.push_back({"Pathway_B", "EXACT", "DRAM-cold-1024M", kind, B, "B2_Fused_Direct",    b2, b0/b2,  "IFMA+direct FMA"});
                rows.push_back({"Pathway_B", "EXACT", "DRAM-cold-1024M", kind, B, "B3_Fused_V5",        b3, b0/b3,  "IFMA+V5+FMA"});
                std::string gnote = "v5=" + std::to_string(last_v5) + "/dir=" + std::to_string(last_dir);
                rows.push_back({"Pathway_B", "EXACT", "DRAM-cold-1024M", kind, B, "B4_Adaptive_Gate",   b4, b0/b4,  gnote});
            }
        }
        std::printf("\n");
    }

    // ========================================================================
    // PATHWAY C: Memory-Hierarchy & Parallelism (HugePages, Layer-Interleaved, RadixSort, OpenMP)
    // ========================================================================
    {
        std::printf("=== PATHWAY C: Memory-Hierarchy & Parallelism (1024 MiB DRAM-cold, W=256B, B=32) ===\n");
        const int B = 32, steps = 128;
        const size_t W = 256, D = 64, total_toks = static_cast<size_t>(B) * steps;
        std::vector<float> gates(B * TOTAL_HEADS, 0.25f);
        std::vector<uint32_t> out_ids(B * TOTAL_HEADS);
        std::vector<uint8_t> out_emb(B * TOTAL_HEADS * W);
        std::vector<float> out_proj(B * NUM_LAYERS * D);
        RadixSortScratch rs;

        // C1: Explicit 4KB (MADV_NOHUGEPAGE) vs 2MB HugePages (MADV_HUGEPAGE)
        size_t hp_off_kb = apply_hugepage_advice(tbl_dram, false);
        std::printf("  [C1] MADV_NOHUGEPAGE AnonHugePages: %zu kB\n", hp_off_kb);
        double c1_off_u = 0, c1_off_r = 0;
        {
            TraceData td_u = generate_trace("uniform_ctrl", B, steps);
            TraceData td_r = generate_trace("repeated_turn", B, steps);
            c1_off_u = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_b2_fused_direct(tbl_dram, ext_dram, td_u.batches[s], gates.data(), out_ids.data(), out_proj.data());
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;
            c1_off_r = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_b2_fused_direct(tbl_dram, ext_dram, td_r.batches[s], gates.data(), out_ids.data(), out_proj.data());
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;
        }
        size_t hp_on_kb = apply_hugepage_advice(tbl_dram, true);
        std::printf("  [C1] MADV_HUGEPAGE   AnonHugePages: %zu kB (%.1f MiB backed by 2MB pages)\n", hp_on_kb, hp_on_kb / 1024.0);
        {
            TraceData td_u = generate_trace("uniform_ctrl", B, steps);
            TraceData td_r = generate_trace("repeated_turn", B, steps);
            double c1_on_u = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_b2_fused_direct(tbl_dram, ext_dram, td_u.batches[s], gates.data(), out_ids.data(), out_proj.data());
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;
            double c1_on_r = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_b2_fused_direct(tbl_dram, ext_dram, td_r.batches[s], gates.data(), out_ids.data(), out_proj.data());
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;

            std::printf("  [C1] uniform_ctrl  B=32 | 4KB: %5.3f us -> 2MB HugePages: %5.3f us (%.2fx)\n", c1_off_u, c1_on_u, c1_off_u / c1_on_u);
            std::printf("  [C1] repeated_turn B=32 | 4KB: %5.3f us -> 2MB HugePages: %5.3f us (%.2fx)\n", c1_off_r, c1_on_r, c1_off_r / c1_on_r);
            rows.push_back({"Pathway_C1", "EXACT", "DRAM-cold-1024M", "uniform_ctrl",  B, "C1_4KB_NoHugePage",  c1_off_u, 1.0,                 "AnonHP=" + std::to_string(hp_off_kb) + "kB"});
            rows.push_back({"Pathway_C1", "EXACT", "DRAM-cold-1024M", "uniform_ctrl",  B, "C1_2MB_HugePages",   c1_on_u,  c1_off_u / c1_on_u,  "AnonHP=" + std::to_string(hp_on_kb) + "kB"});
            rows.push_back({"Pathway_C1", "EXACT", "DRAM-cold-1024M", "repeated_turn", B, "C1_4KB_NoHugePage",  c1_off_r, 1.0,                 "AnonHP=" + std::to_string(hp_off_kb) + "kB"});
            rows.push_back({"Pathway_C1", "EXACT", "DRAM-cold-1024M", "repeated_turn", B, "C1_2MB_HugePages",   c1_on_r,  c1_off_r / c1_on_r,  "AnonHP=" + std::to_string(hp_on_kb) + "kB"});
        }

        // C2 (Layer-Interleaved) & C3 (Radix-Sort Gather) vs V3_Prefetch_Aligned (materialized [B, 48, W])
        for (const char* kind : {"uniform_ctrl", "repeated_turn"}) {
            TraceData td = generate_trace(kind, B, steps);
            double v3 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_v3_prefetch_aligned(tbl_dram, td.batches[s], out_ids.data(), out_emb.data());
                sink_add(out_emb[0]);
            }) / 1000.0;

            double c2 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_c2_layer_interleaved(tbl_dram, ext_dram, td.batches[s], out_ids.data(), out_emb.data());
                sink_add(out_emb[0]);
            }) / 1000.0;

            StepMetrics rs_m;
            double c3 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                rs_m = StepMetrics{};
                for (int s = 0; s < steps; ++s)
                    run_c3_radix_sort_gather(tbl_dram, ext_dram, td.batches[s], out_ids.data(), out_emb.data(), rs, &rs_m);
                sink_add(out_emb[0]);
            }) / 1000.0;
            double sort_us = (rs_m.dedup_ns / tsc_ghz) / (total_toks * 1000.0);

            std::printf("  [C2/C3] %-13s B=32 | V3: %5.3f us | C2_LayerInterleaved: %5.3f us (%.2fx) | C3_RadixSort: %5.3f us (%.2fx, sort=%.3f us)\n",
                        kind, v3, c2, v3/c2, c3, v3/c3, sort_us);
            rows.push_back({"Pathway_C23", "EXACT", "DRAM-cold-1024M-HP", kind, B, "V3_Prefetch_Ref",     v3, 1.0,   "materialized ref"});
            rows.push_back({"Pathway_C23", "EXACT", "DRAM-cold-1024M-HP", kind, B, "C2_LayerInterleaved", c2, v3/c2, "L0<->L1 prefetch"});
            rows.push_back({"Pathway_C23", "EXACT", "DRAM-cold-1024M-HP", kind, B, "C3_RadixSort_Gather", c3, v3/c3, "sort_us=" + std::to_string(sort_us).substr(0,5)});
        }

        // C4: OpenMP Multi-Threaded Scaling (1T vs 2T naive per-step vs 2T persistent parallel region)
        for (const char* kind : {"uniform_ctrl", "repeated_turn"}) {
            TraceData td = generate_trace(kind, B, steps);
            double t1 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_c4_openmp_fused(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), out_proj.data(), 1);
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;
            double t2_naive = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_c4_openmp_fused(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), out_proj.data(), 2);
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;
            // Persistent team: single parallel region hoisted outside step loop (partitions batch tokens per step)
            double t2_persist = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                const uint8_t* base = tbl_dram.data.ptr;
                #pragma omp parallel num_threads(2)
                {
                    int tid = omp_get_thread_num();
                    int nt  = omp_get_num_threads();
                    int t_begin = (B * tid) / nt;
                    int t_end   = (B * (tid + 1)) / nt;
                    for (int s = 0; s < steps; ++s) {
                        const auto& batch = td.batches[s];
                        for (int t = t_begin; t < t_end; ++t) {
                            uint32_t* ids_t = out_ids.data() + static_cast<size_t>(t) * TOTAL_HEADS;
                            float* y_t = out_proj.data() + static_cast<size_t>(t) * NUM_LAYERS * D;
                            const auto& w = batch.window[t];
                            for (int layer = 0; layer < NUM_LAYERS; ++layer)
                                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                                    int base_idx = head_index(layer, ord, 0);
                                    compute_8heads_a1_ifma(tbl_dram, ext_dram, w[0], w[1], w[2], w[3], ord, base_idx, ids_t + base_idx);
                                }
                            const float* g_t = gates.data() + static_cast<size_t>(t) * TOTAL_HEADS;
                            for (int p = 0; p < 6; ++p)
                                prefetch_row_lfb_friendly(base + (tbl_dram.table_offsets[p] + ids_t[p]) * W, W);
                            for (int layer = 0; layer < NUM_LAYERS; ++layer) {
                                float* acc = y_t + static_cast<size_t>(layer) * D;
                                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                                __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                                for (int ord = 0; ord < NUM_ORDERS; ++ord) {
                                    for (int h = 0; h < NUM_HEADS; ++h) {
                                        int idx = head_index(layer, ord, h);
                                        if (idx + 6 < TOTAL_HEADS)
                                            prefetch_row_lfb_friendly(base + (tbl_dram.table_offsets[idx+6] + ids_t[idx+6]) * W, W);
                                        uint64_t grow = tbl_dram.table_offsets[idx] + ids_t[idx];
                                        fma_accum_64f_regs(a0, a1, a2, a3, reinterpret_cast<const float*>(base + grow * W), g_t[idx]);
                                    }
                                }
                                _mm512_storeu_ps(acc +  0, a0);
                                _mm512_storeu_ps(acc + 16, a1);
                                _mm512_storeu_ps(acc + 32, a2);
                                _mm512_storeu_ps(acc + 48, a3);
                            }
                        }
                        #pragma omp barrier
                    }
                }
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;
            std::printf("  [C4] %-13s B=32 | 1T: %5.3f us | 2T-Naive: %5.3f us (%.2fx) | 2T-Persistent: %5.3f us (%.2fx scaling)\n",
                        kind, t1, t2_naive, t1 / t2_naive, t2_persist, t1 / t2_persist);
            rows.push_back({"Pathway_C4", "EXACT", "DRAM-cold-1024M-HP", kind, B, "C4_OpenMP_1T",           t1,         1.0,             "1 thread"});
            rows.push_back({"Pathway_C4", "EXACT", "DRAM-cold-1024M-HP", kind, B, "C4a_OpenMP_2T_PerStep",  t2_naive,   t1 / t2_naive,   "per-step barrier"});
            rows.push_back({"Pathway_C4", "EXACT", "DRAM-cold-1024M-HP", kind, B, "C4b_OpenMP_2T_Persist",  t2_persist, t1 / t2_persist, "hoisted team"});
        }
        std::printf("\n");
    }

    // ========================================================================
    // PATHWAY D: Count-Min Sketch + Tiny L1/L2 Exact Hot-Row Software Cache
    // ========================================================================
    {
        std::printf("=== PATHWAY D: Count-Min Sketch + Tiny L1/L2 Exact Hot-Row Software Cache (1024 MiB DRAM-cold, B=32) ===\n");
        const int B = 32, steps = 256; // 8,192 tokens so CMS warms up and exercises hot rows
        const size_t W = 256, D = 64, total_toks = static_cast<size_t>(B) * steps;
        std::vector<float> gates(B * TOTAL_HEADS, 0.25f);
        std::vector<uint32_t> out_ids(B * TOTAL_HEADS);
        std::vector<float> out_proj(B * NUM_LAYERS * D);
        CMSHotRowCache<128> c128; c128.init(W, 3);
        CMSHotRowCache<512> c512; c512.init(W, 3);

        for (const char* kind : {"zipf_prose", "repeated_turn", "uniform_ctrl"}) {
            TraceData td = generate_trace(kind, B, steps);

            double ref = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                for (int s = 0; s < steps; ++s)
                    run_b2_fused_direct(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), out_proj.data());
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;

            double hit128 = 0.0;
            double d1 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                c128.reset();
                for (int s = 0; s < steps; ++s)
                    run_d_cms_hot_cache_fused(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), out_proj.data(), c128);
                hit128 = 100.0 * c128.hits / std::max<size_t>(1, c128.lookups);
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;

            double hit512 = 0.0;
            double d2 = median_ns_per_tok(5, total_toks, tsc_ghz, true, [&]{
                c512.reset();
                for (int s = 0; s < steps; ++s)
                    run_d_cms_hot_cache_fused(tbl_dram, ext_dram, td.batches[s], gates.data(), out_ids.data(), out_proj.data(), c512);
                hit512 = 100.0 * c512.hits / std::max<size_t>(1, c512.lookups);
                sink_add(static_cast<uint64_t>(out_proj[0] * 1000.0f));
            }) / 1000.0;

            std::printf("  %-14s B=32 | HW_L3_Ref(B2): %5.3f us | D1_CMS_K128(32KB): %5.3f us (%.2fx, hit=%4.1f%%) | D2_CMS_K512(128KB): %5.3f us (%.2fx, hit=%4.1f%%)\n",
                        kind, ref, d1, ref/d1, hit128, d2, ref/d2, hit512);
            rows.push_back({"Pathway_D", "EXACT", "DRAM-cold-1024M-HP", kind, B, "B2_HW_L3_Ref",       ref, 1.0,     "HW L1/L2/L3 only"});
            rows.push_back({"Pathway_D", "EXACT", "DRAM-cold-1024M-HP", kind, B, "D1_CMS_Cache_K128",  d1,  ref/d1,  "hit_pct=" + std::to_string(hit128).substr(0,4)});
            rows.push_back({"Pathway_D", "EXACT", "DRAM-cold-1024M-HP", kind, B, "D2_CMS_Cache_K512",  d2,  ref/d2,  "hit_pct=" + std::to_string(hit512).substr(0,4)});
        }
    }

    // Write results_loop2.csv
    std::ofstream csv("results_loop2.csv");
    csv << "pathway,exactness,regime,trace,batch_size,variant,us_per_tok,speedup,note\n";
    for (const auto& r : rows) {
        csv << r.pathway << "," << r.exactness << "," << r.regime << "," << r.trace << ","
            << r.batch_size << "," << r.variant << "," << r.us_per_tok << "," << r.speedup << "," << r.note << "\n";
    }
    std::printf("\nSaved %zu rows to results_loop2.csv\n", rows.size());
    return 0;
}
