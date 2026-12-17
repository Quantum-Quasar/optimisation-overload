#include "engram_core.hpp"
#include "traces.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace engram;

static double calibrate_tsc_ghz() {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t c0 = __builtin_ia32_rdtsc();
    volatile uint64_t sink = 0;
    while (std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - t0).count() < 100) {
        sink = sink + 1;
    }
    uint64_t c1 = __builtin_ia32_rdtsc();
    auto t1 = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return static_cast<double>(c1 - c0) / ns;
}

static void flush_l3_cache(std::vector<uint8_t>& flusher) {
    uint64_t sum = 0;
    for (size_t i = 0; i < flusher.size(); i += 64) {
        flusher[i] += 1;
        sum += flusher[i];
    }
    volatile uint64_t sink = sum;
    (void)sink;
}

struct BenchResult {
    std::string regime;
    size_t table_mib;
    size_t row_width;
    std::string trace;
    int batch_size;
    std::string variant;
    double id_us_per_tok;
    double dedup_us_per_tok;
    double fetch_us_per_tok;
    double total_us_per_tok;
    double speedup_vs_v0;
    double unique_ratio;
    double eff_bw_gbs;
};

template <typename Fn>
static BenchResult run_bench_variant(
    const std::string& regime,
    size_t table_mib,
    const EngramTables& tbl,
    const TraceData& trace,
    const std::string& variant_name,
    double tsc_ghz,
    std::vector<uint8_t>& flusher,
    bool do_flush,
    Fn&& fn
) {
    const int B = trace.batch_size;
    const size_t W = tbl.row_width;
    const size_t total_tokens = static_cast<size_t>(trace.steps) * B;

    std::vector<uint32_t> out_ids(B * TOTAL_HEADS);
    AlignedBuffer out_emb;
    out_emb.allocate((static_cast<size_t>(B) * TOTAL_HEADS + 1) * W, 64);

    // Warmup
    for (int s = 0; s < std::min(16, trace.steps); ++s) {
        fn(trace.batches[s], out_ids.data(), out_emb.ptr, nullptr);
    }

    constexpr int TRIALS = 5;
    std::array<double, TRIALS> trial_total{}, trial_id{}, trial_dedup{}, trial_fetch{};
    double unique_ratio = 1.0;

    volatile uint64_t checksum = 0;
    for (int tr = 0; tr < TRIALS; ++tr) {
        if (do_flush) flush_l3_cache(flusher);

        StepMetrics m;
        auto wall0 = std::chrono::steady_clock::now();
        for (int s = 0; s < trace.steps; ++s) {
            fn(trace.batches[s], out_ids.data(), out_emb.ptr, &m);
            checksum = checksum ^ out_emb.ptr[0];
        }
        auto wall1 = std::chrono::steady_clock::now();
        double wall_us = std::chrono::duration<double, std::micro>(wall1 - wall0).count();

        double id_us    = (m.id_calc_ns / tsc_ghz) / 1000.0;
        double dedup_us = (m.dedup_ns   / tsc_ghz) / 1000.0;
        double fetch_us = (m.fetch_ns   / tsc_ghz) / 1000.0;
        double sum_us   = id_us + dedup_us + fetch_us;
        double scale    = (sum_us > 0.0) ? (wall_us / sum_us) : 1.0;

        trial_total[tr] = wall_us / total_tokens;
        trial_id[tr]    = (id_us * scale) / total_tokens;
        trial_dedup[tr] = (dedup_us * scale) / total_tokens;
        trial_fetch[tr] = (fetch_us * scale) / total_tokens;
        if (m.total_fetches > 0) {
            unique_ratio = static_cast<double>(m.unique_fetches) / static_cast<double>(m.total_fetches);
        }
    }
    (void)checksum;

    std::array<int, TRIALS> order = {0, 1, 2, 3, 4};
    std::sort(order.begin(), order.end(), [&](int a, int b) { return trial_total[a] < trial_total[b]; });
    int med = order[TRIALS / 2];

    BenchResult r;
    r.regime = regime;
    r.table_mib = table_mib;
    r.row_width = W;
    r.trace = trace.name;
    r.batch_size = B;
    r.variant = variant_name;
    r.id_us_per_tok = trial_id[med];
    r.dedup_us_per_tok = trial_dedup[med];
    r.fetch_us_per_tok = trial_fetch[med];
    r.total_us_per_tok = trial_total[med];
    r.speedup_vs_v0 = 1.0;
    r.unique_ratio = unique_ratio;
    r.eff_bw_gbs = (static_cast<double>(TOTAL_HEADS * W) / 1e9) / (r.total_us_per_tok * 1e-6);
    return r;
}

static void run_id_calc_microbench(const EngramTables& tbl) {
    std::printf("\n================================================================================\n");
    std::printf("Microbenchmark: Pure ID Calculation (48 IDs/token, 131,072 tokens, median of 7)\n");
    std::printf("================================================================================\n");
    constexpr int NTOK = 131072;
    auto trace = generate_trace("uniform_ctrl", 32, NTOK / 32, 128000, 777);
    std::vector<uint32_t> out_ids(32 * TOTAL_HEADS);

    auto measure = [&](auto&& fn) {
        std::array<double, 7> ns_per_tok{};
        volatile uint32_t sink = 0;
        for (int tr = 0; tr < 7; ++tr) {
            auto t0 = std::chrono::steady_clock::now();
            for (const auto& b : trace.batches) {
                fn(tbl, b, out_ids.data());
                sink = sink ^ out_ids[0];
            }
            auto t1 = std::chrono::steady_clock::now();
            ns_per_tok[tr] = std::chrono::duration<double, std::nano>(t1 - t0).count() / NTOK;
        }
        (void)sink;
        std::sort(ns_per_tok.begin(), ns_per_tok.end());
        return ns_per_tok[3];
    };

    double v0_ns = measure(compute_ids_v0_baseline);
    double v1_ns = measure(compute_ids_v1_fastmod);
    double v2_ns = measure(compute_all_ids_avx512);

    std::printf("  V0 Naive `%% P` (64-by-32 divq)   : %7.2f ns/tok (%6.2f ns/head) | 1.00x\n", v0_ns, v0_ns / 48.0);
    std::printf("  V1 Scalar Barrett Reciprocal     : %7.2f ns/tok (%6.2f ns/head) | %.2fx\n", v1_ns, v1_ns / 48.0, v0_ns / v1_ns);
    std::printf("  V2 AVX-512 8-Head Barrett        : %7.2f ns/tok (%6.2f ns/head) | %.2fx\n", v2_ns, v2_ns / 48.0, v0_ns / v2_ns);
}

int main() {
    double tsc_ghz = calibrate_tsc_ghz();
    std::printf("Calibrated TSC: %.3f GHz\n", tsc_ghz);

    std::vector<uint8_t> flusher(160 * 1024 * 1024, 1);
    std::vector<BenchResult> all_results;
    DedupScratch scratch;

    // 0. Pure ID-calc microbenchmark
    {
        EngramTables small_tbl;
        small_tbl.init(32ULL * 1024ULL * 1024ULL, 256, 42);
        run_id_calc_microbench(small_tbl);
    }

    // 1. Main Matrix: DRAM-cold (1024 MiB) & L3-warm (32 MiB) at W = 256 B
    struct RegimeCfg {
        const char* name;
        size_t mib;
        bool flush_l3;
    };
    std::vector<RegimeCfg> regimes = {
        {"DRAM-cold", 1024, true},
        {"L3-warm",   32,   false}
    };

    for (const auto& reg : regimes) {
        std::printf("\n================================================================================\n");
        std::printf("Regime: %s | Table Size: %zu MiB | Row Width: 256 B\n", reg.name, reg.mib);
        std::printf("================================================================================\n");

        EngramTables tbl;
        tbl.init(reg.mib * 1024ULL * 1024ULL, 256, 42);
        std::printf("Allocated %zu rows across 48 prime tables (P_0=%u .. P_47=%u, %.1f MiB)\n",
                    tbl.total_rows, tbl.primes[0], tbl.primes[47],
                    static_cast<double>(tbl.data.size_bytes) / (1024.0 * 1024.0));

        for (const char* trace_c : {"zipf_prose", "repeated_turn", "uniform_ctrl"}) {
            std::string trace_kind(trace_c);
            for (int B : {1, 8, 32}) {
                int steps = 16384 / B;
                auto trace = generate_trace(trace_kind, B, steps, 128000, 1337);

                std::vector<BenchResult> group;
                group.push_back(run_bench_variant(reg.name, reg.mib, tbl, trace, "V0_Baseline", tsc_ghz, flusher, reg.flush_l3,
                    [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                        run_v0_baseline(tbl, b, ids, emb, m);
                    }));
                group.push_back(run_bench_variant(reg.name, reg.mib, tbl, trace, "V1_FastMod", tsc_ghz, flusher, reg.flush_l3,
                    [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                        run_v1_fastmod(tbl, b, ids, emb, m);
                    }));
                group.push_back(run_bench_variant(reg.name, reg.mib, tbl, trace, "V2_SIMD_FastMod", tsc_ghz, flusher, reg.flush_l3,
                    [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                        run_v2_simd_fastmod(tbl, b, ids, emb, m);
                    }));
                group.push_back(run_bench_variant(reg.name, reg.mib, tbl, trace, "V3_Prefetch_Aligned", tsc_ghz, flusher, reg.flush_l3,
                    [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                        run_v3_prefetch_aligned(tbl, b, ids, emb, m);
                    }));
                group.push_back(run_bench_variant(reg.name, reg.mib, tbl, trace, "V4a_RowDedup", tsc_ghz, flusher, reg.flush_l3,
                    [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                        run_v4a_row_dedup(tbl, b, ids, emb, scratch, m, false);
                    }));
                group.push_back(run_bench_variant(reg.name, reg.mib, tbl, trace, "V4b_NgramDedup", tsc_ghz, flusher, reg.flush_l3,
                    [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                        run_v4b_ngram_dedup(tbl, b, ids, emb, scratch, m, false);
                    }));
                group.push_back(run_bench_variant(reg.name, reg.mib, tbl, trace, "V5_ZeroCopy_Dedup", tsc_ghz, flusher, reg.flush_l3,
                    [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                        run_v5_zerocopy_dedup(tbl, b, ids, emb, scratch, m);
                    }));

                double v0_us = group[0].total_us_per_tok;
                std::printf("\n--- Trace: %-14s | Batch: %2d | Steps: %5d ---\n", trace_kind.c_str(), B, steps);
                std::printf("%-20s %8s %8s %8s %9s %8s %8s %8s\n",
                            "Variant", "ID(us)", "Ded(us)", "Fet(us)", "Tot(us)", "Speedup", "Uniq%", "BW(GB/s)");
                for (auto& r : group) {
                    r.speedup_vs_v0 = v0_us / r.total_us_per_tok;
                    std::printf("%-20s %8.3f %8.3f %8.3f %9.3f %7.2fx %7.1f%% %8.2f\n",
                                r.variant.c_str(), r.id_us_per_tok, r.dedup_us_per_tok, r.fetch_us_per_tok,
                                r.total_us_per_tok, r.speedup_vs_v0, r.unique_ratio * 100.0, r.eff_bw_gbs);
                    all_results.push_back(r);
                }
            }
        }
    }

    // 2. Row-Width Sweep at DRAM-cold 512 MiB, B=32 (repeated_turn vs uniform_ctrl)
    std::printf("\n================================================================================\n");
    std::printf("Row-Width Sweep | DRAM-cold 512 MiB | Batch = 32 | repeated_turn vs uniform_ctrl\n");
    std::printf("================================================================================\n");
    for (size_t W : {64ul, 128ul, 256ul, 512ul}) {
        EngramTables tbl;
        tbl.init(512ULL * 1024ULL * 1024ULL, W, 99 + W);
        for (const char* trace_c : {"repeated_turn", "uniform_ctrl"}) {
            std::string trace_kind(trace_c);
            auto trace = generate_trace(trace_kind, 32, 512, 128000, 1337);
            auto r0 = run_bench_variant("WidthSweep-512M", 512, tbl, trace, "V0_Baseline", tsc_ghz, flusher, true,
                [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                    run_v0_baseline(tbl, b, ids, emb, m);
                });
            auto r3 = run_bench_variant("WidthSweep-512M", 512, tbl, trace, "V3_Prefetch_Aligned", tsc_ghz, flusher, true,
                [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                    run_v3_prefetch_aligned(tbl, b, ids, emb, m);
                });
            auto r4b = run_bench_variant("WidthSweep-512M", 512, tbl, trace, "V4b_NgramDedup", tsc_ghz, flusher, true,
                [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                    run_v4b_ngram_dedup(tbl, b, ids, emb, scratch, m, false);
                });
            auto r5 = run_bench_variant("WidthSweep-512M", 512, tbl, trace, "V5_ZeroCopy_Dedup", tsc_ghz, flusher, true,
                [&](const TokenWindowBatch& b, uint32_t* ids, uint8_t* emb, StepMetrics* m) {
                    run_v5_zerocopy_dedup(tbl, b, ids, emb, scratch, m);
                });
            r3.speedup_vs_v0  = r0.total_us_per_tok / r3.total_us_per_tok;
            r4b.speedup_vs_v0 = r0.total_us_per_tok / r4b.total_us_per_tok;
            r5.speedup_vs_v0  = r0.total_us_per_tok / r5.total_us_per_tok;
            std::printf("W=%3zuB | %-13s | V0: %6.3f us | V3: %6.3f us (%4.2fx) | V4b: %6.3f us (%4.2fx) | V5: %6.3f us (%4.2fx, uniq=%.1f%%)\n",
                        W, trace_kind.c_str(), r0.total_us_per_tok,
                        r3.total_us_per_tok, r3.speedup_vs_v0,
                        r4b.total_us_per_tok, r4b.speedup_vs_v0,
                        r5.total_us_per_tok, r5.speedup_vs_v0, r5.unique_ratio * 100.0);
            all_results.push_back(r0);
            all_results.push_back(r3);
            all_results.push_back(r4b);
            all_results.push_back(r5);
        }
    }

    std::ofstream csv("results.csv");
    csv << "regime,table_mib,row_width,trace,batch_size,variant,id_us,dedup_us,fetch_us,total_us,speedup,unique_pct,bw_gbs\n";
    for (const auto& r : all_results) {
        csv << r.regime << "," << r.table_mib << "," << r.row_width << "," << r.trace << ","
            << r.batch_size << "," << r.variant << ","
            << std::fixed << std::setprecision(4)
            << r.id_us_per_tok << "," << r.dedup_us_per_tok << "," << r.fetch_us_per_tok << ","
            << r.total_us_per_tok << "," << r.speedup_vs_v0 << ","
            << (r.unique_ratio * 100.0) << "," << r.eff_bw_gbs << "\n";
    }
    std::printf("\nSaved full results to results.csv\n");
    return 0;
}
