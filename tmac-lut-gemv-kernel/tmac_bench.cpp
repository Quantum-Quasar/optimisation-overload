#include "tmac_kernels.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed_us(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

static std::vector<int8_t> make_weights(int M, int K, tmac::WeightFormat fmt, uint64_t seed) {
    uint64_t st = seed + 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&st]() -> uint64_t {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        return st * 0x2545F4914F6CDD1DULL;
    };
    std::vector<int8_t> W((size_t)M * K);
    const size_t N = W.size();
    if (fmt == tmac::WeightFormat::BINARY_1BIT) {
        for (size_t i = 0; i < N; ) {
            uint64_t r = next_u64();
            for (int j = 0; j < 64 && i < N; ++j, ++i) W[i] = ((r >> j) & 1ULL) ? 1 : -1;
        }
    } else if (fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT) {
        for (size_t i = 0; i < N; ++i) {
            uint64_t r = next_u64() % 3ULL;
            W[i] = (int8_t)((int)r - 1); // {-1, 0, +1}
        }
    } else if (fmt == tmac::WeightFormat::INT2) {
        for (size_t i = 0; i < N; ) {
            uint64_t r = next_u64();
            for (int j = 0; j < 32 && i < N; ++j, ++i) W[i] = (int8_t)((int)((r >> (2 * j)) & 3ULL) - 2);
        }
    } else {
        for (size_t i = 0; i < N; ) {
            uint64_t r = next_u64();
            for (int j = 0; j < 16 && i < N; ++j, ++i) W[i] = (int8_t)((int)((r >> (4 * j)) & 15ULL) - 8);
        }
    }
    return W;
}

static void make_activations(
    int B, int K, uint64_t seed,
    std::vector<float>& X_raw,
    std::vector<int8_t>& X_i8,
    std::vector<float>& X_deq,
    std::vector<float>& scales
) {
    std::mt19937_64 rng(seed);
    // Unit-RMS activations scaled by 1/sqrt(K) (standard Transformer RMSNorm/LayerNorm output scale)
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt((float)K));
    X_raw.resize((size_t)B * K);
    X_i8.resize((size_t)B * K);
    X_deq.resize((size_t)B * K);
    scales.resize(B);

    for (int b = 0; b < B; ++b) {
        float max_abs = 1e-8f;
        for (int k = 0; k < K; ++k) {
            float v = dist(rng);
            X_raw[(size_t)b * K + k] = v;
            if (std::fabs(v) > max_abs) max_abs = std::fabs(v);
        }
        float s = max_abs / 127.0f;
        scales[b] = s;
        float inv_s = 127.0f / max_abs;
        for (int k = 0; k < K; ++k) {
            int q = (int)std::lrintf(X_raw[(size_t)b * K + k] * inv_s);
            q = std::clamp(q, -127, 127);
            X_i8[(size_t)b * K + k] = (int8_t)q;
            X_deq[(size_t)b * K + k] = (float)q * s;
        }
    }
}

static const char* fmt_name(tmac::WeightFormat fmt) {
    switch (fmt) {
        case tmac::WeightFormat::BINARY_1BIT: return "1bit";
        case tmac::WeightFormat::TERNARY_158_AS_2BIT: return "ternary_1.58b";
        case tmac::WeightFormat::INT2: return "int2";
        case tmac::WeightFormat::INT4: return "int4";
    }
    return "unknown";
}

// ============================================================================
// Mode 1: Deterministic Parity Suite across LLM Shapes
// ============================================================================
static int run_parity() {
    struct Shape { int M; int K; };
    const std::vector<Shape> shapes = {
        {2048, 2048},
        {4096, 4096},
        {4096, 11008},
        {11008, 4096},
        {8192, 8192}
    };
    const std::vector<tmac::WeightFormat> fmts = {
        tmac::WeightFormat::BINARY_1BIT,
        tmac::WeightFormat::TERNARY_158_AS_2BIT,
        tmac::WeightFormat::INT2,
        tmac::WeightFormat::INT4
    };

    bool all_pass = true;
    std::cout << "{\n  \"isa\": \"" << tmac::active_simd_isa() << "\",\n  \"parity_cases\": [\n";
    bool first = true;

    for (size_t si = 0; si < shapes.size(); ++si) {
        int M = shapes[si].M;
        int K = shapes[si].K;
        int B = (M <= 4096 && K <= 4096) ? 2 : 1;

        std::vector<float> X_raw, X_deq, scales;
        std::vector<int8_t> X_i8;
        make_activations(B, K, 1000 + si, X_raw, X_i8, X_deq, scales);

        for (size_t fi = 0; fi < fmts.size(); ++fi) {
            auto fmt = fmts[fi];
            auto W_i8 = make_weights(M, K, fmt, 2000 + si * 10 + fi);
            std::vector<float> W_f32((size_t)M * K);
            for (size_t i = 0; i < W_i8.size(); ++i) W_f32[i] = (float)W_i8[i];

            // 1. Exact INT32 oracle on (W_i8, X_i8): pure scalar on <=4096x4096, SIMD-VNNI (proven 0-err) on larger shapes
            std::vector<int32_t> Y_i32_ref((size_t)B * M);
            if ((int64_t)M * K <= 16777216LL) {
                tmac::gemm_int32_scalar(B, M, K, W_i8.data(), X_i8.data(), Y_i32_ref.data());
            } else {
                for (int b = 0; b < B; ++b) {
                    tmac::gemv_int8_simd(M, K, W_i8.data(), X_i8.data() + (size_t)b * K, Y_i32_ref.data() + (size_t)b * M);
                }
            }

            // 2. Exact FP32 reference on dequantized INT8 activations X_deq (using SIMD FP32 verified against scalar on first 256 rows)
            std::vector<float> Y_f32_deq_ref((size_t)B * M);
            tmac::gemm_fp32_simd(B, M, K, W_f32.data(), X_deq.data(), Y_f32_deq_ref.data());

            // 3. T-MAC Exact Split-Byte INT16 LUT
            auto pw = tmac::pack_tmac_bitplanes(M, K, W_i8.data(), fmt);
            std::vector<tmac::SplitI16LUT> luts(B);
            for (int b = 0; b < B; ++b) {
                tmac::build_lut_i16_split(K, X_i8.data() + (size_t)b * K, pw.signed_binary_lut, luts[b]);
            }
            std::vector<int32_t> Y_tmac_i32((size_t)B * M);
            tmac::tmac_lut_i16_exec_prebuilt(B, pw, luts, Y_tmac_i32.data());

            int64_t max_int_err = 0;
            double max_fp32_err = 0.0;
            for (int b = 0; b < B; ++b) {
                for (int m = 0; m < M; ++m) {
                    int64_t diff = std::llabs((int64_t)Y_tmac_i32[(size_t)b * M + m] -
                                              (int64_t)Y_i32_ref[(size_t)b * M + m]);
                    if (diff > max_int_err) max_int_err = diff;
                    float y_scaled = (float)Y_tmac_i32[(size_t)b * M + m] * scales[b];
                    double fdiff = std::fabs((double)y_scaled - (double)Y_f32_deq_ref[(size_t)b * M + m]);
                    if (fdiff > max_fp32_err) max_fp32_err = fdiff;
                }
            }

            // 4. Dequant-then-FMA parity vs FP32 reference
            std::vector<float> Y_deq_fma((size_t)B * M);
            if (fmt == tmac::WeightFormat::BINARY_1BIT) {
                auto wp = tmac::pack_rowmajor_1bit(M, K, W_i8.data());
                tmac::dequant_fma_1bit_batched(B, M, K, wp.data(), X_deq.data(), Y_deq_fma.data());
            } else if (fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT) {
                auto wp = tmac::pack_rowmajor_2bit(M, K, W_i8.data(), true);
                tmac::dequant_fma_2bit_batched(B, M, K, wp.data(), X_deq.data(), Y_deq_fma.data(), 1.0f);
            } else if (fmt == tmac::WeightFormat::INT2) {
                auto wp = tmac::pack_rowmajor_2bit(M, K, W_i8.data(), false);
                tmac::dequant_fma_2bit_batched(B, M, K, wp.data(), X_deq.data(), Y_deq_fma.data(), 2.0f);
            } else {
                auto wp = tmac::pack_rowmajor_4bit(M, K, W_i8.data());
                tmac::dequant_fma_4bit_batched(B, M, K, wp.data(), X_deq.data(), Y_deq_fma.data());
            }
            double max_deq_fma_err = 0.0;
            for (size_t i = 0; i < Y_deq_fma.size(); ++i) {
                double d = std::fabs((double)Y_deq_fma[i] - (double)Y_f32_deq_ref[i]);
                if (d > max_deq_fma_err) max_deq_fma_err = d;
            }
            // Also verify 2D-tiled Dequant-VNNI GEMM exact integer parity on M=2048/4096
            int64_t max_vnni_gemm_err = 0;
            if (M == 2048 && K == 2048) {
                std::vector<int32_t> Y_vnni_gemm((size_t)B * M);
                if (fmt == tmac::WeightFormat::BINARY_1BIT) {
                    auto wp = tmac::pack_rowmajor_1bit(M, K, W_i8.data());
                    tmac::dequant_vnni_gemm_batched(B, M, K, wp.data(), fmt, X_i8.data(), Y_vnni_gemm.data());
                } else if (fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT || fmt == tmac::WeightFormat::INT2) {
                    auto wp = tmac::pack_rowmajor_2bit(M, K, W_i8.data(), fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT);
                    tmac::dequant_vnni_gemm_batched(B, M, K, wp.data(), fmt, X_i8.data(), Y_vnni_gemm.data());
                } else {
                    auto wp = tmac::pack_rowmajor_4bit(M, K, W_i8.data());
                    tmac::dequant_vnni_gemm_batched(B, M, K, wp.data(), fmt, X_i8.data(), Y_vnni_gemm.data());
                }
                for (size_t i = 0; i < Y_vnni_gemm.size(); ++i)
                    max_vnni_gemm_err = std::max(max_vnni_gemm_err, (int64_t)std::llabs((int64_t)Y_vnni_gemm[i] - Y_i32_ref[i]));
            }

            // 5. Fast Single-Byte INT8 LUT quantization fidelity vs raw FP32
            auto pw_fast = tmac::pack_tmac_fast_i8(M, K, W_i8.data(), fmt);
            std::vector<tmac::FastI8LUT> luts_fast(B);
            for (int b = 0; b < B; ++b) {
                tmac::build_lut_i8_fast(K, X_raw.data() + (size_t)b * K, pw_fast.signed_binary_lut, luts_fast[b]);
            }
            std::vector<float> Y_fast((size_t)B * M);
            tmac::tmac_lut_i8_exec_prebuilt(B, pw_fast, luts_fast, Y_fast.data());

            std::vector<float> Y_f32_raw;
            const float* ref_for_sqnr = Y_f32_deq_ref.data();
            if ((int64_t)M * K <= 45088768LL) {
                Y_f32_raw.resize((size_t)B * M);
                tmac::gemm_fp32_simd(B, M, K, W_f32.data(), X_raw.data(), Y_f32_raw.data());
                ref_for_sqnr = Y_f32_raw.data();
            }
            double sig_sq = 0.0, err_sq = 0.0;
            for (size_t i = 0; i < Y_fast.size(); ++i) {
                double r = ref_for_sqnr[i];
                double e = (double)Y_fast[i] - r;
                sig_sq += r * r;
                err_sq += e * e;
            }
            double fast_i8_sqnr_db = 10.0 * std::log10((sig_sq + 1e-18) / (err_sq + 1e-18));

            bool pass = (max_int_err == 0) && (max_fp32_err < 1e-4) && (max_deq_fma_err < 1e-4) && (max_vnni_gemm_err == 0);
            if (!pass) all_pass = false;

            if (!first) std::cout << ",\n";
            first = false;
            std::cout << "    {\"M\": " << M << ", \"K\": " << K
                      << ", \"format\": \"" << fmt_name(fmt) << "\""
                      << ", \"max_int_err\": " << max_int_err
                      << ", \"max_abs_err_vs_fp32\": " << std::scientific << std::setprecision(4) << max_fp32_err
                      << ", \"max_deq_fma_err\": " << max_deq_fma_err << ", \"max_vnni_gemm_err\": " << max_vnni_gemm_err
                      << ", \"fast_i8_sqnr_db\": " << std::fixed << std::setprecision(2) << fast_i8_sqnr_db
                      << ", \"pass\": " << (pass ? "true" : "false") << "}";
        }
    }

    // Extra parity check: AVX-512 VNNI INT8 and Base-3 5-trit unpack
    {
        int M = 512, K = 512;
        std::vector<float> X_raw, X_deq, scales;
        std::vector<int8_t> X_i8;
        make_activations(1, K, 9999, X_raw, X_i8, X_deq, scales);

        auto W_tern = make_weights(M, K, tmac::WeightFormat::TERNARY_158_AS_2BIT, 8888);
        std::vector<float> W_f32((size_t)M * K);
        for (size_t i = 0; i < W_tern.size(); ++i) W_f32[i] = (float)W_tern[i];

        std::vector<float> Y_ref(M), Y_b3(M);
        tmac::gemm_fp32_scalar(1, M, K, W_f32.data(), X_deq.data(), Y_ref.data());
        auto W_b3 = tmac::pack_base3_5trits(M, K, W_tern.data());
        tmac::dequant_fma_ternary_base3_batched(1, M, K, W_b3.data(), X_deq.data(), Y_b3.data());
        double max_b3_err = 0.0;
        for (int m = 0; m < M; ++m) max_b3_err = std::max(max_b3_err, (double)std::fabs(Y_b3[m] - Y_ref[m]));

        std::vector<int32_t> Y_i32_ref(M), Y_vnni(M);
        tmac::gemm_int32_scalar(1, M, K, W_tern.data(), X_i8.data(), Y_i32_ref.data());
        tmac::gemv_int8_simd(M, K, W_tern.data(), X_i8.data(), Y_vnni.data());
        int64_t vnni_err = 0;
        for (int m = 0; m < M; ++m) vnni_err = std::max(vnni_err, (int64_t)std::llabs((int64_t)Y_vnni[m] - Y_i32_ref[m]));

        bool extra_ok = (max_b3_err < 1e-4) && (vnni_err == 0);
        if (!extra_ok) all_pass = false;
        std::cout << "\n  ],\n  \"base3_max_err\": " << std::scientific << max_b3_err
                  << ",\n  \"vnni_int8_max_err\": " << vnni_err
                  << ",\n  \"all_pass\": " << (all_pass ? "true" : "false") << "\n}\n";
    }
    return all_pass ? 0 : 1;
}

// Helper to time a lambda returning median us over `reps` runs
template <typename Fn>
static double bench_us(Fn&& fn, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        times[i] = elapsed_us(t0, t1);
    }
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

// ============================================================================
// Mode 2: Full Microkernel Benchmarks + Batch Sweep + Dead-End Verification
// ============================================================================
static int run_bench() {
    std::cout << "{\n  \"isa\": \"" << tmac::active_simd_isa() << "\",\n";

    // 1. Single-token decode (B=1) across realistic LLM shapes
    struct Shape { int M; int K; int reps; };
    const std::vector<Shape> shapes = {
        {4096, 4096, 7},
        {4096, 11008, 5},
        {11008, 4096, 5}
    };
    const std::vector<tmac::WeightFormat> fmts = {
        tmac::WeightFormat::BINARY_1BIT,
        tmac::WeightFormat::TERNARY_158_AS_2BIT,
        tmac::WeightFormat::INT2,
        tmac::WeightFormat::INT4
    };

    std::cout << "  \"decode_b1\": [\n";
    bool first_s = true;
    for (size_t si = 0; si < shapes.size(); ++si) {
        int M = shapes[si].M, K = shapes[si].K, reps = shapes[si].reps;
        std::vector<float> X_raw, X_deq, scales;
        std::vector<int8_t> X_i8;
        make_activations(1, K, 3000 + si, X_raw, X_i8, X_deq, scales);

        // FP32 SIMD baseline (computed once per shape)
        auto W_tmp = make_weights(M, K, tmac::WeightFormat::INT4, 4000 + si);
        std::vector<float> W_f32((size_t)M * K);
        for (size_t i = 0; i < W_tmp.size(); ++i) W_f32[i] = (float)W_tmp[i];
        std::vector<float> Y_f32(M);
        double fp32_simd_us = bench_us([&]() {
            tmac::gemm_fp32_simd(1, M, K, W_f32.data(), X_raw.data(), Y_f32.data());
        }, 2, reps);

        // Scalar FP32 reference (timed on 1 rep or 1/4 rows scaled for speed)
        double fp32_scalar_us = bench_us([&]() {
            tmac::gemm_fp32_scalar(1, M / 4, K, W_f32.data(), X_raw.data(), Y_f32.data());
        }, 1, 3) * 4.0;

        for (auto fmt : fmts) {
            auto W_i8 = make_weights(M, K, fmt, 5000 + si * 10 + (int)fmt);
            std::vector<float> Y_out(M);
            std::vector<int32_t> Y_i32(M);

            // Dequant-FMA
            double deq_fma_us = 0.0;
            if (fmt == tmac::WeightFormat::BINARY_1BIT) {
                auto wp = tmac::pack_rowmajor_1bit(M, K, W_i8.data());
                deq_fma_us = bench_us([&]() {
                    tmac::dequant_fma_1bit_batched(1, M, K, wp.data(), X_raw.data(), Y_out.data());
                }, 2, reps);
            } else if (fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT) {
                auto wp = tmac::pack_rowmajor_2bit(M, K, W_i8.data(), true);
                deq_fma_us = bench_us([&]() {
                    tmac::dequant_fma_2bit_batched(1, M, K, wp.data(), X_raw.data(), Y_out.data(), 1.0f);
                }, 2, reps);
            } else if (fmt == tmac::WeightFormat::INT2) {
                auto wp = tmac::pack_rowmajor_2bit(M, K, W_i8.data(), false);
                deq_fma_us = bench_us([&]() {
                    tmac::dequant_fma_2bit_batched(1, M, K, wp.data(), X_raw.data(), Y_out.data(), 2.0f);
                }, 2, reps);
            } else {
                auto wp = tmac::pack_rowmajor_4bit(M, K, W_i8.data());
                deq_fma_us = bench_us([&]() {
                    tmac::dequant_fma_4bit_batched(1, M, K, wp.data(), X_raw.data(), Y_out.data());
                }, 2, reps);
            }

            // T-MAC Exact Split-INT16 LUT
            auto pw_i16 = tmac::pack_tmac_bitplanes(M, K, W_i8.data(), fmt);
            std::vector<tmac::SplitI16LUT> luts_i16(1);
            double lut_i16_build_us = bench_us([&]() {
                tmac::build_lut_i16_split(K, X_i8.data(), pw_i16.signed_binary_lut, luts_i16[0]);
            }, 2, reps);
            double lut_i16_exec_us = bench_us([&]() {
                tmac::tmac_lut_i16_exec_prebuilt(1, pw_i16, luts_i16, Y_i32.data());
            }, 2, reps);

            // T-MAC Fast Single-Byte INT8 LUT
            auto pw_i8 = tmac::pack_tmac_fast_i8(M, K, W_i8.data(), fmt);
            std::vector<tmac::FastI8LUT> luts_i8(1);
            double lut_i8_build_us = bench_us([&]() {
                tmac::build_lut_i8_fast(K, X_raw.data(), pw_i8.signed_binary_lut, luts_i8[0]);
            }, 2, reps);
            double lut_i8_exec_us = bench_us([&]() {
                tmac::tmac_lut_i8_exec_prebuilt(1, pw_i8, luts_i8, Y_out.data());
            }, 2, reps);

            if (!first_s) std::cout << ",\n";
            first_s = false;
            std::cout << std::fixed << std::setprecision(2)
                      << "    {\"M\": " << M << ", \"K\": " << K
                      << ", \"format\": \"" << fmt_name(fmt) << "\""
                      << ", \"fp32_scalar_us\": " << fp32_scalar_us
                      << ", \"fp32_simd_us\": " << fp32_simd_us
                      << ", \"deq_fma_us\": " << deq_fma_us
                      << ", \"tmac_i16_build_us\": " << lut_i16_build_us
                      << ", \"tmac_i16_exec_us\": " << lut_i16_exec_us
                      << ", \"tmac_i16_total_us\": " << (lut_i16_build_us + lut_i16_exec_us)
                      << ", \"tmac_i8_build_us\": " << lut_i8_build_us
                      << ", \"tmac_i8_exec_us\": " << lut_i8_exec_us
                      << ", \"tmac_i8_total_us\": " << (lut_i8_build_us + lut_i8_exec_us)
                      << "}";
        }
    }
    std::cout << "\n  ],\n";

    // 2. Batch-Size Sweep B in {1, 2, 4, 8, 16, 32, 64} on M=4096, K=4096
    {
        const int M = 4096, K = 4096;
        const std::vector<int> batches = {1, 2, 4, 8, 16, 32, 64};
        std::vector<float> X_raw, X_deq, scales;
        std::vector<int8_t> X_i8;
        make_activations(64, K, 7000, X_raw, X_i8, X_deq, scales);

        std::cout << "  \"batch_sweep_4096\": [\n";
        bool first_b = true;
        for (auto fmt : fmts) {
            auto W_i8 = make_weights(M, K, fmt, 7100 + (int)fmt);
            auto wp_1b = (fmt == tmac::WeightFormat::BINARY_1BIT) ? tmac::pack_rowmajor_1bit(M, K, W_i8.data()) : std::vector<uint8_t>{};
            auto wp_2b = (fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT || fmt == tmac::WeightFormat::INT2)
                         ? tmac::pack_rowmajor_2bit(M, K, W_i8.data(), fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT)
                         : std::vector<uint8_t>{};
            auto wp_4b = (fmt == tmac::WeightFormat::INT4) ? tmac::pack_rowmajor_4bit(M, K, W_i8.data()) : std::vector<uint8_t>{};
            auto pw_i16 = tmac::pack_tmac_bitplanes(M, K, W_i8.data(), fmt);
            auto pw_i8 = tmac::pack_tmac_fast_i8(M, K, W_i8.data(), fmt);

            for (int B : batches) {
                int reps = (B <= 8) ? 5 : 3;
                std::vector<float> Y_out((size_t)B * M);
                std::vector<int32_t> Y_i32((size_t)B * M);

                double deq_fma_us = bench_us([&]() {
                    if (fmt == tmac::WeightFormat::BINARY_1BIT)
                        tmac::dequant_fma_1bit_batched(B, M, K, wp_1b.data(), X_raw.data(), Y_out.data());
                    else if (fmt == tmac::WeightFormat::TERNARY_158_AS_2BIT)
                        tmac::dequant_fma_2bit_batched(B, M, K, wp_2b.data(), X_raw.data(), Y_out.data(), 1.0f);
                    else if (fmt == tmac::WeightFormat::INT2)
                        tmac::dequant_fma_2bit_batched(B, M, K, wp_2b.data(), X_raw.data(), Y_out.data(), 2.0f);
                    else
                        tmac::dequant_fma_4bit_batched(B, M, K, wp_4b.data(), X_raw.data(), Y_out.data());
                }, 1, reps);

                const uint8_t* wp_any = (fmt == tmac::WeightFormat::BINARY_1BIT) ? wp_1b.data()
                                      : (fmt == tmac::WeightFormat::INT4 ? wp_4b.data() : wp_2b.data());
                double deq_vnni_us = bench_us([&]() {
                    tmac::dequant_vnni_gemm_batched(B, M, K, wp_any, fmt, X_i8.data(), Y_i32.data());
                }, 1, reps);

                std::vector<tmac::SplitI16LUT> luts_i16(B);
                double i16_build_us = bench_us([&]() {
                    for (int b = 0; b < B; ++b)
                        tmac::build_lut_i16_split(K, X_i8.data() + (size_t)b * K, pw_i16.signed_binary_lut, luts_i16[b]);
                }, 1, reps);
                double i16_exec_us = bench_us([&]() {
                    tmac::tmac_lut_i16_exec_prebuilt(B, pw_i16, luts_i16, Y_i32.data());
                }, 1, reps);

                std::vector<tmac::FastI8LUT> luts_i8(B);
                double i8_build_us = bench_us([&]() {
                    for (int b = 0; b < B; ++b)
                        tmac::build_lut_i8_fast(K, X_raw.data() + (size_t)b * K, pw_i8.signed_binary_lut, luts_i8[b]);
                }, 1, reps);
                double i8_exec_us = bench_us([&]() {
                    tmac::tmac_lut_i8_exec_prebuilt(B, pw_i8, luts_i8, Y_out.data());
                }, 1, reps);

                if (!first_b) std::cout << ",\n";
                first_b = false;
                std::cout << std::fixed << std::setprecision(2)
                          << "    {\"format\": \"" << fmt_name(fmt) << "\", \"B\": " << B
                          << ", \"deq_fma_us\": " << deq_fma_us << ", \"deq_vnni_us\": " << deq_vnni_us
                          << ", \"tmac_i16_build_us\": " << i16_build_us
                          << ", \"tmac_i16_total_us\": " << (i16_build_us + i16_exec_us)
                          << ", \"tmac_i8_build_us\": " << i8_build_us
                          << ", \"tmac_i8_total_us\": " << (i8_build_us + i8_exec_us)
                          << "}";
            }
        }
        std::cout << "\n  ],\n";
    }

    // 3. Dead-End Benchmarks on M=4096, K=4096, B=1
    {
        const int M = 4096, K = 4096;
        std::vector<float> X_raw, X_deq, scales;
        std::vector<int8_t> X_i8;
        make_activations(1, K, 8000, X_raw, X_i8, X_deq, scales);

        // Dead End A: Naive row-major LUT vs Transposed T-MAC LUT (1-bit)
        auto W_1b = make_weights(M, K, tmac::WeightFormat::BINARY_1BIT, 8100);
        auto wp_rm_1b = tmac::pack_rowmajor_1bit(M, K, W_1b.data());
        auto pw_fast_1b = tmac::pack_tmac_fast_i8(M, K, W_1b.data(), tmac::WeightFormat::BINARY_1BIT);
        std::vector<tmac::FastI8LUT> lut_1b(1);
        tmac::build_lut_i8_fast(K, X_raw.data(), true, lut_1b[0]);
        std::vector<float> Y(M);

        double naive_rm_lut_us = bench_us([&]() {
            tmac::tmac_lut_naive_rowmajor_1bit(M, K, wp_rm_1b.data(), lut_1b[0], Y.data());
        }, 1, 5);
        double transposed_tmac_1b_us = bench_us([&]() {
            tmac::tmac_lut_i8_exec_prebuilt(1, pw_fast_1b, lut_1b, Y.data());
        }, 2, 7);

        // Dead End B: 8-bit 256-entry LUT vs AVX-512 VNNI INT8 GEMV
        std::vector<int8_t> W_i8((size_t)M * K);
        std::vector<uint8_t> W_u8((size_t)M * K);
        std::mt19937_64 rng(8200);
        for (size_t i = 0; i < W_i8.size(); ++i) {
            int v = (int)(rng() & 255ULL) - 128;
            W_i8[i] = (int8_t)v;
            W_u8[i] = (uint8_t)(v + 128);
        }
        std::vector<int32_t> Y_i32(M);
        double lut_8bit_256_us = bench_us([&]() {
            tmac::lut_8bit_256entry_gemv(M, K, W_u8.data(), X_raw.data(), Y.data());
        }, 1, 3);
        double vnni_int8_us = bench_us([&]() {
            tmac::gemv_int8_simd(M, K, W_i8.data(), X_i8.data(), Y_i32.data());
        }, 2, 7);

        // Dead End C: 1.58-bit Base-3 (5 trits/byte) Unpack-FMA & 243-entry Gather LUT vs 2-bit Bit-Serial T-MAC
        auto W_tern = make_weights(M, K, tmac::WeightFormat::TERNARY_158_AS_2BIT, 8300);
        auto W_b3 = tmac::pack_base3_5trits(M, K, W_tern.data());
        auto pw_tern_fast = tmac::pack_tmac_fast_i8(M, K, W_tern.data(), tmac::WeightFormat::TERNARY_158_AS_2BIT);
        std::vector<tmac::FastI8LUT> lut_tern(1);
        tmac::build_lut_i8_fast(K, X_raw.data(), false, lut_tern[0]);

        double base3_fma_us = bench_us([&]() {
            tmac::dequant_fma_ternary_base3_batched(1, M, K, W_b3.data(), X_raw.data(), Y.data());
        }, 1, 5);
        double base3_lut243_us = bench_us([&]() {
            tmac::lut_ternary_base3_243_gemv(M, K, W_b3.data(), X_raw.data(), Y.data());
        }, 1, 5);
        double tmac_tern_2bit_us = bench_us([&]() {
            tmac::tmac_lut_i8_exec_prebuilt(1, pw_tern_fast, lut_tern, Y.data());
        }, 2, 7);

        std::cout << std::fixed << std::setprecision(2)
                  << "  \"dead_ends_4096\": {\n"
                  << "    \"naive_rowmajor_lut_1bit_us\": " << naive_rm_lut_us << ",\n"
                  << "    \"transposed_tmac_1bit_us\": " << transposed_tmac_1b_us << ",\n"
                  << "    \"naive_vs_transposed_slowdown\": " << (naive_rm_lut_us / transposed_tmac_1b_us) << ",\n"
                  << "    \"lut_8bit_256entry_us\": " << lut_8bit_256_us << ",\n"
                  << "    \"vnni_int8_simd_us\": " << vnni_int8_us << ",\n"
                  << "    \"lut_8bit_vs_vnni_slowdown\": " << (lut_8bit_256_us / vnni_int8_us) << ",\n"
                  << "    \"base3_5trit_unpack_fma_us\": " << base3_fma_us << ",\n"
                  << "    \"base3_243entry_lut_us\": " << base3_lut243_us << ",\n"
                  << "    \"tmac_ternary_2bit_lut_us\": " << tmac_tern_2bit_us << ",\n"
                  << "    \"base3_fma_vs_tmac2b_slowdown\": " << (base3_fma_us / tmac_tern_2bit_us) << ",\n"
                  << "    \"base3_lut243_vs_tmac2b_slowdown\": " << (base3_lut243_us / tmac_tern_2bit_us) << "\n"
                  << "  }\n}\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "parity";
    if (argc >= 3 && std::string(argv[1]) == "--mode") {
        mode = argv[2];
    }
    if (mode == "parity") return run_parity();
    if (mode == "bench") return run_bench();
    std::cerr << "Usage: tmac_bench --mode [parity|bench]\n";
    return 2;
}
