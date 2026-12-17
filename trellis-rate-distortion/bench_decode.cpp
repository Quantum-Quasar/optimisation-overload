// bench_decode.cpp
// Standalone microbenchmark + isolated decode kernel for instruction-count inspection.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

// Isolated non-inlined kernels for exact assembly inspection (objdump -d)
__attribute__((noinline))
float kernel_decode_3inst_single(uint32_t edge, float scale) {
    uint32_t h = edge * 0x9E3779B1u + 0x85EBCA6Bu;
    int32_t s = static_cast<int8_t>(h)
              + static_cast<int8_t>(h >> 8)
              + static_cast<int8_t>(h >> 16)
              + static_cast<int8_t>(h >> 24) + 2;
    return static_cast<float>(s) * scale;
}

__attribute__((noinline))
float kernel_decode_cubic_single(uint32_t edge, float scale) {
    uint32_t h = edge * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0x27D4EB2Du;
    int32_t s = static_cast<int8_t>(h)
              + static_cast<int8_t>(h >> 8)
              + static_cast<int8_t>(h >> 16)
              + static_cast<int8_t>(h >> 24) + 2;
    float z = static_cast<float>(s) * (1.0f / 147.80054127f);
    return z * (0.9285f + 0.0245f * z * z) * scale;
}

// Throughput benchmark on packed 2-bit stream (sliding (L+K)-bit window, parallel random-access)
__attribute__((noinline))
void decode_stream_3inst_k2(const uint64_t* packed, float* out, int n_weights, uint32_t edge_mask, float scale) {
    for (int t = 0; t < n_weights; ++t) {
        int bit_pos = t * 2;
        int word_idx = bit_pos >> 6;
        int bit_off = bit_pos & 63;
        uint64_t w0 = packed[word_idx];
        uint64_t w1 = packed[word_idx + 1];
        uint32_t window = (bit_off <= 48)
            ? static_cast<uint32_t>((w0 >> bit_off) & edge_mask)
            : static_cast<uint32_t>(((w0 >> bit_off) | (w1 << (64 - bit_off))) & edge_mask);
        uint32_t h = window * 0x9E3779B1u + 0x85EBCA6Bu;
        int32_t s = static_cast<int8_t>(h)
                  + static_cast<int8_t>(h >> 8)
                  + static_cast<int8_t>(h >> 16)
                  + static_cast<int8_t>(h >> 24) + 2;
        out[t] = static_cast<float>(s) * scale;
    }
}

__attribute__((noinline))
void decode_stream_cubic_k2(const uint64_t* packed, float* out, int n_weights, uint32_t edge_mask, float scale) {
    for (int t = 0; t < n_weights; ++t) {
        int bit_pos = t * 2;
        int word_idx = bit_pos >> 6;
        int bit_off = bit_pos & 63;
        uint64_t w0 = packed[word_idx];
        uint64_t w1 = packed[word_idx + 1];
        uint32_t window = (bit_off <= 48)
            ? static_cast<uint32_t>((w0 >> bit_off) & edge_mask)
            : static_cast<uint32_t>(((w0 >> bit_off) | (w1 << (64 - bit_off))) & edge_mask);
        uint32_t h = window * 0x9E3779B1u + 0x85EBCA6Bu;
        h ^= (h >> 16);
        h *= 0x27D4EB2Du;
        int32_t s = static_cast<int8_t>(h)
                  + static_cast<int8_t>(h >> 8)
                  + static_cast<int8_t>(h >> 16)
                  + static_cast<int8_t>(h >> 24) + 2;
        float z = static_cast<float>(s) * (1.0f / 147.80054127f);
        out[t] = z * (0.9285f + 0.0245f * z * z) * scale;
    }
}

int main() {
    const int N = 1 << 20;  // 1M weights
    const int ITERS = 50;
    std::vector<uint64_t> packed((N * 2) / 64 + 4, 0xA5A55A5AF0F00F0Full);
    std::vector<float> out(N, 0.0f);
    const uint32_t mask = (1u << 10) - 1u;  // L=8, K=2
    const float scale = 1.0f / 147.80054127f;

    // Warmup
    decode_stream_3inst_k2(packed.data(), out.data(), N, mask, scale);
    decode_stream_cubic_k2(packed.data(), out.data(), N, mask, scale);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        decode_stream_3inst_k2(packed.data(), out.data(), N, mask, scale);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms_3inst = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        decode_stream_cubic_k2(packed.data(), out.data(), N, mask, scale);
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double ms_cubic = std::chrono::duration<double, std::milli>(t3 - t2).count() / ITERS;

    std::printf("3INST_MS_PER_1M=%.4f\n", ms_3inst);
    std::printf("3INST_GWEIGHTS_PER_S=%.4f\n", (N / 1e9) / (ms_3inst / 1e3));
    std::printf("CUBIC_MS_PER_1M=%.4f\n", ms_cubic);
    std::printf("CUBIC_GWEIGHTS_PER_S=%.4f\n", (N / 1e9) / (ms_cubic / 1e3));
    std::printf("CHECKSUM=%.4f\n", out[0] + out[N - 1]);
    return 0;
}
