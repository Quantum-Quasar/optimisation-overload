// tcq_core.cpp
// High-performance C++17 core for:
// 1. Lookup-free bitshift Trellis-Coded Quantization (QTIP-style 3INST, CUBIC, and LUT_GAUSS)
// 2. Exact Viterbi encoder (unweighted MSE and Hessian-diagonal-weighted CurveTQ-style)
// 3. Exact Conway-Sloane E8 lattice nearest-point quantizer (QuIP#-style)
// 4. Fast Walsh-Hadamard Transform (FWHT)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// Standard normal inverse CDF (Acklam's rational approximation, accurate to ~1.15e-9)
inline double norm_ppf(double p) {
    static constexpr double a1 = -3.969683028665376e+01;
    static constexpr double a2 =  2.209460984245205e+02;
    static constexpr double a3 = -2.759285104469687e+02;
    static constexpr double a4 =  1.383577518672690e+02;
    static constexpr double a5 = -3.066479806614716e+01;
    static constexpr double a6 =  2.506628277459239e+00;

    static constexpr double b1 = -5.447609879822406e+01;
    static constexpr double b2 =  1.615858368580409e+02;
    static constexpr double b3 = -1.556989798598866e+02;
    static constexpr double b4 =  6.680131188771972e+01;
    static constexpr double b5 = -1.328068155288572e+01;

    static constexpr double c1 = -7.784894002430293e-03;
    static constexpr double c2 = -3.223964580411365e-01;
    static constexpr double c3 = -2.400758277161838e+00;
    static constexpr double c4 = -2.549732539343734e+00;
    static constexpr double c5 =  4.374664141464968e+00;
    static constexpr double c6 =  2.938163982698783e+00;

    static constexpr double d1 =  7.784695709041462e-03;
    static constexpr double d2 =  3.224671290700398e-01;
    static constexpr double d3 =  2.445134137142996e+00;
    static constexpr double d4 =  3.754408661907416e+00;

    constexpr double p_low  = 0.02425;
    constexpr double p_high = 1.0 - p_low;

    if (p < p_low) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    } else if (p <= p_high) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
}

// -----------------------------------------------------------------------------
// Lookup-Free Computed Trellis Decoders (mode: 0 = 3INST, 1 = CUBIC, 2 = LUT_GAUSS)
// -----------------------------------------------------------------------------

// Mode 0: QTIP-style 3INST (Irwin-Hall n=4 via 4 signed byte sum, ~3-4 GPU instructions)
// GPU PTX/SASS equivalent:
//   IMAD  h, edge, 0x9E3779B1, 0x85EBCA6B
//   DP4A  s, h, 0x01010101, 2
//   I2F   f, s
//   FMUL  w, f, scale_inv_std
__attribute__((always_inline))
inline float decode_edge_3inst(uint32_t edge, uint32_t seed) {
    // 1 IMAD + 1 shift-xor bit-mixer so adjacent trellis edges (varying low K bits)
    // decorrelate across all 4 signed bytes before DP4A (4-5 GPU SASS instructions total).
    uint32_t h = (edge ^ seed) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0x27D4EB2Du;
    // Sum of 4 signed bytes (exact equivalent of GPU __dp4a(h, 0x01010101, 2))
    int32_t b0 = static_cast<int8_t>(h & 0xFFu);
    int32_t b1 = static_cast<int8_t>((h >> 8) & 0xFFu);
    int32_t b2 = static_cast<int8_t>((h >> 16) & 0xFFu);
    int32_t b3 = static_cast<int8_t>((h >> 24) & 0xFFu);
    int32_t s = b0 + b1 + b2 + b3 + 2;
    return static_cast<float>(s) * (1.0f / 147.80054127f);
}

// Mode 1: Lookup-Free Cubic-Shaped Gaussian (5-6 GPU instructions)
// Adds 1 FMUL + 1 FMA to match N(0,1) kurtosis = 3.0 and tail quantiles
__attribute__((always_inline))
inline float decode_edge_cubic(uint32_t edge, uint32_t seed) {
    uint32_t h = (edge ^ seed) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0x27D4EB2Du;
    int32_t b0 = static_cast<int8_t>(h & 0xFFu);
    int32_t b1 = static_cast<int8_t>((h >> 8) & 0xFFu);
    int32_t b2 = static_cast<int8_t>((h >> 16) & 0xFFu);
    int32_t b3 = static_cast<int8_t>((h >> 24) & 0xFFu);
    float z = static_cast<float>(b0 + b1 + b2 + b3 + 2) * (1.0f / 147.80054127f);
    // Cubic shaping: y = z * (a + b * z^2), tuned for E[y^2]=1, E[y^4]~=3.0
    return z * (0.9285f + 0.0245f * z * z);
}

// Mode 2: Ideal Gaussian Hash (exact Phi^-1 of uniform hash; LUT reference bound)
inline float decode_edge_gauss_lut(uint32_t edge, uint32_t seed) {
    uint32_t h = (edge ^ seed) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    h *= 0xC2B2AE35u;
    h ^= (h >> 16);
    // Map uint32 to (0, 1) strictly inside open interval
    double u = (static_cast<double>(h) + 0.5) / 4294967296.0;
    return static_cast<float>(norm_ppf(u));
}

inline void build_edge_table(int L, int K, int mode, uint32_t seed, float scale,
                             std::vector<float>& table) {
    const uint32_t num_edges = 1u << (L + K);
    table.resize(num_edges);
    for (uint32_t e = 0; e < num_edges; ++e) {
        float v = 0.0f;
        if (mode == 0) {
            v = decode_edge_3inst(e, seed);
        } else if (mode == 1) {
            v = decode_edge_cubic(e, seed);
        } else {
            v = decode_edge_gauss_lut(e, seed);
        }
        table[e] = v * scale;
    }
}

}  // namespace

extern "C" {

// Expose codebook values for inspection / testing
void tcq_get_edge_codebook(int L, int K, int mode, uint32_t seed, float scale, float* out) {
    std::vector<float> table;
    build_edge_table(L, K, mode, seed, scale, table);
    std::memcpy(out, table.data(), table.size() * sizeof(float));
}

// Exact Viterbi encoder for a 1D sequence of length T (or batch of B sequences of length T)
// weights_in:   [B * T] target weights
// hess_diag:    [B * T] non-negative per-weight curvature weights (pass nullptr for unweighted MSE)
// init_states:  [B] output optimal initial state s_0 in [0, 2^L - 1]
// symbols_out:  [B * T] output K-bit symbols u_t in [0, 2^K - 1]
// recon_out:    [B * T] output reconstructed weights
void tcq_viterbi_encode_batch(
    const float* weights_in,
    const float* hess_diag,
    int B,
    int T,
    int L,
    int K,
    int mode,
    uint32_t seed,
    float scale,
    uint16_t* init_states,
    uint8_t* symbols_out,
    float* recon_out
) {
    const uint32_t num_states = 1u << L;
    const uint32_t num_sym = 1u << K;
    const uint32_t state_mask = num_states - 1u;

    std::vector<float> edge_val;
    build_edge_table(L, K, mode, seed, scale, edge_val);

    // Precompute incoming transitions for each next_state s_next to make inner loop cache-friendly
    // Given s_prev and u: edge = (s_prev << K) | u, s_next = edge & state_mask.
    // Forward DP: iterate s_prev and u -> push to next_cost[s_next]
    std::vector<double> cur_cost(num_states);
    std::vector<double> nxt_cost(num_states);
    std::vector<uint16_t> back_prev(static_cast<size_t>(T) * num_states);
    std::vector<uint8_t>  back_sym(static_cast<size_t>(T) * num_states);

    constexpr double INF = std::numeric_limits<double>::infinity();

    for (int b = 0; b < B; ++b) {
        const float* w = weights_in + static_cast<size_t>(b) * T;
        const float* h = hess_diag ? (hess_diag + static_cast<size_t>(b) * T) : nullptr;
        uint8_t* sym_b = symbols_out + static_cast<size_t>(b) * T;
        float* rec_b = recon_out + static_cast<size_t>(b) * T;

        // Free initial state: all s_0 start at cost 0
        std::fill(cur_cost.begin(), cur_cost.end(), 0.0);

        for (int t = 0; t < T; ++t) {
            const double wt = static_cast<double>(w[t]);
            const double ht = h ? static_cast<double>(h[t]) : 1.0;
            std::fill(nxt_cost.begin(), nxt_cost.end(), INF);

            uint16_t* bp_t = back_prev.data() + static_cast<size_t>(t) * num_states;
            uint8_t*  bs_t = back_sym.data() + static_cast<size_t>(t) * num_states;

            for (uint32_t s = 0; s < num_states; ++s) {
                const double base_c = cur_cost[s];
                const uint32_t edge_base = s << K;
                for (uint32_t u = 0; u < num_sym; ++u) {
                    const uint32_t e = edge_base | u;
                    const double diff = wt - static_cast<double>(edge_val[e]);
                    const double cand = base_c + ht * diff * diff;
                    const uint32_t sn = e & state_mask;
                    if (cand < nxt_cost[sn]) {
                        nxt_cost[sn] = cand;
                        bp_t[sn] = static_cast<uint16_t>(s);
                        bs_t[sn] = static_cast<uint8_t>(u);
                    }
                }
            }
            std::swap(cur_cost, nxt_cost);
        }

        // Find best final state
        uint32_t best_s = 0;
        double best_c = cur_cost[0];
        for (uint32_t s = 1; s < num_states; ++s) {
            if (cur_cost[s] < best_c) {
                best_c = cur_cost[s];
                best_s = s;
            }
        }

        // Backtrack
        uint32_t s = best_s;
        for (int t = T - 1; t >= 0; --t) {
            const size_t idx = static_cast<size_t>(t) * num_states + s;
            const uint32_t sp = back_prev[idx];
            const uint8_t  u  = back_sym[idx];
            sym_b[t] = u;
            const uint32_t e = (sp << K) | static_cast<uint32_t>(u);
            rec_b[t] = edge_val[e];
            s = sp;
        }
        init_states[b] = static_cast<uint16_t>(s);
    }
}

// Lookup-free streaming bitshift decoder (verifies exact decode without any LUT)
void tcq_decode_lookup_free(
    const uint16_t* init_states,
    const uint8_t* symbols_in,
    int B,
    int T,
    int L,
    int K,
    int mode,
    uint32_t seed,
    float scale,
    float* recon_out
) {
    const uint32_t state_mask = (1u << L) - 1u;
    for (int b = 0; b < B; ++b) {
        uint32_t s = init_states[b];
        const uint8_t* sym_b = symbols_in + static_cast<size_t>(b) * T;
        float* rec_b = recon_out + static_cast<size_t>(b) * T;
        if (mode == 0) {
            for (int t = 0; t < T; ++t) {
                uint32_t e = (s << K) | static_cast<uint32_t>(sym_b[t]);
                rec_b[t] = decode_edge_3inst(e, seed) * scale;
                s = e & state_mask;
            }
        } else if (mode == 1) {
            for (int t = 0; t < T; ++t) {
                uint32_t e = (s << K) | static_cast<uint32_t>(sym_b[t]);
                rec_b[t] = decode_edge_cubic(e, seed) * scale;
                s = e & state_mask;
            }
        } else {
            for (int t = 0; t < T; ++t) {
                uint32_t e = (s << K) | static_cast<uint32_t>(sym_b[t]);
                rec_b[t] = decode_edge_gauss_lut(e, seed) * scale;
                s = e & state_mask;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Exact Conway-Sloane E8 Lattice Nearest-Point Quantizer (O(8) per 8D vector)
// E8 = D8 U (D8 + 0.5), where D8 = {z in Z^8 : sum(z) is even}.
// Given x in R^8, scale s > 0: quantize y = x / s to nearest E8 point, optionally
// projecting to radius R (for finite-rate spherical shaping), then multiply by s.
// -----------------------------------------------------------------------------
static inline void nearest_d8(const float* y, float* out) {
    float f[8];
    int sum_int = 0;
    int worst_i = 0;
    float worst_err = -1.0f;
    for (int i = 0; i < 8; ++i) {
        float r = std::nearbyint(y[i]);
        f[i] = r;
        sum_int += static_cast<int>(r);
        float err = std::fabs(y[i] - r);
        if (err > worst_err) {
            worst_err = err;
            worst_i = i;
        }
    }
    if ((sum_int & 1) != 0) {
        if (y[worst_i] >= f[worst_i]) {
            f[worst_i] += 1.0f;
        } else {
            f[worst_i] -= 1.0f;
        }
    }
    for (int i = 0; i < 8; ++i) out[i] = f[i];
}

void e8_quantize_batch(
    const float* x_in,
    int N_vecs,  // number of 8D vectors (total floats = 8 * N_vecs)
    float scale,
    float max_norm2,  // if > 0, clip vector norm^2 in lattice units before quantizing (spherical shaping)
    float* x_out
) {
    const float inv_s = 1.0f / scale;
    for (int v = 0; v < N_vecs; ++v) {
        const float* x = x_in + static_cast<size_t>(v) * 8;
        float* xo = x_out + static_cast<size_t>(v) * 8;

        float y[8];
        float norm2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            y[i] = x[i] * inv_s;
            norm2 += y[i] * y[i];
        }
        if (max_norm2 > 0.0f && norm2 > max_norm2) {
            float shrink = std::sqrt(max_norm2 / norm2);
            for (int i = 0; i < 8; ++i) y[i] *= shrink;
        }

        float c0[8], c1[8], y_shift[8];
        nearest_d8(y, c0);
        for (int i = 0; i < 8; ++i) y_shift[i] = y[i] - 0.5f;
        nearest_d8(y_shift, c1);
        for (int i = 0; i < 8; ++i) c1[i] += 0.5f;

        float d0 = 0.0f, d1 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            float e0 = y[i] - c0[i];
            float e1 = y[i] - c1[i];
            d0 += e0 * e0;
            d1 += e1 * e1;
        }
        const float* best = (d0 <= d1) ? c0 : c1;
        for (int i = 0; i < 8; ++i) {
            xo[i] = best[i] * scale;
        }
    }
}

// -----------------------------------------------------------------------------
// Fast Walsh-Hadamard Transform (in-place, normalized by 1/sqrt(n))
// -----------------------------------------------------------------------------
void fwht_batch(float* data, int B, int n) {
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (int b = 0; b < B; ++b) {
        float* a = data + static_cast<size_t>(b) * n;
        for (int len = 1; len < n; len <<= 1) {
            for (int i = 0; i < n; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    float u = a[i + j];
                    float v = a[i + j + len];
                    a[i + j] = u + v;
                    a[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < n; ++i) a[i] *= inv_sqrt_n;
    }
}

}  // extern "C"
