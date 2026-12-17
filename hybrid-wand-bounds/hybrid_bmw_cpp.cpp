// hybrid_bmw_cpp.cpp
// Loop 2 Pathway A: Compiled C++20 AVX-512 Hybrid Block-Max WAND Engine
// with Certified INT8 MEB-Ball, Certified INT8 Local Rank-4 Subspace Envelopes,
// and Dense-Guided Threshold Warm-Start vs. Compiled AVX-512 Brute-Force.
//
// Compile:
//   g++ -O3 -march=native -std=c++20 -funroll-loops hybrid_bmw_cpp.cpp -o hybrid_bmw_cpp
//
// Guarantees 100.0% exact full-corpus top-k recall (0 false skips) against
// compiled AVX-512 brute-force across all queries, alphas, and k values.

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <vector>

static constexpr float FP32_SAFETY_EPS = 1e-4f;

// =============================================================================
// AVX-512F SIMD Dot-Product Kernels (dim = 128, multiple of 16)
// =============================================================================

static inline float dot_avx512_f32(const float* __restrict a,
                                   const float* __restrict b, int dim) {
#if defined(__AVX512F__)
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < dim; i += 32) {
        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum0);
        sum1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), sum1);
    }
    for (; i + 15 < dim; i += 16) {
        sum0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum0);
    }
    float res = _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
    for (; i < dim; ++i) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < dim; ++i) res += a[i] * b[i];
    return res;
#endif
}

static inline float dot_avx512_i8_f32(const int8_t* __restrict a_q,
                                      const float* __restrict b, int dim) {
#if defined(__AVX512F__)
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < dim; i += 32) {
        __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + i));
        __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw0));
        sum0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(b + i), sum0);

        __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + i + 16));
        __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw1));
        sum1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(b + i + 16), sum1);
    }
    for (; i + 15 < dim; i += 16) {
        __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + i));
        __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw0));
        sum0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(b + i), sum0);
    }
    float res = _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
    for (; i < dim; ++i) res += static_cast<float>(a_q[i]) * b[i];
    return res;
#else
    float res = 0.0f;
    for (int i = 0; i < dim; ++i) res += static_cast<float>(a_q[i]) * b[i];
    return res;
#endif
}

// =============================================================================
// Data Structures
// =============================================================================

struct SparseQuery {
    std::vector<int32_t> terms;
    std::vector<float> weights;
};

struct PostingList {
    std::vector<int32_t> doc_ids;
    std::vector<float> weights;
    std::vector<int32_t> block_max_doc;
    std::vector<float> block_max_w;
    float list_max_w = 0.0f;
    int block_size = 64;
};

struct ForwardRow {
    uint32_t offset = 0;
    uint32_t len = 0;
};

struct Corpus {
    int n_docs = 0;
    int vocab_size = 0;
    int dim = 128;
    int n_queries = 0;
    std::vector<float> dense; // n_docs * dim
    // Forward CSR sparse representation (sorted term IDs per doc)
    std::vector<ForwardRow> fwd_rows;
    std::vector<int32_t> fwd_terms;
    std::vector<float> fwd_weights;

    std::vector<SparseQuery> q_sparse;
    std::vector<float> q_dense; // n_queries * dim
};

// =============================================================================
// Synthetic Correlated / Orthogonal Corpus Generator (Fast C++20)
// =============================================================================

static Corpus generate_corpus(const std::string& regime, int n_docs, int vocab_size,
                              int dim, int n_topics, int n_queries, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);

    Corpus c;
    c.n_docs = n_docs;
    c.vocab_size = vocab_size;
    c.dim = dim;
    c.n_queries = n_queries;
    c.dense.resize(static_cast<size_t>(n_docs) * dim);
    c.q_dense.resize(static_cast<size_t>(n_queries) * dim);

    // Decaying spectrum weights
    std::vector<float> dim_scales(dim);
    float s_norm = 0.0f;
    for (int j = 0; j < dim; ++j) {
        dim_scales[j] = std::exp(-2.2f * static_cast<float>(j) / static_cast<float>(dim - 1));
        s_norm += dim_scales[j] * dim_scales[j];
    }
    s_norm = std::sqrt(s_norm);
    for (int j = 0; j < dim; ++j) dim_scales[j] /= s_norm;

    // Topic centers
    std::vector<float> topic_centers(static_cast<size_t>(n_topics) * dim);
    for (int t = 0; t < n_topics; ++t) {
        float* ptr = &topic_centers[static_cast<size_t>(t) * dim];
        float nrm = 0.0f;
        for (int j = 0; j < dim; ++j) {
            ptr[j] = norm_dist(rng) * dim_scales[j];
            nrm += ptr[j] * ptr[j];
        }
        nrm = 1.0f / std::sqrt(nrm);
        for (int j = 0; j < dim; ++j) ptr[j] *= nrm;
    }

    std::vector<int> dense_topics(n_docs), sparse_topics(n_docs);
    for (int d = 0; d < n_docs; ++d) {
        dense_topics[d] = static_cast<int>(rng() % n_topics);
        sparse_topics[d] = (regime == "correlated") ? dense_topics[d] : static_cast<int>(rng() % n_topics);
    }

    // Dense doc embeddings
    std::vector<float> tmp(dim);
    for (int d = 0; d < n_docs; ++d) {
        float nrm = 0.0f;
        for (int j = 0; j < dim; ++j) {
            tmp[j] = norm_dist(rng) * dim_scales[j];
            nrm += tmp[j] * tmp[j];
        }
        float inv_n = 1.0f / std::sqrt(nrm);
        float nw = 0.45f + 0.25f * uni01(rng);
        const float* tc = &topic_centers[static_cast<size_t>(dense_topics[d]) * dim];
        float* dst = &c.dense[static_cast<size_t>(d) * dim];
        float dn = 0.0f;
        for (int j = 0; j < dim; ++j) {
            dst[j] = tc[j] + nw * (tmp[j] * inv_n);
            dn += dst[j] * dst[j];
        }
        float inv_dn = 1.0f / std::sqrt(dn);
        for (int j = 0; j < dim; ++j) dst[j] *= inv_dn;
    }

    // Sparse vocabulary setup
    int n_bg = std::max(200, vocab_size / 10);
    int n_topic_pool = vocab_size - n_bg;
    int terms_per_topic = std::max(30, n_topic_pool / n_topics);

    std::vector<double> t_weights(terms_per_topic), b_weights(n_bg);
    for (int i = 0; i < terms_per_topic; ++i) t_weights[i] = 1.0 / std::pow(i + 1.0, 0.85);
    for (int i = 0; i < n_bg; ++i) b_weights[i] = 1.0 / std::pow(i + 1.0, 1.05);
    std::discrete_distribution<int> t_dist(t_weights.begin(), t_weights.end());
    std::discrete_distribution<int> b_dist(b_weights.begin(), b_weights.end());

    std::vector<std::vector<int32_t>> topic_vocab(n_topics, std::vector<int32_t>(terms_per_topic));
    int stride = std::max(1, n_topic_pool / n_topics);
    for (int t = 0; t < n_topics; ++t) {
        int start = (t * stride) % n_topic_pool;
        for (int i = 0; i < terms_per_topic; ++i) {
            topic_vocab[t][i] = n_bg + ((start + i) % n_topic_pool);
        }
    }

    // First pass: generate raw TF per doc & accumulate DF
    c.fwd_rows.resize(n_docs);
    c.fwd_terms.reserve(static_cast<size_t>(n_docs) * 32);
    c.fwd_weights.reserve(static_cast<size_t>(n_docs) * 32);
    std::vector<int32_t> df(vocab_size, 0);
    std::vector<int32_t> doc_terms_buf;
    doc_terms_buf.reserve(64);

    for (int d = 0; d < n_docs; ++d) {
        doc_terms_buf.clear();
        int st = sparse_topics[d];
        int nt = 14 + static_cast<int>(rng() % 14);
        int nb = 6 + static_cast<int>(rng() % 8);
        for (int i = 0; i < nt; ++i) doc_terms_buf.push_back(topic_vocab[st][t_dist(rng)]);
        for (int i = 0; i < nb; ++i) doc_terms_buf.push_back(b_dist(rng));
        std::sort(doc_terms_buf.begin(), doc_terms_buf.end());

        uint32_t off = static_cast<uint32_t>(c.fwd_terms.size());
        size_t i = 0;
        while (i < doc_terms_buf.size()) {
            int32_t term = doc_terms_buf[i];
            int cnt = 0;
            while (i < doc_terms_buf.size() && doc_terms_buf[i] == term) {
                ++cnt;
                ++i;
            }
            float tf_sat = (2.2f * cnt) / (cnt + 1.2f);
            c.fwd_terms.push_back(term);
            c.fwd_weights.push_back(tf_sat);
            df[term]++;
        }
        c.fwd_rows[d] = {off, static_cast<uint32_t>(c.fwd_terms.size()) - off};
    }

    // IDF + L2 row normalization
    std::vector<float> idf(vocab_size);
    for (int t = 0; t < vocab_size; ++t) {
        idf[t] = std::log((n_docs + 1.0f) / (df[t] + 1.0f)) + 1.0f;
    }
    for (int d = 0; d < n_docs; ++d) {
        auto [off, len] = c.fwd_rows[d];
        float sq = 0.0f;
        for (uint32_t k = 0; k < len; ++k) {
            float w = c.fwd_weights[off + k] * idf[c.fwd_terms[off + k]];
            c.fwd_weights[off + k] = w;
            sq += w * w;
        }
        float inv = (sq > 0.0f) ? (1.0f / std::sqrt(sq)) : 1.0f;
        for (uint32_t k = 0; k < len; ++k) c.fwd_weights[off + k] *= inv;
    }

    // Queries
    c.q_sparse.resize(n_queries);
    for (int qi = 0; qi < n_queries; ++qi) {
        int q_dt = static_cast<int>(rng() % n_topics);
        int q_st = q_dt;
        if (regime == "orthogonal") {
            int anchor = static_cast<int>(rng() % n_docs);
            q_dt = dense_topics[anchor];
            q_st = sparse_topics[anchor];
        }

        // Dense query
        float nrm = 0.0f;
        for (int j = 0; j < dim; ++j) {
            tmp[j] = norm_dist(rng) * dim_scales[j];
            nrm += tmp[j] * tmp[j];
        }
        float inv_n = 1.0f / std::sqrt(nrm);
        const float* tc = &topic_centers[static_cast<size_t>(q_dt) * dim];
        float* qdst = &c.q_dense[static_cast<size_t>(qi) * dim];
        float qn = 0.0f;
        for (int j = 0; j < dim; ++j) {
            qdst[j] = tc[j] + 0.40f * (tmp[j] * inv_n);
            qn += qdst[j] * qdst[j];
        }
        float inv_qn = 1.0f / std::sqrt(qn);
        for (int j = 0; j < dim; ++j) qdst[j] *= inv_qn;

        // Sparse query (3-5 topic terms + 0-1 bg term)
        int n_qt = 3 + static_cast<int>(rng() % 3);
        int n_qb = static_cast<int>(rng() % 2);
        std::vector<int32_t> qterms;
        while (static_cast<int>(qterms.size()) < n_qt) {
            int32_t t = topic_vocab[q_st][t_dist(rng)];
            if (std::find(qterms.begin(), qterms.end(), t) == qterms.end()) qterms.push_back(t);
        }
        if (n_qb > 0) {
            int32_t b = b_dist(rng);
            if (std::find(qterms.begin(), qterms.end(), b) == qterms.end()) qterms.push_back(b);
        }
        std::sort(qterms.begin(), qterms.end());
        float qsq = 0.0f;
        c.q_sparse[qi].terms = qterms;
        c.q_sparse[qi].weights.resize(qterms.size());
        for (size_t i = 0; i < qterms.size(); ++i) {
            float w = idf[qterms[i]];
            c.q_sparse[qi].weights[i] = w;
            qsq += w * w;
        }
        float inv_qsq = 1.0f / std::sqrt(qsq);
        for (float& w : c.q_sparse[qi].weights) w *= inv_qsq;
    }

    return c;
}

// =============================================================================
// Fast Spherical K-Means Co-Clustering + Within-Cluster 1D Sorting
// =============================================================================

static std::vector<int32_t> build_coclustered_perm(const Corpus& c, int n_clusters, uint64_t seed) {
    std::mt19937_64 rng(seed);
    int n = c.n_docs;
    int dim = c.dim;

    // Sample centroids via fast random-subset k-means++
    std::vector<float> centroids(static_cast<size_t>(n_clusters) * dim);
    std::vector<int> chosen(n_clusters);
    chosen[0] = static_cast<int>(rng() % n);
    std::memcpy(&centroids[0], &c.dense[static_cast<size_t>(chosen[0]) * dim], dim * sizeof(float));

    // Use a subsample of up to 4096 docs for fast k-means++ seeding at N=100K
    int sample_n = std::min(n, 4096);
    std::vector<int> sample_ids(sample_n);
    for (int i = 0; i < sample_n; ++i) sample_ids[i] = static_cast<int>((static_cast<uint64_t>(i) * n) / sample_n);
    std::vector<float> min_d2(sample_n, 4.0f);

    for (int k = 1; k < n_clusters; ++k) {
        const float* prev_c = &centroids[static_cast<size_t>(k - 1) * dim];
        double total = 0.0;
        for (int i = 0; i < sample_n; ++i) {
            float sim = dot_avx512_f32(&c.dense[static_cast<size_t>(sample_ids[i]) * dim], prev_c, dim);
            float d2 = std::max(0.0f, 2.0f - 2.0f * sim);
            if (d2 < min_d2[i]) min_d2[i] = d2;
            total += min_d2[i];
        }
        std::uniform_real_distribution<double> u(0.0, total);
        double target = u(rng), acc = 0.0;
        int pick = sample_ids[0];
        for (int i = 0; i < sample_n; ++i) {
            acc += min_d2[i];
            if (acc >= target) {
                pick = sample_ids[i];
                break;
            }
        }
        std::memcpy(&centroids[static_cast<size_t>(k) * dim], &c.dense[static_cast<size_t>(pick) * dim], dim * sizeof(float));
    }

    // 8 Lloyd iterations
    std::vector<int> labels(n, 0);
    std::vector<double> accum(static_cast<size_t>(n_clusters) * dim);
    std::vector<int> counts(n_clusters);

    for (int iter = 0; iter < 8; ++iter) {
        std::fill(accum.begin(), accum.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (int d = 0; d < n; ++d) {
            const float* v = &c.dense[static_cast<size_t>(d) * dim];
            int best_c = 0;
            float best_s = -1e9f;
            for (int k = 0; k < n_clusters; ++k) {
                float s = dot_avx512_f32(v, &centroids[static_cast<size_t>(k) * dim], dim);
                if (s > best_s) {
                    best_s = s;
                    best_c = k;
                }
            }
            labels[d] = best_c;
            counts[best_c]++;
            double* dst = &accum[static_cast<size_t>(best_c) * dim];
            for (int j = 0; j < dim; ++j) dst[j] += v[j];
        }
        for (int k = 0; k < n_clusters; ++k) {
            if (counts[k] > 0) {
                double nrm = 0.0;
                const double* src = &accum[static_cast<size_t>(k) * dim];
                for (int j = 0; j < dim; ++j) nrm += src[j] * src[j];
                double inv = (nrm > 1e-12) ? (1.0 / std::sqrt(nrm)) : 1.0;
                float* dst = &centroids[static_cast<size_t>(k) * dim];
                for (int j = 0; j < dim; ++j) dst[j] = static_cast<float>(src[j] * inv);
            }
        }
    }

    // Group docs by cluster and sort within cluster along 1st principal direction
    std::vector<std::vector<int32_t>> clusters(n_clusters);
    for (int d = 0; d < n; ++d) clusters[labels[d]].push_back(d);

    std::vector<int32_t> perm;
    perm.reserve(n);
    std::vector<float> mean(dim), v_dir(dim), next_v(dim);
    for (int k = 0; k < n_clusters; ++k) {
        auto& cl = clusters[k];
        if (cl.empty()) continue;
        if (cl.size() > 2) {
            std::fill(mean.begin(), mean.end(), 0.0f);
            for (int32_t d : cl) {
                const float* x = &c.dense[static_cast<size_t>(d) * dim];
                for (int j = 0; j < dim; ++j) mean[j] += x[j];
            }
            float inv_sz = 1.0f / static_cast<float>(cl.size());
            for (int j = 0; j < dim; ++j) mean[j] *= inv_sz;

            // 3 power iterations for dominant residual axis
            const float* x0 = &c.dense[static_cast<size_t>(cl[0]) * dim];
            for (int j = 0; j < dim; ++j) v_dir[j] = x0[j] - mean[j];
            for (int it = 0; it < 3; ++it) {
                std::fill(next_v.begin(), next_v.end(), 0.0f);
                for (int32_t d : cl) {
                    const float* x = &c.dense[static_cast<size_t>(d) * dim];
                    float p = 0.0f;
                    for (int j = 0; j < dim; ++j) p += (x[j] - mean[j]) * v_dir[j];
                    for (int j = 0; j < dim; ++j) next_v[j] += p * (x[j] - mean[j]);
                }
                float nrm = std::sqrt(dot_avx512_f32(next_v.data(), next_v.data(), dim));
                if (nrm > 1e-12f) {
                    for (int j = 0; j < dim; ++j) v_dir[j] = next_v[j] / nrm;
                }
            }
            std::vector<std::pair<float, int32_t>> keyed;
            keyed.reserve(cl.size());
            for (int32_t d : cl) {
                float p = dot_avx512_f32(&c.dense[static_cast<size_t>(d) * dim], v_dir.data(), dim);
                keyed.push_back({p, d});
            }
            std::sort(keyed.begin(), keyed.end());
            for (auto& kv : keyed) perm.push_back(kv.second);
        } else {
            for (int32_t d : cl) perm.push_back(d);
        }
    }
    return perm;
}

// =============================================================================
// Certified Dense Block Envelopes (FP32 Mean-Ball, INT8 MEB-Ball, INT8 Rank-4 Subspace)
// =============================================================================

struct BlockBounds {
    static constexpr int R = 4;
    int n_blocks = 0;
    int block_size = 64;
    int dim = 128;

    std::vector<int32_t> b_start, b_end;
    std::vector<float> max_norm;

    // FP32 Mean Ball
    std::vector<float> c_mean; // n_blocks * dim
    std::vector<float> r_mean;

    // INT8 MEB Ball (Badoiu-Clarkson 1-center quantized to INT8, 2.12 B/doc)
    std::vector<int8_t> c_meb_q; // n_blocks * dim
    std::vector<float> c_meb_scale;
    std::vector<float> r_meb_q;

    // INT8 Local Rank-4 Subspace (centered at c_meb_q, 11.06 B/doc total!)
    std::vector<int8_t> V_q;      // n_blocks * R * dim (row-major per basis vector for AVX-512!)
    std::vector<float> V_scale;   // n_blocks * R
    std::vector<float> z_min;     // n_blocks * R
    std::vector<float> z_max;     // n_blocks * R
    std::vector<float> r_perp;    // n_blocks
    std::vector<float> gamma;     // n_blocks: 1 / lambda_max(V_tilde^T V_tilde)

    void build(const std::vector<float>& dense, int n_docs, int d, int bs) {
        dim = d;
        block_size = bs;
        n_blocks = (n_docs + bs - 1) / bs;

        b_start.resize(n_blocks);
        b_end.resize(n_blocks);
        max_norm.resize(n_blocks);
        c_mean.resize(static_cast<size_t>(n_blocks) * dim);
        r_mean.resize(n_blocks);

        c_meb_q.resize(static_cast<size_t>(n_blocks) * dim);
        c_meb_scale.resize(n_blocks);
        r_meb_q.resize(n_blocks);

        V_q.resize(static_cast<size_t>(n_blocks) * R * dim, 0);
        V_scale.resize(static_cast<size_t>(n_blocks) * R, 1.0f);
        z_min.resize(static_cast<size_t>(n_blocks) * R, 0.0f);
        z_max.resize(static_cast<size_t>(n_blocks) * R, 0.0f);
        r_perp.resize(n_blocks, 0.0f);
        gamma.resize(n_blocks, 0.0f);

        std::vector<double> cm(dim), cb(dim), best_cb(dim), c_tilde(dim);
        std::vector<double> res(bs * dim), res_defl(bs * dim);
        std::vector<double> V_tilde(R * dim);

        for (int g = 0; g < n_blocks; ++g) {
            int lo = g * bs;
            int hi = std::min(lo + bs, n_docs);
            int cnt = hi - lo;
            b_start[g] = lo;
            b_end[g] = hi - 1;

            // Mean centroid & max norm
            std::fill(cm.begin(), cm.end(), 0.0);
            double mn = 0.0;
            for (int i = 0; i < cnt; ++i) {
                const float* x = &dense[static_cast<size_t>(lo + i) * dim];
                double sq = 0.0;
                for (int j = 0; j < dim; ++j) {
                    cm[j] += x[j];
                    sq += static_cast<double>(x[j]) * x[j];
                }
                mn = std::max(mn, std::sqrt(sq));
            }
            max_norm[g] = static_cast<float>(mn);
            for (int j = 0; j < dim; ++j) {
                cm[j] /= cnt;
                c_mean[static_cast<size_t>(g) * dim + j] = static_cast<float>(cm[j]);
            }

            double rm = 0.0;
            for (int i = 0; i < cnt; ++i) {
                const float* x = &dense[static_cast<size_t>(lo + i) * dim];
                double sq = 0.0;
                for (int j = 0; j < dim; ++j) {
                    double df = x[j] - cm[j];
                    sq += df * df;
                }
                rm = std::max(rm, std::sqrt(sq));
            }
            r_mean[g] = static_cast<float>(rm);

            // Badoiu-Clarkson MEB 1-center (40 iterations)
            cb = cm;
            best_cb = cm;
            double best_rb = rm;
            for (int it = 1; it <= 40; ++it) {
                int far_i = 0;
                double far_d2 = -1.0;
                for (int i = 0; i < cnt; ++i) {
                    const float* x = &dense[static_cast<size_t>(lo + i) * dim];
                    double d2 = 0.0;
                    for (int j = 0; j < dim; ++j) {
                        double df = x[j] - cb[j];
                        d2 += df * df;
                    }
                    if (d2 > far_d2) {
                        far_d2 = d2;
                        far_i = i;
                    }
                }
                double step = 1.0 / (it + 1.0);
                const float* xf = &dense[static_cast<size_t>(lo + far_i) * dim];
                for (int j = 0; j < dim; ++j) cb[j] += step * (xf[j] - cb[j]);
                double cur_r = 0.0;
                for (int i = 0; i < cnt; ++i) {
                    const float* x = &dense[static_cast<size_t>(lo + i) * dim];
                    double d2 = 0.0;
                    for (int j = 0; j < dim; ++j) {
                        double df = x[j] - cb[j];
                        d2 += df * df;
                    }
                    cur_r = std::max(cur_r, std::sqrt(d2));
                }
                if (cur_r < best_rb) {
                    best_rb = cur_r;
                    best_cb = cb;
                }
            }

            // Quantize best_cb to INT8 and certify r_meb_q against quantized c_tilde
            double max_abs_c = 0.0;
            for (int j = 0; j < dim; ++j) max_abs_c = std::max(max_abs_c, std::abs(best_cb[j]));
            double sc = (max_abs_c > 1e-12) ? (max_abs_c / 127.0) : 1.0;
            c_meb_scale[g] = static_cast<float>(sc);
            int8_t* cq_ptr = &c_meb_q[static_cast<size_t>(g) * dim];
            for (int j = 0; j < dim; ++j) {
                int qv = static_cast<int>(std::llround(best_cb[j] / sc));
                qv = std::max(-127, std::min(127, qv));
                cq_ptr[j] = static_cast<int8_t>(qv);
                c_tilde[j] = static_cast<double>(qv) * sc;
            }

            double rq = 0.0;
            for (int i = 0; i < cnt; ++i) {
                const float* x = &dense[static_cast<size_t>(lo + i) * dim];
                double d2 = 0.0;
                for (int j = 0; j < dim; ++j) {
                    double df = static_cast<double>(x[j]) - c_tilde[j];
                    res[i * dim + j] = df;
                    res_defl[i * dim + j] = df;
                    d2 += df * df;
                }
                rq = std::max(rq, std::sqrt(d2));
            }
            r_meb_q[g] = static_cast<float>(rq);

            // Top-R local singular vectors via power iteration + deflation, then INT8 quantize
            std::vector<double> u(dim), next_u(dim);
            int r_valid = 0;
            for (int rk = 0; rk < R; ++rk) {
                // Init from max-norm residual row
                int best_row = 0;
                double best_rn = 0.0;
                for (int i = 0; i < cnt; ++i) {
                    double rn = 0.0;
                    for (int j = 0; j < dim; ++j) rn += res_defl[i * dim + j] * res_defl[i * dim + j];
                    if (rn > best_rn) {
                        best_rn = rn;
                        best_row = i;
                    }
                }
                if (best_rn < 1e-10) break;
                double inv_rn = 1.0 / std::sqrt(best_rn);
                for (int j = 0; j < dim; ++j) u[j] = res_defl[best_row * dim + j] * inv_rn;

                for (int it = 0; it < 12; ++it) {
                    std::fill(next_u.begin(), next_u.end(), 0.0);
                    for (int i = 0; i < cnt; ++i) {
                        double p = 0.0;
                        for (int j = 0; j < dim; ++j) p += res_defl[i * dim + j] * u[j];
                        for (int j = 0; j < dim; ++j) next_u[j] += p * res_defl[i * dim + j];
                    }
                    double un = 0.0;
                    for (int j = 0; j < dim; ++j) un += next_u[j] * next_u[j];
                    if (un < 1e-16) break;
                    double inv_un = 1.0 / std::sqrt(un);
                    for (int j = 0; j < dim; ++j) u[j] = next_u[j] * inv_un;
                }
                // Deflate res_defl
                for (int i = 0; i < cnt; ++i) {
                    double p = 0.0;
                    for (int j = 0; j < dim; ++j) p += res_defl[i * dim + j] * u[j];
                    for (int j = 0; j < dim; ++j) res_defl[i * dim + j] -= p * u[j];
                }
                // Quantize u to INT8
                double max_u = 0.0;
                for (int j = 0; j < dim; ++j) max_u = std::max(max_u, std::abs(u[j]));
                double sv = (max_u > 1e-12) ? (max_u / 127.0) : 1.0;
                V_scale[static_cast<size_t>(g) * R + rk] = static_cast<float>(sv);
                int8_t* vq_ptr = &V_q[(static_cast<size_t>(g) * R + rk) * dim];
                for (int j = 0; j < dim; ++j) {
                    int qv = static_cast<int>(std::llround(u[j] / sv));
                    qv = std::max(-127, std::min(127, qv));
                    vq_ptr[j] = static_cast<int8_t>(qv);
                    V_tilde[rk * dim + j] = static_cast<double>(qv) * sv;
                }
                r_valid++;
            }

            // Build r_valid x r_valid Gram matrix G = V_tilde * V_tilde^T, invert via Gauss-Jordan,
            // compute lambda_max(G) via Gershgorin upper bound (100% certified: lambda_max <= max_i sum_j |G_ij|!)
            if (r_valid == R) {
                double G[R][R], Ginv[R][R];
                double gershgorin_max = 0.0;
                for (int a = 0; a < R; ++a) {
                    double row_sum = 0.0;
                    for (int b = 0; b < R; ++b) {
                        double s = 0.0;
                        for (int j = 0; j < dim; ++j) s += V_tilde[a * dim + j] * V_tilde[b * dim + j];
                        G[a][b] = s;
                        row_sum += std::abs(s);
                        Ginv[a][b] = (a == b) ? 1.0 : 0.0;
                    }
                    gershgorin_max = std::max(gershgorin_max, row_sum);
                }
                // Invert G
                bool invertible = true;
                double A[R][R];
                std::memcpy(A, G, sizeof(G));
                for (int i = 0; i < R; ++i) {
                    int piv = i;
                    for (int r2 = i + 1; r2 < R; ++r2)
                        if (std::abs(A[r2][i]) > std::abs(A[piv][i])) piv = r2;
                    if (std::abs(A[piv][i]) < 1e-8) {
                        invertible = false;
                        break;
                    }
                    if (piv != i) {
                        for (int c2 = 0; c2 < R; ++c2) {
                            std::swap(A[i][c2], A[piv][c2]);
                            std::swap(Ginv[i][c2], Ginv[piv][c2]);
                        }
                    }
                    double diag = A[i][i];
                    for (int c2 = 0; c2 < R; ++c2) {
                        A[i][c2] /= diag;
                        Ginv[i][c2] /= diag;
                    }
                    for (int r2 = 0; r2 < R; ++r2) {
                        if (r2 == i) continue;
                        double f = A[r2][i];
                        for (int c2 = 0; c2 < R; ++c2) {
                            A[r2][c2] -= f * A[i][c2];
                            Ginv[r2][c2] -= f * Ginv[i][c2];
                        }
                    }
                }

                if (invertible && gershgorin_max > 1e-10) {
                    // Exact orthogonal projection z_d = Ginv * (V_tilde * r_d), e_d = r_d - V_tilde^T * z_d
                    double zmn[R], zmx[R];
                    for (int rk = 0; rk < R; ++rk) {
                        zmn[rk] = 1e30;
                        zmx[rk] = -1e30;
                    }
                    double rp_max = 0.0;
                    for (int i = 0; i < cnt; ++i) {
                        double vt_r[R], z[R];
                        for (int rk = 0; rk < R; ++rk) {
                            double s = 0.0;
                            for (int j = 0; j < dim; ++j) s += V_tilde[rk * dim + j] * res[i * dim + j];
                            vt_r[rk] = s;
                        }
                        for (int rk = 0; rk < R; ++rk) {
                            double s = 0.0;
                            for (int b = 0; b < R; ++b) s += Ginv[rk][b] * vt_r[b];
                            z[rk] = s;
                            zmn[rk] = std::min(zmn[rk], s);
                            zmx[rk] = std::max(zmx[rk], s);
                        }
                        double e2 = 0.0;
                        for (int j = 0; j < dim; ++j) {
                            double proj = 0.0;
                            for (int rk = 0; rk < R; ++rk) proj += V_tilde[rk * dim + j] * z[rk];
                            double ej = res[i * dim + j] - proj;
                            e2 += ej * ej;
                        }
                        rp_max = std::max(rp_max, std::sqrt(e2));
                    }
                    for (int rk = 0; rk < R; ++rk) {
                        z_min[static_cast<size_t>(g) * R + rk] = static_cast<float>(zmn[rk]);
                        z_max[static_cast<size_t>(g) * R + rk] = static_cast<float>(zmx[rk]);
                    }
                    r_perp[g] = static_cast<float>(rp_max);
                    // Gershgorin bound guarantees gershgorin_max >= lambda_max(G),
                    // so 1/gershgorin_max <= 1/lambda_max(G) -> 100% certified upper bound on ||q_perp||!
                    gamma[g] = static_cast<float>(1.0 / gershgorin_max);
                } else {
                    r_perp[g] = r_meb_q[g];
                    gamma[g] = 0.0f;
                }
            } else {
                r_perp[g] = r_meb_q[g];
                gamma[g] = 0.0f;
            }
        }
    }

    enum class Mode { Trivial, BallMean, BallMEB_INT8, MinEnv_INT8 };

    void compute_all(const float* q, Mode mode, std::vector<float>& out) const {
        out.resize(n_blocks);
        float q_norm_sq = dot_avx512_f32(q, q, dim);
        float q_norm = std::sqrt(q_norm_sq);

        if (mode == Mode::Trivial) {
            for (int g = 0; g < n_blocks; ++g) out[g] = q_norm * max_norm[g] + FP32_SAFETY_EPS;
            return;
        }
        if (mode == Mode::BallMean) {
            for (int g = 0; g < n_blocks; ++g) {
                float qc = dot_avx512_f32(&c_mean[static_cast<size_t>(g) * dim], q, dim);
                out[g] = qc + q_norm * r_mean[g] + FP32_SAFETY_EPS;
            }
            return;
        }
        if (mode == Mode::BallMEB_INT8) {
            for (int g = 0; g < n_blocks; ++g) {
                float qc = c_meb_scale[g] * dot_avx512_i8_f32(&c_meb_q[static_cast<size_t>(g) * dim], q, dim);
                float ub = std::min(qc + q_norm * r_meb_q[g], q_norm * max_norm[g]);
                out[g] = ub + FP32_SAFETY_EPS;
            }
            return;
        }
        // Mode::MinEnv_INT8: min(INT8 MEB Ball, INT8 Rank-4 Subspace, Trivial)
        for (int g = 0; g < n_blocks; ++g) {
            float qc = c_meb_scale[g] * dot_avx512_i8_f32(&c_meb_q[static_cast<size_t>(g) * dim], q, dim);
            float u_ball = qc + q_norm * r_meb_q[g];

            float q_par_sq = 0.0f;
            float sub_box = 0.0f;
            const size_t base_r = static_cast<size_t>(g) * R;
            for (int rk = 0; rk < R; ++rk) {
                float qp = V_scale[base_r + rk] *
                           dot_avx512_i8_f32(&V_q[(base_r + rk) * dim], q, dim);
                q_par_sq += qp * qp;
                float a = qp * z_min[base_r + rk];
                float b = qp * z_max[base_r + rk];
                sub_box += (a > b) ? a : b;
            }
            float q_perp = std::sqrt(std::max(0.0f, q_norm_sq - gamma[g] * q_par_sq));
            float u_sub = qc + sub_box + q_perp * r_perp[g];
            float u_triv = q_norm * max_norm[g];
            out[g] = std::min(std::min(u_ball, u_sub), u_triv) + FP32_SAFETY_EPS;
        }
    }
};

// =============================================================================
// C++20 Hybrid Block-Max WAND Engine
// =============================================================================

struct Hit {
    float score;
    int32_t orig_id;
    bool operator>(const Hit& o) const {
        if (score != o.score) return score > o.score;
        return orig_id < o.orig_id;
    }
};

struct SearchStats {
    int docs_scored = 0;
};

class HybridEngine {
public:
    int n_docs = 0;
    int vocab_size = 0;
    int dim = 128;
    int block_size = 64;

    std::vector<int32_t> perm; // perm[new_id] = orig_id
    std::vector<float> dense;  // reordered n_docs * dim
    std::vector<PostingList> postings;
    // Reordered forward CSR for O(1) warm-start block scoring
    std::vector<ForwardRow> fwd_rows;
    std::vector<int32_t> fwd_terms;
    std::vector<float> fwd_weights;

    BlockBounds bounds;

    // Reusable query scratch buffers (zero per-query heap allocation!)
    mutable std::vector<float> u_dense_buf;
    mutable std::vector<float> suffix_dense_buf;
    mutable std::vector<uint32_t> visited_stamp;
    mutable uint32_t cur_stamp = 0;
    mutable std::vector<float> bf_scores;
    mutable std::vector<int32_t> cand_blocks;

    void build(const Corpus& c, const std::vector<int32_t>& p, int bs = 64) {
        n_docs = c.n_docs;
        vocab_size = c.vocab_size;
        dim = c.dim;
        block_size = bs;
        perm = p;

        dense.resize(static_cast<size_t>(n_docs) * dim);
        fwd_rows.resize(n_docs);
        fwd_terms.reserve(c.fwd_terms.size());
        fwd_weights.reserve(c.fwd_weights.size());
        postings.assign(vocab_size, PostingList{});

        for (int new_id = 0; new_id < n_docs; ++new_id) {
            int orig_id = perm[new_id];
            std::memcpy(&dense[static_cast<size_t>(new_id) * dim],
                        &c.dense[static_cast<size_t>(orig_id) * dim], dim * sizeof(float));

            auto [off, len] = c.fwd_rows[orig_id];
            uint32_t new_off = static_cast<uint32_t>(fwd_terms.size());
            for (uint32_t k = 0; k < len; ++k) {
                int32_t t = c.fwd_terms[off + k];
                float w = c.fwd_weights[off + k];
                fwd_terms.push_back(t);
                fwd_weights.push_back(w);
                postings[t].doc_ids.push_back(new_id);
                postings[t].weights.push_back(w);
            }
            fwd_rows[new_id] = {new_off, len};
        }

        // Build posting block-maxes
        for (int t = 0; t < vocab_size; ++t) {
            auto& pl = postings[t];
            pl.block_size = bs;
            int np = static_cast<int>(pl.doc_ids.size());
            if (np == 0) continue;
            int npb = (np + bs - 1) / bs;
            pl.block_max_doc.resize(npb);
            pl.block_max_w.resize(npb);
            float lm = 0.0f;
            for (int b = 0; b < npb; ++b) {
                int lo = b * bs;
                int hi = std::min(lo + bs, np);
                pl.block_max_doc[b] = pl.doc_ids[hi - 1];
                float bm = 0.0f;
                for (int i = lo; i < hi; ++i) bm = std::max(bm, pl.weights[i]);
                pl.block_max_w[b] = bm;
                lm = std::max(lm, bm);
            }
            pl.list_max_w = lm;
        }

        bounds.build(dense, n_docs, dim, bs);
        visited_stamp.assign(n_docs, 0);
        bf_scores.resize(n_docs);
        cand_blocks.reserve(bounds.n_blocks);
    }

    std::vector<Hit> search_bruteforce(const SparseQuery& qs, const float* qd,
                                       float alpha, int k) const {
        const float oma = 1.0f - alpha;
        for (int d = 0; d < n_docs; ++d) {
            bf_scores[d] = oma * dot_avx512_f32(&dense[static_cast<size_t>(d) * dim], qd, dim);
        }
        for (size_t i = 0; i < qs.terms.size(); ++i) {
            const auto& pl = postings[qs.terms[i]];
            float aqw = alpha * qs.weights[i];
            const int32_t* dids = pl.doc_ids.data();
            const float* ws = pl.weights.data();
            size_t np = pl.doc_ids.size();
            for (size_t p = 0; p < np; ++p) {
                bf_scores[dids[p]] += aqw * ws[p];
            }
        }
        std::vector<Hit> all(n_docs);
        for (int d = 0; d < n_docs; ++d) all[d] = {bf_scores[d], perm[d]};
        if (k < n_docs) {
            std::nth_element(all.begin(), all.begin() + k, all.end(),
                             [](const Hit& a, const Hit& b) { return a > b; });
            all.resize(k);
        }
        std::sort(all.begin(), all.end(), [](const Hit& a, const Hit& b) { return a > b; });
        return all;
    }

    std::vector<Hit> search_hybrid_bmw(const SparseQuery& qs, const float* qd,
                                       float alpha, int k, BlockBounds::Mode mode,
                                       int warm_blocks, SearchStats& stats) const {
        stats.docs_scored = 0;
        const float oma = 1.0f - alpha;
        const int B = block_size;
        const int M = bounds.n_blocks;

        // Step 0: Vectorized AVX-512 block upper bounds + suffix max
        bounds.compute_all(qd, mode, u_dense_buf);
        suffix_dense_buf.resize(M);
        float run_max = -1e30f;
        for (int g = M - 1; g >= 0; --g) {
            if (u_dense_buf[g] > run_max) run_max = u_dense_buf[g];
            suffix_dense_buf[g] = run_max;
        }

        // Increment visited stamp (O(1) clear)
        cur_stamp++;
        if (cur_stamp == 0) {
            std::fill(visited_stamp.begin(), visited_stamp.end(), 0);
            cur_stamp = 1;
        }

        // Min-heap of size k (top = worst in top-k)
        auto cmp_min = [](const Hit& a, const Hit& b) { return a > b; };
        std::vector<Hit> heap;
        heap.reserve(k + 1);
        float theta = -std::numeric_limits<float>::infinity();

        auto heap_push = [&](float sc, int32_t new_id) {
            Hit h{sc, perm[new_id]};
            if (static_cast<int>(heap.size()) < k) {
                heap.push_back(h);
                std::push_heap(heap.begin(), heap.end(), cmp_min);
                if (static_cast<int>(heap.size()) == k) theta = heap.front().score;
            } else if (h > heap.front()) {
                std::pop_heap(heap.begin(), heap.end(), cmp_min);
                heap.back() = h;
                std::push_heap(heap.begin(), heap.end(), cmp_min);
                theta = heap.front().score;
            }
        };

        // Step 1: Optional Dense-Guided Warm-Start
        if (warm_blocks > 0) {
            int w_cnt = std::min(warm_blocks, M);
            cand_blocks.resize(M);
            std::iota(cand_blocks.begin(), cand_blocks.end(), 0);
            std::nth_element(cand_blocks.begin(), cand_blocks.begin() + w_cnt, cand_blocks.end(),
                             [&](int a, int b) { return u_dense_buf[a] > u_dense_buf[b]; });
            for (int wi = 0; wi < w_cnt; ++wi) {
                int g = cand_blocks[wi];
                int lo = bounds.b_start[g];
                int hi = bounds.b_end[g] + 1;
                for (int d = lo; d < hi; ++d) {
                    visited_stamp[d] = cur_stamp;
                    float sc = oma * dot_avx512_f32(&dense[static_cast<size_t>(d) * dim], qd, dim);
                    // Exact sparse score via sorted-merge on forward row
                    auto [off, len] = fwd_rows[d];
                    size_t qi = 0;
                    uint32_t di = 0;
                    const size_t qn = qs.terms.size();
                    while (qi < qn && di < len) {
                        int32_t qt = qs.terms[qi];
                        int32_t dt = fwd_terms[off + di];
                        if (qt == dt) {
                            sc += (alpha * qs.weights[qi]) * fwd_weights[off + di];
                            ++qi;
                            ++di;
                        } else if (qt < dt) {
                            ++qi;
                        } else {
                            ++di;
                        }
                    }
                    stats.docs_scored++;
                    if (static_cast<int>(heap.size()) < k || sc >= theta) heap_push(sc, d);
                }
            }
        }

        // Step 2: Phase 1 Hybrid Block-Max WAND over D_q
        struct Cursor {
            int32_t cur_doc;
            int pos;
            int b_idx;
            const PostingList* pl;
            float list_ub;
            float aqw;
        };
        std::vector<Cursor> cursors;
        cursors.reserve(qs.terms.size());
        float total_sparse_ub = 0.0f;
        for (size_t i = 0; i < qs.terms.size(); ++i) {
            const auto& pl = postings[qs.terms[i]];
            if (pl.doc_ids.empty()) continue;
            float aqw = alpha * qs.weights[i];
            float lub = aqw * pl.list_max_w;
            total_sparse_ub += lub;
            cursors.push_back({pl.doc_ids[0], 0, 0, &pl, lub, aqw});
        }

        auto advance_geq = [](Cursor& c, int32_t target) -> bool {
            if (c.cur_doc >= target) return true;
            const auto& pl = *c.pl;
            int np = static_cast<int>(pl.doc_ids.size());
            int npb = static_cast<int>(pl.block_max_doc.size());
            int lo = c.pos;
            if (pl.block_max_doc[c.b_idx] < target) {
                auto it = std::lower_bound(pl.block_max_doc.begin() + c.b_idx,
                                           pl.block_max_doc.end(), target);
                int nb = static_cast<int>(it - pl.block_max_doc.begin());
                if (nb >= npb) return false;
                c.b_idx = nb;
                lo = nb * pl.block_size;
            }
            int hi = std::min((c.b_idx + 1) * pl.block_size, np);
            auto dit = std::lower_bound(pl.doc_ids.begin() + lo, pl.doc_ids.begin() + hi, target);
            int npos = static_cast<int>(dit - pl.doc_ids.begin());
            if (npos >= np) return false;
            c.pos = npos;
            c.cur_doc = pl.doc_ids[npos];
            return true;
        };

        auto seek_block = [&](const Cursor& c, int32_t target, float& ub_out, int32_t& end_out) {
            const auto& pl = *c.pl;
            int nb = c.b_idx;
            if (pl.block_max_doc[nb] < target) {
                auto it = std::lower_bound(pl.block_max_doc.begin() + nb,
                                           pl.block_max_doc.end(), target);
                nb = static_cast<int>(it - pl.block_max_doc.begin());
                if (nb >= static_cast<int>(pl.block_max_doc.size())) {
                    ub_out = 0.0f;
                    end_out = n_docs;
                    return;
                }
            }
            ub_out = c.aqw * pl.block_max_w[nb];
            end_out = pl.block_max_doc[nb];
        };

        while (!cursors.empty()) {
            // Insertion sort on tiny cursor array (typically 3-6 cursors!)
            for (size_t i = 1; i < cursors.size(); ++i) {
                Cursor key = cursors[i];
                size_t j = i;
                while (j > 0 && cursors[j - 1].cur_doc > key.cur_doc) {
                    cursors[j] = cursors[j - 1];
                    --j;
                }
                cursors[j] = key;
            }

            int g_min = cursors[0].cur_doc / B;
            float acc = oma * suffix_dense_buf[g_min];
            int p_idx = -1;
            int n_cur = static_cast<int>(cursors.size());
            for (int i = 0; i < n_cur; ++i) {
                acc += cursors[i].list_ub;
                if (acc >= theta) {
                    p_idx = i;
                    break;
                }
            }
            if (p_idx == -1) break;

            int32_t pivot = cursors[p_idx].cur_doc;
            while (p_idx + 1 < n_cur && cursors[p_idx + 1].cur_doc == pivot) ++p_idx;

            int g_p = pivot / B;
            int32_t g_p_end = bounds.b_end[g_p];
            float dense_block_ub = oma * u_dense_buf[g_p];

            // Fast doc-block rejection
            if (total_sparse_ub + dense_block_ub < theta) {
                int32_t nxt = g_p_end + 1;
                int w = 0;
                for (int i = 0; i < n_cur; ++i) {
                    if (advance_geq(cursors[i], nxt)) cursors[w++] = cursors[i];
                }
                cursors.resize(w);
                continue;
            }

            // Block-max refinement
            float bm_sparse_ub = 0.0f;
            int32_t min_bend = g_p_end;
            for (int i = 0; i <= p_idx; ++i) {
                float cub;
                int32_t cbend;
                seek_block(cursors[i], pivot, cub, cbend);
                bm_sparse_ub += cub;
                if (cbend < min_bend) min_bend = cbend;
            }

            if (bm_sparse_ub + dense_block_ub < theta) {
                int32_t d_next = min_bend + 1;
                if (p_idx + 1 < n_cur && cursors[p_idx + 1].cur_doc < d_next) {
                    d_next = cursors[p_idx + 1].cur_doc;
                }
                if (d_next <= pivot) d_next = pivot + 1;
                int w = 0;
                for (int i = 0; i < n_cur; ++i) {
                    if (i <= p_idx) {
                        if (advance_geq(cursors[i], d_next)) cursors[w++] = cursors[i];
                    } else {
                        cursors[w++] = cursors[i];
                    }
                }
                cursors.resize(w);
                continue;
            }

            if (cursors[0].cur_doc == pivot) {
                if (visited_stamp[pivot] != cur_stamp) {
                    float sp = 0.0f;
                    for (int i = 0; i <= p_idx; ++i) {
                        sp += cursors[i].aqw * cursors[i].pl->weights[cursors[i].pos];
                    }
                    float dn = dot_avx512_f32(&dense[static_cast<size_t>(pivot) * dim], qd, dim);
                    float sc = sp + oma * dn;
                    visited_stamp[pivot] = cur_stamp;
                    stats.docs_scored++;
                    if (static_cast<int>(heap.size()) < k || sc >= theta) heap_push(sc, pivot);
                }
                int32_t nxt = pivot + 1;
                int w = 0;
                for (int i = 0; i < n_cur; ++i) {
                    if (i <= p_idx) {
                        if (advance_geq(cursors[i], nxt)) cursors[w++] = cursors[i];
                    } else {
                        cursors[w++] = cursors[i];
                    }
                }
                cursors.resize(w);
            } else {
                int w = 0;
                for (int i = 0; i < n_cur; ++i) {
                    if (i < p_idx && cursors[i].cur_doc < pivot) {
                        if (advance_geq(cursors[i], pivot)) cursors[w++] = cursors[i];
                    } else {
                        cursors[w++] = cursors[i];
                    }
                }
                cursors.resize(w);
            }
        }

        // Step 3: Phase 2 Certified Dense-Only Closure over D \ D_q
        if (oma > 0.0f || static_cast<int>(heap.size()) < k) {
            cand_blocks.clear();
            for (int g = 0; g < M; ++g) {
                if (oma * u_dense_buf[g] >= theta) cand_blocks.push_back(g);
            }
            std::sort(cand_blocks.begin(), cand_blocks.end(),
                      [&](int a, int b) { return u_dense_buf[a] > u_dense_buf[b]; });
            for (int g : cand_blocks) {
                if (oma * u_dense_buf[g] < theta) break;
                int lo = bounds.b_start[g];
                int hi = bounds.b_end[g] + 1;
                for (int d = lo; d < hi; ++d) {
                    if (visited_stamp[d] == cur_stamp) continue;
                    float sc = oma * dot_avx512_f32(&dense[static_cast<size_t>(d) * dim], qd, dim);
                    stats.docs_scored++;
                    if (static_cast<int>(heap.size()) < k || sc >= theta) heap_push(sc, d);
                }
            }
        }

        std::sort(heap.begin(), heap.end(), [](const Hit& a, const Hit& b) { return a > b; });
        return heap;
    }
};

// =============================================================================
// Benchmark Harness (N = 10K and N = 100K, Exactness Verification)
// =============================================================================

static void run_scale(int n_docs, int n_clusters, int n_queries, const std::string& regime) {
    std::cout << "\n========================================================================================\n";
    std::cout << "C++20 AVX-512 BENCHMARK | REGIME=" << regime << " | N=" << n_docs
              << " | Q=" << n_queries << " | dim=128 | B=64 | K=" << n_clusters << "\n";
    std::cout << "========================================================================================\n";

    auto t_gen0 = std::chrono::steady_clock::now();
    Corpus corpus = generate_corpus(regime, n_docs, 4000, 128, 64, n_queries, 42);
    std::vector<int32_t> perm = build_coclustered_perm(corpus, n_clusters, 42);
    HybridEngine engine;
    engine.build(corpus, perm, 64);
    auto t_gen1 = std::chrono::steady_clock::now();
    double build_s = std::chrono::duration<double>(t_gen1 - t_gen0).count();
    std::cout << "Index built in " << std::fixed << std::setprecision(2) << build_s << " s\n\n";

    std::printf("%-5s %-4s %-18s %9s %9s %9s %9s %9s %8s\n",
                "alpha", "k", "Method", "SkipRate", "P50(ms)", "P95(ms)", "BF_P50", "Speedup", "ExactRec");

    struct MethodSpec {
        std::string name;
        BlockBounds::Mode mode;
        bool use_warm;
    };
    std::vector<MethodSpec> methods = {
        {"trivial", BlockBounds::Mode::Trivial, false},
        {"ball_mean", BlockBounds::Mode::BallMean, false},
        {"ball_meb_int8", BlockBounds::Mode::BallMEB_INT8, false},
        {"min_env_int8", BlockBounds::Mode::MinEnv_INT8, false},
        {"min_env_int8+W", BlockBounds::Mode::MinEnv_INT8, true},
    };

    const float alphas[] = {0.1f, 0.3f, 0.5f, 0.7f, 0.9f};
    const int ks[] = {10, 100};

    for (int k : ks) {
        int W = std::max(1, (k + 63) / 64); // W=1 for k=10, W=2 for k=100
        for (float alpha : alphas) {
            // Brute-force ground truth + latency
            std::vector<std::vector<Hit>> gt(n_queries);
            std::vector<double> bf_lats(n_queries);
            for (int qi = 0; qi < n_queries; ++qi) {
                auto t0 = std::chrono::steady_clock::now();
                gt[qi] = engine.search_bruteforce(corpus.q_sparse[qi], &corpus.q_dense[static_cast<size_t>(qi) * 128], alpha, k);
                auto t1 = std::chrono::steady_clock::now();
                bf_lats[qi] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            std::sort(bf_lats.begin(), bf_lats.end());
            double bf_p50 = bf_lats[n_queries / 2];

            for (const auto& m : methods) {
                std::vector<double> lats(n_queries);
                int64_t total_scored = 0;
                int exact_ok = 0;
                SearchStats st;
                int warm = m.use_warm ? W : 0;

                for (int qi = 0; qi < n_queries; ++qi) {
                    auto t0 = std::chrono::steady_clock::now();
                    auto res = engine.search_hybrid_bmw(
                        corpus.q_sparse[qi], &corpus.q_dense[static_cast<size_t>(qi) * 128],
                        alpha, k, m.mode, warm, st);
                    auto t1 = std::chrono::steady_clock::now();
                    lats[qi] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    total_scored += st.docs_scored;

                    // Verify 100.0% exact top-k recall (score tol 1e-4 for FP32 FMA vs scalar order)
                    bool ok = (static_cast<int>(res.size()) == k);
                    for (int r = 0; ok && r < k; ++r) {
                        if (std::abs(res[r].score - gt[qi][r].score) > 1e-4f) ok = false;
                    }
                    if (!ok) {
                        std::cerr << "EXACTNESS FAILURE: N=" << n_docs << " alpha=" << alpha
                                  << " k=" << k << " method=" << m.name << " q=" << qi << "\n";
                        std::exit(1);
                    }
                    exact_ok++;
                }

                std::sort(lats.begin(), lats.end());
                double p50 = lats[n_queries / 2];
                double p95 = lats[static_cast<int>(0.95 * (n_queries - 1))];
                double skip = 1.0 - static_cast<double>(total_scored) / (static_cast<double>(n_queries) * n_docs);
                double speedup = bf_p50 / p50;

                std::printf("%5.1f %4d %-18s %8.2f%% %9.3f %9.3f %9.3f %8.2fx %7.1f%%\n",
                            alpha, k, m.name.c_str(), skip * 100.0, p50, p95, bf_p50, speedup,
                            100.0 * exact_ok / n_queries);
            }
        }
    }
}

int main() {
    run_scale(10000, 128, 100, "correlated");
    run_scale(100000, 512, 50, "correlated");
    run_scale(100000, 512, 50, "orthogonal");
    return 0;
}
