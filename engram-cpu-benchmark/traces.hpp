#pragma once

#include "engram_core.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

namespace engram {

struct TraceData {
    std::string name;
    int batch_size = 1;
    int steps = 0; // number of decode steps (each step has batch_size tokens)
    std::vector<TokenWindowBatch> batches;
};

// Fast Zipfian sampler using precomputed CDF + binary search (exact Zipf(alpha, V))
struct ZipfSampler {
    std::vector<double> cdf;
    uint32_t vocab_size = 0;

    void init(uint32_t V, double alpha) {
        vocab_size = V;
        cdf.resize(V);
        double sum = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1), alpha);
            cdf[i] = sum;
        }
        double inv = 1.0 / sum;
        for (uint32_t i = 0; i < V; ++i) {
            cdf[i] *= inv;
        }
        cdf[V - 1] = 1.0;
    }

    uint32_t sample(uint64_t& rng) const {
        double u = static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        return static_cast<uint32_t>(it - cdf.begin());
    }
};

// Generates realistic traces for decode batches of size B across `num_steps` steps:
// 1. "zipf_prose": Independent prose/code streams with Zipf(alpha=1.10) vocabulary +
//    Markovian frequent-phrase continuation (models natural English/code n-gram locality).
// 2. "repeated_turn": Multi-turn dialogue / agentic batch where sequences share common
//    system/tool-call phrases and repeat prior-turn n-grams across the batch.
// 3. "uniform_ctrl": Uniform-random shuffled tokens in [0, 128000) (zero locality control).
inline TraceData generate_trace(
    const std::string& kind,
    int batch_size,
    int num_steps,
    uint32_t vocab_size = 128000,
    uint64_t seed = 1337
) {
    TraceData td;
    td.name = kind;
    td.batch_size = batch_size;
    td.steps = num_steps;
    td.batches.resize(num_steps);

    uint64_t rng = seed ^ (static_cast<uint64_t>(batch_size) * 0x9e3779b97f4a7c15ULL);

    // Pre-generate a pool of 256 hot 4-gram phrases (models common English/code idioms like
    // " of the ", " in the ", "\n    return ", "```python\n", JSON keys, etc.)
    constexpr int NUM_HOT_PHRASES = 256;
    std::vector<std::array<uint32_t, 4>> hot_phrases(NUM_HOT_PHRASES);
    for (int i = 0; i < NUM_HOT_PHRASES; ++i) {
        for (int k = 0; k < 4; ++k) {
            hot_phrases[i][k] = static_cast<uint32_t>(splitmix64(rng) % 512);
        }
    }

    // Shared multi-turn prompt/dialogue template (128 tokens) for repeated_turn
    std::vector<uint32_t> shared_turn(128);
    for (int i = 0; i < 128; ++i) {
        shared_turn[i] = static_cast<uint32_t>(splitmix64(rng) % 4096);
    }

    ZipfSampler zipf;
    if (kind != "uniform_ctrl") {
        zipf.init(vocab_size, 1.12);
    }

    // Maintain rolling 4-token history per sequence in batch
    std::vector<std::array<uint32_t, MAX_NGRAM>> hist(batch_size, {PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID});
    std::vector<int> phrase_id(batch_size, -1);
    std::vector<int> phrase_pos(batch_size, 0);

    for (int step = 0; step < num_steps; ++step) {
        TokenWindowBatch& wb = td.batches[step];
        wb.num_tokens = batch_size;
        wb.window.resize(batch_size);
        wb.valid.assign(batch_size, 1);

        for (int b = 0; b < batch_size; ++b) {
            uint32_t tok = 0;
            if (kind == "uniform_ctrl") {
                tok = static_cast<uint32_t>(splitmix64(rng) % vocab_size);
            } else if (kind == "zipf_prose") {
                // 30% chance to emit a hot 4-gram phrase (models natural prose/code bigram/trigram/4-gram Zipf)
                if (phrase_id[b] >= 0) {
                    tok = hot_phrases[phrase_id[b]][phrase_pos[b]++];
                    if (phrase_pos[b] >= 4) phrase_id[b] = -1;
                } else {
                    uint64_t r = splitmix64(rng) % 100;
                    if (r < 32) {
                        // Zipf-weighted hot phrase selection (top 32 phrases are much more frequent)
                        int pid = static_cast<int>((splitmix64(rng) % 100 < 65)
                                                   ? (splitmix64(rng) % 32)
                                                   : (splitmix64(rng) % NUM_HOT_PHRASES));
                        phrase_id[b] = pid;
                        phrase_pos[b] = 1;
                        tok = hot_phrases[pid][0];
                    } else {
                        tok = zipf.sample(rng);
                    }
                }
            } else if (kind == "repeated_turn") {
                // Multi-turn dialogue / agentic batch: 65% of sequences step through synchronized
                // shared system/turn boilerplate or hot tool-call templates, 35% diverge with Zipf prose
                bool in_shared = ((step % 128) < 84) && ((b % 10) < 7);
                if (in_shared) {
                    tok = shared_turn[step % 128];
                } else if (phrase_id[b] >= 0) {
                    tok = hot_phrases[phrase_id[b]][phrase_pos[b]++];
                    if (phrase_pos[b] >= 4) phrase_id[b] = -1;
                } else {
                    uint64_t r = splitmix64(rng) % 100;
                    if (r < 45) {
                        int pid = static_cast<int>(splitmix64(rng) % 24);
                        phrase_id[b] = pid;
                        phrase_pos[b] = 1;
                        tok = hot_phrases[pid][0];
                    } else {
                        tok = zipf.sample(rng);
                    }
                }
            }

            // Shift rolling history: [0]=cur, [1]=t-1, [2]=t-2, [3]=t-3
            hist[b][3] = hist[b][2];
            hist[b][2] = hist[b][1];
            hist[b][1] = hist[b][0];
            hist[b][0] = tok;
            wb.window[b] = hist[b];
        }
    }

    return td;
}

} // namespace engram
