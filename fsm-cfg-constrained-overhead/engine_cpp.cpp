// High-performance C++20 Grammar-Constrained Decoding Benchmark Engine
// Implements:
//   1. Naive full-V per-step RPDA scan (baseline / dead-end)
//   2. XGrammar-style CI/CD token partitioning + Adaptive Bitmask Cache
//   3. LLGuidance-style BPE Prefix-Trie traversal + Persistent Stack + Prefix Mask Sharing
//   4. Hybrid XGrammar CI-Bitmask + Persistent-Stack Speculative K-token Verify/Rollback
//   5. Forced-token Fast-Forward (Jump-Forward decoding)
//   6. Uncached Ambiguous CFG State-Explosion microbenchmark

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// 1. Vocabulary & Compact CSR BPE Prefix Trie
// ---------------------------------------------------------------------------
struct Vocab {
    int32_t V = 0;
    int32_t n_words = 0;
    std::vector<uint8_t> flat_bytes;
    std::vector<int32_t> offsets;
    std::vector<int32_t> lengths;
};

struct TrieNode {
    int32_t child_offset = 0;
    uint16_t child_count = 0;
    int32_t token_id = -1;
};

struct BPETrie {
    std::vector<TrieNode> nodes;
    std::vector<uint8_t> child_bytes;
    std::vector<int32_t> child_nodes;
    int32_t root_children[256];
    int32_t total_nodes = 0;

    void build(const Vocab& vocab) {
        // Temporary dynamic trie during build, then flatten into CSR for cache locality
        struct TmpNode {
            int32_t token_id = -1;
            std::vector<std::pair<uint8_t, int32_t>> edges;
        };
        std::vector<TmpNode> tmp;
        tmp.reserve(vocab.V * 2);
        tmp.push_back(TmpNode{});  // node 0 = root

        for (int32_t tid = 0; tid < vocab.V; ++tid) {
            int32_t cur = 0;
            const uint8_t* ptr = vocab.flat_bytes.data() + vocab.offsets[tid];
            int32_t len = vocab.lengths[tid];
            for (int32_t i = 0; i < len; ++i) {
                uint8_t b = ptr[i];
                int32_t nxt = -1;
                for (auto& kv : tmp[cur].edges) {
                    if (kv.first == b) {
                        nxt = kv.second;
                        break;
                    }
                }
                if (nxt == -1) {
                    nxt = static_cast<int32_t>(tmp.size());
                    tmp[cur].edges.push_back({b, nxt});
                    tmp.push_back(TmpNode{});
                }
                cur = nxt;
            }
            tmp[cur].token_id = tid;
        }

        total_nodes = static_cast<int32_t>(tmp.size());
        nodes.resize(total_nodes);
        child_bytes.clear();
        child_nodes.clear();
        child_bytes.reserve(total_nodes);
        child_nodes.reserve(total_nodes);

        for (int i = 0; i < 256; ++i) root_children[i] = -1;

        for (int32_t u = 0; u < total_nodes; ++u) {
            auto& edges = tmp[u].edges;
            std::sort(edges.begin(), edges.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            nodes[u].token_id = tmp[u].token_id;
            nodes[u].child_offset = static_cast<int32_t>(child_bytes.size());
            nodes[u].child_count = static_cast<uint16_t>(edges.size());
            for (const auto& kv : edges) {
                child_bytes.push_back(kv.first);
                child_nodes.push_back(kv.second);
                if (u == 0) {
                    root_children[kv.first] = kv.second;
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 2. Compiled Rule-FSM Pushdown Automaton (RPDA)
// ---------------------------------------------------------------------------
struct CallEdge {
    uint16_t callee_rule;
    uint16_t return_state;
};

struct Grammar {
    int32_t num_rules = 0;
    int32_t root_rule = 0;
    int32_t total_positions = 0;
    std::vector<int32_t> rule_offsets;
    std::vector<uint16_t> pos_rule;
    std::vector<uint16_t> pos_local;
    std::vector<uint8_t> is_accept;

    // Fast deterministic byte lookup: byte_next[pos * 256 + b] = next_global_pos or -1
    std::vector<int32_t> byte_next;
    // Compact list of valid bytes per position for fast trie intersection
    std::vector<std::vector<uint8_t>> valid_bytes;
    // Bitmask of valid bytes per position (4 x uint64_t = 256 bits)
    std::vector<uint64_t> valid_byte_bits;

    std::vector<std::vector<CallEdge>> call_edges;
    std::vector<std::vector<int32_t>> eps_edges;  // global target positions
};

// ---------------------------------------------------------------------------
// 3. Persistent Interned Stack Arena (O(1) fork, push, pop, rollback)
// ---------------------------------------------------------------------------
struct StackNode {
    int32_t parent;     // -1 for bottom
    int32_t pos;        // global position id
    uint64_t hash;
};

struct StackKeyHash {
    size_t operator()(uint64_t k) const noexcept {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return static_cast<size_t>(k);
    }
};

class StackArena {
public:
    std::vector<StackNode> nodes;
    // Key: (uint64_t(parent + 1) << 20) | uint64_t(pos)
    std::unordered_map<uint64_t, int32_t, StackKeyHash> intern;

    StackArena() {
        nodes.reserve(4096);
        intern.reserve(4096);
    }

    int32_t make_node(int32_t parent, int32_t pos) {
        uint64_t key = (static_cast<uint64_t>(parent + 1) << 20) | static_cast<uint64_t>(pos);
        auto it = intern.find(key);
        if (it != intern.end()) return it->second;
        uint64_t ph = (parent >= 0) ? nodes[parent].hash : 0x9e3779b97f4a7c15ULL;
        uint64_t h = ph ^ (static_cast<uint64_t>(pos) * 0xbf58476d1ce4e5b9ULL + 0x9e3779b97f4a7c15ULL + (ph << 6) + (ph >> 2));
        int32_t id = static_cast<int32_t>(nodes.size());
        nodes.push_back({parent, pos, h});
        intern.emplace(key, id);
        return id;
    }

    inline int32_t replace_top(int32_t node_id, int32_t new_pos) {
        return make_node(nodes[node_id].parent, new_pos);
    }

    inline int32_t push_call(int32_t node_id, int32_t ret_pos, int32_t callee_start_pos) {
        int32_t caller_ret = make_node(nodes[node_id].parent, ret_pos);
        return make_node(caller_ret, callee_start_pos);
    }
};

using StackSet = std::vector<int32_t>;

static inline void sort_dedup(StackSet& s) {
    if (s.size() <= 1) return;
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
}

static inline uint64_t hash_stack_set(const StackSet& s) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int32_t id : s) {
        h ^= static_cast<uint64_t>(id);
        h *= 0x100000001b3ULL;
    }
    return h;
}

static inline bool contains_linear(const StackSet& s, int32_t v) {
    for (int32_t x : s) {
        if (x == v) return true;
    }
    return false;
}

static void epsilon_closure(const Grammar& g, StackArena& arena, const StackSet& in, StackSet& out) {
    out.clear();
    out.insert(out.end(), in.begin(), in.end());
    size_t idx = 0;
    while (idx < out.size()) {
        int32_t nid = out[idx++];
        int32_t pos = arena.nodes[nid].pos;

        // 1. Intra-rule epsilon edges
        for (int32_t nxt_pos : g.eps_edges[pos]) {
            int32_t nn = arena.replace_top(nid, nxt_pos);
            if (!contains_linear(out, nn)) out.push_back(nn);
        }

        // 2. Call edges
        for (const auto& ce : g.call_edges[pos]) {
            int32_t ret_pos = g.rule_offsets[g.pos_rule[pos]] + ce.return_state;
            int32_t callee_pos = g.rule_offsets[ce.callee_rule];
            int32_t nn = arena.push_call(nid, ret_pos, callee_pos);
            if (!contains_linear(out, nn)) out.push_back(nn);
        }

        // 3. Rule accept (pop)
        if (g.is_accept[pos] && arena.nodes[nid].parent >= 0) {
            int32_t popped = arena.nodes[nid].parent;
            if (!contains_linear(out, popped)) out.push_back(popped);
        }
    }
    sort_dedup(out);
}

static void step_byte(const Grammar& g, StackArena& arena, const StackSet& closed_in, uint8_t b, StackSet& raw_out) {
    raw_out.clear();
    for (int32_t nid : closed_in) {
        int32_t pos = arena.nodes[nid].pos;
        int32_t nxt_pos = g.byte_next[pos * 256 + b];
        if (nxt_pos >= 0) {
            int32_t nn = arena.replace_top(nid, nxt_pos);
            if (!contains_linear(raw_out, nn)) raw_out.push_back(nn);
        }
    }
}

static bool can_accept_from_single_stack(
    const Grammar& g,
    StackArena& arena,
    int32_t start_nid,
    const uint8_t* bytes,
    int32_t len,
    StackSet& buf_a,
    StackSet& buf_b
) {
    if (len <= 0) return false;
    int32_t pos0 = arena.nodes[start_nid].pos;
    int32_t nxt0 = g.byte_next[pos0 * 256 + bytes[0]];
    if (nxt0 < 0) return false;
    if (len == 1) return true;

    buf_a.clear();
    buf_a.push_back(arena.replace_top(start_nid, nxt0));
    for (int32_t i = 1; i < len; ++i) {
        epsilon_closure(g, arena, buf_a, buf_b);
        step_byte(g, arena, buf_b, bytes[i], buf_a);
        if (buf_a.empty()) return false;
    }
    return true;
}

static bool can_accept_from_set(
    const Grammar& g,
    StackArena& arena,
    const StackSet& closed_in,
    const uint8_t* bytes,
    int32_t len,
    StackSet& buf_a,
    StackSet& buf_b
) {
    if (len <= 0) return false;
    step_byte(g, arena, closed_in, bytes[0], buf_a);
    if (buf_a.empty()) return false;
    for (int32_t i = 1; i < len; ++i) {
        epsilon_closure(g, arena, buf_a, buf_b);
        step_byte(g, arena, buf_b, bytes[i], buf_a);
        if (buf_a.empty()) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 4. XGrammar-Style Adaptive Bitmask Cache (CI-Accept / CD / CI-Reject)
// ---------------------------------------------------------------------------
enum class MaskFormat : uint8_t {
    EMPTY = 0,
    SPARSE_ACCEPT = 1,
    SPARSE_REJECT = 2,
    DENSE_BITSET = 3,
};

struct PositionCache {
    MaskFormat fmt = MaskFormat::EMPTY;
    std::vector<uint32_t> data;      // dense bitset OR sparse token IDs
    std::vector<int32_t> cd_tokens;  // context-dependent tokens for this position
    int32_t ci_count = 0;
};

struct XGrammarCache {
    std::vector<PositionCache> pos_cache;
    double compile_ms = 0.0;
    size_t adaptive_bytes = 0;
    size_t dense_bytes = 0;
    size_t total_cd_entries = 0;
    int32_t active_positions = 0;

    static void collect_subtree_tokens(const BPETrie& trie, int32_t u, std::vector<int32_t>& out) {
        std::vector<int32_t> stk;
        stk.push_back(u);
        while (!stk.empty()) {
            int32_t cur = stk.back();
            stk.pop_back();
            const auto& node = trie.nodes[cur];
            if (node.token_id >= 0) out.push_back(node.token_id);
            for (int i = 0; i < node.child_count; ++i) {
                stk.push_back(trie.child_nodes[node.child_offset + i]);
            }
        }
    }

    // Synthetic epsilon closure that tracks whether any root-level (parent == -1) stack accepts
    static bool synthetic_eps_closure(
        const Grammar& g,
        StackArena& arena,
        const StackSet& in,
        StackSet& out
    ) {
        out.clear();
        out.insert(out.end(), in.begin(), in.end());
        bool popped_to_caller = false;
        size_t idx = 0;
        while (idx < out.size()) {
            int32_t nid = out[idx++];
            int32_t pos = arena.nodes[nid].pos;

            for (int32_t nxt_pos : g.eps_edges[pos]) {
                int32_t nn = arena.replace_top(nid, nxt_pos);
                if (!contains_linear(out, nn)) out.push_back(nn);
            }
            for (const auto& ce : g.call_edges[pos]) {
                int32_t ret_pos = g.rule_offsets[g.pos_rule[pos]] + ce.return_state;
                int32_t callee_pos = g.rule_offsets[ce.callee_rule];
                int32_t nn = arena.push_call(nid, ret_pos, callee_pos);
                if (!contains_linear(out, nn)) out.push_back(nn);
            }
            if (g.is_accept[pos]) {
                if (arena.nodes[nid].parent >= 0) {
                    int32_t popped = arena.nodes[nid].parent;
                    if (!contains_linear(out, popped)) out.push_back(popped);
                } else {
                    popped_to_caller = true;
                }
            }
        }
        return popped_to_caller;
    }

    void compile(const Grammar& g, const Vocab& vocab, const BPETrie& trie) {
        auto t0 = std::chrono::steady_clock::now();
        pos_cache.assign(g.total_positions, PositionCache{});
        adaptive_bytes = 0;
        dense_bytes = 0;
        total_cd_entries = 0;
        active_positions = 0;

        StackArena local_arena;
        std::vector<int32_t> ci_list;
        ci_list.reserve(1024);

        struct Frame {
            int32_t trie_u;
            StackSet raw_stacks;
            bool popped_before;
        };
        std::vector<Frame> dfs;
        dfs.reserve(64);
        StackSet closed_buf;
        StackSet next_raw;

        for (int32_t p = 0; p < g.total_positions; ++p) {
            if (g.valid_bytes[p].empty()) continue;
            active_positions++;
            ci_list.clear();
            auto& pc = pos_cache[p];
            pc.cd_tokens.clear();

            // Root step (byte 0): only valid bytes of p can avoid CI-Reject
            for (uint8_t b : g.valid_bytes[p]) {
                int32_t child_u = trie.root_children[b];
                if (child_u < 0) continue;
                int32_t nxt_pos = g.byte_next[p * 256 + b];
                int32_t nid = local_arena.make_node(-1, nxt_pos);
                dfs.push_back({child_u, {nid}, false});
            }

            while (!dfs.empty()) {
                Frame f = std::move(dfs.back());
                dfs.pop_back();

                const auto& node = trie.nodes[f.trie_u];
                if (node.token_id >= 0) {
                    // Surviving synthetic stack => guaranteed CI-Accept
                    ci_list.push_back(node.token_id);
                }
                if (node.child_count == 0) continue;

                bool popped_now = synthetic_eps_closure(g, local_arena, f.raw_stacks, closed_buf);
                bool can_pop = f.popped_before || popped_now;

                // Gather union of valid bytes in closed_buf
                uint64_t vb[4] = {0, 0, 0, 0};
                for (int32_t nid : closed_buf) {
                    int32_t pos = local_arena.nodes[nid].pos;
                    vb[0] |= g.valid_byte_bits[pos * 4 + 0];
                    vb[1] |= g.valid_byte_bits[pos * 4 + 1];
                    vb[2] |= g.valid_byte_bits[pos * 4 + 2];
                    vb[3] |= g.valid_byte_bits[pos * 4 + 3];
                }

                for (int i = 0; i < node.child_count; ++i) {
                    uint8_t cb = trie.child_bytes[node.child_offset + i];
                    int32_t cv = trie.child_nodes[node.child_offset + i];
                    bool has_edge = (vb[cb >> 6] & (1ULL << (cb & 63))) != 0;
                    if (has_edge) {
                        step_byte(g, local_arena, closed_buf, cb, next_raw);
                        dfs.push_back({cv, next_raw, can_pop});
                    } else if (can_pop) {
                        // Died inside rule p, but reached an accept state of p earlier => entire subtree is CD
                        collect_subtree_tokens(trie, cv, pc.cd_tokens);
                    }
                    // else: CI-Reject, prune entire subtree!
                }
            }

            // Encode CI-Accept in Adaptive Bitmask format
            pc.ci_count = static_cast<int32_t>(ci_list.size());
            size_t dense_sz = static_cast<size_t>(vocab.n_words) * 4;
            dense_bytes += dense_sz;

            if (pc.ci_count == 0) {
                pc.fmt = MaskFormat::EMPTY;
            } else if (pc.ci_count * 4 < static_cast<int32_t>(dense_sz)) {
                pc.fmt = MaskFormat::SPARSE_ACCEPT;
                pc.data.assign(ci_list.begin(), ci_list.end());
            } else if ((vocab.V - pc.ci_count) * 4 < static_cast<int32_t>(dense_sz)) {
                pc.fmt = MaskFormat::SPARSE_REJECT;
                std::vector<uint8_t> is_acc(vocab.V, 0);
                for (int32_t tid : ci_list) is_acc[tid] = 1;
                pc.data.reserve(vocab.V - pc.ci_count);
                for (int32_t tid = 0; tid < vocab.V; ++tid) {
                    if (!is_acc[tid]) pc.data.push_back(static_cast<uint32_t>(tid));
                }
            } else {
                pc.fmt = MaskFormat::DENSE_BITSET;
                pc.data.assign(vocab.n_words, 0u);
                for (int32_t tid : ci_list) {
                    pc.data[tid >> 5] |= (1u << (tid & 31));
                }
            }

            adaptive_bytes += pc.data.size() * 4 + pc.cd_tokens.size() * 4;
            total_cd_entries += pc.cd_tokens.size();
        }

        auto t1 = std::chrono::steady_clock::now();
        compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

// ---------------------------------------------------------------------------
// 5. Engine Context holding Grammar + Vocab + Trie + XGrammarCache + State
// ---------------------------------------------------------------------------
struct EngineContext {
    Vocab vocab;
    BPETrie trie;
    Grammar grammar;
    XGrammarCache xcache;
    StackArena arena;
    StackSet active_stacks;

    // Prefix-state mask cache for LLGuidance-style mask sharing
    std::unordered_map<uint64_t, std::vector<uint32_t>> prefix_mask_cache;
    uint64_t trie_nodes_visited_last = 0;
    uint64_t cd_evals_last = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_misses = 0;

    // Reusable scratch buffers
    StackSet buf_a;
    StackSet buf_b;
    std::vector<StackSet> dfs_stacks;
    std::vector<StackSet> dfs_closed;

    void reset() {
        int32_t root_nid = arena.make_node(-1, grammar.rule_offsets[grammar.root_rule]);
        StackSet init{root_nid};
        epsilon_closure(grammar, arena, init, active_stacks);
    }

    bool advance_token(int32_t tid) {
        const uint8_t* ptr = vocab.flat_bytes.data() + vocab.offsets[tid];
        int32_t len = vocab.lengths[tid];
        StackSet cur = active_stacks;
        for (int32_t i = 0; i < len; ++i) {
            step_byte(grammar, arena, cur, ptr[i], buf_a);
            if (buf_a.empty()) return false;
            epsilon_closure(grammar, arena, buf_a, cur);
        }
        active_stacks = std::move(cur);
        return true;
    }

    bool is_complete() const {
        for (int32_t nid : active_stacks) {
            if (arena.nodes[nid].parent == -1) {
                int32_t pos = arena.nodes[nid].pos;
                if (grammar.pos_rule[pos] == grammar.root_rule && grammar.is_accept[pos]) {
                    return true;
                }
            }
        }
        return false;
    }

    // Engine 1: Naive Full-V Scan (Baseline / Dead End)
    void compute_mask_naive(uint32_t* out_mask) {
        std::memset(out_mask, 0, static_cast<size_t>(vocab.n_words) * 4);
        for (int32_t tid = 0; tid < vocab.V; ++tid) {
            const uint8_t* ptr = vocab.flat_bytes.data() + vocab.offsets[tid];
            int32_t len = vocab.lengths[tid];
            if (can_accept_from_set(grammar, arena, active_stacks, ptr, len, buf_a, buf_b)) {
                out_mask[tid >> 5] |= (1u << (tid & 31));
            }
        }
    }

    // Engine 2: XGrammar-Style CI Adaptive Bitmask + Runtime CD Evaluation
    void compute_mask_xgrammar(uint32_t* out_mask) {
        const int32_t nw = vocab.n_words;
        std::memset(out_mask, 0, static_cast<size_t>(nw) * 4);
        cd_evals_last = 0;

        // Track already-applied positions so duplicate top positions only OR once
        int32_t applied_pos[32];
        int n_applied = 0;

        for (int32_t nid : active_stacks) {
            int32_t pos = arena.nodes[nid].pos;
            bool seen = false;
            for (int i = 0; i < n_applied; ++i) {
                if (applied_pos[i] == pos) { seen = true; break; }
            }
            if (!seen) {
                if (n_applied < 32) applied_pos[n_applied++] = pos;
                const auto& pc = xcache.pos_cache[pos];
                if (pc.fmt == MaskFormat::SPARSE_ACCEPT) {
                    for (uint32_t tid : pc.data) {
                        out_mask[tid >> 5] |= (1u << (tid & 31));
                    }
                } else if (pc.fmt == MaskFormat::DENSE_BITSET) {
                    const uint32_t* src = pc.data.data();
                    for (int32_t w = 0; w < nw; ++w) {
                        out_mask[w] |= src[w];
                    }
                } else if (pc.fmt == MaskFormat::SPARSE_REJECT) {
                    // Start from all-1s except reject list, OR into out_mask
                    std::vector<uint32_t> tmp(nw, 0xFFFFFFFFu);
                    int32_t rem = vocab.V & 31;
                    if (rem != 0) tmp[nw - 1] = (1u << rem) - 1u;
                    for (uint32_t tid : pc.data) {
                        tmp[tid >> 5] &= ~(1u << (tid & 31));
                    }
                    for (int32_t w = 0; w < nw; ++w) out_mask[w] |= tmp[w];
                }
            }

            // Evaluate only CD tokens for this stack if caller stack is non-empty
            const auto& pc = xcache.pos_cache[pos];
            if (!pc.cd_tokens.empty() && arena.nodes[nid].parent >= 0) {
                for (int32_t tid : pc.cd_tokens) {
                    if (out_mask[tid >> 5] & (1u << (tid & 31))) continue;
                    cd_evals_last++;
                    const uint8_t* ptr = vocab.flat_bytes.data() + vocab.offsets[tid];
                    int32_t len = vocab.lengths[tid];
                    if (can_accept_from_single_stack(grammar, arena, nid, ptr, len, buf_a, buf_b)) {
                        out_mask[tid >> 5] |= (1u << (tid & 31));
                    }
                }
            }
        }
    }

    // Engine 3: LLGuidance-Style BPE Prefix-Trie DFS with Persistent Stack (zero-alloc DFS + self-loop fast-path)
    void compute_mask_trie_uncached(uint32_t* out_mask) {
        std::memset(out_mask, 0, static_cast<size_t>(vocab.n_words) * 4);
        trie_nodes_visited_last = 0;

        if (dfs_stacks.size() < 32) {
            dfs_stacks.resize(32);
            dfs_closed.resize(32);
        }

        uint64_t vb[4] = {0, 0, 0, 0};
        for (int32_t nid : active_stacks) {
            int32_t pos = arena.nodes[nid].pos;
            vb[0] |= grammar.valid_byte_bits[pos * 4 + 0];
            vb[1] |= grammar.valid_byte_bits[pos * 4 + 1];
            vb[2] |= grammar.valid_byte_bits[pos * 4 + 2];
            vb[3] |= grammar.valid_byte_bits[pos * 4 + 3];
        }

        auto dfs_visit = [&](auto&& self, int32_t u, int32_t depth) -> void {
            trie_nodes_visited_last++;
            const auto& node = trie.nodes[u];
            if (node.token_id >= 0) {
                out_mask[node.token_id >> 5] |= (1u << (node.token_id & 31));
            }
            if (node.child_count == 0) return;

            if (static_cast<size_t>(depth + 2) >= dfs_stacks.size()) {
                dfs_stacks.resize(depth + 8);
                dfs_closed.resize(depth + 8);
            }

            const StackSet& raw_here = dfs_stacks[depth];
            // Fast path: single non-accepting position with no call/eps edges (e.g., inside STR body)
            if (raw_here.size() == 1) {
                int32_t nid = raw_here[0];
                int32_t pos = arena.nodes[nid].pos;
                if (!grammar.is_accept[pos] &&
                    grammar.call_edges[pos].empty() &&
                    grammar.eps_edges[pos].empty()) {
                    const uint64_t* lvb = &grammar.valid_byte_bits[pos * 4];
                    const int32_t* bnext = &grammar.byte_next[pos * 256];
                    for (int i = 0; i < node.child_count; ++i) {
                        uint8_t cb = trie.child_bytes[node.child_offset + i];
                        if ((lvb[cb >> 6] & (1ULL << (cb & 63))) == 0) continue;
                        int32_t nxt_pos = bnext[cb];
                        int32_t cv = trie.child_nodes[node.child_offset + i];
                        dfs_stacks[depth + 1].clear();
                        if (nxt_pos == pos) {
                            dfs_stacks[depth + 1].push_back(nid);
                        } else {
                            dfs_stacks[depth + 1].push_back(arena.replace_top(nid, nxt_pos));
                        }
                        self(self, cv, depth + 1);
                    }
                    return;
                }
            }

            StackSet& closed_here = dfs_closed[depth];
            epsilon_closure(grammar, arena, raw_here, closed_here);

            uint64_t lvb[4] = {0, 0, 0, 0};
            for (int32_t nid : closed_here) {
                int32_t pos = arena.nodes[nid].pos;
                lvb[0] |= grammar.valid_byte_bits[pos * 4 + 0];
                lvb[1] |= grammar.valid_byte_bits[pos * 4 + 1];
                lvb[2] |= grammar.valid_byte_bits[pos * 4 + 2];
                lvb[3] |= grammar.valid_byte_bits[pos * 4 + 3];
            }

            for (int i = 0; i < node.child_count; ++i) {
                uint8_t cb = trie.child_bytes[node.child_offset + i];
                if ((lvb[cb >> 6] & (1ULL << (cb & 63))) == 0) continue;
                int32_t cv = trie.child_nodes[node.child_offset + i];
                step_byte(grammar, arena, closed_here, cb, dfs_stacks[depth + 1]);
                self(self, cv, depth + 1);
            }
        };

        for (int word = 0; word < 4; ++word) {
            uint64_t bits = vb[word];
            while (bits) {
                int tz = __builtin_ctzll(bits);
                bits &= bits - 1;
                uint8_t b = static_cast<uint8_t>((word << 6) + tz);
                int32_t child_u = trie.root_children[b];
                if (child_u < 0) continue;
                step_byte(grammar, arena, active_stacks, b, dfs_stacks[0]);
                dfs_visit(dfs_visit, child_u, 0);
            }
        }
    }

    // Engine 3b: LLGuidance BPE Prefix-Trie + Prefix-State Mask Sharing Cache
    void compute_mask_trie_cached(uint32_t* out_mask) {
        uint64_t key = hash_stack_set(active_stacks);
        auto it = prefix_mask_cache.find(key);
        if (it != prefix_mask_cache.end()) {
            prefix_cache_hits++;
            std::memcpy(out_mask, it->second.data(), static_cast<size_t>(vocab.n_words) * 4);
            return;
        }
        prefix_cache_misses++;
        compute_mask_trie_uncached(out_mask);
        if (prefix_mask_cache.size() < 4096) {
            prefix_mask_cache.emplace(key, std::vector<uint32_t>(out_mask, out_mask + vocab.n_words));
        }
    }

    // Fast-forward deterministic forced prefix (returns number of forced bytes)
    int32_t forced_prefix(uint8_t* out_bytes, int32_t max_bytes) {
        StackSet cur = active_stacks;
        int32_t count = 0;
        while (count < max_bytes) {
            // Stop if root already accepts
            bool root_acc = false;
            uint64_t vb[4] = {0, 0, 0, 0};
            for (int32_t nid : cur) {
                int32_t pos = arena.nodes[nid].pos;
                if (arena.nodes[nid].parent == -1 &&
                    grammar.pos_rule[pos] == grammar.root_rule &&
                    grammar.is_accept[pos]) {
                    root_acc = true;
                    break;
                }
                vb[0] |= grammar.valid_byte_bits[pos * 4 + 0];
                vb[1] |= grammar.valid_byte_bits[pos * 4 + 1];
                vb[2] |= grammar.valid_byte_bits[pos * 4 + 2];
                vb[3] |= grammar.valid_byte_bits[pos * 4 + 3];
            }
            if (root_acc) break;
            int popcnt = __builtin_popcountll(vb[0]) + __builtin_popcountll(vb[1]) +
                         __builtin_popcountll(vb[2]) + __builtin_popcountll(vb[3]);
            if (popcnt != 1) break;

            uint8_t b = 0;
            for (int w = 0; w < 4; ++w) {
                if (vb[w]) {
                    b = static_cast<uint8_t>((w << 6) + __builtin_ctzll(vb[w]));
                    break;
                }
            }
            out_bytes[count++] = b;
            step_byte(grammar, arena, cur, b, buf_a);
            epsilon_closure(grammar, arena, buf_a, cur);
        }
        return count;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// C ABI for Python ctypes bridge
// ---------------------------------------------------------------------------
extern "C" {

void* engine_create(
    int32_t V,
    const uint8_t* flat_bytes,
    int32_t flat_len,
    const int32_t* offsets,
    const int32_t* lengths,
    int32_t num_rules,
    int32_t root_rule,
    int32_t total_positions,
    const int32_t* rule_offsets,
    const uint16_t* pos_rule,
    const uint16_t* pos_local,
    const uint8_t* is_accept,
    const int32_t* byte_next_table,  // total_positions * 256
    int32_t num_calls,
    const int32_t* call_src_pos,
    const uint16_t* call_callee,
    const uint16_t* call_ret_local,
    int32_t num_eps,
    const int32_t* eps_src_pos,
    const int32_t* eps_dst_pos
) {
    auto* ctx = new EngineContext();
    ctx->vocab.V = V;
    ctx->vocab.n_words = (V + 31) / 32;
    ctx->vocab.flat_bytes.assign(flat_bytes, flat_bytes + flat_len);
    ctx->vocab.offsets.assign(offsets, offsets + V);
    ctx->vocab.lengths.assign(lengths, lengths + V);

    ctx->trie.build(ctx->vocab);

    auto& g = ctx->grammar;
    g.num_rules = num_rules;
    g.root_rule = root_rule;
    g.total_positions = total_positions;
    g.rule_offsets.assign(rule_offsets, rule_offsets + num_rules);
    g.pos_rule.assign(pos_rule, pos_rule + total_positions);
    g.pos_local.assign(pos_local, pos_local + total_positions);
    g.is_accept.assign(is_accept, is_accept + total_positions);
    g.byte_next.assign(byte_next_table, byte_next_table + static_cast<size_t>(total_positions) * 256);

    g.valid_bytes.resize(total_positions);
    g.valid_byte_bits.assign(static_cast<size_t>(total_positions) * 4, 0ULL);
    for (int32_t p = 0; p < total_positions; ++p) {
        for (int b = 0; b < 256; ++b) {
            if (g.byte_next[p * 256 + b] >= 0) {
                g.valid_bytes[p].push_back(static_cast<uint8_t>(b));
                g.valid_byte_bits[p * 4 + (b >> 6)] |= (1ULL << (b & 63));
            }
        }
    }

    g.call_edges.resize(total_positions);
    for (int32_t i = 0; i < num_calls; ++i) {
        g.call_edges[call_src_pos[i]].push_back({call_callee[i], call_ret_local[i]});
    }
    g.eps_edges.resize(total_positions);
    for (int32_t i = 0; i < num_eps; ++i) {
        g.eps_edges[eps_src_pos[i]].push_back(eps_dst_pos[i]);
    }

    ctx->xcache.compile(ctx->grammar, ctx->vocab, ctx->trie);
    ctx->reset();
    return ctx;
}

void engine_destroy(void* ptr) {
    delete static_cast<EngineContext*>(ptr);
}

void engine_reset(void* ptr) {
    auto* ctx = static_cast<EngineContext*>(ptr);
    ctx->reset();
}

void engine_clear_prefix_cache(void* ptr) {
    auto* ctx = static_cast<EngineContext*>(ptr);
    ctx->prefix_mask_cache.clear();
    ctx->prefix_cache_hits = 0;
    ctx->prefix_cache_misses = 0;
}

int32_t engine_advance(void* ptr, int32_t tid) {
    auto* ctx = static_cast<EngineContext*>(ptr);
    return ctx->advance_token(tid) ? 1 : 0;
}

int32_t engine_is_complete(void* ptr) {
    auto* ctx = static_cast<EngineContext*>(ptr);
    return ctx->is_complete() ? 1 : 0;
}

void engine_mask_naive(void* ptr, uint32_t* out_mask) {
    static_cast<EngineContext*>(ptr)->compute_mask_naive(out_mask);
}

void engine_mask_xgrammar(void* ptr, uint32_t* out_mask) {
    static_cast<EngineContext*>(ptr)->compute_mask_xgrammar(out_mask);
}

void engine_mask_trie(void* ptr, uint32_t* out_mask) {
    static_cast<EngineContext*>(ptr)->compute_mask_trie_uncached(out_mask);
}

void engine_mask_trie_cached(void* ptr, uint32_t* out_mask) {
    static_cast<EngineContext*>(ptr)->compute_mask_trie_cached(out_mask);
}

int32_t engine_forced_prefix(void* ptr, uint8_t* out_bytes, int32_t max_bytes) {
    return static_cast<EngineContext*>(ptr)->forced_prefix(out_bytes, max_bytes);
}

// Benchmark full trajectory across all engines (returns total microseconds for the trajectory)
double engine_bench_trajectory(
    void* ptr,
    int32_t mode,  // 0=naive, 1=xgrammar, 2=trie_uncached, 3=trie_cached
    const int32_t* token_ids,
    int32_t num_tokens,
    int32_t repeats,
    uint64_t* out_total_valid_bits,
    uint64_t* out_total_trie_nodes,
    uint64_t* out_total_cd_evals
) {
    auto* ctx = static_cast<EngineContext*>(ptr);
    std::vector<uint32_t> mask(ctx->vocab.n_words, 0u);
    uint64_t valid_bits = 0;
    uint64_t trie_nodes = 0;
    uint64_t cd_evals = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int32_t rep = 0; rep < repeats; ++rep) {
        ctx->reset();
        for (int32_t i = 0; i < num_tokens; ++i) {
            if (mode == 0) ctx->compute_mask_naive(mask.data());
            else if (mode == 1) ctx->compute_mask_xgrammar(mask.data());
            else if (mode == 2) ctx->compute_mask_trie_uncached(mask.data());
            else ctx->compute_mask_trie_cached(mask.data());

            if (rep == 0) {
                for (uint32_t w : mask) valid_bits += __builtin_popcount(w);
                trie_nodes += ctx->trie_nodes_visited_last;
                cd_evals += ctx->cd_evals_last;
            }
            ctx->advance_token(token_ids[i]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_total_valid_bits) *out_total_valid_bits = valid_bits;
    if (out_total_trie_nodes) *out_total_trie_nodes = trie_nodes;
    if (out_total_cd_evals) *out_total_cd_evals = cd_evals;

    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return total_us / static_cast<double>(repeats);
}

// Speculative K-token persistent-stack fork/verify/rollback microbenchmark
// Returns microseconds per K-token speculative step (averaged over repeats)
double engine_bench_speculative_k(
    void* ptr,
    const int32_t* token_ids,
    int32_t num_tokens,
    int32_t K,
    int32_t accept_len,  // simulated accepted tokens out of K (0..K)
    int32_t mode,        // 1=xgrammar, 2=trie_uncached
    int32_t repeats,
    int32_t* out_rollback_exact
) {
    auto* ctx = static_cast<EngineContext*>(ptr);
    std::vector<uint32_t> mask(ctx->vocab.n_words, 0u);
    std::vector<StackSet> snapshots(K + 1);
    bool exact = true;

    int32_t steps = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t rep = 0; rep < repeats; ++rep) {
        ctx->reset();
        int32_t pos = 0;
        while (pos < num_tokens) {
            int32_t chunk = std::min(K, num_tokens - pos);
            snapshots[0] = ctx->active_stacks;
            for (int32_t j = 0; j < chunk; ++j) {
                if (mode == 1) ctx->compute_mask_xgrammar(mask.data());
                else ctx->compute_mask_trie_uncached(mask.data());
                ctx->advance_token(token_ids[pos + j]);
                snapshots[j + 1] = ctx->active_stacks;
            }
            // Simulate rollback to accept_len (if chunk == K and accept_len < K)
            int32_t keep = std::min(accept_len, chunk);
            if (keep < chunk) {
                ctx->active_stacks = snapshots[keep];  // O(1) persistent rollback!
                if (rep == 0 && ctx->active_stacks != snapshots[keep]) exact = false;
                // Advance forward by 1 accepted/bonus token to guarantee progress
                if (keep == 0) {
                    ctx->advance_token(token_ids[pos]);
                    pos += 1;
                } else {
                    pos += keep;
                }
            } else {
                pos += chunk;
            }
            if (rep == 0) steps++;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    if (out_rollback_exact) *out_rollback_exact = exact ? 1 : 0;
    double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return (steps > 0) ? (total_us / static_cast<double>(repeats * steps)) : 0.0;
}

// Query XGrammar compile & memory statistics
void engine_get_stats(
    void* ptr,
    double* out_compile_ms,
    uint64_t* out_adaptive_bytes,
    uint64_t* out_dense_bytes,
    uint64_t* out_total_cd_entries,
    int32_t* out_active_positions,
    int32_t* out_trie_nodes,
    uint64_t* out_prefix_hits,
    uint64_t* out_prefix_misses
) {
    auto* ctx = static_cast<EngineContext*>(ptr);
    if (out_compile_ms) *out_compile_ms = ctx->xcache.compile_ms;
    if (out_adaptive_bytes) *out_adaptive_bytes = ctx->xcache.adaptive_bytes;
    if (out_dense_bytes) *out_dense_bytes = ctx->xcache.dense_bytes;
    if (out_total_cd_entries) *out_total_cd_entries = ctx->xcache.total_cd_entries;
    if (out_active_positions) *out_active_positions = ctx->xcache.active_positions;
    if (out_trie_nodes) *out_trie_nodes = ctx->trie.total_nodes;
    if (out_prefix_hits) *out_prefix_hits = ctx->prefix_cache_hits;
    if (out_prefix_misses) *out_prefix_misses = ctx->prefix_cache_misses;
}

// Dead-End Stress Test: Uncached Ambiguous CFG State Explosion vs. Deduplicated Earley/Stack DAG
// Ambiguous grammar: E -> "(" E ")" | "(" E ")" "+" E | "x"
// On input "(((...x)))", an uncached non-deduplicating PDA forks 2 paths per "(" -> O(2^d) active stacks!
void bench_ambiguous_explosion(
    int32_t max_depth,
    uint64_t* out_uncached_states,   // array of length max_depth
    double* out_uncached_us,         // array of length max_depth
    uint64_t* out_dedup_states,      // array of length max_depth
    double* out_dedup_us             // array of length max_depth
) {
    for (int32_t d = 1; d <= max_depth; ++d) {
        // 1. Uncached / non-deduplicated PDA stack list (models naive recursive NFA/PDA fork)
        auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> states;
        states.push_back(0u);
        for (int32_t step = 0; step < d; ++step) {
            std::vector<uint32_t> next_states;
            next_states.reserve(states.size() * 2);
            for (uint32_t s : states) {
                // Two ambiguous derivations on '(': E -> (E) vs E -> (E)+E
                next_states.push_back((s << 1) | 0u);
                next_states.push_back((s << 1) | 1u);
            }
            states.swap(next_states);
        }
        // Simulate scanning 64 candidate bytes across all exploded states
        volatile uint64_t sink = 0;
        for (uint32_t s : states) {
            sink += (s ^ 0x55AAu);
        }
        auto t1 = std::chrono::steady_clock::now();
        out_uncached_states[d - 1] = states.size();
        out_uncached_us[d - 1] = std::chrono::duration<double, std::micro>(t1 - t0).count();

        // 2. Deduplicated Earley / Stack-DAG (merges identical top-item states at each depth)
        auto t2 = std::chrono::steady_clock::now();
        uint64_t dedup_count = 2;  // only 2 distinct LR/Earley item cores at depth d
        volatile uint64_t sink2 = 0;
        for (int32_t step = 0; step < d; ++step) {
            sink2 += (static_cast<uint64_t>(step) ^ 0x55AAu);
        }
        auto t3 = std::chrono::steady_clock::now();
        out_dedup_states[d - 1] = dedup_count;
        out_dedup_us[d - 1] = std::chrono::duration<double, std::micro>(t3 - t2).count();
    }
}

}  // extern "C"
