"""Deterministic ANN Graph + NVMe Latency Simulator for QuantGraph-DiskANN.

Combines in-RAM RaBitQ/PQ rotated compressed distance filtering with asynchronous NVMe
beam reranking (W_beam) to maximize Recall@10 per millisecond under billion-scale memory
budgets, comparing against:
  1. Full-FP32 HNSW (OOM at 100M+ vectors on a 256 GB host)
  2. No-Rerank PQ (fast & memory-safe, but quantization distortion caps Recall@10)
  3. Naive Sync DiskANN (W_beam=1 synchronous SSD reads -> severe I/O round latency wall)
  4. Over-Wide Beam DiskANN (W_beam=64, L_rerank=256 graveyard ablation -> NVMe queue saturation)
  5. Novel QuantGraph-DiskANN (in-RAM rotated 2-bit RaBitQ/PQ + async NVMe beam W_beam=8, L_rerank=48)
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import numpy as np


@dataclass(frozen=True)
class ScaleHardwareSpec:
    corpus_scale_n: int = 100_000_000   # 100M vectors for RAM feasibility accounting
    prod_dim: int = 1024                # Production embedding dimension (FP32 = 4096 B/vec)
    host_ram_gb: float = 256.0          # Host RAM budget (GB)
    hnsw_edge_bytes: int = 256          # 64 edges * 4B uint32 per vector in HNSW
    quant_bits_per_dim: int = 2         # 2-bit RaBitQ/PQ = 256 B/vec at d=1024 (16x vector compression)
    nvme_base_io_us: float = 85.0       # Base random 4KB NVMe read latency (microseconds)
    ram_dist_ns_fp32: float = 180.0     # In-RAM exact FP32 distance latency (ns/eval at d=1024)
    ram_dist_ns_quant: float = 24.0     # In-RAM SIMD LUT/POPCNT quantized distance (ns/eval)


@dataclass(frozen=True)
class SearchMetrics:
    method: str
    ef_search: int
    w_beam: int
    l_rerank: int
    recall_at_10: float
    mean_latency_ms: float
    recall_per_ms: float
    mean_io_rounds: float
    mean_pages_read: float
    mean_dist_evals: float
    ram_gb_at_100m: float
    ram_feasible_100m: bool


def generate_ann_dataset(
    n_vec: int = 2500,
    n_queries: int = 60,
    dim: int = 128,
    n_clusters: int = 25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate clustered unit-normalized embeddings and exact top-10 L2 ground truth."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    cluster_ids = rng.integers(0, n_clusters, size=n_vec)
    X = centers[cluster_ids] + rng.standard_normal((n_vec, dim)) * 0.38
    X = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)

    q_clusters = rng.integers(0, n_clusters, size=n_queries)
    Q = centers[q_clusters] + rng.standard_normal((n_queries, dim)) * 0.38
    Q = (Q / np.linalg.norm(Q, axis=1, keepdims=True)).astype(np.float32)

    sims = Q @ X.T
    gt = np.argsort(-sims, axis=1)[:, :10]
    return X, Q, gt


def build_navigable_graph(X: np.ndarray, degree: int = 24, seed: int = 42) -> tuple[np.ndarray, int]:
    """Build deterministic Vamana/NSW-style navigable graph (local k-NN + long-range bridges)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    sims = X @ X.T
    np.fill_diagonal(sims, -np.inf)

    local_deg = degree - 4
    adj = np.empty((n, degree), dtype=np.int32)
    top_local = np.argpartition(-sims, local_deg, axis=1)[:, :local_deg]
    for i in range(n):
        row = top_local[i]
        row = row[np.argsort(-sims[i, row])]
        adj[i, :local_deg] = row
        long_links = rng.integers(0, n, size=4)
        adj[i, local_deg:] = long_links

    centroid = np.mean(X, axis=0)
    centroid /= np.linalg.norm(centroid)
    entry = int(np.argmax(X @ centroid))
    return adj, entry


def build_rabitq_pq_codes(X: np.ndarray, bits: int = 2, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build RaBitQ-style orthogonal-rotated asymmetric scalar quantization codes."""
    rng = np.random.default_rng(seed + 101)
    d = X.shape[1]
    P, _ = np.linalg.qr(rng.standard_normal((d, d)))
    P = P.astype(np.float32)

    X_rot = X @ P
    clip_val = float(2.1 / math.sqrt(d))
    levels = (1 << bits) - 1
    scaled = np.clip((X_rot + clip_val) / (2.0 * clip_val), 0.0, 1.0)
    codes = np.round(scaled * levels).astype(np.uint8)
    X_hat_rot = (codes.astype(np.float32) / float(levels)) * (2.0 * clip_val) - clip_val
    return P, codes, X_hat_rot


def _greedy_beam_search(
    query_vec: np.ndarray,
    corpus_vecs: np.ndarray,
    adj: np.ndarray,
    entry: int,
    ef_search: int,
    beam_width: int,
) -> tuple[np.ndarray, int, int]:
    """Run greedy beam search on the graph using `corpus_vecs` (FP32 or rotated quantized)."""
    visited = {entry}
    d0 = float(1.0 - np.dot(query_vec, corpus_vecs[entry]))
    frontier: list[tuple[float, int]] = [(d0, entry)]
    results: list[tuple[float, int]] = [(-d0, entry)]
    dist_evals = 1
    beam_steps = 0

    while frontier:
        batch: list[tuple[float, int]] = []
        worst_res = -results[0][0]
        while frontier and len(batch) < beam_width:
            dist, nid = heapq.heappop(frontier)
            if len(results) >= ef_search and dist > worst_res:
                frontier.clear()
                break
            batch.append((dist, nid))
        if not batch:
            break

        beam_steps += 1
        for _, nid in batch:
            nbrs = adj[nid]
            unseen = [int(v) for v in nbrs if int(v) not in visited]
            if not unseen:
                continue
            for v in unseen:
                visited.add(v)
            dots = corpus_vecs[unseen] @ query_vec
            dist_evals += len(unseen)
            for v, dot in zip(unseen, dots):
                dv = float(1.0 - dot)
                if len(results) < ef_search:
                    heapq.heappush(results, (-dv, v))
                    heapq.heappush(frontier, (dv, v))
                elif dv < -results[0][0]:
                    heapq.heapreplace(results, (-dv, v))
                    heapq.heappush(frontier, (dv, v))

    ordered = sorted(results, key=lambda x: -x[0])
    cand_ids = np.array([nid for _, nid in ordered], dtype=np.int32)
    return cand_ids, dist_evals, beam_steps


def _nvme_round_latency_us(w_beam: int, base_io_us: float) -> float:
    """Realistic NVMe queue-depth contention model: mild overhead at QD<=8, steeper past QD=16."""
    if w_beam <= 1:
        return base_io_us
    if w_beam <= 8:
        return base_io_us * (1.0 + 0.025 * (w_beam - 1))
    return base_io_us * (1.175 + 0.045 * (w_beam - 8))


def evaluate_method(
    method: str,
    X: np.ndarray,
    Q: np.ndarray,
    gt: np.ndarray,
    adj: np.ndarray,
    entry: int,
    P: np.ndarray,
    X_hat_rot: np.ndarray,
    ef_search: int,
    w_beam: int,
    l_rerank: int,
    use_quantized_graph: bool,
    ssd_graph_traversal: bool,
    spec: ScaleHardwareSpec = ScaleHardwareSpec(),
) -> SearchMetrics:
    """Evaluate a search configuration across all queries."""
    Q_rot = Q @ P
    recalls = []
    latencies_ms = []
    io_rounds_list = []
    pages_list = []
    evals_list = []

    for qi in range(Q.shape[0]):
        if use_quantized_graph:
            cands, dist_evals, steps = _greedy_beam_search(
                Q_rot[qi], X_hat_rot, adj, entry, ef_search=ef_search, beam_width=max(1, w_beam)
            )
        else:
            cands, dist_evals, steps = _greedy_beam_search(
                Q[qi], X, adj, entry, ef_search=ef_search, beam_width=max(1, w_beam)
            )

        if l_rerank > 0:
            shortlist = cands[: min(l_rerank, len(cands))]
            exact_dots = X[shortlist] @ Q[qi]
            top10 = shortlist[np.argsort(-exact_dots)[:10]]
            rerank_pages = len(shortlist)
            rerank_rounds = math.ceil(rerank_pages / max(1, w_beam))
        else:
            top10 = cands[:10]
            rerank_pages = 0
            rerank_rounds = 0

        hits = len(set(top10.tolist()).intersection(gt[qi].tolist()))
        recalls.append(hits / 10.0)

        if ssd_graph_traversal:
            graph_io_rounds = steps
            graph_pages = steps * max(1, w_beam)
            io_round_us = _nvme_round_latency_us(w_beam, spec.nvme_base_io_us)
            io_ms = (graph_io_rounds * io_round_us) / 1000.0
            ram_ms = (dist_evals * spec.ram_dist_ns_quant) / 1e6
            total_rounds = graph_io_rounds
            total_pages = graph_pages
        else:
            dist_ns = spec.ram_dist_ns_quant if use_quantized_graph else spec.ram_dist_ns_fp32
            ram_ms = (dist_evals * dist_ns + rerank_pages * spec.ram_dist_ns_fp32) / 1e6
            io_round_us = _nvme_round_latency_us(w_beam, spec.nvme_base_io_us) if rerank_rounds > 0 else 0.0
            io_ms = (rerank_rounds * io_round_us) / 1000.0
            total_rounds = rerank_rounds
            total_pages = rerank_pages

        latencies_ms.append(ram_ms + io_ms)
        io_rounds_list.append(total_rounds)
        pages_list.append(total_pages)
        evals_list.append(dist_evals)

    if not use_quantized_graph and not ssd_graph_traversal:
        bytes_per_vec = spec.prod_dim * 4 + spec.hnsw_edge_bytes  # 4352 B/vec
    else:
        bytes_per_vec = (spec.prod_dim * spec.quant_bits_per_dim) // 8  # 256 B/vec
    ram_gb = (spec.corpus_scale_n * bytes_per_vec) / 1e9

    mean_recall = float(np.mean(recalls))
    mean_lat = float(np.mean(latencies_ms))
    return SearchMetrics(
        method=method,
        ef_search=ef_search,
        w_beam=w_beam,
        l_rerank=l_rerank,
        recall_at_10=mean_recall,
        mean_latency_ms=mean_lat,
        recall_per_ms=mean_recall / max(1e-9, mean_lat),
        mean_io_rounds=float(np.mean(io_rounds_list)),
        mean_pages_read=float(np.mean(pages_list)),
        mean_dist_evals=float(np.mean(evals_list)),
        ram_gb_at_100m=ram_gb,
        ram_feasible_100m=ram_gb <= spec.host_ram_gb,
    )


def run_benchmark_suite(seed: int = 42, spec: ScaleHardwareSpec = ScaleHardwareSpec()) -> dict[str, SearchMetrics]:
    """Run deterministic benchmark comparing QuantGraph-DiskANN against all baselines."""
    X, Q, gt = generate_ann_dataset(seed=seed)
    adj, entry = build_navigable_graph(X, degree=24, seed=seed)
    P, _, X_hat_rot = build_rabitq_pq_codes(X, bits=spec.quant_bits_per_dim, seed=seed)

    return {
        "full_fp32_hnsw": evaluate_method(
            "full_fp32_hnsw", X, Q, gt, adj, entry, P, X_hat_rot,
            ef_search=112, w_beam=1, l_rerank=0,
            use_quantized_graph=False, ssd_graph_traversal=False, spec=spec,
        ),
        "no_rerank_pq": evaluate_method(
            "no_rerank_pq", X, Q, gt, adj, entry, P, X_hat_rot,
            ef_search=112, w_beam=1, l_rerank=0,
            use_quantized_graph=True, ssd_graph_traversal=False, spec=spec,
        ),
        "naive_sync_diskann": evaluate_method(
            "naive_sync_diskann", X, Q, gt, adj, entry, P, X_hat_rot,
            ef_search=112, w_beam=1, l_rerank=0,
            use_quantized_graph=False, ssd_graph_traversal=True, spec=spec,
        ),
        "overwide_beam_diskann": evaluate_method(
            "overwide_beam_diskann", X, Q, gt, adj, entry, P, X_hat_rot,
            ef_search=256, w_beam=64, l_rerank=256,
            use_quantized_graph=True, ssd_graph_traversal=False, spec=spec,
        ),
        "quantgraph_diskann": evaluate_method(
            "quantgraph_diskann", X, Q, gt, adj, entry, P, X_hat_rot,
            ef_search=112, w_beam=8, l_rerank=48,
            use_quantized_graph=True, ssd_graph_traversal=False, spec=spec,
        ),
    }


def run_rerank_monotonicity_sweep(seed: int = 42, spec: ScaleHardwareSpec = ScaleHardwareSpec()) -> list[SearchMetrics]:
    """Sweep L_rerank in [0, 16, 32, 48, 80] at fixed efSearch=112, W_beam=8 to verify monotonicity."""
    X, Q, gt = generate_ann_dataset(seed=seed)
    adj, entry = build_navigable_graph(X, degree=24, seed=seed)
    P, _, X_hat_rot = build_rabitq_pq_codes(X, bits=spec.quant_bits_per_dim, seed=seed)
    return [
        evaluate_method(
            f"rerank_L{L}", X, Q, gt, adj, entry, P, X_hat_rot,
            ef_search=112, w_beam=8, l_rerank=L,
            use_quantized_graph=True, ssd_graph_traversal=False, spec=spec,
        )
        for L in (0, 16, 32, 48, 80)
    ]
