"""Barnes-Hut O(N log N) Hierarchical Quadtree Multipole Approximation for Geometric / N-Body GNNs.

Implements:
  1. Exact O(N^2) all-pairs 2D Coulomb / Gravitational & Geometric-GNN message-passing kernels.
  2. Flat-array Quadtree construction with O(N) bottom-up center-of-mass monopole aggregation
     and max-depth leaf bucketing (safe against coincident/duplicate particles).
  3. Level-synchronous vectorized Barnes-Hut traversal (mathematically identical to per-particle
     recursive Barnes-Hut, evaluating each tree level in SIMD NumPy with O(log N) Python steps).
  4. Benchmarks across N in {500, 2000, 5000} and opening angles theta in {0.0, 0.3, 0.5, 0.8}.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class QuadTree:
    """Flat-array Quadtree with exact bottom-up center-of-mass monopoles and leaf buckets."""

    cx: np.ndarray            # [M] box center x
    cy: np.ndarray            # [M] box center y
    width: np.ndarray         # [M] box side length s
    mass: np.ndarray          # [M] total mass/charge in subtree
    com_x: np.ndarray         # [M] center-of-mass x
    com_y: np.ndarray         # [M] center-of-mass y
    children: np.ndarray      # [M, 4] child node indices (-1 if empty)
    is_leaf: np.ndarray       # [M] bool: True if leaf node (1 particle or max_depth bucket)
    leaf_particles: list[np.ndarray]  # particle indices stored in each leaf (empty for internal)
    max_depth_reached: int


def build_quadtree(
    pos: np.ndarray,
    mass: np.ndarray,
    max_depth: int = 18,
    leaf_capacity: int = 1,
) -> QuadTree:
    """Build 2D Quadtree and compute exact O(N) bottom-up center-of-mass monopoles.

    Handles coincident/duplicate particles safely by stopping subdivision at `max_depth`.
    """
    n = pos.shape[0]
    if n == 0:
        raise ValueError("Cannot build quadtree with 0 particles")

    min_xy = np.min(pos, axis=0)
    max_xy = np.max(pos, axis=0)
    span = float(np.max(max_xy - min_xy))
    width0 = max(span * 1.0001, 1e-6)
    center0 = 0.5 * (min_xy + max_xy)

    cx_list: list[float] = []
    cy_list: list[float] = []
    w_list: list[float] = []
    m_list: list[float] = []
    comx_list: list[float] = []
    comy_list: list[float] = []
    ch_list: list[list[int]] = []
    leaf_list: list[bool] = []
    bucket_list: list[np.ndarray] = []
    max_d = 0

    def _build(indices: np.ndarray, cx: float, cy: float, width: float, depth: int) -> int:
        nonlocal max_d
        if depth > max_d:
            max_d = depth

        node_id = len(cx_list)
        cx_list.append(cx)
        cy_list.append(cy)
        w_list.append(width)
        ch_list.append([-1, -1, -1, -1])

        if indices.size <= leaf_capacity or depth >= max_depth:
            tot_m = float(np.sum(mass[indices]))
            if tot_m > 0.0:
                cmx = float(np.sum(mass[indices] * pos[indices, 0]) / tot_m)
                cmy = float(np.sum(mass[indices] * pos[indices, 1]) / tot_m)
            else:
                cmx, cmy = cx, cy
            m_list.append(tot_m)
            comx_list.append(cmx)
            comy_list.append(cmy)
            leaf_list.append(True)
            bucket_list.append(indices)
            return node_id

        # Reserve internal node slot; aggregate exact monopole bottom-up from children
        m_list.append(0.0)
        comx_list.append(0.0)
        comy_list.append(0.0)
        leaf_list.append(False)
        bucket_list.append(np.empty(0, dtype=np.int64))

        px = pos[indices, 0]
        py = pos[indices, 1]
        # Quadrant code: bit 0 = right (x >= cx), bit 1 = top (y >= cy)
        q_code = (px >= cx).astype(np.int64) + 2 * (py >= cy).astype(np.int64)
        half = 0.5 * width
        quarter = 0.25 * width
        offsets = ((-quarter, -quarter), (quarter, -quarter), (-quarter, quarter), (quarter, quarter))

        tot_m = 0.0
        mom_x = 0.0
        mom_y = 0.0
        for q in range(4):
            sub = indices[q_code == q]
            if sub.size > 0:
                ox, oy = offsets[q]
                cid = _build(sub, cx + ox, cy + oy, half, depth + 1)
                ch_list[node_id][q] = cid
                cm = m_list[cid]
                tot_m += cm
                mom_x += cm * comx_list[cid]
                mom_y += cm * comy_list[cid]

        m_list[node_id] = tot_m
        if tot_m > 0.0:
            comx_list[node_id] = mom_x / tot_m
            comy_list[node_id] = mom_y / tot_m
        else:
            comx_list[node_id] = cx
            comy_list[node_id] = cy
        return node_id

    _build(np.arange(n, dtype=np.int64), float(center0[0]), float(center0[1]), width0, 0)

    return QuadTree(
        cx=np.array(cx_list, dtype=np.float64),
        cy=np.array(cy_list, dtype=np.float64),
        width=np.array(w_list, dtype=np.float64),
        mass=np.array(m_list, dtype=np.float64),
        com_x=np.array(comx_list, dtype=np.float64),
        com_y=np.array(comy_list, dtype=np.float64),
        children=np.array(ch_list, dtype=np.int64),
        is_leaf=np.array(leaf_list, dtype=bool),
        leaf_particles=bucket_list,
        max_depth_reached=max_d,
    )


def exact_nbody_forces(
    pos: np.ndarray,
    mass: np.ndarray,
    softening: float = 0.05,
    kernel: str = "coulomb",
    chunk_size: int = 256,
) -> tuple[np.ndarray, int, float]:
    """Exact O(N^2) all-pairs 2D force / geometric-GNN aggregation.

    Kernels:
      - `coulomb`: F_i = sum_{j != i} m_j * (x_j - x_i) / (||x_j - x_i||^2 + eps^2)^(3/2)
      - `gnn_rbf`: m_i = sum_{j != i} m_j * (x_j - x_i) / (||x_j - x_i||^2 + eps^2)
    """
    n = pos.shape[0]
    eps2 = softening * softening
    out = np.zeros((n, 2), dtype=np.float64)

    t0 = time.perf_counter()
    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        dx = pos[None, :, 0] - pos[i0:i1, None, 0]  # [B, N]
        dy = pos[None, :, 1] - pos[i0:i1, None, 1]  # [B, N]
        dist2 = dx * dx + dy * dy + eps2
        if kernel == "coulomb":
            inv = 1.0 / (dist2 * np.sqrt(dist2))
        elif kernel == "gnn_rbf":
            inv = 1.0 / dist2
        else:
            raise ValueError(f"Unknown kernel: {kernel}")
        # Zero self-interaction on diagonal
        rows = np.arange(i1 - i0)
        inv[rows, rows + i0] = 0.0
        w = inv * mass[None, :]
        out[i0:i1, 0] = np.sum(w * dx, axis=1)
        out[i0:i1, 1] = np.sum(w * dy, axis=1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, n * (n - 1), elapsed_ms


def barnes_hut_forces(
    pos: np.ndarray,
    mass: np.ndarray,
    theta: float = 0.5,
    softening: float = 0.05,
    kernel: str = "coulomb",
    tree: QuadTree | None = None,
) -> tuple[np.ndarray, int, float]:
    """Level-synchronous vectorized Barnes-Hut O(N log N) force / geometric-GNN evaluation.

    Exact same opening criterion `s / d < theta` as recursive Barnes-Hut; at `theta = 0.0`
    visits every leaf and matches exact O(N^2) to `< 1e-12` in FP64.
    """
    n = pos.shape[0]
    eps2 = softening * softening
    theta2 = theta * theta
    out = np.zeros((n, 2), dtype=np.float64)

    t0 = time.perf_counter()
    if tree is None:
        tree = build_quadtree(pos, mass)

    # Identify single-particle leaves vs multi-particle coincident buckets
    leaf_single_pid = np.full(tree.cx.shape[0], -1, dtype=np.int64)
    multi_leaves: dict[int, np.ndarray] = {}
    for nid, is_lf in enumerate(tree.is_leaf):
        if is_lf:
            pts = tree.leaf_particles[nid]
            if pts.size == 1:
                leaf_single_pid[nid] = int(pts[0])
            elif pts.size > 1:
                multi_leaves[nid] = pts

    # Start frontier at root node 0 for all N query particles
    p_idx = np.arange(n, dtype=np.int64)
    n_idx = np.zeros(n, dtype=np.int64)
    interactions = 0

    while p_idx.size > 0:
        dx = tree.com_x[n_idx] - pos[p_idx, 0]
        dy = tree.com_y[n_idx] - pos[p_idx, 1]
        r2 = dx * dx + dy * dy
        is_lf = tree.is_leaf[n_idx]

        # Barnes-Hut opening criterion: accept if leaf OR (width^2 < theta^2 * r2)
        if theta == 0.0:
            accept = is_lf
        else:
            accept = is_lf | ((tree.width[n_idx] ** 2) < (theta2 * r2))

        if np.any(accept):
            ap = p_idx[accept]
            an = n_idx[accept]
            adx = dx[accept]
            ady = dy[accept]
            ar2 = r2[accept]

            # Handle standard monopoles & single-particle leaves (excluding self-interaction)
            spid = leaf_single_pid[an]
            is_self = spid == ap

            if multi_leaves:
                is_multi = np.array([int(nid) in multi_leaves for nid in an], dtype=bool)
            else:
                is_multi = np.zeros(an.size, dtype=bool)

            std_mask = (~is_self) & (~is_multi)
            if np.any(std_mask):
                mp = ap[std_mask]
                mn = an[std_mask]
                mdx = adx[std_mask]
                mdy = ady[std_mask]
                dist2 = ar2[std_mask] + eps2
                if kernel == "coulomb":
                    inv = 1.0 / (dist2 * np.sqrt(dist2))
                elif kernel == "gnn_rbf":
                    inv = 1.0 / dist2
                else:
                    raise ValueError(f"Unknown kernel: {kernel}")
                w = inv * tree.mass[mn]
                np.add.at(out[:, 0], mp, w * mdx)
                np.add.at(out[:, 1], mp, w * mdy)
                interactions += int(mp.size)

            # Exact direct sum for any max-depth coincident-particle leaf buckets
            if np.any(is_multi):
                for pid, nid in zip(ap[is_multi], an[is_multi]):
                    pts = multi_leaves[int(nid)]
                    pts_other = pts[pts != pid]
                    if pts_other.size == 0:
                        continue
                    bdx = pos[pts_other, 0] - pos[pid, 0]
                    bdy = pos[pts_other, 1] - pos[pid, 1]
                    bdist2 = bdx * bdx + bdy * bdy + eps2
                    if kernel == "coulomb":
                        binv = 1.0 / (bdist2 * np.sqrt(bdist2))
                    else:
                        binv = 1.0 / bdist2
                    bw = binv * mass[pts_other]
                    out[pid, 0] += float(np.sum(bw * bdx))
                    out[pid, 1] += float(np.sum(bw * bdy))
                    interactions += int(pts_other.size)

        # Expand non-accepted internal nodes to their non-empty children
        expand = ~accept
        if not np.any(expand):
            break
        ep = p_idx[expand]
        en = n_idx[expand]
        child_mat = tree.children[en]  # [K, 4]
        valid = child_mat >= 0
        p_idx = np.repeat(ep, 4)[valid.ravel()]
        n_idx = child_mat[valid]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, interactions, elapsed_ms


def relative_l2_error(approx: np.ndarray, exact: np.ndarray) -> float:
    """Relative Frobenius/L2 error `||approx - exact||_F / ||exact||_F`."""
    denom = float(np.linalg.norm(exact))
    if denom < 1e-15:
        return float(np.linalg.norm(approx - exact))
    return float(np.linalg.norm(approx - exact) / denom)


def generate_clustered_particles(n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic multi-cluster 2D molecular/astrophysical particle distribution."""
    rng = np.random.default_rng(seed)
    n_clusters = 4
    centers = np.array([[-3.0, -3.0], [3.0, -2.5], [-2.5, 3.0], [3.5, 3.5]], dtype=np.float64)
    c_ids = rng.integers(0, n_clusters, size=n)
    pos = centers[c_ids] + rng.standard_normal((n, 2)) * 0.85
    mass = rng.uniform(0.5, 2.0, size=n)
    return pos, mass


@dataclass(frozen=True)
class BHBenchRow:
    n: int
    theta: float
    exact_interactions: int
    bh_interactions: int
    interaction_reduction_x: float
    rel_l2_err: float
    exact_ms: float
    bh_ms: float
    wall_speedup_x: float


def run_benchmark_sweep(
    ns: tuple[int, ...] = (500, 2000, 5000),
    thetas: tuple[float, ...] = (0.0, 0.3, 0.5, 0.8),
    seed: int = 42,
) -> list[BHBenchRow]:
    """Benchmark Exact O(N^2) vs Barnes-Hut across N and theta."""
    rows: list[BHBenchRow] = []
    for n in ns:
        pos, mass = generate_clustered_particles(n=n, seed=seed)
        f_exact, exact_inter, exact_ms = exact_nbody_forces(pos, mass)
        # Skip theta=0.0 at N=5000 (equivalent to 25M exact pairs via tree); always run at N=500
        active_thetas = thetas if n <= 500 else tuple(t for t in thetas if t > 0.0)
        for th in active_thetas:
            f_bh, bh_inter, bh_ms = barnes_hut_forces(pos, mass, theta=th)
            err = relative_l2_error(f_bh, f_exact)
            rows.append(
                BHBenchRow(
                    n=n,
                    theta=th,
                    exact_interactions=exact_inter,
                    bh_interactions=bh_inter,
                    interaction_reduction_x=exact_inter / max(1, bh_inter),
                    rel_l2_err=err,
                    exact_ms=exact_ms,
                    bh_ms=bh_ms,
                    wall_speedup_x=exact_ms / max(1e-9, bh_ms),
                )
            )
    return rows


if __name__ == "__main__":
    print("Barnes-Hut O(N log N) Quadtree Multipole vs Exact O(N^2) All-Pairs Benchmark")
    hdr = (
        f"{'N':>5} | {'theta':>5} | {'Exact Pairs':>11} | {'BH Inter':>10} ({'Red':>7}) | "
        f"{'Rel L2 Err':>10} | {'Exact ms':>8} | {'BH ms':>8} ({'Spd':>6})"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in run_benchmark_sweep():
        print(
            f"{r.n:>5d} | {r.theta:>5.1f} | {r.exact_interactions:>11,d} | "
            f"{r.bh_interactions:>10,d} ({r.interaction_reduction_x:>6.2f}x) | "
            f"{r.rel_l2_err:>10.2e} | {r.exact_ms:>8.1f} | {r.bh_ms:>8.1f} ({r.wall_speedup_x:>5.2f}x)"
        )
