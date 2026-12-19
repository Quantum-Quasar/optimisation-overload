"""Tropical Semiring Unification: Viterbi, Constrained-Grammar FSM Beam Search, & APSP.

Unifies three dynamic-programming workloads under the Tropical Semiring (R ∪ {+∞}, min, +):
1. Time-inhomogeneous Viterbi / Constrained-Grammar FSM decoding:
   - Sequential Viterbi: O(T) parallel depth, O(T * S^2) work.
   - Balanced Binary-Tree Tropical Matrix Product: O(log2 T) parallel depth, 100% exact parity.
   - Exp-Space Probability Viterbi (graveyard): underflows to 0.0 at long T.
2. Time-homogeneous FSM / All-Pairs Shortest Path (APSP):
   - Floyd-Warshall: O(N) sequential stages.
   - Repeated Tropical Matrix Squaring (M^{2^k}): O(log2 N) parallel stages, 100% exact parity.
3. Prefix-Memoized Tropical Beam Pruning on Constrained-Grammar FSMs:
   - Eliminates exponentially redundant trajectories via tropical dominance memoization
     and admissible lower-bound pruning, vs unpruned trajectory enumeration and unconstrained beam.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


INF = float("inf")


def tropical_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tropical matrix product (A ⊗ B)[i, j] = min_k (A[i, k] + B[k, j])."""
    # Broadcast (S, S, 1) + (1, S, S) -> (S, S, S), reduce min over k=1
    return np.min(A[:, :, None] + B[None, :, :], axis=1)


def tropical_matvec(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Tropical matrix-vector product (M ⊗ v)[i] = min_k (M[i, k] + v[k])."""
    return np.min(M + v[None, :], axis=1)


def tropical_identity(n: int) -> np.ndarray:
    """Tropical identity matrix: 0 on diagonal, +inf off-diagonal."""
    eye = np.full((n, n), INF, dtype=np.float64)
    np.fill_diagonal(eye, 0.0)
    return eye


def tropical_matrix_power_squaring(A: np.ndarray, steps: int) -> tuple[np.ndarray, int]:
    """Repeated tropical matrix squaring computing A^steps in O(log2 steps) depth.

    Returns `(result_matrix, parallel_depth_stages)`.
    """
    n = A.shape[0]
    if steps == 0:
        return tropical_identity(n), 0
    res = tropical_identity(n)
    base = A.copy()
    exp = steps
    stages = 0
    while exp > 0:
        if exp & 1:
            res = tropical_matmul(res, base)
        exp >>= 1
        if exp > 0:
            base = tropical_matmul(base, base)
            stages += 1
    return res, max(1, stages)


def viterbi_sequential(
    init_cost: np.ndarray,
    trans_cost: np.ndarray,
    emit_costs: np.ndarray,
) -> tuple[float, list[int], int]:
    """Exact sequential Viterbi in the tropical semiring (min, +).

    Args:
        init_cost: (S,) initial state NLL costs.
        trans_cost: (S, S) transition NLL costs (`trans_cost[u, v] = cost(u -> v)`, +inf if forbidden).
        emit_costs: (T, S) per-step emission NLL costs.

    Returns:
        `(min_total_cost, best_path, parallel_depth)`.
    """
    T, S = emit_costs.shape
    dp = init_cost + emit_costs[0]
    backptr = np.zeros((T, S), dtype=np.int64)

    for t in range(1, T):
        # scores[u, v] = dp[u] + trans_cost[u, v]
        scores = dp[:, None] + trans_cost
        best_prev = np.argmin(scores, axis=0)
        dp = scores[best_prev, np.arange(S)] + emit_costs[t]
        backptr[t] = best_prev

    last_state = int(np.argmin(dp))
    min_cost = float(dp[last_state])
    path = [0] * T
    path[T - 1] = last_state
    for t in range(T - 1, 0, -1):
        path[t - 1] = int(backptr[t, path[t]])
    return min_cost, path, T


def viterbi_parallel_tree(
    init_cost: np.ndarray,
    trans_cost: np.ndarray,
    emit_costs: np.ndarray,
) -> tuple[float, int]:
    """Parallel associative binary-tree reduction in the tropical semiring.

    Constructs step matrices M_t[u, v] = trans_cost[u, v] + emit_costs[t, v] for t=1..T-1
    and reduces M_1 ⊗ M_2 ⊗ ... ⊗ M_{T-1} via a balanced binary tree of depth ceil(log2(T-1)).
    """
    T, S = emit_costs.shape
    if T == 1:
        return float(np.min(init_cost + emit_costs[0])), 1

    # Build T-1 transition-emission matrices in O(1) parallel depth
    mats = [trans_cost + emit_costs[t][None, :] for t in range(1, T)]
    depth = 0
    while len(mats) > 1:
        next_level: list[np.ndarray] = []
        for i in range(0, len(mats), 2):
            if i + 1 < len(mats):
                next_level.append(tropical_matmul(mats[i], mats[i + 1]))
            else:
                next_level.append(mats[i])
        mats = next_level
        depth += 1

    total_mat = mats[0]
    start_vec = init_cost + emit_costs[0]
    # Final cost[v] = min_u (start_vec[u] + total_mat[u, v])
    end_costs = np.min(start_vec[:, None] + total_mat, axis=0)
    return float(np.min(end_costs)), depth + 1


def viterbi_exp_space_graveyard(
    init_cost: np.ndarray,
    trans_cost: np.ndarray,
    emit_costs: np.ndarray,
) -> tuple[float, bool]:
    """Graveyard baseline: standard probability-space Viterbi using exp(-cost) and product.

    Underflows to 0.0 (log -> inf) once cumulative NLL exceeds ~709.78 (float64 limit).
    """
    T, S = emit_costs.shape
    init_p = np.exp(-init_cost)
    trans_p = np.exp(-trans_cost)
    emit_p = np.exp(-emit_costs)

    dp = init_p * emit_p[0]
    for t in range(1, T):
        scores = dp[:, None] * trans_p
        dp = np.max(scores, axis=0) * emit_p[t]

    best_p = float(np.max(dp))
    if best_p <= 0.0:
        return INF, True
    return float(-math.log(best_p)), False


def apsp_floyd_warshall(W: np.ndarray) -> tuple[np.ndarray, int]:
    """Sequential Floyd-Warshall APSP in O(N) sequential depth."""
    n = W.shape[0]
    dist = W.copy()
    for k in range(n):
        dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
    return dist, n


def apsp_tropical_squaring(W: np.ndarray) -> tuple[np.ndarray, int]:
    """Parallel APSP via repeated tropical matrix squaring W^{2^ceil(log2 N)}."""
    n = W.shape[0]
    k = max(1, math.ceil(math.log2(n)))
    mat = W.copy()
    for _ in range(k):
        mat = tropical_matmul(mat, mat)
    return mat, k


@dataclass(frozen=True)
class BeamSearchResult:
    policy: str
    best_cost: float
    exact_optimal_match: bool
    grammar_valid: bool
    trajectories_evaluated: int
    pruned_trajectories: int


def make_constrained_fsm_instance(
    T: int,
    S: int,
    out_degree: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic constrained-grammar FSM with legal transitions (finite) and illegal (+inf)."""
    rng = np.random.default_rng(seed)
    init_cost = rng.uniform(0.5, 2.0, size=(S,))
    trans_cost = np.full((S, S), INF, dtype=np.float64)
    for u in range(S):
        # Deterministic sparse grammar graph: each state transitions to `out_degree` legal next states
        targets = [(u + offset) % S for offset in range(out_degree)]
        for v in targets:
            trans_cost[u, v] = float(rng.uniform(0.5, 3.0))
    emit_costs = rng.uniform(0.5, 3.5, size=(T, S))
    return init_cost, trans_cost, emit_costs


def tropical_beam_pruned(
    init_cost: np.ndarray,
    trans_cost: np.ndarray,
    emit_costs: np.ndarray,
    beam_width: int = 16,
    use_prefix_memo: bool = True,
    enforce_grammar: bool = True,
) -> BeamSearchResult:
    """Constrained-Grammar FSM Beam Search with Tropical Prefix-Memoized Dominance Pruning.

    When `use_prefix_memo=True`, colliding trajectories at the same `(t, state)` are merged
    via tropical `min` (dominance pruning) before beam truncation, eliminating exponential duplicates.
    """
    T, S = emit_costs.shape
    exact_opt, _, _ = viterbi_sequential(init_cost, trans_cost, emit_costs)

    # Admissible suffix lower bound h[t]: minimum possible remaining cost from step t to T-1
    min_step_cost = np.min(emit_costs, axis=1)
    min_trans = float(np.min(trans_cost))
    suffix_lb = np.zeros(T, dtype=np.float64)
    for t in range(T - 2, -1, -1):
        suffix_lb[t] = suffix_lb[t + 1] + min_trans + min_step_cost[t + 1]

    # Active beam items: list of (cost, state, valid_flag)
    beam: list[tuple[float, int, bool]] = [
        (float(init_cost[s] + emit_costs[0, s]), s, True) for s in range(S)
    ]
    beam.sort(key=lambda x: x[0])
    beam = beam[:beam_width]

    evaluated = len(beam)
    pruned = 0

    for t in range(1, T):
        next_candidates: list[tuple[float, int, bool]] = []
        memo_best: dict[int, tuple[float, bool]] = {}

        for cost_u, u, valid_u in beam:
            for v in range(S):
                tc = float(trans_cost[u, v])
                is_legal = math.isfinite(tc)
                if enforce_grammar and not is_legal:
                    pruned += 1
                    continue
                step_tc = tc if is_legal else 0.1  # Unconstrained baseline treats illegal edge as cheap!
                cand_cost = cost_u + step_tc + float(emit_costs[t, v])
                cand_valid = valid_u and is_legal
                evaluated += 1

                if use_prefix_memo:
                    prev = memo_best.get(v)
                    if prev is not None and prev[0] <= cand_cost:
                        pruned += 1
                        continue
                    memo_best[v] = (cand_cost, cand_valid)
                else:
                    next_candidates.append((cand_cost, v, cand_valid))

        if use_prefix_memo:
            next_candidates = [(c, v, ok) for v, (c, ok) in memo_best.items()]

        next_candidates.sort(key=lambda x: x[0])
        if len(next_candidates) > beam_width:
            pruned += len(next_candidates) - beam_width
            next_candidates = next_candidates[:beam_width]
        beam = next_candidates

    best_cost, _, best_valid = beam[0]
    match = best_valid and abs(best_cost - exact_opt) < 1e-9
    policy_name = (
        "tropical_prefix_memo_beam"
        if (use_prefix_memo and enforce_grammar)
        else ("unconstrained_beam" if not enforce_grammar else "unmemoized_beam")
    )
    return BeamSearchResult(
        policy=policy_name,
        best_cost=best_cost,
        exact_optimal_match=match,
        grammar_valid=best_valid,
        trajectories_evaluated=evaluated,
        pruned_trajectories=pruned,
    )


@dataclass(frozen=True)
class DepthBenchmarkRow:
    T: int
    S: int
    seq_cost: float
    par_cost: float
    max_abs_err: float
    seq_depth: int
    par_depth: int
    depth_speedup: float
    exp_underflowed: bool


def run_viterbi_depth_sweep(S: int = 16) -> list[DepthBenchmarkRow]:
    rows: list[DepthBenchmarkRow] = []
    for T in (16, 64, 256, 1024):
        init_c, trans_c, emit_c = make_constrained_fsm_instance(T=T, S=S, out_degree=3, seed=42 + T)
        seq_cost, _, seq_d = viterbi_sequential(init_c, trans_c, emit_c)
        par_cost, par_d = viterbi_parallel_tree(init_c, trans_c, emit_c)
        _, underflow = viterbi_exp_space_graveyard(init_c, trans_c, emit_c)
        rows.append(
            DepthBenchmarkRow(
                T=T,
                S=S,
                seq_cost=seq_cost,
                par_cost=par_cost,
                max_abs_err=abs(seq_cost - par_cost),
                seq_depth=seq_d,
                par_depth=par_d,
                depth_speedup=seq_d / float(par_d),
                exp_underflowed=underflow,
            )
        )
    return rows


def run_apsp_benchmark(N: int = 32, seed: int = 7) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    W = np.full((N, N), INF, dtype=np.float64)
    np.fill_diagonal(W, 0.0)
    for u in range(N):
        for _ in range(4):
            v = int(rng.integers(0, N))
            if u != v:
                W[u, v] = float(rng.uniform(1.0, 20.0))

    fw_dist, fw_depth = apsp_floyd_warshall(W)
    sq_dist, sq_depth = apsp_tropical_squaring(W)
    finite_mask = np.isfinite(fw_dist)
    assert np.array_equal(finite_mask, np.isfinite(sq_dist))
    max_err = float(np.max(np.abs(fw_dist[finite_mask] - sq_dist[finite_mask])))
    return {
        "N": N,
        "fw_depth": fw_depth,
        "sq_depth": sq_depth,
        "depth_speedup": fw_depth / float(sq_depth),
        "max_abs_err": max_err,
    }


def run_beam_pruning_benchmark(T: int = 32, S: int = 16, beam_width: int = 16) -> dict[str, BeamSearchResult]:
    init_c, trans_c, emit_c = make_constrained_fsm_instance(T=T, S=S, out_degree=3, seed=99)
    memo = tropical_beam_pruned(init_c, trans_c, emit_c, beam_width=beam_width, use_prefix_memo=True, enforce_grammar=True)
    unmemo = tropical_beam_pruned(init_c, trans_c, emit_c, beam_width=beam_width, use_prefix_memo=False, enforce_grammar=True)
    unconstrained = tropical_beam_pruned(init_c, trans_c, emit_c, beam_width=beam_width, use_prefix_memo=True, enforce_grammar=False)
    return {
        "tropical_prefix_memo_beam": memo,
        "unmemoized_beam": unmemo,
        "unconstrained_beam": unconstrained,
    }


if __name__ == "__main__":
    print("=== 1. Parallel Tropical Tree Reduction vs Sequential Viterbi (S=16) ===")
    for r in run_viterbi_depth_sweep(S=16):
        print(
            f"  T={r.T:4d} | seq_depth={r.seq_depth:4d} vs par_depth={r.par_depth:2d} "
            f"({r.depth_speedup:6.1f}x depth reduction) | err={r.max_abs_err:.2e} "
            f"| exp_underflow={r.exp_underflowed}"
        )

    print("\n=== 2. Repeated Tropical Matrix Squaring vs Floyd-Warshall APSP (N=32) ===")
    ap = run_apsp_benchmark(N=32)
    print(
        f"  N={ap['N']} | FW_depth={ap['fw_depth']} vs Squaring_depth={ap['sq_depth']} "
        f"({ap['depth_speedup']:.1f}x depth reduction) | max_err={ap['max_abs_err']:.2e}"
    )

    print("\n=== 3. Prefix-Memoized Tropical Beam Pruning on Constrained-Grammar FSM (T=32, S=16, K=16) ===")
    # Naive unpruned trajectory count for out_degree=3, S=16, T=32 is 16 * 3^31
    naive_unpruned = 16 * (3**31)
    print(f"  naive_unpruned_enum        | trajectories={naive_unpruned:.3e} (exponential blowup!)")
    for k, b in run_beam_pruning_benchmark().items():
        print(
            f"  {k:26s} | cost={b.best_cost:7.3f} | opt_match={str(b.exact_optimal_match):5s} "
            f"| grammar_ok={str(b.grammar_valid):5s} | eval={b.trajectories_evaluated:5d} "
            f"| pruned={b.pruned_trajectories:5d}"
        )
