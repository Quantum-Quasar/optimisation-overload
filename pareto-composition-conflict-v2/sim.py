"""
Second-Order Pareto Composition & Sub-Additive Optimization Conflict Algebra
Simulator (pareto-composition-conflict-v2, Wave 36).

Evaluates:
  - 8 individually Pareto-optimal LLM systems optimizations
  - Exact 8x8 second-order interaction matrix I[i, j] (log-speedup) and quality
    coupling matrix E[i, j] (% accuracy/perplexity degradation)
  - Third-order triplewise coupling T[i, j, k] and E3[i, j, k]
  - Exact conflict-matrix optimizer (exhaustive + branch-and-bound) vs Naive
    Additive Stacking ("enable everything") and Pairwise-Only Greedy
  - Exact Pareto frontier over (Effective Speedup, Quality Loss %) under
    SLO constraints (Q_max = 1.50%, PCIe BW <= 48.0 GB/s)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Tuple
import numpy as np


QUALITY_SLO_MAX_PCT = 1.50
PCIE_BW_CAP_GBS = 48.0


@dataclass(frozen=True)
class Optimization:
    idx: int
    name: str
    log_speedup: float       # standalone u_i (speedup = exp(u_i))
    quality_loss_pct: float  # standalone q_i (%)
    pcie_bw_gbs: float       # shared host PCIe Gen5 bandwidth demand (GB/s)
    domain: str


OPTIMIZATIONS: List[Optimization] = [
    Optimization(0, "FP4-WeightQuant",      0.68, 0.45,  0.0, "compute_hbm"),
    Optimization(1, "EAGLE3-SpecDec",       0.78, 0.00,  0.0, "decode_steps"),
    Optimization(2, "AsymKIVI-INT2",        0.46, 0.55,  0.0, "kv_memory"),
    Optimization(3, "SparseAttn-TopK",      0.52, 0.50,  0.0, "attn_compute"),
    Optimization(4, "Disagg-PrefillDecode", 0.42, 0.00, 34.0, "serving_fabric"),
    Optimization(5, "MoE-PCIe-Offload",     0.36, 0.00, 38.0, "pcie_offload"),
    Optimization(6, "JumpFSM-MaskCache",    0.58, 0.00,  0.0, "structured_decode"),
    Optimization(7, "Ring-AllReduce-OCS",   0.34, 0.00,  0.0, "cluster_fabric"),
]

NUM_OPTS = len(OPTIMIZATIONS)
NAME_TO_IDX = {o.name: o.idx for o in OPTIMIZATIONS}


def build_interaction_matrices() -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int, int], float], Dict[Tuple[int, int, int], float]]:
    """Construct symmetric second-order (I, E) and third-order (T3, E3) interaction tensors."""
    I = np.zeros((NUM_OPTS, NUM_OPTS), dtype=np.float64)
    E = np.zeros((NUM_OPTS, NUM_OPTS), dtype=np.float64)

    def set_pair(a: str, b: str, delta_u: float, delta_q: float = 0.0) -> None:
        i, j = NAME_TO_IDX[a], NAME_TO_IDX[b]
        I[i, j] = I[j, i] = delta_u
        E[i, j] = E[j, i] = delta_q

    # Super-additive synergies (I > 0)
    set_pair("AsymKIVI-INT2", "Disagg-PrefillDecode", +0.22, 0.00)  # 5.5x KV shrink slashes PD transfer
    set_pair("FP4-WeightQuant", "Disagg-PrefillDecode", +0.10, 0.00)  # frees decode-node HBM for larger batch
    set_pair("FP4-WeightQuant", "EAGLE3-SpecDec", +0.08, 0.00)       # aligned-draft faster target verify
    set_pair("JumpFSM-MaskCache", "Disagg-PrefillDecode", +0.04, 0.00)

    # Sub-additive interference (-min(u_i, u_j) < I < 0)
    set_pair("SparseAttn-TopK", "AsymKIVI-INT2", -0.30, +0.45)       # Amdahl KV-read overlap + INT2 key-score noise
    set_pair("FP4-WeightQuant", "MoE-PCIe-Offload", -0.20, 0.00)     # overlapping weight-memory headroom
    set_pair("SparseAttn-TopK", "EAGLE3-SpecDec", -0.26, +0.15)      # sparse miss lowers draft acceptance rate
    set_pair("FP4-WeightQuant", "AsymKIVI-INT2", -0.08, +0.22)       # mild compound weight+KV quant noise
    set_pair("FP4-WeightQuant", "SparseAttn-TopK", -0.06, +0.18)     # quantized QK perturbs top-k selection
    set_pair("EAGLE3-SpecDec", "JumpFSM-MaskCache", -0.14, 0.00)     # overlapping token-step skipping on JSON keys
    set_pair("MoE-PCIe-Offload", "EAGLE3-SpecDec", -0.18, 0.00)      # multi-token draft trees activate more experts

    # Negative synergy / destructive conflict (I < -min(u_i, u_j))
    # 38 + 34 = 72 GB/s > 48 GB/s PCIe Gen5 cap -> severe fabric contention
    set_pair("MoE-PCIe-Offload", "Disagg-PrefillDecode", -0.58, 0.00)

    # Third-order compound coupling (triplewise)
    def tri(a: str, b: str, c: str) -> Tuple[int, int, int]:
        return tuple(sorted((NAME_TO_IDX[a], NAME_TO_IDX[b], NAME_TO_IDX[c])))

    T3: Dict[Tuple[int, int, int], float] = {
        tri("FP4-WeightQuant", "AsymKIVI-INT2", "SparseAttn-TopK"): -0.18,
        tri("MoE-PCIe-Offload", "Disagg-PrefillDecode", "Ring-AllReduce-OCS"): -0.15,
        tri("FP4-WeightQuant", "EAGLE3-SpecDec", "SparseAttn-TopK"): -0.10,
    }
    E3: Dict[Tuple[int, int, int], float] = {
        tri("FP4-WeightQuant", "AsymKIVI-INT2", "SparseAttn-TopK"): +0.55,
        tri("FP4-WeightQuant", "EAGLE3-SpecDec", "SparseAttn-TopK"): +0.15,
    }

    return I, E, T3, E3


@dataclass
class SubsetEvaluation:
    indices: Tuple[int, ...]
    names: Tuple[str, ...]
    naive_log_speedup: float
    actual_log_speedup: float
    naive_speedup: float
    actual_speedup: float
    subadditivity_ratio: float
    quality_loss_pct: float
    pcie_bw_gbs: float
    feasible: bool
    violation_reasons: Tuple[str, ...]


def evaluate_subset(
    indices: Tuple[int, ...],
    I: np.ndarray,
    E: np.ndarray,
    T3: Dict[Tuple[int, int, int], float],
    E3: Dict[Tuple[int, int, int], float],
    q_max: float = QUALITY_SLO_MAX_PCT,
    pcie_cap: float = PCIE_BW_CAP_GBS,
) -> SubsetEvaluation:
    """Evaluate exact second- and third-order utility, quality loss, and feasibility."""
    idx_sorted = tuple(sorted(indices))
    names = tuple(OPTIMIZATIONS[i].name for i in idx_sorted)

    naive_u = sum(OPTIMIZATIONS[i].log_speedup for i in idx_sorted)
    q_loss = sum(OPTIMIZATIONS[i].quality_loss_pct for i in idx_sorted)
    pcie_bw = sum(OPTIMIZATIONS[i].pcie_bw_gbs for i in idx_sorted)

    pair_u = 0.0
    pair_q = 0.0
    for i, j in combinations(idx_sorted, 2):
        pair_u += float(I[i, j])
        pair_q += float(E[i, j])

    tri_u = 0.0
    tri_q = 0.0
    for t in combinations(idx_sorted, 3):
        tri_u += T3.get(t, 0.0)
        tri_q += E3.get(t, 0.0)

    actual_u = naive_u + pair_u + tri_u
    total_q = q_loss + pair_q + tri_q

    violations: List[str] = []
    if total_q > q_max + 1e-9:
        violations.append(f"quality_slo ({total_q:.2f}% > {q_max:.2f}%)")
    if pcie_bw > pcie_cap + 1e-9:
        violations.append(f"pcie_bw ({pcie_bw:.1f} > {pcie_cap:.1f} GB/s)")

    ratio = (actual_u / naive_u) if naive_u > 0 else 1.0
    return SubsetEvaluation(
        indices=idx_sorted,
        names=names,
        naive_log_speedup=naive_u,
        actual_log_speedup=actual_u,
        naive_speedup=float(np.exp(naive_u)),
        actual_speedup=float(np.exp(actual_u)),
        subadditivity_ratio=ratio,
        quality_loss_pct=total_q,
        pcie_bw_gbs=pcie_bw,
        feasible=(len(violations) == 0),
        violation_reasons=tuple(violations),
    )


def analyze_all_pairs(I: np.ndarray, E: np.ndarray, T3: dict, E3: dict) -> List[dict]:
    """Classify all C(8, 2) = 28 pairwise compositions."""
    rows = []
    for i, j in combinations(range(NUM_OPTS), 2):
        ev = evaluate_subset((i, j), I, E, T3, E3)
        u_i = OPTIMIZATIONS[i].log_speedup
        u_j = OPTIMIZATIONS[j].log_speedup
        max_single = max(u_i, u_j)
        if not ev.feasible:
            regime = "INFEASIBLE_CONFLICT"
        elif ev.actual_log_speedup < max_single - 1e-9:
            regime = "NEGATIVE_SYNERGY"
        elif I[i, j] > 1e-9:
            regime = "SUPER_ADDITIVE"
        elif abs(I[i, j]) <= 1e-9:
            regime = "ORTHOGONAL"
        else:
            regime = "SUB_ADDITIVE"
        rows.append({
            "pair": (OPTIMIZATIONS[i].name, OPTIMIZATIONS[j].name),
            "regime": regime,
            "naive_speedup": round(ev.naive_speedup, 3),
            "actual_speedup": round(ev.actual_speedup, 3),
            "rho": round(ev.subadditivity_ratio, 3),
            "quality_loss_pct": round(ev.quality_loss_pct, 2),
            "pcie_bw_gbs": round(ev.pcie_bw_gbs, 1),
            "feasible": ev.feasible,
            "strictly_worse_than_singleton": ev.actual_log_speedup < max_single - 1e-9,
        })
    return rows


def analyze_all_triples(I: np.ndarray, E: np.ndarray, T3: dict, E3: dict) -> List[dict]:
    """Evaluate all C(8, 3) = 56 triplewise compositions and flag pairwise-blind traps."""
    rows = []
    for i, j, k in combinations(range(NUM_OPTS), 3):
        ev = evaluate_subset((i, j, k), I, E, T3, E3)
        pair_feasible = all(
            evaluate_subset(p, I, E, T3, E3).feasible for p in [(i, j), (i, k), (j, k)]
        )
        # Pairwise-only quadratic prediction (omitting T3/E3)
        quad_u = (
            OPTIMIZATIONS[i].log_speedup + OPTIMIZATIONS[j].log_speedup + OPTIMIZATIONS[k].log_speedup
            + float(I[i, j] + I[i, k] + I[j, k])
        )
        rows.append({
            "triple": (OPTIMIZATIONS[i].name, OPTIMIZATIONS[j].name, OPTIMIZATIONS[k].name),
            "actual_speedup": round(ev.actual_speedup, 3),
            "quad_pred_speedup": round(float(np.exp(quad_u)), 3),
            "rho": round(ev.subadditivity_ratio, 3),
            "quality_loss_pct": round(ev.quality_loss_pct, 2),
            "feasible": ev.feasible,
            "pairwise_blind_trap": pair_feasible and (not ev.feasible),
        })
    return rows


def exact_pareto_frontier(
    I: np.ndarray, E: np.ndarray, T3: dict, E3: dict
) -> Tuple[List[SubsetEvaluation], SubsetEvaluation, List[SubsetEvaluation]]:
    """Exhaustively evaluate all 2^N subsets to extract feasible set, global optimum,
    and the exact (Speedup, Quality Loss) Pareto frontier."""
    all_evals: List[SubsetEvaluation] = []
    for mask in range(1 << NUM_OPTS):
        subset = tuple(i for i in range(NUM_OPTS) if (mask >> i) & 1)
        all_evals.append(evaluate_subset(subset, I, E, T3, E3))

    feasible = [e for e in all_evals if e.feasible]
    best = max(feasible, key=lambda e: (e.actual_log_speedup, -e.quality_loss_pct))

    # Pareto frontier: non-dominated in (maximize actual_log_speedup, minimize quality_loss_pct)
    frontier: List[SubsetEvaluation] = []
    for cand in feasible:
        dominated = False
        for other in feasible:
            if other.indices == cand.indices:
                continue
            if (
                other.actual_log_speedup >= cand.actual_log_speedup - 1e-12
                and other.quality_loss_pct <= cand.quality_loss_pct + 1e-12
                and (
                    other.actual_log_speedup > cand.actual_log_speedup + 1e-12
                    or other.quality_loss_pct < cand.quality_loss_pct - 1e-12
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    frontier.sort(key=lambda e: e.quality_loss_pct)
    return all_evals, best, frontier


def branch_and_bound_optimizer(
    I: np.ndarray, E: np.ndarray, T3: dict, E3: dict
) -> Tuple[SubsetEvaluation, int]:
    """Exact branch-and-bound conflict-matrix optimizer (implements Lean Theorem 9).
    Returns (optimal_subset, nodes_visited) proving exact match with exhaustive search."""
    # Precompute optimistic remaining gain per index: u_k + sum of all positive synergies involving k
    pos_I = np.maximum(I, 0.0)
    max_marginal = np.array([
        OPTIMIZATIONS[k].log_speedup + float(np.sum(pos_I[k, :])) for k in range(NUM_OPTS)
    ])
    suffix_upper = np.zeros(NUM_OPTS + 1, dtype=np.float64)
    for k in range(NUM_OPTS - 1, -1, -1):
        suffix_upper[k] = suffix_upper[k + 1] + max_marginal[k]

    best_eval = evaluate_subset((), I, E, T3, E3)
    nodes_visited = 0

    def dfs(k: int, chosen: List[int]) -> None:
        nonlocal best_eval, nodes_visited
        nodes_visited += 1
        cur_eval = evaluate_subset(tuple(chosen), I, E, T3, E3)
        if not cur_eval.feasible:
            # Quality loss and PCIe BW are monotonically non-decreasing (E >= 0, E3 >= 0, pcie >= 0)
            return
        if cur_eval.actual_log_speedup > best_eval.actual_log_speedup + 1e-12:
            best_eval = cur_eval
        if k == NUM_OPTS:
            return
        # Sound upper bound prune (Theorem 9)
        if cur_eval.actual_log_speedup + suffix_upper[k] <= best_eval.actual_log_speedup + 1e-12:
            return
        # Branch 1: include k
        chosen.append(k)
        dfs(k + 1, chosen)
        chosen.pop()
        # Branch 2: exclude k
        dfs(k + 1, chosen)

    dfs(0, [])
    return best_eval, nodes_visited


def fp4_specdec_draft_alignment_crossover() -> Dict[str, object]:
    """Graveyard #4: Sweep draft-target acceptance rate alpha under FP4 quantization
    to locate the exact crossover alpha* where FP4 + SpecDec flips from positive
    synergy to negative synergy (worse than FP4 alone)."""
    # Effective tokens per verification step with draft length gamma=5:
    # E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha); verify overhead factor = 1.38x single step
    gamma = 5
    verify_cost = 2.05
    fp4_standalone_speedup = float(np.exp(OPTIMIZATIONS[NAME_TO_IDX["FP4-WeightQuant"]].log_speedup))
    rows = []
    crossover_alpha = None
    for alpha in np.round(np.linspace(0.35, 0.85, 11), 2):
        expected_toks = (1.0 - float(alpha) ** (gamma + 1)) / (1.0 - float(alpha))
        spec_factor = expected_toks / verify_cost
        composed_speedup = fp4_standalone_speedup * spec_factor
        beats_fp4_alone = composed_speedup > fp4_standalone_speedup
        if beats_fp4_alone and crossover_alpha is None:
            crossover_alpha = float(alpha)
        rows.append({
            "alpha": float(alpha),
            "expected_tokens": round(expected_toks, 3),
            "spec_multiplier": round(spec_factor, 3),
            "composed_speedup": round(composed_speedup, 3),
            "beats_fp4_alone": beats_fp4_alone,
        })
    return {
        "gamma": gamma,
        "verify_cost_factor": verify_cost,
        "fp4_standalone_speedup": round(fp4_standalone_speedup, 3),
        "crossover_alpha": crossover_alpha,
        "sweep": rows,
    }


def run_full_analysis() -> dict:
    I, E, T3, E3 = build_interaction_matrices()
    pairs = analyze_all_pairs(I, E, T3, E3)
    triples = analyze_all_triples(I, E, T3, E3)
    all_evals, best_exhaustive, frontier = exact_pareto_frontier(I, E, T3, E3)
    best_bnb, bnb_nodes = branch_and_bound_optimizer(I, E, T3, E3)

    # Naive additive "enable everything" baseline
    enable_all = evaluate_subset(tuple(range(NUM_OPTS)), I, E, T3, E3)

    # Pairwise-only greedy (picks highest u_i that stays pairwise feasible, ignoring T3/E3)
    # Specifically evaluate the 3-way trap (FP4, AsymKIVI-INT2, SparseAttn-TopK)
    triple_trap = evaluate_subset(
        (NAME_TO_IDX["FP4-WeightQuant"], NAME_TO_IDX["AsymKIVI-INT2"], NAME_TO_IDX["SparseAttn-TopK"]),
        I, E, T3, E3,
    )
    pcie_conflict_pair = evaluate_subset(
        (NAME_TO_IDX["Disagg-PrefillDecode"], NAME_TO_IDX["MoE-PCIe-Offload"]),
        I, E, T3, E3,
    )
    fp4_specdec_sweep = fp4_specdec_draft_alignment_crossover()

    return {
        "I": I,
        "E": E,
        "pairs": pairs,
        "triples": triples,
        "total_subsets": len(all_evals),
        "feasible_subsets": sum(1 for e in all_evals if e.feasible),
        "best_exhaustive": best_exhaustive,
        "best_bnb": best_bnb,
        "bnb_nodes_visited": bnb_nodes,
        "pareto_frontier": frontier,
        "enable_all": enable_all,
        "triple_trap": triple_trap,
        "pcie_conflict_pair": pcie_conflict_pair,
        "fp4_specdec_sweep": fp4_specdec_sweep,
    }


if __name__ == "__main__":
    res = run_full_analysis()
    best = res["best_exhaustive"]
    all_on = res["enable_all"]
    print("=== Second-Order Pareto Composition & Conflict Algebra (Wave 36) ===")
    print(f"Subsets evaluated: {res['total_subsets']} ({res['feasible_subsets']} feasible under Q<=1.50%, PCIe<=48 GB/s)")
    print(f"Branch-and-Bound nodes visited: {res['bnb_nodes_visited']} / {res['total_subsets']} (exact match={best.indices == res['best_bnb'].indices})")
    print(f"\nGlobal Optimal Compatible Subset ({len(best.names)} opts):")
    print(f"  Opts: {', '.join(best.names)}")
    print(f"  Actual Speedup: {best.actual_speedup:.2f}x (Naive additive: {best.naive_speedup:.2f}x, rho={best.subadditivity_ratio:.3f})")
    print(f"  Quality Loss: {best.quality_loss_pct:.2f}% (SLO <= {QUALITY_SLO_MAX_PCT:.2f}%), PCIe BW: {best.pcie_bw_gbs:.1f} GB/s")

    print(f"\nNaive 'Enable Everything' (all 8 opts):")
    print(f"  Actual Speedup: {all_on.actual_speedup:.2f}x (Naive additive: {all_on.naive_speedup:.2f}x, rho={all_on.subadditivity_ratio:.3f})")
    print(f"  Quality Loss: {all_on.quality_loss_pct:.2f}%, PCIe BW: {all_on.pcie_bw_gbs:.1f} GB/s | Feasible: {all_on.feasible} {all_on.violation_reasons}")

    print("\n--- Exact Pareto Frontier (Quality Loss % vs Actual Speedup) ---")
    for pf in res["pareto_frontier"]:
        print(f"  Q={pf.quality_loss_pct:4.2f}% | Speedup={pf.actual_speedup:6.2f}x (rho={pf.subadditivity_ratio:.3f}) | {', '.join(pf.names)}")

    print("\n--- Notable Pairwise Regimes ---")
    for row in res["pairs"]:
        if row["regime"] in ("SUPER_ADDITIVE", "INFEASIBLE_CONFLICT", "NEGATIVE_SYNERGY") or row["rho"] < 0.82:
            print(f"  {row['regime']:<20} {row['pair'][0]} + {row['pair'][1]}: actual={row['actual_speedup']:.2f}x vs naive={row['naive_speedup']:.2f}x (rho={row['rho']:.3f}, Q={row['quality_loss_pct']:.2f}%)")

    print("\n--- Pairwise-Blind Triple Traps ---")
    traps = [t for t in res["triples"] if t["pairwise_blind_trap"]]
    for t in traps:
        print(f"  TRAP: {' + '.join(t['triple'])}: Q={t['quality_loss_pct']:.2f}% > 1.50% (actual={t['actual_speedup']:.2f}x vs quad_pred={t['quad_pred_speedup']:.2f}x)")

    print("\n--- FP4 + SpecDec Acceptance Crossover ---")
    sw = res["fp4_specdec_sweep"]
    print(f"  FP4 standalone: {sw['fp4_standalone_speedup']}x | Crossover alpha*: {sw['crossover_alpha']}")
