"""Automated symbolic tensor-shape, broadcast, and memory-aliasing verifier
over dynamic computational graphs.

Implements:
  - Algo 1: Interval-Affine-SMT-ShapeVerifier (sound affine symbolic shape &
    broadcast verification + minimal counterexample synthesis).
  - Algo 2: Strided-Polyhedral-AliasVerifier (exact self-aliasing + pairwise
    interval & GCD/Bezout lattice disjointness checker for in-place mutations).
  - Falsified baselines F1 (concrete fuzzing), F2 (storage-ID-only alias check),
    and F3 (zero-stride-only alias check).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class SymExpr:
    """Linear affine integer expression: const + sum(coeff[v] * v)."""

    const: int = 0
    terms: Tuple[Tuple[str, int], ...] = ()

    @staticmethod
    def lit(c: int) -> "SymExpr":
        return SymExpr(const=c, terms=())

    @staticmethod
    def var(name: str, coeff: int = 1) -> "SymExpr":
        return SymExpr(const=0, terms=((name, coeff),)) if coeff != 0 else SymExpr.lit(0)

    def _to_dict(self) -> Dict[str, int]:
        d: Dict[str, int] = {}
        for k, v in self.terms:
            d[k] = d.get(k, 0) + v
        return {k: v for k, v in sorted(d.items()) if v != 0}

    def __add__(self, other: "SymExpr") -> "SymExpr":
        d = self._to_dict()
        for k, v in other.terms:
            d[k] = d.get(k, 0) + v
        return SymExpr(self.const + other.const, tuple((k, v) for k, v in sorted(d.items()) if v != 0))

    def __sub__(self, other: "SymExpr") -> "SymExpr":
        d = self._to_dict()
        for k, v in other.terms:
            d[k] = d.get(k, 0) - v
        return SymExpr(self.const - other.const, tuple((k, v) for k, v in sorted(d.items()) if v != 0))

    def scale(self, k: int) -> "SymExpr":
        if k == 0:
            return SymExpr.lit(0)
        return SymExpr(self.const * k, tuple((v, c * k) for v, c in self.terms))

    def eval(self, env: Dict[str, int]) -> int:
        return self.const + sum(c * env[v] for v, c in self.terms)

    def is_const(self) -> bool:
        return len(self.terms) == 0


@dataclass(frozen=True)
class SymDomain:
    """Symbolic variable bounds (inclusive positive integers) and optional divisibility."""

    bounds: Dict[str, Tuple[int, int]]
    divisors: Dict[str, int]  # var -> required divisor (default 1)


@dataclass(frozen=True)
class GraphCheckResult:
    graph_name: str
    is_safe: bool
    reason: str
    counterexample: Optional[Dict[str, int]] = None


def _sample_corner_and_small_envs(dom: SymDomain) -> List[Dict[str, int]]:
    """Generate boundary, small-integer, and non-divisible candidate assignments for SMT refutation."""
    keys = sorted(dom.bounds.keys())
    choices: List[List[int]] = []
    for k in keys:
        lo, hi = dom.bounds[k]
        div = dom.divisors.get(k, 1)
        vals = set()
        for v in (lo, lo + 1, lo + 2, 1, 2, 3, 7, 8, 16, 17, hi - 1, hi):
            if lo <= v <= hi and v % div == 0:
                vals.add(v)
        # Ensure at least 3 valid points in domain
        cur = lo
        while len(vals) < 4 and cur <= hi:
            if cur % div == 0:
                vals.add(cur)
            cur += 1
        choices.append(sorted(vals))
    envs: List[Dict[str, int]] = []
    for prod in itertools.product(*choices):
        envs.append(dict(zip(keys, prod)))
    return envs


def check_dims_equal_symbolic(
    d1: SymExpr, d2: SymExpr, dom: SymDomain
) -> Tuple[bool, Optional[Dict[str, int]]]:
    """Sound affine equality check: d1 == d2 for all env in dom iff (d1 - d2) == 0 identically."""
    diff = d1 - d2
    if diff.is_const() and diff.const == 0:
        return True, None
    # Synthesize concrete counterexample witnessing d1 != d2
    for env in _sample_corner_and_small_envs(dom):
        if diff.eval(env) != 0:
            return False, env
    return False, {k: dom.bounds[k][0] for k in sorted(dom.bounds)}


def check_broadcast_symbolic(
    d1: SymExpr, d2: SymExpr, dom: SymDomain
) -> Tuple[bool, Optional[Dict[str, int]]]:
    """Sound symbolic NumPy/PyTorch broadcast rule: for ALL env, d1==d2 or d1==1 or d2==1."""
    if (d1 - d2).is_const() and (d1 - d2).const == 0:
        return True, None
    if (d1.is_const() and d1.const == 1) or (d2.is_const() and d2.const == 1):
        return True, None
    for env in _sample_corner_and_small_envs(dom):
        v1, v2 = d1.eval(env), d2.eval(env)
        if v1 != v2 and v1 != 1 and v2 != 1:
            return False, env
    # If all sampled points satisfied, check if single-point domain
    if all(dom.bounds[k][0] == dom.bounds[k][1] for k in dom.bounds):
        return True, None
    return False, {k: dom.bounds[k][1] for k in sorted(dom.bounds)}


def check_divisible_symbolic(
    expr: SymExpr, divisor: int, dom: SymDomain
) -> Tuple[bool, Optional[Dict[str, int]]]:
    """Sound symbolic divisibility check: divisor | expr for all env in dom."""
    all_terms_div = (expr.const % divisor == 0) and all(
        (c * dom.divisors.get(v, 1)) % divisor == 0 for v, c in expr.terms
    )
    if all_terms_div:
        return True, None
    for env in _sample_corner_and_small_envs(dom):
        if expr.eval(env) % divisor != 0:
            return False, env
    return False, {k: dom.bounds[k][0] for k in sorted(dom.bounds)}


@dataclass(frozen=True)
class GraphOp:
    op: str  # "matmul", "broadcast_add", "reshape_div"
    lhs: Tuple[SymExpr, ...]
    rhs: Tuple[SymExpr, ...] = ()
    divisor: int = 1


def verify_graph_smt(
    name: str, ops: List[GraphOp], dom: SymDomain
) -> GraphCheckResult:
    """Novel Algo 1: Interval-Affine-SMT-ShapeVerifier over dynamic computation graphs."""
    for step_idx, gop in enumerate(ops):
        if gop.op == "matmul":
            if len(gop.lhs) < 2 or len(gop.rhs) < 2:
                return GraphCheckResult(name, False, f"step {step_idx}: matmul rank < 2")
            ok, cex = check_dims_equal_symbolic(gop.lhs[-1], gop.rhs[-2], dom)
            if not ok:
                return GraphCheckResult(name, False, f"step {step_idx}: matmul inner-dim mismatch", cex)
            # Check leading batch dims broadcast-compatible
            for b1, b2 in zip(reversed(gop.lhs[:-2]), reversed(gop.rhs[:-2])):
                ok_b, cex_b = check_broadcast_symbolic(b1, b2, dom)
                if not ok_b:
                    return GraphCheckResult(name, False, f"step {step_idx}: matmul batch broadcast mismatch", cex_b)
        elif gop.op == "broadcast_add":
            for d1, d2 in zip(reversed(gop.lhs), reversed(gop.rhs)):
                ok, cex = check_broadcast_symbolic(d1, d2, dom)
                if not ok:
                    return GraphCheckResult(name, False, f"step {step_idx}: broadcast_add incompatible", cex)
        elif gop.op == "reshape_div":
            # Reshape dim lhs[-1] into (lhs[-1] / divisor, divisor)
            ok, cex = check_divisible_symbolic(gop.lhs[-1], gop.divisor, dom)
            if not ok:
                return GraphCheckResult(
                    name, False, f"step {step_idx}: reshape dim not divisible by {gop.divisor}", cex
                )
    return GraphCheckResult(name, True, "PROVED_SAFE_ALL_DYNAMIC_SHAPES")


def verify_graph_concrete_fuzz(
    name: str, ops: List[GraphOp], sample_envs: List[Dict[str, int]]
) -> GraphCheckResult:
    """Falsified Baseline F1: Concrete-Sample-Fuzzing-Only on fixed trace shapes."""
    for env in sample_envs:
        for step_idx, gop in enumerate(ops):
            if gop.op == "matmul":
                if gop.lhs[-1].eval(env) != gop.rhs[-2].eval(env):
                    return GraphCheckResult(name, False, f"step {step_idx}: concrete matmul mismatch", env)
                for b1, b2 in zip(reversed(gop.lhs[:-2]), reversed(gop.rhs[:-2])):
                    v1, v2 = b1.eval(env), b2.eval(env)
                    if v1 != v2 and v1 != 1 and v2 != 1:
                        return GraphCheckResult(name, False, f"step {step_idx}: concrete batch mismatch", env)
            elif gop.op == "broadcast_add":
                for d1, d2 in zip(reversed(gop.lhs), reversed(gop.rhs)):
                    v1, v2 = d1.eval(env), d2.eval(env)
                    if v1 != v2 and v1 != 1 and v2 != 1:
                        return GraphCheckResult(name, False, f"step {step_idx}: concrete broadcast mismatch", env)
            elif gop.op == "reshape_div":
                if gop.lhs[-1].eval(env) % gop.divisor != 0:
                    return GraphCheckResult(name, False, f"step {step_idx}: concrete reshape mismatch", env)
    return GraphCheckResult(name, True, "PASSED_CONCRETE_SAMPLES")


# ---------------------------------------------------------------------------
# Algo 2: Strided-Polyhedral-AliasVerifier (Memory Aliasing & In-Place Safety)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TensorView:
    name: str
    storage_id: int
    offset: int
    shape: Tuple[int, ...]
    strides: Tuple[int, ...]


def _view_span(v: TensorView) -> Tuple[int, int]:
    """Return exact [min_addr, max_addr] inclusive storage span for non-negative strides."""
    if any(n == 0 for n in v.shape):
        return (v.offset, v.offset - 1)
    lo = v.offset + sum(min(0, s * (n - 1)) for n, s in zip(v.shape, v.strides))
    hi = v.offset + sum(max(0, s * (n - 1)) for n, s in zip(v.shape, v.strides))
    return (lo, hi)


def check_self_aliasing_polyhedral(v: TensorView) -> Tuple[bool, str]:
    """Return (has_self_alias, reason) using exact strided injectivity & overlap test."""
    # Empty or scalar views cannot self-alias
    if any(n == 0 for n in v.shape):
        return False, "empty_view"
    active = [(n, s) for n, s in zip(v.shape, v.strides) if n > 1]
    if not active:
        return False, "scalar_or_singleton"
    # Rule 1: Any zero stride on a dim with size > 1 immediately self-aliases (e.g., expand)
    for n, s in active:
        if s == 0:
            return True, f"zero_stride_on_dim_size_{n}"
    # Rule 2: Sort active dims by |stride| ascending; a strided layout is guaranteed injective
    # if for every dim k, |s_k| > sum_{j < k} (n_j - 1) * |s_j| (exact non-overlapping hyper-rectangle).
    sorted_dims = sorted(active, key=lambda pair: abs(pair[1]))
    max_sub_span = 0
    possibly_overlapping = False
    for n, s in sorted_dims:
        if abs(s) <= max_sub_span:
            possibly_overlapping = True
            break
        max_sub_span += (n - 1) * abs(s)
    if not possibly_overlapping:
        return False, "proved_injective_hierarchical_strides"
    # Exact collision witness check on overlapping window
    seen = set()
    for idx in itertools.product(*(range(n) for n in v.shape)):
        addr = v.offset + sum(i * s for i, s in zip(idx, v.strides))
        if addr in seen:
            return True, f"overlapping_strided_window_at_addr_{addr}"
        seen.add(addr)
    return False, "proved_injective_exact"


def check_pairwise_aliasing_polyhedral(v1: TensorView, v2: TensorView) -> Tuple[bool, str]:
    """Novel Algo 2: Exact pairwise aliasing check via storage ID, bounding interval, & GCD lattice."""
    if v1.storage_id != v2.storage_id:
        return False, "distinct_storage_id"
    lo1, hi1 = _view_span(v1)
    lo2, hi2 = _view_span(v2)
    if hi1 < lo2 or hi2 < lo1:
        return False, f"disjoint_intervals_[{lo1},{hi1}]_vs_[{lo2},{hi2}]"
    # GCD / Bezout lattice congruence test:
    # Any address in v1 is off1 + sum s1_k i_k; any in v2 is off2 + sum s2_m j_m.
    # Let g = gcd(all strides of v1 and v2). If (off1 - off2) % g != 0, intersection is EMPTY!
    all_strides = [abs(s) for s in (*v1.strides, *v2.strides) if s != 0]
    if all_strides:
        g = math.gcd(*all_strides)
        if g > 1 and (v1.offset - v2.offset) % g != 0:
            return False, f"disjoint_gcd_lattice_mod_{g}"
    # Exact address intersection witness for overlapping intervals & compatible lattice
    addrs1 = {
        v1.offset + sum(i * s for i, s in zip(idx, v1.strides))
        for idx in itertools.product(*(range(n) for n in v1.shape))
    }
    for idx in itertools.product(*(range(n) for n in v2.shape)):
        addr = v2.offset + sum(i * s for i, s in zip(idx, v2.strides))
        if addr in addrs1:
            return True, f"exact_alias_witness_addr_{addr}"
    return False, "disjoint_exact_lattice"


def check_inplace_safe_polyhedral(target: TensorView, read_views: List[TensorView]) -> Tuple[bool, str]:
    """Algo 2 top-level: In-place write to `target` is safe iff no self-alias and no read-view alias."""
    self_alias, r_self = check_self_aliasing_polyhedral(target)
    if self_alias:
        return False, f"self_alias:{r_self}"
    for rv in read_views:
        pair_alias, r_pair = check_pairwise_aliasing_polyhedral(target, rv)
        if pair_alias:
            return False, f"pairwise_alias_with_{rv.name}:{r_pair}"
    return True, "PROVED_INPLACE_SAFE"


def check_inplace_safe_storage_id_only(target: TensorView, read_views: List[TensorView]) -> bool:
    """Falsified Baseline F2: Rejects any in-place op if any read view shares storage_id."""
    if any(s == 0 and n > 1 for n, s in zip(target.shape, target.strides)):
        return False
    return all(rv.storage_id != target.storage_id for rv in read_views)


def check_inplace_safe_zero_stride_only(target: TensorView, read_views: List[TensorView]) -> bool:
    """Falsified Baseline F3: Only checks `stride == 0` on target, ignoring overlapping windows/slices."""
    return not any(s == 0 and n > 1 for n, s in zip(target.shape, target.strides))


# ---------------------------------------------------------------------------
# Benchmark Suites (10 Dynamic Shape Graphs + 8 In-Place Aliasing Cases)
# ---------------------------------------------------------------------------

def build_dynamic_graph_suite() -> Tuple[SymDomain, List[Tuple[str, List[GraphOp], bool]]]:
    """Return (domain, list of (name, ops, ground_truth_is_safe))."""
    B = SymExpr.var("B")
    S = SymExpr.var("S")
    H = SymExpr.var("H")
    D = SymExpr.var("H", coeff=64)  # D = 64 * H (exact affine relation)
    dom = SymDomain(bounds={"B": (1, 16), "S": (1, 64), "H": (1, 16)}, divisors={"B": 1, "S": 1, "H": 1})

    suite: List[Tuple[str, List[GraphOp], bool]] = [
        # 5 Truly Safe Dynamic Graphs
        ("safe_gqa_qkv_proj", [GraphOp("matmul", (B, S, D), (D, D))], True),
        ("safe_causal_bias_add", [GraphOp("broadcast_add", (B, H, S, S), (SymExpr.lit(1), SymExpr.lit(1), S, S))], True),
        ("safe_head_split_reshape", [GraphOp("reshape_div", (B, S, D), divisor=64)], True),
        ("safe_residual_add", [GraphOp("broadcast_add", (B, S, D), (B, SymExpr.lit(1), D))], True),
        ("safe_bmm_attn_scores", [GraphOp("matmul", (B, H, S, SymExpr.lit(64)), (B, H, SymExpr.lit(64), S))], True),
        # 5 Subtle Buggy Dynamic Graphs (ALL pass concrete fuzzing at B=1, S=16, H=8!)
        ("bug_accidental_b1_broadcast", [GraphOp("broadcast_add", (B, S, D), (SymExpr.lit(2), S, D))], False),
        ("bug_nondivisible_seq_chunk16", [GraphOp("reshape_div", (B, S), divisor=16)], False),
        ("bug_hardcoded_512_matmul", [GraphOp("matmul", (B, S, D), (SymExpr.lit(512), SymExpr.lit(512)))], False),
        ("bug_batch_vs_head_confusion", [GraphOp("broadcast_add", (B, S, SymExpr.lit(64)), (SymExpr.lit(8), S, SymExpr.lit(64)))], False),
        ("bug_seq_bias_fixed16", [GraphOp("broadcast_add", (B, H, S, SymExpr.lit(64)), (SymExpr.lit(1), H, SymExpr.lit(16), SymExpr.lit(64)))], False),
    ]
    return dom, suite


def build_aliasing_suite() -> List[Tuple[str, TensorView, List[TensorView], bool]]:
    """Return list of (name, target_write_view, read_views, ground_truth_is_safe)."""
    return [
        # 4 Truly Safe Disjoint In-Place Ops (all share storage_id=1!)
        ("safe_disjoint_half_split", TensorView("left", 1, 0, (4, 8), (8, 1)), [TensorView("right", 1, 32, (4, 8), (8, 1))], True),
        ("safe_even_odd_strided_lattice", TensorView("even", 1, 0, (16,), (2,)), [TensorView("odd", 1, 1, (16,), (2,))], True),
        ("safe_disjoint_2d_tiles", TensorView("tile0", 1, 0, (4, 4), (16, 1)), [TensorView("tile1", 1, 64, (4, 4), (16, 1))], True),
        ("safe_mod4_strided_channels", TensorView("ch0", 1, 0, (8,), (4,)), [TensorView("ch2", 1, 2, (8,), (4,))], True),
        # 4 Hazardous Aliasing In-Place Ops
        ("hazard_expand_zero_stride", TensorView("exp", 2, 0, (4, 8), (0, 1)), [], False),
        ("hazard_sliding_window_pos_stride", TensorView("win", 3, 0, (4, 3), (1, 1)), [], False),
        ("hazard_overlapping_slice_pair", TensorView("s1", 4, 0, (6,), (1,)), [TensorView("s2", 4, 4, (6,), (1,))], False),
        ("hazard_compatible_gcd_lattice_hit", TensorView("g1", 5, 0, (8,), (2,)), [TensorView("g2", 5, 4, (8,), (4,))], False),
    ]


def run_full_benchmark() -> Dict[str, object]:
    dom, shape_suite = build_dynamic_graph_suite()
    # Concrete fuzzing baseline tests trace shape (B=1, S=16, H=8)
    fuzz_envs = [{"B": 1, "S": 16, "H": 8}]

    smt_tp = smt_tn = smt_fp = smt_fn = 0
    fuzz_tp = fuzz_tn = fuzz_fp = fuzz_fn = 0
    for name, ops, gt_safe in shape_suite:
        r_smt = verify_graph_smt(name, ops, dom)
        r_fuzz = verify_graph_concrete_fuzz(name, ops, fuzz_envs)
        # Positive = bug detected (not safe)
        if not gt_safe:
            if not r_smt.is_safe:
                smt_tp += 1
            else:
                smt_fn += 1
            if not r_fuzz.is_safe:
                fuzz_tp += 1
            else:
                fuzz_fn += 1
        else:
            if r_smt.is_safe:
                smt_tn += 1
            else:
                smt_fp += 1
            if r_fuzz.is_safe:
                fuzz_tn += 1
            else:
                fuzz_fp += 1

    alias_suite = build_aliasing_suite()
    poly_tp = poly_tn = poly_fp = poly_fn = 0
    sid_fp = sid_fn = 0
    zstr_fp = zstr_fn = 0
    for name, target, reads, gt_safe in alias_suite:
        p_safe, _ = check_inplace_safe_polyhedral(target, reads)
        s_safe = check_inplace_safe_storage_id_only(target, reads)
        z_safe = check_inplace_safe_zero_stride_only(target, reads)
        if not gt_safe:
            poly_tp += int(not p_safe)
            poly_fn += int(p_safe)
            sid_fn += int(s_safe)
            zstr_fn += int(z_safe)
        else:
            poly_tn += int(p_safe)
            poly_fp += int(not p_safe)
            sid_fp += int(not s_safe)
            zstr_fp += int(not z_safe)

    return {
        "algo1_smt_bugs_caught": smt_tp,
        "algo1_smt_false_negatives": smt_fn,
        "algo1_smt_false_positives": smt_fp,
        "algo1_smt_recall_pct": 100.0 * smt_tp / (smt_tp + smt_fn),
        "f1_fuzz_bugs_caught": fuzz_tp,
        "f1_fuzz_false_negatives": fuzz_fn,
        "f1_fuzz_recall_pct": 100.0 * fuzz_tp / (fuzz_tp + fuzz_fn),
        "algo2_poly_hazards_caught": poly_tp,
        "algo2_poly_false_negatives": poly_fn,
        "algo2_poly_false_positives": poly_fp,
        "algo2_poly_safe_proved": poly_tn,
        "f2_storage_id_false_positives": sid_fp,
        "f2_storage_id_false_negatives": sid_fn,
        "f3_zero_stride_false_negatives": zstr_fn,
        "f3_zero_stride_false_positives": zstr_fp,
    }
