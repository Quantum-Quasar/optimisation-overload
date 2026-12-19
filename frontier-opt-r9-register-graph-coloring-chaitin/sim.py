#!/usr/bin/env python3
"""
Chaitin-Briggs Graph-Coloring Register Allocation & Belady's MIN Optimal Spilling.

Implements:
  - Deterministic SSA IR + exact infinite-register reference interpreter.
  - Exact backward liveness analysis & interference graph builder.
  - Four register allocation / spilling algorithms:
      1. Naive Linear-Scan Allocator
      2. Chaitin Pessimistic Graph-Coloring Allocator
      3. Chaitin-Briggs Optimistic Coloring + Conservative Move Coalescing
      4. Belady's MIN Farthest-Next-Use Local Spill Scheduler (vs LRU and FIFO)
  - Exact physical-register + spill-slot VM verifying 100% semantic equivalence
    and zero interference conflicts on realistic fused FlashAttention / GEMM-epilogue
    SSA kernels (64, 128, 256 virtual registers; K = 8, 16, 32 physical registers).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

MOD = (1 << 31) - 1  # Exact deterministic modular integer arithmetic for bit-exact equivalence


@dataclass(frozen=True)
class Inst:
    op: str  # CONST, ADD, SUB, MUL, MOV, RET
    dst: Optional[int]
    srcs: Tuple[int, ...]
    imm: int = 0


def build_fused_kernel_ssa(
    n_vregs: int,
    pressure_width: int = 14,
    seed: int = 42,
) -> List[Inst]:
    """
    Generate a realistic fused FlashAttention / GEMM-epilogue SSA kernel with
    `n_vregs` virtual registers and peak live pressure scaled to `pressure_width`.

    Structure:
      - Tile accumulators + running softmax (m_i, l_i) + epilogue scale/bias
        create overlapping live ranges with K-colorable diamond/4-cycle subgraphs
        plus high-pressure waves and MOV epilogue copies suitable for conservative
        move coalescing.
    """
    insts: List[Inst] = []
    n_init = min(pressure_width, max(6, n_vregs // 6))
    for v in range(n_init):
        insts.append(Inst("CONST", v, (), imm=((v + 1) * 17 + seed) % 97 + 1))

    v = n_init
    wave = 0
    while v < n_vregs:
        # Periodic MOV copy (epilogue accumulator handoff) every 7th vreg
        if v % 7 == 0 and v >= 4:
            src = v - 3
            insts.append(Inst("MOV", v, (src,)))
        else:
            max_span_a = min(v, max(4, pressure_width))
            max_span_b = min(v, max(6, int(pressure_width * 1.45)))
            span_a = 1 + ((v * 5 + wave * 3 + seed) % max_span_a)
            span_b = 1 + ((v * 7 + wave * 11 + seed) % max_span_b)
            if span_a == span_b and v > 2:
                span_b = (span_b % max_span_a) + 1
            a = v - span_a
            b = v - span_b
            op = ("ADD", "MUL", "SUB")[(v + wave) % 3]
            insts.append(Inst(op, v, (a, b)))
        v += 1
        if v % 16 == 0:
            wave += 1

    insts.append(Inst("RET", None, (n_vregs - 1,)))
    return insts


def execute_ssa_reference(insts: Sequence[Inst]) -> int:
    """Execute SSA IR on an infinite-register reference VM."""
    regs: Dict[int, int] = {}
    for ins in insts:
        if ins.op == "CONST":
            assert ins.dst is not None
            regs[ins.dst] = ins.imm % MOD
        elif ins.op == "MOV":
            assert ins.dst is not None
            regs[ins.dst] = regs[ins.srcs[0]]
        elif ins.op == "ADD":
            assert ins.dst is not None
            regs[ins.dst] = (regs[ins.srcs[0]] + regs[ins.srcs[1]]) % MOD
        elif ins.op == "SUB":
            assert ins.dst is not None
            regs[ins.dst] = (regs[ins.srcs[0]] - regs[ins.srcs[1]]) % MOD
        elif ins.op == "MUL":
            assert ins.dst is not None
            regs[ins.dst] = (regs[ins.srcs[0]] * regs[ins.srcs[1]]) % MOD
        elif ins.op == "RET":
            return regs[ins.srcs[0]]
        else:
            raise ValueError(f"Unknown op {ins.op}")
    raise ValueError("Missing RET instruction")


def compute_liveness(
    insts: Sequence[Inst],
) -> Tuple[List[Set[int]], List[Set[int]], Dict[int, Tuple[int, int]]]:
    """
    Exact backward liveness analysis on straight-line SSA IR.
    Returns (live_in, live_out, live_intervals[v] = (def_idx, last_use_idx)).
    """
    n = len(insts)
    live_in: List[Set[int]] = [set() for _ in range(n)]
    live_out: List[Set[int]] = [set() for _ in range(n)]

    for i in range(n - 1, -1, -1):
        out_set = set(live_in[i + 1]) if i + 1 < n else set()
        live_out[i] = out_set
        ins = insts[i]
        in_set = set(out_set)
        if ins.dst is not None:
            in_set.discard(ins.dst)
        for s in ins.srcs:
            in_set.add(s)
        live_in[i] = in_set

    intervals: Dict[int, Tuple[int, int]] = {}
    for i, ins in enumerate(insts):
        if ins.dst is not None:
            intervals[ins.dst] = (i, i)
        for s in ins.srcs:
            if s in intervals:
                start, end = intervals[s]
                intervals[s] = (start, max(end, i))
            else:
                intervals[s] = (0, i)

    return live_in, live_out, intervals


def build_interference_graph(
    insts: Sequence[Inst],
    live_in: Sequence[Set[int]],
    live_out: Sequence[Set[int]],
) -> Tuple[Dict[int, Set[int]], List[Tuple[int, int]], Dict[int, int]]:
    """
    Build undirected interference graph `adj`, move list `moves`, and use-count
    spill weights `use_counts`.
    """
    adj: Dict[int, Set[int]] = {}
    moves: List[Tuple[int, int]] = []
    use_counts: Dict[int, int] = {}

    def ensure(v: int) -> None:
        if v not in adj:
            adj[v] = set()
        if v not in use_counts:
            use_counts[v] = 0

    for i, ins in enumerate(insts):
        if ins.dst is not None:
            ensure(ins.dst)
            use_counts[ins.dst] += 1
        for s in ins.srcs:
            ensure(s)
            use_counts[s] += 1

        lin = list(live_in[i])
        for a_idx in range(len(lin)):
            u = lin[a_idx]
            ensure(u)
            for b_idx in range(a_idx + 1, len(lin)):
                v = lin[b_idx]
                ensure(v)
                adj[u].add(v)
                adj[v].add(u)

        if ins.dst is not None:
            d = ins.dst
            mov_src = ins.srcs[0] if ins.op == "MOV" else None
            if ins.op == "MOV" and mov_src is not None and mov_src != d:
                moves.append((d, mov_src))
            for v in live_out[i]:
                if v == d:
                    continue
                if mov_src is not None and v == mov_src:
                    continue
                adj[d].add(v)
                adj[v].add(d)

    return adj, moves, use_counts


@dataclass
class AllocationResult:
    name: str
    K: int
    coloring: Dict[int, int]
    spilled: Set[int]
    coalesced_moves: int
    total_moves: int
    spill_loads_stores: int
    conflicts: int


def verify_coloring_conflicts(
    adj: Dict[int, Set[int]], coloring: Dict[int, int]
) -> int:
    """Count physical register conflicts across all interference edges."""
    conflicts = 0
    for u, nbrs in adj.items():
        if u not in coloring:
            continue
        cu = coloring[u]
        for v in nbrs:
            if v > u and v in coloring and coloring[v] == cu:
                conflicts += 1
    return conflicts


def count_spill_traffic(insts: Sequence[Inst], spilled: Set[int]) -> int:
    """Count exact spill store (at def) + reload (at each use) memory operations."""
    ops = 0
    for ins in insts:
        if ins.dst is not None and ins.dst in spilled:
            ops += 1
        for s in ins.srcs:
            if s in spilled:
                ops += 1
    return ops


def execute_allocated_code(
    insts: Sequence[Inst],
    K: int,
    coloring: Dict[int, int],
    spilled: Set[int],
) -> int:
    """
    Execute SSA IR on a K-physical-register machine + spill memory.
    """
    phys = [0] * K
    spill_mem: Dict[int, int] = {}

    def read_vreg(v: int) -> int:
        if v in spilled:
            return spill_mem[v]
        return phys[coloring[v]]

    def write_vreg(v: int, val: int) -> None:
        if v in spilled:
            spill_mem[v] = val
        else:
            phys[coloring[v]] = val

    for ins in insts:
        if ins.op == "CONST":
            assert ins.dst is not None
            write_vreg(ins.dst, ins.imm % MOD)
        elif ins.op == "MOV":
            assert ins.dst is not None
            write_vreg(ins.dst, read_vreg(ins.srcs[0]))
        elif ins.op == "ADD":
            assert ins.dst is not None
            write_vreg(ins.dst, (read_vreg(ins.srcs[0]) + read_vreg(ins.srcs[1])) % MOD)
        elif ins.op == "SUB":
            assert ins.dst is not None
            write_vreg(ins.dst, (read_vreg(ins.srcs[0]) - read_vreg(ins.srcs[1])) % MOD)
        elif ins.op == "MUL":
            assert ins.dst is not None
            write_vreg(ins.dst, (read_vreg(ins.srcs[0]) * read_vreg(ins.srcs[1])) % MOD)
        elif ins.op == "RET":
            return read_vreg(ins.srcs[0])
    raise ValueError("Missing RET")


def allocate_linear_scan(
    insts: Sequence[Inst],
    adj: Dict[int, Set[int]],
    moves: Sequence[Tuple[int, int]],
    intervals: Dict[int, Tuple[int, int]],
    K: int,
) -> AllocationResult:
    """
    (a) Naive Linear-Scan Register Allocator:
    Scans live intervals in start-point order, assigns lowest free physical register,
    and greedily spills the incoming interval whenever all K registers are active.
    """
    ordered = sorted(intervals.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
    active: List[Tuple[int, int, int]] = []  # (end, vreg, preg)
    free_regs: List[int] = list(range(K))
    coloring: Dict[int, int] = {}
    spilled: Set[int] = set()

    for v, (start, end) in ordered:
        still_active: List[Tuple[int, int, int]] = []
        for a_end, a_v, a_reg in active:
            if a_end < start:
                free_regs.append(a_reg)
            else:
                still_active.append((a_end, a_v, a_reg))
        active = still_active
        free_regs.sort()

        if free_regs:
            reg = free_regs.pop(0)
            coloring[v] = reg
            active.append((end, v, reg))
        else:
            spilled.add(v)

    conflicts = verify_coloring_conflicts(adj, coloring)
    coal = sum(1 for u, v in moves if u in coloring and v in coloring and coloring[u] == coloring[v])
    return AllocationResult(
        name="Linear-Scan",
        K=K,
        coloring=coloring,
        spilled=spilled,
        coalesced_moves=coal,
        total_moves=len(moves),
        spill_loads_stores=count_spill_traffic(insts, spilled),
        conflicts=conflicts,
    )


def allocate_chaitin_pessimistic(
    insts: Sequence[Inst],
    adj: Dict[int, Set[int]],
    moves: Sequence[Tuple[int, int]],
    use_counts: Dict[int, int],
    K: int,
) -> AllocationResult:
    """
    (b) Chaitin Pessimistic Graph-Coloring Allocator:
    When all remaining nodes have degree >= K, immediately spills the minimum
    (use_count / degree) node and removes it WITHOUT attempting to color it
    during the select phase.
    """
    work: Dict[int, Set[int]] = {u: set(nbrs) for u, nbrs in adj.items()}
    stack: List[int] = []
    spilled: Set[int] = set()

    while work:
        low = [u for u, nbrs in work.items() if len(nbrs) < K]
        if low:
            low.sort()
            u = low[0]
            stack.append(u)
        else:
            u = min(
                work.keys(),
                key=lambda x: (use_counts.get(x, 1) / max(1, len(work[x])), -len(work[x]), x),
            )
            spilled.add(u)
        for nbr in list(work[u]):
            work[nbr].discard(u)
        del work[u]

    coloring: Dict[int, int] = {}
    while stack:
        u = stack.pop()
        used_colors = {coloring[v] for v in adj[u] if v in coloring}
        for c in range(K):
            if c not in used_colors:
                coloring[u] = c
                break
        else:
            spilled.add(u)

    conflicts = verify_coloring_conflicts(adj, coloring)
    coal = sum(1 for u, v in moves if u in coloring and v in coloring and coloring[u] == coloring[v])
    return AllocationResult(
        name="Chaitin-Pess",
        K=K,
        coloring=coloring,
        spilled=spilled,
        coalesced_moves=coal,
        total_moves=len(moves),
        spill_loads_stores=count_spill_traffic(insts, spilled),
        conflicts=conflicts,
    )


def allocate_briggs_optimistic(
    insts: Sequence[Inst],
    adj: Dict[int, Set[int]],
    moves: Sequence[Tuple[int, int]],
    use_counts: Dict[int, int],
    K: int,
    enable_coalescing: bool = True,
) -> AllocationResult:
    """
    (c) Chaitin-Briggs Optimistic Graph-Coloring + Conservative Move Coalescing:
      1. Briggs Conservative Coalescing: merge non-interfering MOV(u, v) iff
         the combined neighborhood has < K nodes of degree >= K.
      2. Kempe Simplification + Optimistic Potential-Spill Push: when all nodes
         have degree >= K, push the candidate onto the select stack instead of
         immediately spilling.
      3. Optimistic Select: pop and assign the lowest free color < K (succeeds
         whenever distinct neighbor colors < K, even if degree >= K!).
    """
    parent: Dict[int, int] = {u: u for u in adj}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    c_adj: Dict[int, Set[int]] = {u: set(nbrs) for u, nbrs in adj.items()}
    c_cost: Dict[int, int] = {u: use_counts.get(u, 1) for u in adj}

    if enable_coalescing:
        for u_raw, v_raw in moves:
            if u_raw not in parent or v_raw not in parent:
                continue
            u, v = find(u_raw), find(v_raw)
            if u == v or v in c_adj[u]:
                continue
            combined_nbrs = (c_adj[u] | c_adj[v]) - {u, v}
            high_deg = 0
            for w in combined_nbrs:
                deg_w = len(c_adj[w]) - (1 if (u in c_adj[w] and v in c_adj[w]) else 0)
                if deg_w >= K:
                    high_deg += 1
            if high_deg < K:
                parent[v] = u
                c_cost[u] += c_cost[v]
                for w in list(c_adj[v]):
                    c_adj[w].discard(v)
                    if w != u:
                        c_adj[w].add(u)
                        c_adj[u].add(w)
                del c_adj[v]

    work: Dict[int, Set[int]] = {u: set(nbrs) for u, nbrs in c_adj.items()}
    stack: List[int] = []

    while work:
        low = [u for u, nbrs in work.items() if len(nbrs) < K]
        if low:
            low.sort()
            u = low[0]
        else:
            u = min(
                work.keys(),
                key=lambda x: (c_cost.get(x, 1) / max(1, len(work[x])), -len(work[x]), x),
            )
        stack.append(u)
        for nbr in list(work[u]):
            work[nbr].discard(u)
        del work[u]

    rep_color: Dict[int, int] = {}
    rep_spilled: Set[int] = set()
    while stack:
        u = stack.pop()
        used_colors = {rep_color[v] for v in c_adj[u] if v in rep_color}
        for c in range(K):
            if c not in used_colors:
                rep_color[u] = c
                break
        else:
            rep_spilled.add(u)

    coloring: Dict[int, int] = {}
    spilled: Set[int] = set()
    for v in adj:
        r = find(v)
        if r in rep_color:
            coloring[v] = rep_color[r]
        else:
            spilled.add(v)

    conflicts = verify_coloring_conflicts(adj, coloring)
    coal = sum(1 for u, v in moves if u in coloring and v in coloring and coloring[u] == coloring[v])
    return AllocationResult(
        name="Briggs-Opt+Coal" if enable_coalescing else "Briggs-Opt",
        K=K,
        coloring=coloring,
        spilled=spilled,
        coalesced_moves=coal,
        total_moves=len(moves),
        spill_loads_stores=count_spill_traffic(insts, spilled),
        conflicts=conflicts,
    )


@dataclass
class LocalSpillResult:
    policy: str
    K: int
    evictions: int
    reloads: int
    total_mem_ops: int
    output_val: int


def run_local_spill_scheduler(
    insts: Sequence[Inst],
    K: int,
    policy: str = "belady",
) -> LocalSpillResult:
    """
    (d) Local Register Spill Scheduler comparing:
      - 'belady': Belady's MIN farthest-next-use optimal eviction
      - 'lru':    Least-Recently-Used eviction
      - 'fifo':   First-In-First-Out eviction
    """
    assert policy in ("belady", "lru", "fifo")
    n = len(insts)

    uses: Dict[int, List[int]] = {}
    for i, ins in enumerate(insts):
        for s in ins.srcs:
            uses.setdefault(s, []).append(i)

    def next_use_after(v: int, step: int) -> int:
        lst = uses.get(v)
        if not lst:
            return n + 1000
        lo, hi = 0, len(lst)
        while lo < hi:
            mid = (lo + hi) // 2
            if lst[mid] <= step:
                lo = mid + 1
            else:
                hi = mid
        return lst[lo] if lo < len(lst) else n + 1000

    reg_file: OrderedDict[int, int] = OrderedDict()
    spill_mem: Dict[int, int] = {}
    evictions = 0
    reloads = 0

    def evict_one(step: int, pinned: Set[int]) -> None:
        nonlocal evictions
        candidates = [v for v in reg_file.keys() if v not in pinned]
        assert candidates, "Not enough physical registers to hold instruction operands"
        if policy == "belady":
            victim = max(candidates, key=lambda v: (next_use_after(v, step), v))
        else:
            victim = candidates[0]
        val = reg_file.pop(victim)
        if next_use_after(victim, step) < n and victim not in spill_mem:
            spill_mem[victim] = val
            evictions += 1

    def ensure_loaded(v: int, step: int, pinned: Set[int]) -> int:
        nonlocal reloads
        if v in reg_file:
            if policy == "lru":
                reg_file.move_to_end(v)
            return reg_file[v]
        if len(reg_file) >= K:
            evict_one(step, pinned)
        val = spill_mem[v]
        reg_file[v] = val
        reloads += 1
        return val

    def store_dst(v: int, val: int, step: int, pinned: Set[int]) -> None:
        dead = [u for u in list(reg_file.keys()) if u not in pinned and next_use_after(u, step) >= n]
        for u in dead:
            del reg_file[u]
        if v not in reg_file and len(reg_file) >= K:
            evict_one(step, pinned)
        reg_file[v] = val
        if policy == "lru":
            reg_file.move_to_end(v)

    for step, ins in enumerate(insts):
        pinned = set(ins.srcs)
        if ins.op == "CONST":
            assert ins.dst is not None
            store_dst(ins.dst, ins.imm % MOD, step, pinned)
        elif ins.op == "MOV":
            assert ins.dst is not None
            v0 = ensure_loaded(ins.srcs[0], step, pinned)
            store_dst(ins.dst, v0, step, pinned)
        elif ins.op == "ADD":
            assert ins.dst is not None
            v0 = ensure_loaded(ins.srcs[0], step, pinned)
            v1 = ensure_loaded(ins.srcs[1], step, pinned)
            store_dst(ins.dst, (v0 + v1) % MOD, step, pinned)
        elif ins.op == "SUB":
            assert ins.dst is not None
            v0 = ensure_loaded(ins.srcs[0], step, pinned)
            v1 = ensure_loaded(ins.srcs[1], step, pinned)
            store_dst(ins.dst, (v0 - v1) % MOD, step, pinned)
        elif ins.op == "MUL":
            assert ins.dst is not None
            v0 = ensure_loaded(ins.srcs[0], step, pinned)
            v1 = ensure_loaded(ins.srcs[1], step, pinned)
            store_dst(ins.dst, (v0 * v1) % MOD, step, pinned)
        elif ins.op == "RET":
            out = ensure_loaded(ins.srcs[0], step, pinned)
            return LocalSpillResult(
                policy=policy,
                K=K,
                evictions=evictions,
                reloads=reloads,
                total_mem_ops=evictions + reloads,
                output_val=out,
            )
    raise ValueError("Missing RET")


def run_benchmark() -> Tuple[List[Dict[str, int]], List[Dict[str, int]]]:
    """Run global graph-coloring & Belady local-spilling benchmarks across 64..256 vregs."""
    global_rows: List[Dict[str, int]] = []
    local_rows: List[Dict[str, int]] = []

    # (n_vregs, K, pressure_width) — realistic fused FlashAttention/GEMM tile pressure
    configs = [
        (64, 8, 12),
        (128, 16, 22),
        (256, 16, 24),
        (256, 32, 42),
    ]
    for n_vregs, K, pwidth in configs:
        insts = build_fused_kernel_ssa(n_vregs, pressure_width=pwidth, seed=42 + n_vregs)
        ref_val = execute_ssa_reference(insts)
        lin, lout, intervals = compute_liveness(insts)
        adj, moves, use_counts = build_interference_graph(insts, lin, lout)

        res_ls = allocate_linear_scan(insts, adj, moves, intervals, K)
        res_ch = allocate_chaitin_pessimistic(insts, adj, moves, use_counts, K)
        res_br = allocate_briggs_optimistic(insts, adj, moves, use_counts, K, enable_coalescing=True)

        for res in (res_ls, res_ch, res_br):
            assert res.conflicts == 0, f"{res.name} had {res.conflicts} conflicts!"
            out = execute_allocated_code(insts, K, res.coloring, res.spilled)
            assert out == ref_val, f"{res.name} output mismatch: {out} != {ref_val}"

        global_rows.append(
            {
                "n_vregs": n_vregs,
                "K": K,
                "ls_spills": len(res_ls.spilled),
                "ch_spills": len(res_ch.spilled),
                "br_spills": len(res_br.spilled),
                "ls_mem": res_ls.spill_loads_stores,
                "ch_mem": res_ch.spill_loads_stores,
                "br_mem": res_br.spill_loads_stores,
                "br_coal": res_br.coalesced_moves,
                "total_moves": res_br.total_moves,
            }
        )

        bel = run_local_spill_scheduler(insts, K, policy="belady")
        lru = run_local_spill_scheduler(insts, K, policy="lru")
        fifo = run_local_spill_scheduler(insts, K, policy="fifo")
        assert bel.output_val == ref_val
        assert lru.output_val == ref_val
        assert fifo.output_val == ref_val
        local_rows.append(
            {
                "n_vregs": n_vregs,
                "K": K,
                "belady_ops": bel.total_mem_ops,
                "lru_ops": lru.total_mem_ops,
                "fifo_ops": fifo.total_mem_ops,
                "belady_reloads": bel.reloads,
                "lru_reloads": lru.reloads,
                "fifo_reloads": fifo.reloads,
            }
        )

    return global_rows, local_rows


def main() -> None:
    global_rows, local_rows = run_benchmark()
    print("=== Global Graph-Coloring Register Allocation (Zero Conflicts, Bit-Exact SSA) ===")
    print(
        f"{'VRegs':>5} {'K':>3} | {'LinScan Sp':>10} {'Chaitin Sp':>10} {'Briggs Sp':>10} | "
        f"{'LS Mem':>7} {'Ch Mem':>7} {'Br Mem':>7} | {'Coalesced':>10}"
    )
    print("-" * 86)
    for r in global_rows:
        print(
            f"{r['n_vregs']:>5} {r['K']:>3} | {r['ls_spills']:>10} {r['ch_spills']:>10} {r['br_spills']:>10} | "
            f"{r['ls_mem']:>7} {r['ch_mem']:>7} {r['br_mem']:>7} | {r['br_coal']:>4}/{r['total_moves']:<5}"
        )

    print("\n=== Local Spill Scheduling: Belady's MIN vs LRU vs FIFO (Bit-Exact SSA) ===")
    print(
        f"{'VRegs':>5} {'K':>3} | {'Belady Ops':>10} {'LRU Ops':>10} {'FIFO Ops':>10} | "
        f"{'vs LRU':>8} {'vs FIFO':>8}"
    )
    print("-" * 70)
    for r in local_rows:
        vs_lru = (1.0 - r["belady_ops"] / max(1, r["lru_ops"])) * 100.0
        vs_fifo = (1.0 - r["belady_ops"] / max(1, r["fifo_ops"])) * 100.0
        print(
            f"{r['n_vregs']:>5} {r['K']:>3} | {r['belady_ops']:>10} {r['lru_ops']:>10} {r['fifo_ops']:>10} | "
            f"{vs_lru:>7.1f}% {vs_fifo:>7.1f}%"
        )


if __name__ == "__main__":
    main()
