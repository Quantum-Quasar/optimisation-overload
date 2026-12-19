"""Exact ILP / Branch-and-Bound & Cliff-Aware Graph-Coloring Warp-Spec Allocators."""

from __future__ import annotations

from typing import List, Optional, Tuple
import math

from hw_ir import (
    AllocationPlan,
    MegakernelIR,
    align_tmem_cols_pow2,
    evaluate_allocation,
    role_chromatic_after_tmem_offload,
)


def _round_up_8(x: int, min_val: int = 24, max_val: int = 255) -> int:
    v = max(min_val, x)
    rem = v % 8
    if rem != 0:
        v += 8 - rem
    return min(max_val, v)


def _round_down_8(x: int, min_val: int = 24, max_val: int = 255) -> int:
    v = min(max_val, x)
    if v == 255:
        return 255
    v = (v // 8) * 8
    return max(min_val, v)


def alloc_uniform_maxreg_d1(kernel: MegakernelIR) -> AllocationPlan:
    """Dead End D1: Uniform non-warp-specialized register allocation (`Uniform-MaxReg`)."""
    arch = kernel.arch
    C = 1
    S = max(kernel.min_stages, min(kernel.max_stages, arch.smem_kb_per_sm // kernel.smem_kb_per_stage))
    max_unif = arch.total_regs_per_sm // (C * kernel.total_threads)
    r_unif = _round_down_8(min(max_unif, arch.max_regs_per_thread))
    while (256 if r_unif == 255 else r_unif) * kernel.total_threads > arch.total_regs_per_sm:
        r_unif = _round_down_8(r_unif - 8)
    regs = [r_unif] * len(kernel.roles)
    tmem = [0] * len(kernel.roles)
    return evaluate_allocation(kernel, "Uniform-MaxReg-D1", C, S, regs, tmem)


def alloc_force_2cta_cap_d2(kernel: MegakernelIR) -> AllocationPlan:
    """Dead End D2: Greedy max-occupancy register capping (`Force-2CTA-Cap`)."""
    arch = kernel.arch
    C = 2
    max_s = arch.smem_kb_per_sm // (C * kernel.smem_kb_per_stage)
    S = max(kernel.min_stages, min(kernel.max_stages, max_s))
    budget_cta = arch.total_regs_per_sm // C
    r_cap = _round_down_8(budget_cta // kernel.total_threads)
    regs = [r_cap] * len(kernel.roles)
    tmem = [0] * len(kernel.roles)
    return evaluate_allocation(kernel, "Force-2CTA-Cap-D2", C, S, regs, tmem)


def alloc_unaligned_tmem_pack_d3(kernel: MegakernelIR) -> AllocationPlan:
    """Dead End D3: Naive TMEM offloading ignoring power-of-2 column alignment (`Unaligned-TMEM-Pack`)."""
    arch = kernel.arch
    tmem_off: List[int] = []
    raw_cols = 0.0
    for role in kernel.roles:
        n_acc = sum(1 for iv in role.intervals if iv.is_mma_accum)
        if arch.tmem_cols_per_sm > 0:
            tmem_off.append(n_acc)
            raw_cols += n_acc * role.base_tmem_cols_per_accum_reg
        else:
            tmem_off.append(0)

    aligned = align_tmem_cols_pow2(int(math.ceil(raw_cols)), arch)
    if aligned is None or aligned == 0:
        max_c_tmem = arch.max_ctas_per_sm
    else:
        max_c_tmem = arch.tmem_cols_per_sm // aligned

    max_c_warps = arch.max_warps_per_sm // kernel.total_warps
    max_c_smem = arch.smem_kb_per_sm // (kernel.min_stages * kernel.smem_kb_per_stage)
    C = max(1, min(arch.max_ctas_per_sm, max_c_tmem, max_c_warps, max_c_smem))
    S = min(kernel.max_stages, arch.smem_kb_per_sm // (C * kernel.smem_kb_per_stage))

    budget_cta = arch.total_regs_per_sm // C
    regs: List[int] = []
    for role, off_k in zip(kernel.roles, tmem_off):
        chi, _, _ = role_chromatic_after_tmem_offload(role, off_k)
        regs.append(_round_up_8(chi, role.min_regs, arch.max_regs_per_thread))

    while sum(r.num_threads * (256 if q == 255 else q) for r, q in zip(kernel.roles, regs)) > budget_cta:
        idx = max(range(len(regs)), key=lambda i: regs[i] - kernel.roles[i].min_regs)
        regs[idx] = _round_down_8(regs[idx] - 8, kernel.roles[idx].min_regs)

    return evaluate_allocation(kernel, "Unaligned-TMEM-Pack-D3", C, S, regs, tmem_off)


def solve_ws_ilp_color_alloc(kernel: MegakernelIR) -> AllocationPlan:
    """Novel Algorithm 1: `WS-ILP-ColorAlloc`.

    Exact discrete-lattice branch-and-bound integer optimizer with fast inner-loop
    objective evaluation and full post-hoc verification via `evaluate_allocation`.
    """
    arch = kernel.arch
    n_roles = len(kernel.roles)
    best_tput = -1.0
    best_spills = 10**9
    best_cfg: Optional[Tuple[int, int, Tuple[int, ...], Tuple[int, ...]]] = None

    role_tmem_candidates: List[List[int]] = []
    for role in kernel.roles:
        n_acc = sum(1 for iv in role.intervals if iv.is_mma_accum)
        if arch.tmem_cols_per_sm == 0 or n_acc == 0:
            role_tmem_candidates.append([0])
        else:
            cands = {0, n_acc}
            for col_cap in arch.tmem_valid_alloc_cols:
                k = int(math.floor(col_cap / role.base_tmem_cols_per_accum_reg))
                if 0 <= k <= n_acc:
                    cands.add(k)
            role_tmem_candidates.append(sorted(cands))

    max_c_warps = arch.max_warps_per_sm // kernel.total_warps
    max_c_smem = arch.smem_kb_per_sm // (kernel.min_stages * kernel.smem_kb_per_stage)
    max_c = min(arch.max_ctas_per_sm, max_c_warps, max_c_smem)

    def _product(lists: List[List[int]]) -> List[Tuple[int, ...]]:
        res: List[Tuple[int, ...]] = [()]
        for lst in lists:
            res = [p + (x,) for p in res for x in lst]
        return res

    tmem_combos = _product(role_tmem_candidates)

    for C in range(max_c, 0, -1):  # Try highest occupancy first for tighter pruning
        rf_budget_cta = arch.total_regs_per_sm // C
        max_s = min(kernel.max_stages, arch.smem_kb_per_sm // (C * kernel.smem_kb_per_stage))
        if max_s < kernel.min_stages:
            continue
        S = max_s
        occ_gain = kernel.cta_occupancy_gain[min(C, len(kernel.cta_occupancy_gain) - 1)]
        stage_stall = 1.0 + 0.08 * max(0, kernel.max_stages - S)
        ub_tput_C = occ_gain / stage_stall
        if ub_tput_C <= best_tput + 1e-12:
            continue

        for tmem_off in tmem_combos:
            raw_cols = sum(
                int(math.ceil(off_k * role.base_tmem_cols_per_accum_reg))
                for role, off_k in zip(kernel.roles, tmem_off)
            )
            aligned_cols = align_tmem_cols_pow2(raw_cols, arch)
            if aligned_cols is None or aligned_cols * C > arch.tmem_cols_per_sm:
                continue

            rf_chis = [
                role_chromatic_after_tmem_offload(role, off_k)[0]
                for role, off_k in zip(kernel.roles, tmem_off)
            ]

            reg_cands: List[List[int]] = []
            for role, chi in zip(kernel.roles, rf_chis):
                top = _round_up_8(chi, role.min_regs, arch.max_regs_per_thread)
                cands = list(range(role.min_regs, min(top, 248) + 1, 8))
                if top == 255 and 255 not in cands:
                    cands.append(255)
                reg_cands.append(cands)

            base_cycles = kernel.base_tile_cycles * stage_stall

            def dfs(idx: int, rem_rf: int, cur_pen: float, cur_sp: int, cur_regs: List[int]) -> None:
                nonlocal best_tput, best_spills, best_cfg
                # Branch-and-bound upper bound check
                ub_tput = occ_gain * (kernel.base_tile_cycles / (base_cycles + cur_pen))
                if ub_tput < best_tput - 1e-12:
                    return
                if idx == n_roles:
                    if (
                        ub_tput > best_tput + 1e-12
                        or (abs(ub_tput - best_tput) <= 1e-12 and cur_sp < best_spills)
                    ):
                        best_tput = ub_tput
                        best_spills = cur_sp
                        best_cfg = (C, S, tuple(cur_regs), tmem_off)
                    return

                role = kernel.roles[idx]
                chi = rf_chis[idx]
                min_rest = sum(
                    kernel.roles[j].num_threads * kernel.roles[j].min_regs
                    for j in range(idx + 1, n_roles)
                )
                for r_val in reversed(reg_cands[idx]):
                    hw_slot = 256 if r_val == 255 else r_val
                    cost = role.num_threads * hw_slot
                    if cost + min_rest > rem_rf:
                        continue
                    sp = max(0, chi - r_val)
                    pen = 0.0
                    if sp > 0:
                        pen = sp * kernel.spill_cycles_per_reg * role.critical_loop_weight * (
                            1.0 + 0.015 * max(0, sp - 16)
                        )
                    cur_regs.append(r_val)
                    dfs(idx + 1, rem_rf - cost, cur_pen + pen, cur_sp + sp, cur_regs)
                    cur_regs.pop()

            dfs(0, rf_budget_cta, 0.0, 0, [])

    assert best_cfg is not None, f"No valid allocation found for {kernel.name}"
    C_opt, S_opt, regs_opt, tmem_opt = best_cfg
    plan = evaluate_allocation(kernel, "WS-ILP-ColorAlloc", C_opt, S_opt, regs_opt, tmem_opt)
    assert plan.valid, f"WS-ILP-ColorAlloc produced invalid plan: {plan.violation_reason}"
    return plan


def solve_cliffguard_spectral_color(kernel: MegakernelIR) -> AllocationPlan:
    """Novel Algorithm 2: `CliffGuard-SpectralColor`."""
    arch = kernel.arch
    max_c_warps = arch.max_warps_per_sm // kernel.total_warps
    max_c_smem = arch.smem_kb_per_sm // (kernel.min_stages * kernel.smem_kb_per_stage)
    max_c = min(arch.max_ctas_per_sm, max_c_warps, max_c_smem)

    best_plan: Optional[AllocationPlan] = None

    for C in range(1, max_c + 1):
        max_s = min(kernel.max_stages, arch.smem_kb_per_sm // (C * kernel.smem_kb_per_stage))
        if max_s < kernel.min_stages:
            continue
        S = max_s
        rf_budget_cta = arch.total_regs_per_sm // C

        tmem_cap_cta = 0
        if arch.tmem_cols_per_sm > 0:
            raw_cap = arch.tmem_cols_per_sm // C
            for c_val in reversed(arch.tmem_valid_alloc_cols):
                if c_val <= raw_cap:
                    tmem_cap_cta = c_val
                    break

        tmem_off: List[int] = [0] * len(kernel.roles)
        rem_cols = tmem_cap_cta
        role_order = sorted(
            range(len(kernel.roles)),
            key=lambda i: -kernel.roles[i].critical_loop_weight,
        )
        for idx in role_order:
            role = kernel.roles[idx]
            n_acc = sum(1 for iv in role.intervals if iv.is_mma_accum)
            if n_acc > 0 and rem_cols > 0:
                max_k = int(math.floor(rem_cols / role.base_tmem_cols_per_accum_reg))
                k = min(n_acc, max_k)
                tmem_off[idx] = k
                rem_cols -= int(math.ceil(k * role.base_tmem_cols_per_accum_reg))

        rf_chis = [
            role_chromatic_after_tmem_offload(role, off_k)[0]
            for role, off_k in zip(kernel.roles, tmem_off)
        ]

        regs = [role.min_regs for role in kernel.roles]
        used_rf = sum(role.num_threads * r for role, r in zip(kernel.roles, regs))
        if used_rf > rf_budget_cta:
            continue

        while True:
            best_idx = -1
            best_gain_per_rf = 0.0
            best_next_r = 0

            for idx, (role, chi) in enumerate(zip(kernel.roles, rf_chis)):
                cur_r = regs[idx]
                if cur_r >= chi or cur_r >= arch.max_regs_per_thread:
                    continue
                next_r = min(arch.max_regs_per_thread, cur_r + 8)
                cur_slot = 256 if cur_r == 255 else cur_r
                next_slot = 256 if next_r == 255 else next_r
                delta_rf = role.num_threads * (next_slot - cur_slot)
                if used_rf + delta_rf > rf_budget_cta:
                    continue

                sp_before = max(0, chi - cur_r)
                sp_after = max(0, chi - next_r)
                c_before = sp_before * (1.0 + 0.015 * max(0, sp_before - 16))
                c_after = sp_after * (1.0 + 0.015 * max(0, sp_after - 16))
                marginal_gain = (c_before - c_after) * role.critical_loop_weight
                gain_per_rf = marginal_gain / max(delta_rf, 1)
                if gain_per_rf > best_gain_per_rf:
                    best_gain_per_rf = gain_per_rf
                    best_idx = idx
                    best_next_r = next_r

            if best_idx < 0:
                break
            old_slot = 256 if regs[best_idx] == 255 else regs[best_idx]
            new_slot = 256 if best_next_r == 255 else best_next_r
            used_rf += kernel.roles[best_idx].num_threads * (new_slot - old_slot)
            regs[best_idx] = best_next_r

        plan = evaluate_allocation(
            kernel, "CliffGuard-SpectralColor", C, S, regs, tmem_off
        )
        if plan.valid:
            if (
                best_plan is None
                or plan.normalized_throughput > best_plan.normalized_throughput + 1e-12
            ):
                best_plan = plan

    assert best_plan is not None, f"CliffGuard failed to find valid plan for {kernel.name}"
    return best_plan
