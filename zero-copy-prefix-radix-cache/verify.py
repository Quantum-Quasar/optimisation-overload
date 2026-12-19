#!/usr/bin/env python3
"""Deterministic verification entrypoint for `zero-copy-prefix-radix-cache` (Wave 18).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `$HOME/.elan/bin/lean`
   (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s, >= 6 theorems).
2. Exact zero-copy token-prefix & causal KV digest parity (`0` mismatches)
   across all 4 policies and all sweeps.
3. Main 4-way multi-tenant comparison (No Cache vs Global-Lock Radix+LRU vs
   Flat Hash vs `TenantGuard-RadixKV`).
4. Page granularity sweep (`P in [16, 32, 64, 128, 256]`): confirms optimal `P* = 32`
   and coarse `P = 256` internal fragmentation wall (`> 25%` waste).
5. Noisy-neighbor burst sweep (`0.00..0.75`): confirms Global-LRU system-prompt
   wipe `breaks_at` (`noisy_fraction >= 0.30`) vs `100.0%` survival & `0` victim
   evictions for `TenantGuard-RadixKV`.
6. QPS lock-contention sweep (`20..300 QPS`): confirms Global-Lock speedup
   inversion at `QPS >= 180` and saturation at `QPS >= 260` vs flat `3.04x` scaling
   for `TenantGuard-RadixKV`.
7. Runtime budget (`< 20s` CPU).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import (
    PAGE_SIZES,
    QPS_LEVELS,
    run_main_comparison,
    run_noisy_neighbor_sweep,
    run_page_granularity_sweep,
    run_qps_contention_sweep,
)


def verify_lean_proofs() -> None:
    """Compile proofs.lean and verify 0 sorry, 0 Mathlib, 0 custom axioms, >= 6 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(
        r"^\s*axiom\b", src, re.MULTILINE
    ), "proofs.lean must contain ZERO custom axioms"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 6, f"Expected >= 6 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found at ~/.elan/bin/lean or on PATH"
        lean_bin = found

    t0 = time.perf_counter()
    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Lean 4 verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    print(f"[PASS] Lean 4 proofs verified ({len(theorems)} theorems, 0 sorry, 0 axioms, {dt:.2f}s)")


def verify_all_claims() -> None:
    t_start = time.perf_counter()

    # 1. Lean 4 proofs
    verify_lean_proofs()

    # 2. Main 4-way comparison
    main = run_main_comparison(page_size=32, qps=180.0, max_tokens=8192, noisy_fraction=0.45, seed=42)
    for name, res in main.items():
        assert res.parity_mismatches == 0, f"Parity mismatch in {name}: {res.parity_mismatches}"

    nc = main["no_cache"]
    gl = main["global_lock_radix_lru"]
    fh = main["flat_hash"]
    tg = main["tenant_guard_radix_kv"]

    assert tg.sys_prompt_survival_rate == 1.0, f"Expected 100% sys survival, got {tg.sys_prompt_survival_rate}"
    assert tg.victim_evictions == 0, f"Expected 0 victim evictions, got {tg.victim_evictions}"
    assert tg.compliant_hit_rate > 0.70, f"Expected >70% compliant hit rate, got {tg.compliant_hit_rate:.3f}"
    assert tg.speedup_vs_no_cache > 3.0, f"Expected >3.0x TTFT speedup, got {tg.speedup_vs_no_cache:.2f}x"
    assert tg.compliant_mean_ttft_ms < fh.compliant_mean_ttft_ms * 0.5
    assert tg.compliant_mean_ttft_ms < gl.compliant_mean_ttft_ms * 0.35
    assert gl.speedup_vs_no_cache < 1.0, f"Expected Global-Lock inversion <1.0x at 180 QPS, got {gl.speedup_vs_no_cache:.2f}x"
    assert fh.compliant_hit_rate < 0.30, f"Expected Flat Hash partial-prefix collapse <30%, got {fh.compliant_hit_rate:.3f}"
    print(
        f"[PASS] C1 Main 4-way (P*=32, QPS=180, noisy=45%): "
        f"TenantGuard={tg.compliant_mean_ttft_ms:.2f}ms ({tg.speedup_vs_no_cache:.2f}x, hit={tg.compliant_hit_rate*100:.1f}%, "
        f"surv=100%, vic_ev=0) vs FlatHash={fh.compliant_mean_ttft_ms:.2f}ms ({fh.speedup_vs_no_cache:.2f}x, hit={fh.compliant_hit_rate*100:.1f}%) "
        f"vs GlobalLock={gl.compliant_mean_ttft_ms:.2f}ms ({gl.speedup_vs_no_cache:.2f}x, hit={gl.compliant_hit_rate*100:.1f}%) "
        f"vs NoCache={nc.compliant_mean_ttft_ms:.2f}ms (0 mismatches)"
    )

    # 3. Page granularity sweep (16..256)
    psweep = run_page_granularity_sweep(page_sizes=PAGE_SIZES, qps=180.0, max_tokens=8192, seed=42)
    for p, r in psweep.items():
        assert r.parity_mismatches == 0, f"Parity mismatch at P={p}"
    best_p = min(psweep.keys(), key=lambda p: psweep[p].compliant_mean_ttft_ms)
    assert best_p == 32, f"Expected optimal P*=32, got P*={best_p}"
    assert psweep[256].fragmentation_pct > 25.0, (
        f"Expected P=256 fragmentation >25%, got {psweep[256].fragmentation_pct:.1f}%"
    )
    assert psweep[256].compliant_hit_rate < psweep[32].compliant_hit_rate - 0.08
    assert psweep[16].compliant_mean_ttft_ms > psweep[32].compliant_mean_ttft_ms
    print(
        f"[PASS] C2/G2 Page sweep (16..256): optimal P*={best_p} "
        f"(ttft={psweep[32].compliant_mean_ttft_ms:.2f}ms, frag={psweep[32].fragmentation_pct:.1f}%) "
        f"vs P=16 (ttft={psweep[16].compliant_mean_ttft_ms:.2f}ms, meta overhead) "
        f"vs P=256 wall (frag={psweep[256].fragmentation_pct:.1f}%, hit={psweep[256].compliant_hit_rate*100:.1f}%, "
        f"ttft={psweep[256].compliant_mean_ttft_ms:.2f}ms)"
    )

    # 4. Noisy-neighbor LRU thrashing sweep (Graveyard G1)
    nnsweep = run_noisy_neighbor_sweep(page_size=32, qps=120.0, max_tokens=8192, seed=42)
    for nf, d in nnsweep.items():
        for pol_res in d.values():
            assert pol_res.parity_mismatches == 0
        assert d["tenant_guard_radix_kv"].sys_prompt_survival_rate == 1.0
        assert d["tenant_guard_radix_kv"].victim_evictions == 0
    assert nnsweep[0.30]["global_lock_radix_lru"].sys_prompt_survival_rate < 0.90
    assert nnsweep[0.75]["global_lock_radix_lru"].sys_prompt_survival_rate < 0.50
    assert nnsweep[0.75]["global_lock_radix_lru"].compliant_hit_rate < 0.35
    print(
        f"[PASS] G1 Noisy-neighbor LRU thrashing: breaks_at noisy>=0.30 "
        f"(GL sys_surv={nnsweep[0.30]['global_lock_radix_lru'].sys_prompt_survival_rate*100:.1f}% -> "
        f"{nnsweep[0.75]['global_lock_radix_lru'].sys_prompt_survival_rate*100:.1f}% at 0.75, "
        f"hit={nnsweep[0.75]['global_lock_radix_lru'].compliant_hit_rate*100:.1f}%) "
        f"vs TenantGuard 100.0% survival & 0 victim evictions across 0.00..0.75"
    )

    # 5. QPS global-mutex contention sweep (Graveyard G3)
    qsweep = run_qps_contention_sweep(qps_levels=QPS_LEVELS, page_size=32, max_tokens=8192, seed=42)
    for q, d in qsweep.items():
        for pol_res in d.values():
            assert pol_res.parity_mismatches == 0
        assert not d["tenant_guard_radix_kv"].lock_saturated
        assert d["tenant_guard_radix_kv"].mean_lock_wait_ms < 1.0
        assert d["tenant_guard_radix_kv"].speedup_vs_no_cache > 3.0
    assert qsweep[150]["global_lock_radix_lru"].speedup_vs_no_cache > 1.0
    assert qsweep[180]["global_lock_radix_lru"].speedup_vs_no_cache < 1.0
    assert qsweep[260]["global_lock_radix_lru"].lock_saturated
    print(
        f"[PASS] G3 Global mutex contention: breaks_at QPS>=180 "
        f"(GL speedup={qsweep[180]['global_lock_radix_lru'].speedup_vs_no_cache:.2f}x, "
        f"lock={qsweep[180]['global_lock_radix_lru'].mean_lock_wait_ms:.2f}ms; "
        f"saturated at QPS=260, rho={qsweep[260]['global_lock_radix_lru'].lock_rho:.2f}) "
        f"vs TenantGuard lock={qsweep[300]['tenant_guard_radix_kv'].mean_lock_wait_ms:.2f}ms "
        f"({qsweep[300]['tenant_guard_radix_kv'].speedup_vs_no_cache:.2f}x at 300 QPS)"
    )

    elapsed = time.perf_counter() - t_start
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget: {elapsed:.2f}s"
    print(f"[PASS] ALL CHECKS PASSED in {elapsed:.2f}s (< 20s budget)")


if __name__ == "__main__":
    verify_all_claims()
