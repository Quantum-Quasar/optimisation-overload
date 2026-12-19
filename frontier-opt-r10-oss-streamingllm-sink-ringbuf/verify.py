"""
Standalone verification suite for frontier-opt-r10-oss-streamingllm-sink-ringbuf.
Verifies:
  1. Lean 4 proofs (proofs.lean: >=12 pure Init theorems, 0 sorry, 0 Mathlib, 0 axioms).
  2. Strict O(1) memory bound (128 slots vs 4096 = exact 32.0x reduction).
  3. Strict RoPE boundedness (max_pos = 127 < L_train = 256, 0 OOD steps).
  4. Exact relative-distance preservation inside the rolling window.
  5. StreamingLLM prevents sliding-window sink collapse (>10x lower L2 error than
     both Naive-Sliding-Window and Naive-Absolute-RoPE) and cuts eviction copies
     by 128x vs O(W) array shift.
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

import numpy as np

from sim import CircularSinkRingBuffer, run_benchmark

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    cleaned = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    assert not re.search(r"\bsorry\b", cleaned), "Found forbidden 'sorry' in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", cleaned), "Found forbidden 'import Mathlib'"
    assert not re.search(r"^\s*axiom\s+", cleaned, flags=re.MULTILINE), "Found forbidden 'axiom'"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >=12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_ring_buffer_and_relative_distances() -> None:
    s_sink, W, d = 4, 124, 16
    ring = CircularSinkRingBuffer(s_sink=s_sink, window=W, d_head=d)
    for t in range(1000):
        slot = ring.append(t, np.ones(d) * t, np.ones(d))
        assert ring.size <= s_sink + W
        if t >= s_sink:
            assert s_sink <= slot < s_sink + W
    ord_idx = ring.ordered_indices()
    toks = ring.token_ids[ord_idx]
    # Sinks [0, 1, 2, 3] permanently retained
    assert list(toks[:s_sink]) == [0, 1, 2, 3]
    # Window holds exact contiguous last W tokens [876..999] -> exact relative distances!
    assert list(toks[s_sink:]) == list(range(1000 - W, 1000))
    assert ring.evictions == 1000 - (s_sink + W)


def main() -> int:
    t0 = time.perf_counter()
    n_thms = verify_lean_proofs()
    verify_ring_buffer_and_relative_distances()

    reports = run_benchmark(T=4096, L_train=256, s_sink=4, W=124, d_head=64)
    by_pol = {r.policy: r for r in reports}
    sw = by_pol["Naive-Sliding-Window"]
    ab = by_pol["Naive-Absolute-RoPE"]
    st = by_pol["StreamingLLM-RingBuf"]

    assert st.max_kv_slots == 128
    assert st.memory_reduction_vs_full == 32.0
    assert st.max_rope_pos == 127 and st.max_rope_pos < 256
    assert st.ood_rope_steps == 0
    assert ab.ood_rope_steps > 200 and ab.max_rope_pos > 256
    assert sw.mean_sink_attn_mass == 0.0
    assert st.mean_sink_attn_mass > 0.80
    assert sw.mean_l2_err_post_evict / st.mean_l2_err_post_evict > 10.0
    assert ab.mean_l2_err_post_evict / st.mean_l2_err_post_evict > 10.0
    assert sw.eviction_slot_copies // st.eviction_slot_copies == 128

    dt = time.perf_counter() - t0
    print(f"[PASS] Lean 4 proofs verified: {n_thms} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    print(
        f"[PASS] StreamingLLM-RingBuf: 128 slots ({st.memory_reduction_vs_full:.1f}x memory cut) | "
        f"max_pos={st.max_rope_pos} (< L_train=256, 0 OOD) | "
        f"L2Err={st.mean_l2_err_post_evict:.4f} ({sw.mean_l2_err_post_evict/st.mean_l2_err_post_evict:.1f}x vs SlidingWin, "
        f"{ab.mean_l2_err_post_evict/st.mean_l2_err_post_evict:.1f}x vs AbsRoPE)"
    )
    print(
        f"[PASS] O(1) Ring-Buffer Eviction: {st.eviction_slot_copies:,} writes vs "
        f"{sw.eviction_slot_copies:,} O(W) shift copies (128x reduction)"
    )
    print(f"[PASS] All frontier-opt-r10-oss-streamingllm-sink-ringbuf checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
