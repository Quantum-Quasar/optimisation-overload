"""Deterministic verification entrypoint for `elastic-cluster-checkpointless-rec/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from simulator import ClusterConfig, run_all_benchmarks


def verify_lean() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    if not Path(lean_bin).exists():
        raise RuntimeError("Lean 4 binary not found")
    res = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{res.stdout}\n{res.stderr}")
    text = proofs_file.read_text()
    assert "sorry" not in text.split("-/")[-1], "Found sorry in proofs.lean"
    assert "axiom " not in text, "Found custom axiom in proofs.lean"


def main() -> int:
    verify_lean()
    res = run_all_benchmarks(ClusterConfig())
    peer = res["peer"]
    elastic = res["elastic"]
    pfs = res["pfs"]
    cold = res["cold_nccl"]

    # Gate 1: Bit-exact rack-disjoint peer-replica restoration & elastic batch invariance
    assert res["replica_mismatches"] == 0
    assert res["recovered_shards"] == 16
    assert res["elastic_batch_exact"] is True
    assert res["elastic_batch_orig"] == 7680

    # Gate 2: Sub-10s SLA verified for both novel pathways at 32K-GPU scale
    assert peer.recovery_max_sec < 10.0, f"Peer max recovery exceeded 10s: {peer.recovery_max_sec}"
    assert elastic.recovery_max_sec < 5.0, f"Elastic max recovery exceeded 5s: {elastic.recovery_max_sec}"
    assert peer.ettr_goodput >= 0.99, f"Low peer ETTR: {peer.ettr_goodput}"

    # Gate 3: Falsified dead ends F1 (PFS) and F2 (Cold NCCL) violate sub-10s SLA massively
    assert pfs.recovery_p99_sec >= 200.0
    assert pfs.ettr_goodput <= 0.80
    assert cold.recovery_p99_sec >= 45.0
    assert res["peer_vs_pfs_p99_speedup_x"] >= 40.0
    assert res["peer_vs_cold_p99_speedup_x"] >= 9.0

    print("PASS: elastic-cluster-checkpointless-rec")
    print(f"  Peer Replica Recovery: {res['recovered_shards']}/16 shards, {res['replica_mismatches']} mismatches")
    print(f"  Elastic Batch Invariance: {res['elastic_batch_orig']} == {res['elastic_batch_new']} ({res['elastic_batch_exact']})")
    print(f"  RDMA-PeerMirror-Sub10s:        p99={peer.recovery_p99_sec} s, max={peer.recovery_max_sec} s, ETTR={peer.ettr_goodput:.4f}")
    print(f"  Elastic-ShrinkGrow-StepGuard:  p99={elastic.recovery_p99_sec} s, max={elastic.recovery_max_sec} s, ETTR={elastic.ettr_goodput:.4f}")
    print(f"  Sync-PFS-Checkpoint-Reload:    p99={pfs.recovery_p99_sec} s, max={pfs.recovery_max_sec} s, ETTR={pfs.ettr_goodput:.4f}")
    print(f"  Full-Cluster-Cold-NCCL-Reinit: p99={cold.recovery_p99_sec} s, max={cold.recovery_max_sec} s, ETTR={cold.ettr_goodput:.4f}")
    print(f"  Peer vs PFS p99 speedup: {res['peer_vs_pfs_p99_speedup_x']}x (+{res['ettr_gain_pts_vs_pfs']} ETTR pts)")
    print(f"  Peer vs Cold-NCCL p99 speedup: {res['peer_vs_cold_p99_speedup_x']}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
