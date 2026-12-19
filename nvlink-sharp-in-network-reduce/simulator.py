"""NVLink Switch SHARP In-Network FP16/BF16 AllReduce Simulator.

Models NVLink 4/5 Switch SHARP (NVLS multicast + in-switch FP16/BF16 reduction)
across H100 NVL8, GB200 NVL36, and GB200 NVL72 fabrics from 64 KB decode TP
collectives up to 512 MB training gradient AllReduces, plus FP16 overflow vs
block-exponent prescaling numerical parity.

Algorithms compared:
  - Alg1: SHARP-Adaptive-Chunked-Pipeline (optimal chunking + FP16 block prescaling)
  - Alg2: Hybrid-SHARP-Ring-Crossover-Router (splits congested flows across SHARP + P2P Ring)
  - D1:   Classic-Ring-AllReduce (dead end: 2(P-1) hops + ~2x traffic penalty)
  - D2:   Unchunked-StoreAndForward-SHARP (dead end: loses Tx/Rx full-duplex overlap)
  - D3:   Unscaled-Naive-FP16-SwitchReduce (dead end: overflows FP16 max=65504 at P=72)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

FP16_MAX = 65504.0


@dataclass(frozen=True)
class CollectiveScenario:
    name: str
    num_gpus: int             # P (e.g. 8, 36, 72)
    msg_bytes: int            # Tensor size M in bytes
    nvlink_bw_gbps: float     # Unidirectional NVLink BW per GPU (GB/s)
    p2p_hop_us: float         # P2P hop latency alpha_p2p (us)
    switch_rt_us: float       # NVLS SHARP round-trip switch latency (us)
    chunk_hdr_us: float       # Per-chunk SHARP descriptor overhead (us)
    sharp_alu_eff: float      # Effective SHARP switch ALU throughput fraction (<=1.0 under contention)


@dataclass(frozen=True)
class CollectiveResult:
    policy: str
    scenario: str
    latency_us: float
    algbw_gbps: float
    busbw_gbps: float
    optimal_chunks: int
    sharp_split_beta: float


def ring_allreduce_us(sc: CollectiveScenario, msg_bytes: float) -> float:
    """Exact Ring AllReduce time: 2(P-1)*alpha + 2*((P-1)/P) * M / B."""
    if msg_bytes <= 0.0:
        return 0.0
    p = sc.num_gpus
    lat_us = 2.0 * (p - 1) * sc.p2p_hop_us
    # msg_bytes / (GB/s * 1e3 bytes/us) -> us
    bw_us = 2.0 * ((p - 1) / p) * (msg_bytes / (sc.nvlink_bw_gbps * 1e3))
    return lat_us + bw_us


def sharp_store_and_forward_us(sc: CollectiveScenario, msg_bytes: float) -> float:
    """Unchunked store-and-forward SHARP: serializes full Tx then full Rx (no pipeline overlap)."""
    if msg_bytes <= 0.0:
        return 0.0
    eff_bw = sc.nvlink_bw_gbps * sc.sharp_alu_eff
    tx_us = msg_bytes / (eff_bw * 1e3)
    return sc.switch_rt_us + 2.0 * tx_us


def sharp_chunked_pipeline_us(sc: CollectiveScenario, msg_bytes: float) -> Tuple[float, int]:
    """Alg1: Optimal K-chunk full-duplex pipelined NVLS SHARP AllReduce."""
    if msg_bytes <= 0.0:
        return 0.0, 0
    eff_bw = sc.nvlink_bw_gbps * sc.sharp_alu_eff
    tx_us = msg_bytes / (eff_bw * 1e3)
    # T(K) = switch_rt_us + tx_us * (1 + 1/K) + K * chunk_hdr_us
    # Minimized at K* = sqrt(tx_us / chunk_hdr_us)
    k_star = max(1, int(round(math.sqrt(max(1.0, tx_us / max(1e-9, sc.chunk_hdr_us))))))
    k_star = min(k_star, 256)
    best_t = float("inf")
    best_k = k_star
    for k in range(max(1, k_star - 2), min(256, k_star + 3)):
        t = sc.switch_rt_us + tx_us * (1.0 + 1.0 / k) + k * sc.chunk_hdr_us
        if t < best_t:
            best_t = t
            best_k = k
    return best_t, best_k


def hybrid_sharp_ring_us(sc: CollectiveScenario, msg_bytes: float) -> Tuple[float, int, float]:
    """Alg2: Hybrid SHARP + residual P2P Ring router minimizing max(T_sharp(beta*M), T_ring((1-beta)*M)).

    When the NVLS switch SHARP ALUs are partially contended (sharp_alu_eff < 1.0),
    residual P2P NVLink bandwidth (1 - sharp_alu_eff) * nvlink_bw_gbps is still
    available on the GPU's NVLink ports, allowing concurrent SHARP + P2P Ring execution.
    """
    t_pure_sharp, k_pure = sharp_chunked_pipeline_us(sc, msg_bytes)
    best_t = t_pure_sharp
    best_k = k_pure
    best_beta = 1.0

    # Residual P2P bandwidth available alongside contended SHARP ALUs
    residual_p2p_bw = sc.nvlink_bw_gbps * max(0.0, 1.0 - sc.sharp_alu_eff)
    if residual_p2p_bw > 1e-6:
        sc_res = CollectiveScenario(
            name=sc.name,
            num_gpus=sc.num_gpus,
            msg_bytes=sc.msg_bytes,
            nvlink_bw_gbps=residual_p2p_bw,
            p2p_hop_us=sc.p2p_hop_us,
            switch_rt_us=sc.switch_rt_us,
            chunk_hdr_us=sc.chunk_hdr_us,
            sharp_alu_eff=sc.sharp_alu_eff,
        )
        # Grid + golden-section search over split fraction beta in [0.5, 1.0]
        for i in range(50, 100):
            beta = i / 100.0
            t_s, k_s = sharp_chunked_pipeline_us(sc, beta * msg_bytes)
            t_r = ring_allreduce_us(sc_res, (1.0 - beta) * msg_bytes)
            t_comb = max(t_s, t_r)
            if t_comb < best_t:
                best_t = t_comb
                best_k = k_s
                best_beta = beta
    return best_t, best_k, best_beta


def _quantize_fp16(x: float) -> float:
    """Deterministic IEEE-754 binary16 round-to-nearest-even model (overflows to inf > 65504)."""
    if math.isnan(x) or math.isinf(x):
        return x
    if abs(x) > FP16_MAX:
        return math.copysign(float("inf"), x)
    if x == 0.0:
        return 0.0
    exp = math.floor(math.log2(abs(x)))
    if exp < -14:
        step = 2.0 ** -24
        return round(x / step) * step
    step = 2.0 ** (exp - 10)
    return round(x / step) * step


def verify_fp16_prescaling_parity(num_gpus: int = 72, vec_len: int = 256, seed: int = 80) -> Dict[str, float]:
    """Compare FP64 exact AllReduce vs Alg1 block-exponent prescaled FP16 vs D3 unscaled FP16."""
    rng = random.Random(seed)
    # High-variance gradient tensor across P=72 GPUs (individual entries up to ~2500 -> sum exceeds 65504)
    tensors = [[rng.gauss(1400.0, 400.0) for _ in range(vec_len)] for _ in range(num_gpus)]

    exact_fp64 = [sum(tensors[p][i] for p in range(num_gpus)) for i in range(vec_len)]

    # D3: Naive unscaled FP16 in-switch accumulation
    d3_overflows = 0
    for i in range(vec_len):
        acc = 0.0
        for p in range(num_gpus):
            acc = _quantize_fp16(acc + _quantize_fp16(tensors[p][i]))
        if math.isinf(acc) or math.isnan(acc):
            d3_overflows += 1

    # Alg1: Block-exponent prescaling by power-of-2 shift s = ceil(log2(P))
    shift = 2.0 ** math.ceil(math.log2(num_gpus))
    alg1_overflows = 0
    max_rel_err = 0.0
    for i in range(vec_len):
        acc = 0.0
        for p in range(num_gpus):
            acc = _quantize_fp16(acc + _quantize_fp16(tensors[p][i] / shift))
        out = acc * shift
        if math.isinf(out) or math.isnan(out):
            alg1_overflows += 1
        else:
            rel = abs(out - exact_fp64[i]) / max(1e-12, abs(exact_fp64[i]))
            max_rel_err = max(max_rel_err, rel)

    return {
        "d3_overflow_count": float(d3_overflows),
        "alg1_overflow_count": float(alg1_overflows),
        "alg1_max_rel_err": max_rel_err,
        "vec_len": float(vec_len),
    }


def evaluate_scenario(sc: CollectiveScenario) -> Dict[str, CollectiveResult]:
    def _wrap(policy: str, lat_us: float, k: int, beta: float) -> CollectiveResult:
        algbw = (sc.msg_bytes / 1e3) / max(1e-9, lat_us)  # GB/s
        busbw = algbw * 2.0 * (sc.num_gpus - 1) / sc.num_gpus
        return CollectiveResult(policy, sc.name, lat_us, algbw, busbw, k, beta)

    t_a1, k_a1 = sharp_chunked_pipeline_us(sc, float(sc.msg_bytes))
    t_a2, k_a2, b_a2 = hybrid_sharp_ring_us(sc, float(sc.msg_bytes))
    t_d1 = ring_allreduce_us(sc, float(sc.msg_bytes))
    t_d2 = sharp_store_and_forward_us(sc, float(sc.msg_bytes))

    return {
        "alg1": _wrap("alg1_sharp_pipelined", t_a1, k_a1, 1.0),
        "alg2": _wrap("alg2_hybrid_sharp_ring", t_a2, k_a2, b_a2),
        "d1": _wrap("d1_classic_ring", t_d1, 1, 0.0),
        "d2": _wrap("d2_unchunked_sharp", t_d2, 1, 1.0),
    }


def default_scenarios() -> List[CollectiveScenario]:
    return [
        CollectiveScenario(
            name="NVL72_Decode_TP_256KB",
            num_gpus=72,
            msg_bytes=256 * 1024,
            nvlink_bw_gbps=900.0,
            p2p_hop_us=0.55,
            switch_rt_us=2.2,
            chunk_hdr_us=0.08,
            sharp_alu_eff=1.0,
        ),
        CollectiveScenario(
            name="NVL72_Train_Grad_128MB_Contended",
            num_gpus=72,
            msg_bytes=128 * 1024 * 1024,
            nvlink_bw_gbps=900.0,
            p2p_hop_us=0.55,
            switch_rt_us=2.2,
            chunk_hdr_us=0.12,
            sharp_alu_eff=0.72,
        ),
        CollectiveScenario(
            name="NVL36_Grad_64MB_Contended",
            num_gpus=36,
            msg_bytes=64 * 1024 * 1024,
            nvlink_bw_gbps=900.0,
            p2p_hop_us=0.55,
            switch_rt_us=2.0,
            chunk_hdr_us=0.10,
            sharp_alu_eff=0.72,
        ),
        CollectiveScenario(
            name="NVL8_H100_Grad_64MB",
            num_gpus=8,
            msg_bytes=64 * 1024 * 1024,
            nvlink_bw_gbps=450.0,
            p2p_hop_us=0.60,
            switch_rt_us=1.8,
            chunk_hdr_us=0.10,
            sharp_alu_eff=1.0,
        ),
    ]


def run_all_benchmarks() -> List[Dict[str, object]]:
    rows = []
    for sc in default_scenarios():
        res = evaluate_scenario(sc)
        rows.append({"scenario": sc.name, "sc": sc, **res})
    return rows


if __name__ == "__main__":
    for row in run_all_benchmarks():
        print(f"=== {row['scenario']} ===")
        for key in ("alg1", "alg2", "d1", "d2"):
            m: CollectiveResult = row[key]  # type: ignore[assignment]
            print(
                f"  {m.policy:24s} | lat={m.latency_us:7.2f} us | "
                f"algbw={m.algbw_gbps:6.1f} GB/s | K={m.optimal_chunks:3d} | beta={m.sharp_split_beta:.2f}"
            )
    fp = verify_fp16_prescaling_parity()
    print("FP16 parity:", fp)
