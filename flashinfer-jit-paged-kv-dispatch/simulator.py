"""FlashInfer JIT specialized paged-KV dispatch for heterogeneous batch lengths."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class DispatchResult:
    method: str
    num_ctas: int
    max_cta_work_tokens: int
    mean_cta_work_tokens: float
    imbalance_ratio: float
    effective_latency_us: float
    speedup_vs_static: float

def heterogeneous_batch() -> List[int]:
    # Mix of short decode (128-512) and long-context requests (4096-16384)
    return [128, 256, 256, 512, 512, 1024, 4096, 8192, 16384]

def evaluate_dispatch(
    seq_lens: List[int],
    num_sms: int = 132,
    page_size: int = 16,
    us_per_token: float = 0.008,
) -> List[DispatchResult]:
    total_tokens = sum(seq_lens)

    def make(name: str, cta_loads: List[int], overhead_us: float, base_lat: float) -> DispatchResult:
        mx = max(cta_loads)
        mn = sum(cta_loads) / len(cta_loads)
        imb = mx / mn if mn > 0 else 1.0
        waves = (len(cta_loads) + num_sms - 1) // num_sms
        lat = waves * mx * us_per_token + overhead_us
        sp = base_lat / lat if base_lat > 0 else 1.0
        return DispatchResult(name, len(cta_loads), mx, mn, imb, lat, sp)

    # D1: Static 1-CTA-per-request (severe straggler on 16384-token request)
    d1 = make("DeadEnd-D1-Static-1CTA-Per-Req", list(seq_lens), 2.0, 0.0)
    d1 = DispatchResult(d1.method, d1.num_ctas, d1.max_cta_work_tokens, d1.mean_cta_work_tokens, d1.imbalance_ratio, d1.effective_latency_us, 1.0)

    # D2: Fixed uniform split=4 for every request (still imbalanced on 16384 vs 128)
    d2_loads = [max(page_size, (s + 3) // 4) for s in seq_lens for _ in range(4)]
    d2 = make("DeadEnd-D2-Fixed-Split4", d2_loads, 4.0, d1.effective_latency_us)

    # A1: FlashInfer JIT work-balanced KV-tile bin-packing (target tile = 512 tokens)
    tile = 512
    a1_loads: List[int] = []
    for s in seq_lens:
        chunks = max(1, (s + tile - 1) // tile)
        base = s // chunks
        rem = s % chunks
        for c in range(chunks):
            a1_loads.append(base + (1 if c < rem else 0))
    a1 = make("Algo-A1-JIT-WorkBalanced-SplitKV", a1_loads, 3.5, d1.effective_latency_us)

    # A2: Adaptive SM-filling JIT planner (targets exactly num_sms CTAs for 1 wave)
    budget = max(1, num_sms - len(seq_lens))
    target_tile = max(page_size, (total_tokens + budget - 1) // budget)
    a2_loads: List[int] = []
    for s in seq_lens:
        chunks = max(1, (s + target_tile - 1) // target_tile)
        base = s // chunks
        rem = s % chunks
        for c in range(chunks):
            a2_loads.append(base + (1 if c < rem else 0))
    a2 = make("Algo-A2-Adaptive-1Wave-JIT-Planner", a2_loads, 4.0, d1.effective_latency_us)
    return [d1, d2, a1, a2]
