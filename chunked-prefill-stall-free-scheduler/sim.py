"""Deterministic discrete-event serving simulator for chunked-prefill schedulers.

Compares four scheduling policies on an H100 SXM5 80GB (Llama-3-8B-BF16) roofline:
1. `prefill_first`: vLLM-legacy Prefill-First (full unchunked prompts block decode -> P99 ITL stalls).
2. `decode_first`: Orca-style Decode-First (drains active decode before prefill -> high TTFT, low MFU).
3. `tiny_chunk_c32`: Naive Tiny-Chunk (C=32 -> quadratic KV reread explosion + weight-read tax).
4. `token_budget_chunk_pf`: Novel `TokenBudget-ChunkPF` (Sarathi-Serve style co-scheduling of
   active decode batches + bounded prefill chunks under strict token budget B_max).
5. `oversized_budget_b2048`: Ablation/graveyard with B_max=2048 (reintroduces ITL stalls).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class HardwareConfig:
    """H100 SXM5 80GB running Llama-3-8B-BF16."""

    name: str = "H100-SXM5-80GB-Llama3-8B-BF16"
    weight_bytes_gb: float = 16.0
    hbm_bw_gbs: float = 2800.0
    peak_bf16_tflops: float = 750.0
    # Model dimensions (Llama-3-8B GQA-8)
    num_layers: int = 32
    hidden_dim: int = 4096
    kv_heads: int = 8
    head_dim: int = 128
    # Fixed per-iteration launch + scheduler overhead (ms)
    sched_overhead_ms: float = 0.45

    @property
    def weight_read_ms(self) -> float:
        """Minimum HBM weight-read latency per iteration (ms)."""
        return (self.weight_bytes_gb / self.hbm_bw_gbs) * 1000.0

    @property
    def linear_ms_per_token(self) -> float:
        """Linear-projection BF16 compute time per active token (ms). 2 * 8B params = 16 GFLOPs/tok."""
        return (16.0e9 / (self.peak_bf16_tflops * 1e12)) * 1000.0

    @property
    def ridge_tokens(self) -> int:
        """Hardware compute-memory ridge point B_ridge = floor(weight_read_ms / linear_ms_per_token)."""
        return int(math.floor(self.weight_read_ms / self.linear_ms_per_token))

    @property
    def kv_bytes_per_token(self) -> float:
        """KV cache bytes per token across all layers (BF16 K and V)."""
        return float(self.num_layers * 2 * self.kv_heads * self.head_dim * 2)

    def kv_read_ms(self, kv_tokens: int) -> float:
        """HBM bandwidth time to read `kv_tokens` of cached KV (ms)."""
        return ((kv_tokens * self.kv_bytes_per_token) / (self.hbm_bw_gbs * 1e9)) * 1000.0

    def attn_compute_ms(self, attn_pairs: float) -> float:
        """FlashAttention compute time for `attn_pairs` (query_tok * key_tok) pairs (ms)."""
        # 4 * num_layers * hidden_dim FLOPs per (q, k) pair
        flops = 4.0 * self.num_layers * self.hidden_dim * attn_pairs
        return (flops / (self.peak_bf16_tflops * 1e12)) * 1000.0

    def step_latency_ms(
        self,
        num_decode: int,
        decode_kv_tokens: int,
        prefill_chunks: Sequence[tuple[int, int]],  # list of (chunk_len C, prefix_offset L_pref)
    ) -> tuple[float, float, int]:
        """Compute (step_time_ms, tensor_core_mfu_pct, kv_reread_tokens)."""
        total_prefill = sum(c for c, _ in prefill_chunks)
        b_step = num_decode + total_prefill
        if b_step == 0:
            return 0.0, 0.0, 0

        # Linear projection roofline: max(weight_read, B_step * c_tok)
        lin_comp_ms = b_step * self.linear_ms_per_token
        lin_ms = max(self.weight_read_ms, lin_comp_ms)

        # Attention KV read (decode KV + prefill prefix KV reread) & attention compute
        kv_reread = sum(l_pref for _, l_pref in prefill_chunks)
        # Note: each chunk of length C rereads L_pref cached KV tokens (with FlashAttention
        # tiling over Q-blocks of size 128, KV is read once per Q-tile -> ceil(C/128) passes,
        # modeled cleanly as 1 full pass for C<=512 or proportional passes, keeping exact L_pref metric)
        kv_ms = self.kv_read_ms(decode_kv_tokens + kv_reread)
        attn_pairs = float(decode_kv_tokens) + sum(c * (l_pref + 0.5 * c) for c, l_pref in prefill_chunks)
        attn_comp_ms = self.attn_compute_ms(attn_pairs)
        attn_ms = max(kv_ms, attn_comp_ms)

        total_ms = self.sched_overhead_ms + lin_ms + attn_ms
        # Effective Tensor Core MFU: useful compute FLOPs / (peak * total_ms)
        total_comp_ms = lin_comp_ms + attn_comp_ms
        mfu_pct = min(100.0, 100.0 * (total_comp_ms / total_ms))
        return total_ms, mfu_pct, kv_reread


DEFAULT_HW = HardwareConfig()


@dataclass(frozen=True)
class RequestSpec:
    """Immutable arriving LLM inference request."""

    req_id: int
    arrival_ms: float
    prompt_len: int
    output_len: int


@dataclass
class _ReqState:
    spec: RequestSpec
    prefilled: int = 0
    decoded: int = 0
    first_token_ms: float | None = None
    last_token_ms: float | None = None
    finish_ms: float | None = None
    itls_ms: list[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.itls_ms is None:
            self.itls_ms = []


@dataclass(frozen=True)
class SimResult:
    """Aggregate serving metrics for a scheduling policy."""

    policy: str
    token_budget: int
    num_requests: int
    total_time_ms: float
    total_output_tokens: int
    total_prompt_tokens: int
    throughput_tok_s: float
    mean_ttft_ms: float
    p99_ttft_ms: float
    mean_itl_ms: float
    p95_itl_ms: float
    p99_itl_ms: float
    max_itl_ms: float
    mean_mfu_pct: float
    total_kv_reread_tokens: int
    num_steps: int


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((q / 100.0) * len(s))) - 1))
    return s[idx]


def generate_workload(num_requests: int = 48, seed: int = 42) -> list[RequestSpec]:
    """Deterministic bimodal chat + long-RAG serving trace."""
    rng = random.Random(seed)
    reqs: list[RequestSpec] = []
    t_ms = 0.0
    for i in range(num_requests):
        # Poisson-like inter-arrival (~45 ms mean -> ~22 req/s, sustaining mixed prefill+decode)
        if i > 0:
            t_ms += rng.expovariate(1.0 / 45.0)
        # 60% short chat prompts (256..768), 40% long RAG/code prompts (2048..5120)
        if rng.random() < 0.60:
            p_len = rng.choice([256, 384, 512, 640, 768])
        else:
            p_len = rng.choice([2048, 3072, 4096, 5120])
        o_len = rng.randint(24, 56)
        reqs.append(RequestSpec(req_id=i, arrival_ms=t_ms, prompt_len=p_len, output_len=o_len))
    return reqs


def run_scheduler(
    policy: str,
    requests: Sequence[RequestSpec],
    hw: HardwareConfig = DEFAULT_HW,
    token_budget: int = 512,
    max_decode_batch: int = 64,
) -> SimResult:
    """Simulate a scheduling policy deterministically until all requests complete."""
    pending = sorted((_ReqState(r) for r in requests), key=lambda s: s.spec.arrival_ms)
    prefill_q: list[_ReqState] = []
    decode_q: list[_ReqState] = []
    completed: list[_ReqState] = []

    now_ms = 0.0
    total_kv_reread = 0
    mfu_weighted = 0.0
    busy_time_ms = 0.0
    num_steps = 0
    idx_pending = 0
    n_req = len(pending)

    def admit_arrivals(cur_t: float) -> None:
        nonlocal idx_pending
        while idx_pending < n_req and pending[idx_pending].spec.arrival_ms <= cur_t + 1e-9:
            prefill_q.append(pending[idx_pending])
            idx_pending += 1

    while len(completed) < n_req:
        admit_arrivals(now_ms)
        if not prefill_q and not decode_q:
            # Jump to next arrival
            now_ms = pending[idx_pending].spec.arrival_ms
            admit_arrivals(now_ms)

        active_decodes: list[_ReqState] = []
        active_prefills: list[tuple[_ReqState, int, int]] = []  # (state, chunk_len, prefix_offset)

        if policy == "prefill_first":
            # vLLM legacy: full unchunked prefill preempts decode
            if prefill_q:
                st = prefill_q.pop(0)
                active_prefills.append((st, st.spec.prompt_len, 0))
            else:
                active_decodes = decode_q[:max_decode_batch]

        elif policy == "decode_first":
            # Orca decode-priority: drain active decode batch before admitting new prefills
            if decode_q:
                active_decodes = decode_q[:max_decode_batch]
            elif prefill_q:
                st = prefill_q.pop(0)
                active_prefills.append((st, st.spec.prompt_len, 0))

        elif policy == "tiny_chunk_c32":
            # Naive tiny-chunk (C=32): co-schedules decodes + fixed tiny 32-token prefill chunk
            active_decodes = decode_q[:max_decode_batch]
            if prefill_q:
                st = prefill_q[0]
                rem = st.spec.prompt_len - st.prefilled
                chunk = min(32, rem)
                active_prefills.append((st, chunk, st.prefilled))

        elif policy in ("token_budget_chunk_pf", "oversized_budget_b2048"):
            # TokenBudget-ChunkPF (Sarathi-Serve style):
            # 1. Schedule all active decodes up to min(max_decode_batch, token_budget)
            # 2. Fill remaining token budget B_max - D with bounded prefill chunks
            dec_cap = min(max_decode_batch, token_budget)
            active_decodes = decode_q[:dec_cap]
            rem_budget = token_budget - len(active_decodes)
            q_idx = 0
            while rem_budget > 0 and q_idx < len(prefill_q):
                st = prefill_q[q_idx]
                rem_p = st.spec.prompt_len - st.prefilled
                chunk = min(rem_budget, rem_p)
                if chunk > 0:
                    active_prefills.append((st, chunk, st.prefilled))
                    rem_budget -= chunk
                q_idx += 1
        else:
            raise ValueError(f"Unknown policy: {policy}")

        # Execute step on hardware roofline
        decode_kv = sum(st.spec.prompt_len + st.decoded for st in active_decodes)
        pf_tuples = [(c, l_pref) for _, c, l_pref in active_prefills]
        step_ms, mfu_pct, kv_reread = hw.step_latency_ms(len(active_decodes), decode_kv, pf_tuples)

        now_ms += step_ms
        busy_time_ms += step_ms
        mfu_weighted += mfu_pct * step_ms
        total_kv_reread += kv_reread
        num_steps += 1

        # Advance decode requests
        finished_decodes: set[int] = set()
        for st in active_decodes:
            assert st.last_token_ms is not None
            st.itls_ms.append(now_ms - st.last_token_ms)
            st.last_token_ms = now_ms
            st.decoded += 1
            if st.decoded >= st.spec.output_len:
                st.finish_ms = now_ms
                finished_decodes.add(st.spec.req_id)
                completed.append(st)
        if finished_decodes:
            decode_q = [st for st in decode_q if st.spec.req_id not in finished_decodes]

        # Advance prefill requests
        finished_prefills: set[int] = set()
        for st, chunk, _ in active_prefills:
            st.prefilled += chunk
            if st.prefilled >= st.spec.prompt_len:
                finished_prefills.add(st.spec.req_id)
                st.first_token_ms = now_ms
                st.last_token_ms = now_ms
                st.decoded = 1  # First token generated at end of final prefill chunk
                if st.decoded >= st.spec.output_len:
                    st.finish_ms = now_ms
                    completed.append(st)
                else:
                    decode_q.append(st)
        if finished_prefills:
            prefill_q = [st for st in prefill_q if st.spec.req_id not in finished_prefills]

    ttfts = [st.first_token_ms - st.spec.arrival_ms for st in completed if st.first_token_ms is not None]
    all_itls = [itl for st in completed for itl in st.itls_ms]
    tot_out = sum(st.spec.output_len for st in completed)
    tot_prompt = sum(st.spec.prompt_len for st in completed)
    throughput = (tot_out + tot_prompt) / (now_ms / 1000.0) if now_ms > 0 else 0.0

    return SimResult(
        policy=policy,
        token_budget=token_budget,
        num_requests=n_req,
        total_time_ms=now_ms,
        total_output_tokens=tot_out,
        total_prompt_tokens=tot_prompt,
        throughput_tok_s=throughput,
        mean_ttft_ms=sum(ttfts) / len(ttfts),
        p99_ttft_ms=_percentile(ttfts, 99.0),
        mean_itl_ms=sum(all_itls) / len(all_itls),
        p95_itl_ms=_percentile(all_itls, 95.0),
        p99_itl_ms=_percentile(all_itls, 99.0),
        max_itl_ms=max(all_itls),
        mean_mfu_pct=mfu_weighted / busy_time_ms if busy_time_ms > 0 else 0.0,
        total_kv_reread_tokens=total_kv_reread,
        num_steps=num_steps,
    )


def run_benchmark_suite(seed: int = 42) -> dict[str, SimResult]:
    """Run all 5 policies on the canonical deterministic workload."""
    reqs = generate_workload(num_requests=48, seed=seed)
    return {
        "prefill_first": run_scheduler("prefill_first", reqs, DEFAULT_HW, token_budget=0),
        "decode_first": run_scheduler("decode_first", reqs, DEFAULT_HW, token_budget=0),
        "tiny_chunk_c32": run_scheduler("tiny_chunk_c32", reqs, DEFAULT_HW, token_budget=32),
        "token_budget_chunk_pf": run_scheduler("token_budget_chunk_pf", reqs, DEFAULT_HW, token_budget=512),
        "oversized_budget_b2048": run_scheduler("oversized_budget_b2048", reqs, DEFAULT_HW, token_budget=2048),
    }


def run_chunk_budget_sweep(
    budgets: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048),
    seed: int = 42,
) -> list[SimResult]:
    """Sweep token budget B_max to map the TTFT / P99 ITL / throughput Pareto frontier."""
    reqs = generate_workload(num_requests=48, seed=seed)
    return [run_scheduler("token_budget_chunk_pf", reqs, DEFAULT_HW, token_budget=b) for b in budgets]


if __name__ == "__main__":
    res = run_benchmark_suite(seed=42)
    print(f"Hardware: {DEFAULT_HW.name} | ridge_tokens={DEFAULT_HW.ridge_tokens}")
    for name, r in res.items():
        print(
            f"{name:24s} | TTFT mean={r.mean_ttft_ms:7.2f}ms p99={r.p99_ttft_ms:7.2f}ms "
            f"| ITL mean={r.mean_itl_ms:5.2f}ms p99={r.p99_itl_ms:6.2f}ms max={r.max_itl_ms:6.2f}ms "
            f"| tput={r.throughput_tok_s:8.1f} tok/s | MFU={r.mean_mfu_pct:5.1f}% | reread={r.total_kv_reread_tokens:9d}"
        )
