"""Overlapped speculative-drafting + chunked-prefill stall-free pipeline simulator.

Models mixed long-context prefill (16K-24K tokens) + latency-sensitive interactive chat
serving under a strict inter-token latency (ITL) SLO, comparing:
  - Novel 1: StallFree-SpecChunk-Overlap (SLO-safe chunked prefill + overlapped K=4 drafting)
  - Novel 2: Adaptive-TokenBudget-Piggyback (dynamic per-step prefill budget + overlapped K=4 drafting)
  - Falsified 1: PrefillFirst-NonChunked-FCFS (atomic long prefills -> catastrophic HOL stalls)
  - Falsified 2: FixedLargeChunk-NoSpec (4096-tok chunks, no spec -> ITL SLO violations + slow decode)
  - Falsified 3: NaiveSpec-SerializedLargeChunk (serial draft + 4096-tok chunk -> high ITL & SLO breaks)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LongPrefillReq:
    req_id: int
    arrival_step: int
    prompt_tokens: int


@dataclass(frozen=True)
class ChatDecodeReq:
    req_id: int
    arrival_step: int
    output_tokens: int
    acceptance_seq: tuple[int, ...]


@dataclass(frozen=True)
class MixedWorkload:
    prefills: tuple[LongPrefillReq, ...]
    chats: tuple[ChatDecodeReq, ...]


@dataclass(frozen=True)
class PipelineMetrics:
    policy: str
    per_user_decode_tps: float
    mean_chat_tpot_ms: float
    mean_itl_ms: float
    p99_itl_ms: float
    itl_slo_violation_rate: float
    mean_prefill_ttft_ms: float
    total_prefill_tokens_done: int
    total_decode_tokens_done: int
    token_conservation_ok: bool


def generate_mixed_workload(
    num_prefills: int = 12,
    num_chats: int = 24,
    chat_output_tokens: int = 64,
    spec_k: int = 4,
    seed: int = 42,
) -> MixedWorkload:
    """Generate deterministic mixed long-context prefill + interactive chat workload."""
    rng = random.Random(seed)
    prefills: List[LongPrefillReq] = []
    for i in range(num_prefills):
        arrival_step = i * 8 + rng.randint(0, 3)
        prompt_tokens = rng.choice([16384, 20480, 24576])
        prefills.append(LongPrefillReq(i, arrival_step, prompt_tokens))

    # Per-step speculative acceptance distribution (mean ~2.91 tokens/step for K=4)
    choices = [1, 2, 3, 4, 5]
    weights = [0.12, 0.25, 0.33, 0.20, 0.10]
    chats: List[ChatDecodeReq] = []
    for j in range(num_chats):
        arrival_step = (j // 3) * 10
        acc_seq = tuple(rng.choices(choices, weights=weights, k=chat_output_tokens + 4))
        chats.append(ChatDecodeReq(j, arrival_step, chat_output_tokens, acc_seq))

    return MixedWorkload(tuple(prefills), tuple(chats))


class SpecPrefillPipelineSim:
    """Discrete-step mixed prefill+decode GPU pipeline simulator."""

    def __init__(
        self,
        itl_slo_ms: float = 35.0,
        base_decode_ms: float = 11.0,
        decode_tok_ms: float = 0.12,
        prefill_tok_ms: float = 0.015,
        spec_k: int = 4,
        draft_ms: float = 6.5,
        overlap_sync_ms: float = 0.6,
    ) -> None:
        self.itl_slo_ms = itl_slo_ms
        self.base_decode_ms = base_decode_ms
        self.decode_tok_ms = decode_tok_ms
        self.prefill_tok_ms = prefill_tok_ms
        self.spec_k = spec_k
        self.draft_ms = draft_ms
        self.overlap_sync_ms = overlap_sync_ms

    def run_workload(self, workload: MixedWorkload, policy: str) -> PipelineMetrics:
        rem_prefill = {p.req_id: p.prompt_tokens for p in workload.prefills}
        prefill_arr_ms: Dict[int, float] = {}
        prefill_done_ms: Dict[int, float] = {}

        rem_chat = {c.req_id: c.output_tokens for c in workload.chats}
        chat_arr_ms: Dict[int, float] = {}
        chat_done_ms: Dict[int, float] = {}
        chat_step_idx = {c.req_id: 0 for c in workload.chats}
        chat_by_id = {c.req_id: c for c in workload.chats}

        now_ms = 0.0
        step = 0
        itls: List[float] = []
        slo_violations = 0
        total_prefill_done = 0
        total_decode_done = 0

        expected_prefill = sum(p.prompt_tokens for p in workload.prefills)
        expected_decode = sum(c.output_tokens for c in workload.chats)

        max_steps = 50_000
        while (any(v > 0 for v in rem_prefill.values()) or any(v > 0 for v in rem_chat.values())) and step < max_steps:
            active_prefills = [p for p in workload.prefills if p.arrival_step <= step and rem_prefill[p.req_id] > 0]
            for p in active_prefills:
                if p.req_id not in prefill_arr_ms:
                    prefill_arr_ms[p.req_id] = now_ms

            active_chats = [c for c in workload.chats if c.arrival_step <= step and rem_chat[c.req_id] > 0]
            for c in active_chats:
                if c.req_id not in chat_arr_ms:
                    chat_arr_ms[c.req_id] = now_ms

            if not active_prefills and not active_chats:
                step += 1
                continue

            if policy == "PrefillFirst-NonChunked-FCFS":
                if active_prefills:
                    p = active_prefills[0]
                    toks = rem_prefill[p.req_id]
                    dt = self.base_decode_ms + toks * self.prefill_tok_ms
                    now_ms += dt
                    rem_prefill[p.req_id] = 0
                    total_prefill_done += toks
                    prefill_done_ms[p.req_id] = now_ms
                    for _ in active_chats:
                        itls.append(dt)
                        if dt > self.itl_slo_ms:
                            slo_violations += 1
                    step += 1
                    continue
                dt = self.base_decode_ms + len(active_chats) * self.decode_tok_ms
                now_ms += dt
                for c in active_chats:
                    rem_chat[c.req_id] -= 1
                    total_decode_done += 1
                    if rem_chat[c.req_id] == 0:
                        chat_done_ms[c.req_id] = now_ms
                    itls.append(dt)
                    if dt > self.itl_slo_ms:
                        slo_violations += 1
                step += 1
                continue

            use_spec = policy in (
                "StallFree-SpecChunk-Overlap",
                "Adaptive-TokenBudget-Piggyback",
                "NaiveSpec-SerializedLargeChunk",
            )
            use_overlap = policy in (
                "StallFree-SpecChunk-Overlap",
                "Adaptive-TokenBudget-Piggyback",
            )

            verify_tokens = len(active_chats) * (self.spec_k + 1 if use_spec else 1)
            verify_ms = verify_tokens * self.decode_tok_ms

            if policy in ("FixedLargeChunk-NoSpec", "NaiveSpec-SerializedLargeChunk"):
                chunk_budget = 4096
            elif policy == "StallFree-SpecChunk-Overlap":
                chunk_budget = 900
            elif policy == "Adaptive-TokenBudget-Piggyback":
                slack_ms = self.itl_slo_ms - self.base_decode_ms - verify_ms - self.overlap_sync_ms - 0.5
                chunk_budget = max(128, int(slack_ms / self.prefill_tok_ms))
            else:
                raise ValueError(f"Unknown policy: {policy}")

            prefill_toks_this_step = 0
            if active_prefills:
                p = active_prefills[0]
                take = min(rem_prefill[p.req_id], chunk_budget)
                rem_prefill[p.req_id] -= take
                prefill_toks_this_step = take
                total_prefill_done += take

            target_ms = self.base_decode_ms + verify_ms + prefill_toks_this_step * self.prefill_tok_ms
            if use_spec and active_chats:
                if use_overlap:
                    dt = max(target_ms, self.draft_ms) + self.overlap_sync_ms
                else:
                    dt = target_ms + self.draft_ms
            else:
                dt = target_ms

            now_ms += dt
            if active_prefills and rem_prefill[active_prefills[0].req_id] == 0:
                prefill_done_ms[active_prefills[0].req_id] = now_ms

            for c in active_chats:
                if use_spec:
                    idx = chat_step_idx[c.req_id]
                    acc = chat_by_id[c.req_id].acceptance_seq[idx % len(c.acceptance_seq)]
                    chat_step_idx[c.req_id] += 1
                    produced = min(rem_chat[c.req_id], acc)
                else:
                    produced = 1
                rem_chat[c.req_id] -= produced
                total_decode_done += produced
                if rem_chat[c.req_id] == 0:
                    chat_done_ms[c.req_id] = now_ms
                itls.append(dt)
                if dt > self.itl_slo_ms:
                    slo_violations += 1

            step += 1

        itls_sorted = sorted(itls)
        p99_idx = min(len(itls_sorted) - 1, int(0.99 * len(itls_sorted)))
        ttfts = [prefill_done_ms[p.req_id] - prefill_arr_ms[p.req_id] for p in workload.prefills]
        chat_durations_ms = [chat_done_ms[c.req_id] - chat_arr_ms[c.req_id] for c in workload.chats]
        per_user_tps = [
            c.output_tokens / max((chat_done_ms[c.req_id] - chat_arr_ms[c.req_id]) / 1000.0, 1e-9)
            for c in workload.chats
        ]
        mean_tpot = sum(chat_durations_ms) / max(expected_decode, 1)

        return PipelineMetrics(
            policy=policy,
            per_user_decode_tps=sum(per_user_tps) / max(len(per_user_tps), 1),
            mean_chat_tpot_ms=mean_tpot,
            mean_itl_ms=sum(itls) / max(len(itls), 1),
            p99_itl_ms=itls_sorted[p99_idx],
            itl_slo_violation_rate=slo_violations / max(len(itls), 1),
            mean_prefill_ttft_ms=sum(ttfts) / max(len(ttfts), 1),
            total_prefill_tokens_done=total_prefill_done,
            total_decode_tokens_done=total_decode_done,
            token_conservation_ok=(
                total_prefill_done == expected_prefill and total_decode_done == expected_decode
            ),
        )
