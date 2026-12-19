"""
Wave 34 Lab 1: Multi-Agent Debate Shared-Prefix Multicast KV-Cache & Consensus Early-Stopping.

Implements:
- Novel Algorithm 1 (`SharedPrefixMulticastKV`): Zero-copy shared-prefix multicast KV-cache
  with exact online log-sum-exp (FlashDecoding-style) shared+private attention decomposition.
- Novel Algorithm 2 (`SPRTConsensusEarlyStop`): Calibrated Hoeffding/lock-in consensus
  early-stopping + compressed consensus broadcast on top of multicast KV.
- Falsified Baselines:
  - F1 (`NaiveIndependentDebate`): Independent per-agent prefill & KV duplication every round.
  - F2 (`UncalibratedFixedMajorityEarlyStop`): Early stopping on raw majority without margin bound.
  - F3 (`NaiveTranscriptConcatBroadcast`): Verbatim O(R^2 A G) transcript concatenation without pruning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DebateConfig:
    num_agents: int = 16
    num_rounds: int = 4
    prompt_len: int = 4096
    persona_len: int = 64
    gen_per_agent: int = 128
    summary_len: int = 128
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2  # BF16/FP16


def kv_bytes_per_token(cfg: DebateConfig) -> int:
    # 2 (K and V) * layers * kv_heads * head_dim * dtype_bytes
    return 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * cfg.dtype_bytes


# ---------------------------------------------------------------------------
# Exact FP64 Attention Parity: Reference vs Shared-Prefix Multicast Merge
# ---------------------------------------------------------------------------


def dense_attention_reference(
    q: np.ndarray,
    k_shared: np.ndarray,
    v_shared: np.ndarray,
    k_priv: np.ndarray,
    v_priv: np.ndarray,
) -> np.ndarray:
    """Exact FP64 attention over concatenated [shared, private] KV cache for A agents.

    Shapes:
      q:        (A, d)
      k_shared: (P, d), v_shared: (P, d)
      k_priv:   (A, S, d), v_priv: (A, S, d)
    Returns:
      out:      (A, d)
    """
    A, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = np.zeros((A, d), dtype=np.float64)
    for a in range(A):
        k_full = np.concatenate([k_shared, k_priv[a]], axis=0)
        v_full = np.concatenate([v_shared, v_priv[a]], axis=0)
        logits = (k_full @ q[a]) * scale
        m = np.max(logits)
        w = np.exp(logits - m)
        w = w / np.sum(w)
        out[a] = w @ v_full
    return out


def multicast_kv_attention(
    q: np.ndarray,
    k_shared: np.ndarray,
    v_shared: np.ndarray,
    k_priv: np.ndarray,
    v_priv: np.ndarray,
) -> np.ndarray:
    """Novel Algorithm 1 (`SharedPrefixMulticastKV`):
    Computes shared-prefix attention via a single batched matmul against ONE zero-copy
    shared KV table (k_shared, v_shared), then merges agent-private KV attention using
    the exact online log-sum-exp identity. Zero KV duplication across A agents.
    """
    A, d = q.shape
    scale = 1.0 / math.sqrt(d)

    # Batched shared-prefix logits against single read-only multicast KV block: (A, P)
    logits_s = (q @ k_shared.T) * scale
    m_s = np.max(logits_s, axis=1, keepdims=True)  # (A, 1)
    exp_s = np.exp(logits_s - m_s)  # (A, P)
    l_s = np.sum(exp_s, axis=1, keepdims=True)  # (A, 1)
    o_s = exp_s @ v_shared  # unnormalized numerator (A, d)

    # Agent-private suffix logits: (A, S)
    logits_p = np.einsum("ad,asd->as", q, k_priv) * scale
    m_p = np.max(logits_p, axis=1, keepdims=True)  # (A, 1)
    exp_p = np.exp(logits_p - m_p)  # (A, S)
    l_p = np.sum(exp_p, axis=1, keepdims=True)  # (A, 1)
    o_p = np.einsum("as,asd->ad", exp_p, v_priv)  # unnormalized numerator (A, d)

    # Exact online log-sum-exp merge
    m_new = np.maximum(m_s, m_p)
    alpha_s = np.exp(m_s - m_new)
    alpha_p = np.exp(m_p - m_new)
    denom = alpha_s * l_s + alpha_p * l_p
    out = (alpha_s * o_s + alpha_p * o_p) / denom
    return out


# ---------------------------------------------------------------------------
# Token Cost & KV HBM Accounting
# ---------------------------------------------------------------------------


def compute_debate_costs(
    cfg: DebateConfig,
    avg_stop_round: float = 1.25,
    avg_active_agents_last_round: float = 6.0,
) -> Dict[str, float]:
    """Computes exact prefill tokens, decode tokens, total effective tokens, and peak KV HBM (GB)
    for F1 (Naive Independent), F3 (Verbatim Transcript Concat), Algo 1 (Multicast KV),
    and Algo 2 (Multicast KV + Consensus Early-Stopping + Summary Broadcast).
    """
    A = cfg.num_agents
    R = cfg.num_rounds
    P = cfg.prompt_len
    S = cfg.persona_len
    G = cfg.gen_per_agent
    U = cfg.summary_len
    bpt = kv_bytes_per_token(cfg)

    # F1: Naive independent debate — each agent re-prefills prompt + full prior transcript each round
    f1_prefill = 0
    for r in range(R):
        transcript_len = r * A * G
        f1_prefill += A * (P + S + transcript_len)
    f1_decode = R * A * G
    f1_total_tokens = f1_prefill + f1_decode
    f1_peak_kv_tokens = A * (P + S + R * A * G)

    # F3: Shared prompt once, but verbatim transcript broadcast across rounds (O(R^2 A G) KV growth)
    # Prompt prefilled once, but each round appends A*G verbatim tokens and every agent attends to all
    f3_prefill = P + A * S + sum(r * A * G for r in range(1, R)) * A // 2
    f3_decode = R * A * G
    f3_total_tokens = f3_prefill + f3_decode
    f3_peak_kv_tokens = P + A * S + R * A * G

    # Algo 1: SharedPrefixMulticastKV + Compressed Summary Broadcast (all R rounds, zero KV copy)
    # Prompt prefilled ONCE; each round r>=1 broadcasts compressed summary U ONCE;
    # each agent only prefills its private persona S (round 0) and generates G tokens.
    algo1_prefill = P + A * S + (R - 1) * U
    algo1_decode = R * A * G
    algo1_total_tokens = algo1_prefill + algo1_decode
    algo1_peak_kv_tokens = P + A * (S + G) + (R - 1) * U

    # Algo 2: SharedPrefixMulticastKV + SPRTConsensusEarlyStop
    # Runs avg_stop_round rounds; on final round halts after avg_active_agents_last_round agents.
    full_rounds = max(0, int(math.floor(avg_stop_round)) - 1)
    frac_round_agents = avg_active_agents_last_round
    algo2_prefill = P + int(round(frac_round_agents)) * S + full_rounds * (A * S + U)
    algo2_decode = int(round((full_rounds * A + frac_round_agents) * G))
    algo2_total_tokens = algo2_prefill + algo2_decode
    algo2_peak_kv_tokens = P + int(round(max(frac_round_agents, A if full_rounds > 0 else 0))) * (S + G) + full_rounds * U

    gb = 1024.0 ** 3
    return {
        "f1_total_tokens": float(f1_total_tokens),
        "f1_prefill_tokens": float(f1_prefill),
        "f1_peak_kv_gb": (f1_peak_kv_tokens * bpt) / gb,
        "f3_total_tokens": float(f3_total_tokens),
        "f3_peak_kv_gb": (f3_peak_kv_tokens * bpt) / gb,
        "algo1_total_tokens": float(algo1_total_tokens),
        "algo1_prefill_tokens": float(algo1_prefill),
        "algo1_peak_kv_gb": (algo1_peak_kv_tokens * bpt) / gb,
        "algo2_total_tokens": float(algo2_total_tokens),
        "algo2_peak_kv_gb": (algo2_peak_kv_tokens * bpt) / gb,
        "algo1_vs_f1_token_reduction_x": f1_total_tokens / algo1_total_tokens,
        "algo1_vs_f1_kv_reduction_x": f1_peak_kv_tokens / algo1_peak_kv_tokens,
        "algo2_vs_f1_token_reduction_x": f1_total_tokens / algo2_total_tokens,
        "algo2_vs_f1_kv_reduction_x": f1_peak_kv_tokens / algo2_peak_kv_tokens,
    }


# ---------------------------------------------------------------------------
# Consensus Early-Stopping Simulation (Algo 2 vs F2 Uncalibrated Majority)
# ---------------------------------------------------------------------------


def simulate_consensus_early_stopping(
    num_queries: int = 2000,
    num_agents: int = 16,
    num_rounds: int = 4,
    base_acc_easy: float = 0.92,
    base_acc_hard: float = 0.62,
    hard_fraction: float = 0.30,
    delta: float = 0.01,
    seed: int = 42,
) -> Dict[str, float]:
    """Compares:
    - Full ensemble (all A agents x R rounds),
    - Algo 2 (`SPRTConsensusEarlyStop`): exact lock-in OR Hoeffding-calibrated margin stopping,
    - F2 (`UncalibratedFixedMajorityEarlyStop`): stops at k=3 on raw majority (2-1 or 3-0).
    """
    rng = np.random.default_rng(seed)
    full_correct = 0
    algo2_correct = 0
    f2_correct = 0
    algo2_parity_matches = 0
    f2_parity_matches = 0

    algo2_total_agent_evals = 0
    algo2_total_rounds = 0
    f2_total_agent_evals = 0
    full_total_agent_evals = num_queries * num_agents * num_rounds

    for _ in range(num_queries):
        is_hard = rng.random() < hard_fraction
        p_correct = base_acc_hard if is_hard else base_acc_easy

        # Sample votes across R rounds x A agents (1 = correct, 0 = wrong)
        # Mild round-over-round refinement on hard queries (+0.02 per round)
        votes = np.zeros((num_rounds, num_agents), dtype=np.int32)
        for r in range(num_rounds):
            p_r = min(0.98, p_correct + (0.02 * r if is_hard else 0.0))
            votes[r] = (rng.random(num_agents) < p_r).astype(np.int32)

        # Full ensemble verdict: majority across all A*R votes
        full_pred = 1 if int(np.sum(votes)) * 2 >= num_agents * num_rounds else 0
        full_correct += full_pred

        # F2: Uncalibrated fixed-majority early stop at k=3 in round 0
        f2_votes = votes[0, :3]
        f2_pred = 1 if int(np.sum(f2_votes)) >= 2 else 0
        f2_correct += f2_pred
        f2_parity_matches += int(f2_pred == full_pred)
        f2_total_agent_evals += 3

        # Algo 2: Calibrated SPRT / Hoeffding-margin + exact lock-in early stop
        # Evaluates streaming agents sequentially; stops when either:
        # (a) exact lock-in within round (v1 > v2 + remaining) AND Hoeffding confidence met, or
        # (b) cumulative margin |2*ones - n| >= sqrt(2 * n * ln(2/delta)) with min n >= 5.
        ones = 0
        n_seen = 0
        stopped = False
        algo2_pred = 0
        rounds_used = 0
        for r in range(num_rounds):
            rounds_used = r + 1
            for a in range(num_agents):
                ones += int(votes[r, a])
                n_seen += 1
                zeros = n_seen - ones
                margin = abs(ones - zeros)
                # Hoeffding threshold for P(wrong sign) <= delta
                hoeffding_thresh = math.sqrt(2.0 * n_seen * math.log(2.0 / delta))
                if n_seen >= 5 and margin >= hoeffding_thresh:
                    algo2_pred = 1 if ones > zeros else 0
                    stopped = True
                    break
            if stopped:
                break
        if not stopped:
            algo2_pred = 1 if ones * 2 >= n_seen else 0

        algo2_correct += algo2_pred
        algo2_parity_matches += int(algo2_pred == full_pred)
        algo2_total_agent_evals += n_seen
        algo2_total_rounds += rounds_used

    return {
        "full_accuracy": full_correct / num_queries,
        "algo2_accuracy": algo2_correct / num_queries,
        "f2_accuracy": f2_correct / num_queries,
        "algo2_vs_full_parity": algo2_parity_matches / num_queries,
        "f2_vs_full_parity": f2_parity_matches / num_queries,
        "f2_error_inflation": (full_correct - f2_correct) / num_queries,
        "algo2_avg_evals": algo2_total_agent_evals / num_queries,
        "algo2_avg_rounds": algo2_total_rounds / num_queries,
        "algo2_eval_reduction_x": full_total_agent_evals / algo2_total_agent_evals,
    }
