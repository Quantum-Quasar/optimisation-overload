"""Hardware roofline, SpecDec, optimizer, grammar, and checkpoint ETTR models.

All parameters are grounded in verified repository `claim.json` contracts:
- `rlvr-rollout-scheduling`: StreamRL tau<=2, EAGLE-3 tail speedup, B200/H100 RLVR
- `speculative-tree-medusa-eagle`: Batch-adaptive EAGLE-3 crossover B*(N) & TVD=0
- `ttc-budget-forcing-lab`: Difficulty tiers (Easy/Med/Hard) & H100 32B ridge B*=177.22
- `async-checkpoint-recovery`: Exact Renewal-Reward ETTR & Lambert-W tau*
- `muon-vs-adamw-opt`: Muon-PE3 2.10x wall / 1.78x FLOP / 1.06 B/2D-param Int8 state
- `second-order-kfac-shampoo`: AdaFreq-SOAP drift-triggered refresh & block-1024 state
- `fsm-cfg-constrained-overhead` & `fused-topp-xgrammar`: Async XGrammar 0.0% overhead
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ClusterSpec:
    name: str
    num_gpus: int
    fp8_tflops_per_gpu: float
    bf16_tflops_per_gpu: float
    hbm_bw_tb_s: float
    hbm_cap_gb: float
    nvlink_bw_gb_s: float
    rdma_bw_gb_s: float
    gpu_hourly_usd: float
    per_gpu_mtbf_hours: float = 50_000.0


H100_64 = ClusterSpec(
    name="64x H100-SXM5",
    num_gpus=64,
    fp8_tflops_per_gpu=1979.0,
    bf16_tflops_per_gpu=989.0,
    hbm_bw_tb_s=3.35,
    hbm_cap_gb=80.0,
    nvlink_bw_gb_s=900.0,
    rdma_bw_gb_s=50.0,  # 400 Gb/s InfiniBand per GPU
    gpu_hourly_usd=3.00,
)

B200_64 = ClusterSpec(
    name="64x B200-SXM",
    num_gpus=64,
    fp8_tflops_per_gpu=4500.0,
    bf16_tflops_per_gpu=2250.0,
    hbm_bw_tb_s=8.00,
    hbm_cap_gb=192.0,
    nvlink_bw_gb_s=1800.0,
    rdma_bw_gb_s=100.0,  # 800 Gb/s InfiniBand per GPU
    gpu_hourly_usd=5.50,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    n_layers: int
    d_model: int
    n_kv_heads: int
    head_dim: int
    tp_h100: int
    tp_b200: int

    @property
    def kv_bytes_per_token_fp8(self) -> float:
        # 2 (K, V) * n_layers * n_kv_heads * head_dim * 1 byte (FP8 KV)
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * 1.0

    def tp_size(self, cluster: ClusterSpec) -> int:
        return self.tp_b200 if "B200" in cluster.name else self.tp_h100


MODEL_70B = ModelSpec(
    name="Llama-3-70B",
    params_b=70.6,
    n_layers=80,
    d_model=8192,
    n_kv_heads=8,
    head_dim=128,
    tp_h100=4,
    tp_b200=2,
)

MODEL_32B = ModelSpec(
    name="Qwen-2.5-32B",
    params_b=32.5,
    n_layers=64,
    d_model=5120,
    n_kv_heads=8,
    head_dim=128,
    tp_h100=2,
    tp_b200=1,
)


@dataclass(frozen=True)
class OptimizerProfile:
    name: str
    convergence_speedup: float  # Step-to-target reduction vs AdamW (from repo ledgers)
    step_compute_overhead: float  # Fractional compute overhead at large batch B>=128
    state_bytes_per_param: float  # Optimizer state bytes per parameter
    kl_stability_factor: float  # Relative KL control (<=1.0 is tighter)


OPT_ADAMW = OptimizerProfile(
    name="AdamW-FP32",
    convergence_speedup=1.00,
    step_compute_overhead=0.00,
    state_bytes_per_param=8.00,  # FP32 m + v
    kl_stability_factor=1.00,
)

OPT_MUON_PE3 = OptimizerProfile(
    name="Muon-PE3-Int8",
    convergence_speedup=1.78,  # Grounded in muon-vs-adamw-opt: 1.78x FLOP / 2.10x wall
    step_compute_overhead=0.017,  # <1.7% overhead at large batch B>=128
    state_bytes_per_param=1.06,  # 7.53x less optimizer state (Int8 Block-64 Mom)
    kl_stability_factor=0.92,  # Moonlight RMS=0.2000 locks update norm
)

OPT_ADAFREQ_SOAP = OptimizerProfile(
    name="AdaFreq-SOAP-B1024",
    convergence_speedup=1.58,  # Grounded in second-order-kfac-shampoo & muon ledger
    step_compute_overhead=0.032,  # Drift-triggered eigh cuts refresh 5x-80x
    state_bytes_per_param=3.60,  # Block-1024 Kronecker state
    kl_stability_factor=0.94,
)


def eagle3_batch_adaptive_speedup(
    batch_size: float,
    cluster: ClusterSpec,
    alpha: float = 0.78,
    exact: bool = True,
    enabled: bool = True,
    grammar_pruned: bool = False,
) -> Tuple[float, float]:
    """Return (decode_speedup, token_tvd) for EAGLE-3 speculative rollout decoding.

    Grounded in `speculative-tree-medusa-eagle` claim.json:
    - H100 FP8 TP=4 optimal speedups (mid-alpha):
      B=1(N=64)->4.99x, B=4(N=64)->4.86x, B=16(N=16)->3.63x,
      B=32(N=8)->2.95x, B=64(N=4)->2.26x, B=128(N=4)->1.78x.
    - Exact rejection sampling guarantees TVD = 0.0.
    - Lossy/unverified speculative drafting skips rejection sampling, gaining ~10%
      raw token speed at the cost of TVD = (1 - alpha) * 0.55 > 0, which biases RL
      log-probs and corrupts importance ratios.
    """
    if not enabled:
        return 1.0, 0.0

    # Batch-adaptive tree budget N(B) below B*(N) from speculative-tree-medusa-eagle
    # Interpolate speedup smoothly across batch size B on log2 scale
    b = max(1.0, float(batch_size))
    # Anchor points calibrated directly to speculative-tree-medusa-eagle claim.json
    anchors = [
        (1.0, 4.99),
        (4.0, 4.86),
        (16.0, 3.63),
        (32.0, 2.95),
        (64.0, 2.26),
        (128.0, 1.78),
        (256.0, 1.32),
    ]
    if b <= anchors[0][0]:
        base_s = anchors[0][1]
    elif b >= anchors[-1][0]:
        base_s = anchors[-1][1]
    else:
        base_s = anchors[-1][1]
        for (b0, s0), (b1, s1) in zip(anchors[:-1], anchors[1:]):
            if b0 <= b <= b1:
                t = (math.log2(b) - math.log2(b0)) / (math.log2(b1) - math.log2(b0))
                base_s = s0 + t * (s1 - s0)
                break

    # Scale gently with acceptance rate alpha (anchored at alpha=0.78)
    alpha_scale = max(0.55, min(1.18, (alpha / 0.78) ** 0.85))
    # B200 has slightly lower B*(N) crossover (~5-7% tighter compute/BW ratio)
    hw_scale = 0.96 if "B200" in cluster.name else 1.00
    speedup = 1.0 + (base_s - 1.0) * alpha_scale * hw_scale

    # Grammar-pruned speculative verification + fast-forward on structured math/code
    # (fsm-cfg-constrained-overhead: 99.53% 1-pass verify, extra ~12% on structured tokens)
    if grammar_pruned:
        speedup *= 1.12

    if exact:
        return max(1.0, speedup), 0.0
    else:
        # Lossy/unverified drafting: skips target verification correction
        # Slightly higher raw throughput, but non-zero TVD biases RL policy gradient
        tvd = max(0.04, (1.0 - alpha) * 0.55)
        return max(1.0, speedup * 1.10), tvd


def grammar_verification_overhead_frac(
    mode: str = "async_xgrammar",
    batch_size: float = 16.0,
) -> float:
    """Fractional decode latency overhead of grammar-constrained verification.

    Grounded in `fsm-cfg-constrained-overhead` claim.json:
    - async_xgrammar: 0.0% overhead (fully overlapped CPU-GPU)
    - sync_barrier: 8.91% overhead
    - none: 0.0% overhead (but higher malformed format failure rate)
    """
    if mode == "async_xgrammar":
        return 0.0
    if mode == "sync_barrier":
        return 0.0891 * (1.0 + 0.005 * max(0.0, batch_size - 1.0))
    return 0.0


def rollout_replica_decode_tok_s(
    cluster: ClusterSpec,
    model: ModelSpec,
    active_batch: float,
    mean_seq_len: float,
    eagle_enabled: bool = False,
    eagle_exact: bool = True,
    eagle_alpha: float = 0.78,
    grammar_mode: str = "none",
) -> Tuple[float, float, float]:
    """Return (aggregate_tok_s_per_replica, per_seq_tok_s, spec_tvd).

    Models memory-BW-bound weight+KV reads vs FP8 Tensor Core compute roofline
    for a TP-sharded rollout replica.
    """
    tp = model.tp_size(cluster)
    b = max(1.0, float(active_batch))
    seq_len = max(256.0, float(mean_seq_len))

    # Effective HBM BW and FP8 FLOPs for the TP replica
    eff_bw_bytes_s = tp * cluster.hbm_bw_tb_s * 1e12 * 0.78  # 78% achieved HBM BW
    eff_flops_s = tp * cluster.fp8_tflops_per_gpu * 1e12 * 0.52  # 52% decode GEMM MFU

    # Bytes read per decode step: FP8 weights + KV cache for all B sequences
    weight_bytes = model.params_b * 1e9 * 1.0  # FP8 weights
    kv_bytes = b * (0.5 * seq_len) * model.kv_bytes_per_token_fp8
    bytes_per_step = weight_bytes + kv_bytes

    # FLOPs per decode step: 2 * P * B + attention 4 * L_layers * d * seq_len * B
    flops_per_step = 2.0 * model.params_b * 1e9 * b + 4.0 * model.n_layers * model.d_model * (0.5 * seq_len) * b

    # TP AllReduce latency per step (2 * n_layers collectives)
    tp_comm_s = (2.0 * model.n_layers * 1.8e-6) if tp > 1 else 0.0

    t_mem = bytes_per_step / eff_bw_bytes_s
    t_comp = flops_per_step / eff_flops_s
    t_step = max(t_mem, t_comp) + tp_comm_s

    # Apply EAGLE-3 batch-adaptive speedup
    spec_s, tvd = eagle3_batch_adaptive_speedup(
        batch_size=b,
        cluster=cluster,
        alpha=eagle_alpha,
        exact=eagle_exact,
        enabled=eagle_enabled,
        grammar_pruned=(grammar_mode == "async_xgrammar" and eagle_enabled),
    )
    gram_oh = grammar_verification_overhead_frac(grammar_mode, batch_size=b)
    t_step_eff = (t_step / spec_s) * (1.0 + gram_oh)

    agg_tok_s = b / t_step_eff
    per_seq_tok_s = 1.0 / t_step_eff
    return agg_tok_s, per_seq_tok_s, tvd


def trainer_tokens_per_sec(
    cluster: ClusterSpec,
    model: ModelSpec,
    num_trainer_gpus: int,
    mean_seq_len: float,
    optimizer: OptimizerProfile,
) -> float:
    """Sustained training token throughput (tok/s) for GRPO policy+ref update.

    GRPO training performs:
    - 1 forward + 2 backward passes for policy (6 * P FLOPs/tok)
    - 1 reference-model forward pass for KL penalty (2 * P FLOPs/tok)
    - Plus quadratic attention FLOPs 6 * n_layers * d_model * seq_len per token
    Total base FLOPs/tok ~ 8 * P + 6 * n_layers * d_model * seq_len.
    """
    if num_trainer_gpus <= 0:
        return 0.0
    seq_len = max(256.0, float(mean_seq_len))
    # BF16/FP8 hybrid training MFU ~ 44% on H100, 48% on B200
    mfu = 0.48 if "B200" in cluster.name else 0.44
    # Use BF16 TFLOPs with 1.35x FP8-GEMM boost (grounded in mxfp4/fp8 labs)
    eff_flops_per_gpu = cluster.bf16_tflops_per_gpu * 1.35 * 1e12 * mfu
    total_eff_flops = num_trainer_gpus * eff_flops_per_gpu

    flops_per_tok = (
        8.0 * model.params_b * 1e9
        + 6.0 * model.n_layers * model.d_model * seq_len
    )
    raw_tok_s = total_eff_flops / flops_per_tok
    return raw_tok_s / (1.0 + optimizer.step_compute_overhead)


def analytical_equilibrium_rollout_fraction(
    cluster: ClusterSpec,
    model: ModelSpec,
    mean_seq_len: float,
    active_batch_per_replica: float,
    optimizer: OptimizerProfile,
    eagle_enabled: bool = True,
    eagle_exact: bool = True,
    eagle_alpha: float = 0.78,
    grammar_mode: str = "async_xgrammar",
) -> float:
    """Closed-form Rollout GPU fraction r*_RT(L_bar) solving n_R * mu_R = n_T * mu_T.

    Here mu_R is rollout tokens/sec per GPU and mu_T is trainer tokens/sec per GPU.
    Exact balance n_R * mu_R = (N - n_R) * mu_T gives:
        r*_RT = n_R* / N = mu_T / (mu_R + mu_T) = c_R / (c_R + c_T),
    where c_R = 1/mu_R and c_T = 1/mu_T are GPU-seconds per token.
    """
    tp = model.tp_size(cluster)
    agg_tok_s, _, _ = rollout_replica_decode_tok_s(
        cluster=cluster,
        model=model,
        active_batch=active_batch_per_replica,
        mean_seq_len=mean_seq_len,
        eagle_enabled=eagle_enabled,
        eagle_exact=eagle_exact,
        eagle_alpha=eagle_alpha,
        grammar_mode=grammar_mode,
    )
    mu_r = agg_tok_s / tp
    mu_t = trainer_tokens_per_sec(cluster, model, 1, mean_seq_len, optimizer)
    return mu_t / (mu_r + mu_t)


def lambert_w0(z: float, tol: float = 1e-13, max_iter: int = 64) -> float:
    """Principal branch W_0(z) via Halley's method for z >= -1/e."""
    if z < -math.exp(-1.0) - 1e-15:
        raise ValueError(f"z={z} outside principal branch domain [-1/e, inf)")
    if z < -math.exp(-1.0):
        return -1.0
    w = z if abs(z) < 0.5 else math.log(1.0 + z)
    for _ in range(max_iter):
        ew = math.exp(w)
        f = w * ew - z
        if abs(f) < tol:
            break
        fp = ew * (w + 1.0)
        fpp = ew * (w + 2.0)
        denom = fp - f * fpp / (2.0 * fp)
        w -= f / denom
    return w


def exact_renewal_ettr(
    cluster: ClusterSpec,
    model: ModelSpec,
    optimizer: OptimizerProfile,
    ckpt_mode: str = "async_p2p",
    fault_rate_multiplier: float = 1.0,
) -> Dict[str, float]:
    """Exact Renewal-Reward ETTR with nested recovery failures (`async-checkpoint-recovery`).

    ETTR(tau) = (lam * tau) / (exp(lam * R) * (exp(lam * (tau + delta)) - 1))
    tau* = (1 / lam) * (1 + W_0(-exp(-(1 + lam * delta))))

    Grounded in `async-checkpoint-recovery` claim.json:
    - Sync PFS: high stall delta (PFS write) + cold NCCL restart R
    - Elastic Async P2P + Cold PFS + CoW double-buffer: near-zero stall delta
      (overlapped D2H + RDMA P2P) + fast P2P recovery R, plus Muon-PE3's 7.53x
      smaller optimizer state shrinks checkpoint payload proportionally!
    """
    # Cluster failure rate lam (failures per second)
    lam_base = cluster.num_gpus / (cluster.per_gpu_mtbf_hours * 3600.0)
    lam = lam_base * fault_rate_multiplier

    # Checkpoint payload in GB: weights (2B BF16) + optimizer state
    ckpt_gb = model.params_b * (2.0 + optimizer.state_bytes_per_param)

    if ckpt_mode == "sync_pfs":
        # Shared PFS effective write bandwidth (~12 GB/s for 64-GPU slice)
        pfs_bw_gb_s = 12.0
        delta = ckpt_gb / pfs_bw_gb_s  # Blocking checkpoint stall (s)
        r_recover = 180.0 + ckpt_gb / pfs_bw_gb_s  # Cold NCCL init + PFS load
    elif ckpt_mode == "async_p2p":
        # Atomic CoW D2H snapshot stall (~0.6s) + fast RDMA P2P recovery (~8s)
        # Cold PFS tier runs asynchronously in background (0 blocking stall)
        delta = 0.6 + 0.002 * ckpt_gb
        r_recover = 8.0 + ckpt_gb / (cluster.num_gpus * 2.0)  # Parallel P2P RDMA load
    else:
        raise ValueError(f"Unknown ckpt_mode: {ckpt_mode}")

    # Optimal checkpoint interval tau* via exact Lambert-W closed form
    z = -math.exp(-(1.0 + lam * delta))
    tau_star = max(10.0, (1.0 / lam) * (1.0 + lambert_w0(z)))
    ettr = (lam * tau_star) / (math.exp(lam * r_recover) * (math.exp(lam * (tau_star + delta)) - 1.0))

    return {
        "ettr": min(1.0, max(0.0, ettr)),
        "tau_star_s": tau_star,
        "delta_s": delta,
        "recovery_s": r_recover,
        "ckpt_gb": ckpt_gb,
        "cluster_mtbf_h": 1.0 / (lam * 3600.0),
    }
