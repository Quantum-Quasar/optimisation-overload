"""Deterministic simulator for Per-Parameter FSDP2/DTensor Comm-Overlap Prefetch Scheduling.

Compares `FSDP2-PrefetchOpt` (depths k=1..4 + optimal k* selection) against:
- `FSDP1-FlatParam`: coarse layer-level FlatParameter sharding with flat-buffer
  padding/fragmentation and double/triple-buffered AllGather/ReduceScatter.
- `FSDP2-NoOverlap`: per-parameter sharding with synchronous unoverlapped collectives.
- `FSDP2-FullPrefetch`: naive full-model prefetching before forward pass.

Evaluated across Llama-style 7B, 70B, and 405B models on 64–1024 H100 SXM5 (80 GB HBM3) GPUs.
"""

from dataclasses import dataclass, asdict
import math


H100_HBM_GB = 80.0
H100_BF16_TFLOPS = 989.0
H100_MFU = 0.48
GPUS_PER_NODE = 8


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float         # Total parameters in billions
    num_layers: int         # Transformer blocks
    params_per_layer: int   # Per-parameter DTensor shards per layer (Q, K, V, O, Gate, Up, Down = 7)
    hidden_dim: int
    microbatch_tokens: int  # Tokens per GPU per microbatch (with activation checkpointing)

    @property
    def total_params(self) -> float:
        return self.params_b * 1e9

    @property
    def param_bytes_bf16(self) -> float:
        return self.total_params * 2.0

    @property
    def bytes_per_layer_bf16(self) -> float:
        return self.param_bytes_bf16 / self.num_layers

    @property
    def bytes_per_param_bf16(self) -> float:
        return self.bytes_per_layer_bf16 / self.params_per_layer


@dataclass(frozen=True)
class ClusterSpec:
    num_gpus: int
    hbm_capacity_gb: float = H100_HBM_GB
    intra_node_bw_gbps: float = 360.0   # Effective NVLink 4.0 busbw per GPU (GB/s)
    inter_node_bw_gbps: float = 44.0    # Effective 8x400Gb/s NDR IB busbw per GPU (GB/s)
    base_launch_lat_us: float = 45.0    # Base collective startup + stream sync latency (us)
    hop_lat_us: float = 18.0            # Per-doubling tree/ring collective latency (us)

    def effective_busbw_gbps(self) -> float:
        if self.num_gpus <= GPUS_PER_NODE:
            return self.intra_node_bw_gbps
        # Multi-node FSDP AllGather/ReduceScatter is bottlenecked by inter-node IB
        # with mild congestion factor at 1024 GPUs
        nodes = self.num_gpus / GPUS_PER_NODE
        congestion = 1.0 + 0.03 * math.log2(max(1.0, nodes))
        return self.inter_node_bw_gbps / congestion

    def collective_startup_ms(self) -> float:
        hops = math.log2(max(2, self.num_gpus))
        return (self.base_launch_lat_us + self.hop_lat_us * hops) / 1e3


@dataclass(frozen=True)
class ScheduleMetrics:
    strategy: str
    model: str
    num_gpus: int
    prefetch_depth: int
    step_time_ms: float
    compute_time_ms: float
    exposed_comm_ms: float
    comm_hidden_pct: float
    peak_hbm_gb: float
    static_hbm_gb: float
    activation_hbm_gb: float
    transient_param_hbm_gb: float
    oom: bool
    achieved_tflops_per_gpu: float


def standard_models() -> list[ModelSpec]:
    return [
        ModelSpec(
            name="7B",
            params_b=7.0,
            num_layers=32,
            params_per_layer=7,
            hidden_dim=4096,
            microbatch_tokens=8192,
        ),
        ModelSpec(
            name="70B",
            params_b=70.0,
            num_layers=80,
            params_per_layer=7,
            hidden_dim=8192,
            microbatch_tokens=8192,
        ),
        ModelSpec(
            name="405B",
            params_b=405.0,
            num_layers=126,
            params_per_layer=7,
            hidden_dim=16384,
            microbatch_tokens=4096,
        ),
    ]


def _compute_times_ms(model: ModelSpec) -> tuple[float, float, float]:
    """Return (fwd_ms_per_param, bwd_ms_per_param, total_compute_ms)."""
    # Standard 6 * M * tokens FLOPs (2 * M * tokens fwd, 4 * M * tokens bwd)
    total_flops = 6.0 * model.total_params * model.microbatch_tokens
    effective_flops_per_s = H100_BF16_TFLOPS * 1e12 * H100_MFU
    total_compute_ms = (total_flops / effective_flops_per_s) * 1e3
    n_params = model.num_layers * model.params_per_layer
    fwd_per_param = (total_compute_ms / 3.0) / n_params
    bwd_per_param = (2.0 * total_compute_ms / 3.0) / n_params
    return fwd_per_param, bwd_per_param, total_compute_ms


def _static_and_activation_gb(model: ModelSpec, cluster: ClusterSpec) -> tuple[float, float]:
    """Static sharded state (16 B/param / N) + selective-checkpointed activations."""
    # 2B BF16 param + 2B BF16 grad + 4B FP32 master + 8B Adam (m, v) = 16 B/param sharded
    # For 405B on 64 GPUs, 405*16/64 = 101.25 GB > 80 GB unless using BF16-optimizer/8-bit;
    # we keep exact 16 B/param FP32-Adam so OOM regimes are truthfully captured.
    static_gb = (model.total_params * 16.0 / cluster.num_gpus) / 1e9
    # Activation checkpointing stores 1 layer boundary tensor per layer + 1 active layer workspace
    boundary_bytes = model.num_layers * model.microbatch_tokens * model.hidden_dim * 2.0
    active_layer_bytes = 12.0 * model.microbatch_tokens * model.hidden_dim * 2.0
    act_gb = (boundary_bytes + active_layer_bytes) / 1e9
    return static_gb, act_gb


def _collective_time_ms(payload_bytes: float, cluster: ClusterSpec) -> tuple[float, float]:
    """Return (startup_ms, bw_transfer_ms) for AllGather or ReduceScatter."""
    n = cluster.num_gpus
    ring_factor = (n - 1.0) / n
    effective_bytes = payload_bytes * ring_factor
    bw_ms = (effective_bytes / (cluster.effective_busbw_gbps() * 1e9)) * 1e3
    startup_ms = cluster.collective_startup_ms()
    return startup_ms, bw_ms


def simulate_fsdp2_depth(model: ModelSpec, cluster: ClusterSpec, k: int) -> ScheduleMetrics:
    """Simulate per-parameter FSDP2/DTensor at prefetch depth k (k=0 is No-Overlap)."""
    fwd_p, bwd_p, total_comp_ms = _compute_times_ms(model)
    static_gb, act_gb = _static_and_activation_gb(model, cluster)
    s_p = model.bytes_per_param_bf16
    n_total = model.num_layers * model.params_per_layer

    startup_ms, bw_ms = _collective_time_ms(s_p, cluster)
    single_ag_ms = startup_ms + bw_ms
    single_rs_ms = startup_ms + bw_ms

    # Total unoverlapped collective time across fwd (AG) + bwd (AG + RS)
    total_comm_ms = n_total * (2.0 * single_ag_ms + single_rs_ms)

    if k == 0:
        exposed_comm_ms = total_comm_ms
        # 1 active unsharded param + 1 active grad buffer during backward
        transient_gb = (2.0 * s_p) / 1e9
        strategy = "FSDP2-NoOverlap"
    else:
        # Pipelined per-parameter overlap with depth k:
        # - Cold start on first param AG (fwd) and first param AG (bwd) + drain on last RS
        # - Steady state: prefetch depth k pipelines startup latency across k compute windows;
        #   effective per-param exposed stall is max(0, bw_ms + startup_ms/k - comp_ms)
        #   plus cold-start/drain boundary of 2 * single_ag_ms + single_rs_ms.
        fwd_stall_per_p = max(0.0, (bw_ms + startup_ms / k) - fwd_p)
        # In backward, both AG (next param) and RS (prev param) share the comm stream
        bwd_comm_per_p = 2.0 * bw_ms + (2.0 * startup_ms) / k
        bwd_stall_per_p = max(0.0, bwd_comm_per_p - bwd_p)

        boundary_ms = single_ag_ms + single_ag_ms + single_rs_ms
        exposed_comm_ms = boundary_ms + (n_total - 1) * (fwd_stall_per_p + bwd_stall_per_p)
        exposed_comm_ms = min(total_comm_ms, exposed_comm_ms)

        # Transient HBM: (k + 1) unsharded BF16 params (k prefetched + 1 active) + 1 in-flight RS grad
        transient_gb = ((k + 2) * s_p) / 1e9
        strategy = f"FSDP2-Prefetch(k={k})"

    peak_hbm_gb = static_gb + act_gb + transient_gb
    step_time_ms = total_comp_ms + exposed_comm_ms
    comm_hidden_pct = 100.0 * max(0.0, 1.0 - exposed_comm_ms / max(1e-9, total_comm_ms))
    total_flops = 6.0 * model.total_params * model.microbatch_tokens
    achieved_tflops = (total_flops / (step_time_ms * 1e-3)) / 1e12

    return ScheduleMetrics(
        strategy=strategy,
        model=model.name,
        num_gpus=cluster.num_gpus,
        prefetch_depth=k,
        step_time_ms=round(step_time_ms, 3),
        compute_time_ms=round(total_comp_ms, 3),
        exposed_comm_ms=round(exposed_comm_ms, 3),
        comm_hidden_pct=round(comm_hidden_pct, 2),
        peak_hbm_gb=round(peak_hbm_gb, 3),
        static_hbm_gb=round(static_gb, 3),
        activation_hbm_gb=round(act_gb, 3),
        transient_param_hbm_gb=round(transient_gb, 3),
        oom=peak_hbm_gb > cluster.hbm_capacity_gb,
        achieved_tflops_per_gpu=round(achieved_tflops, 2),
    )


def simulate_fsdp1_flatparam(model: ModelSpec, cluster: ClusterSpec) -> ScheduleMetrics:
    """Simulate coarse layer-level FSDP1 FlatParameter with 1-layer lookahead prefetch."""
    fwd_p, bwd_p, total_comp_ms = _compute_times_ms(model)
    static_gb, act_gb = _static_and_activation_gb(model, cluster)
    s_layer = model.bytes_per_layer_bf16
    fwd_layer = fwd_p * model.params_per_layer
    bwd_layer = bwd_p * model.params_per_layer

    startup_ms, bw_ms = _collective_time_ms(s_layer, cluster)
    # FlatParameter incurs ~6% memory-copy/padding overhead on flat-buffer assembly
    flat_copy_ms = 0.06 * bw_ms
    layer_ag_ms = startup_ms + bw_ms + flat_copy_ms
    layer_rs_ms = startup_ms + bw_ms + flat_copy_ms
    total_comm_ms = model.num_layers * (2.0 * layer_ag_ms + layer_rs_ms)

    # FSDP1 overlaps 1 whole layer at a time, suffering full-layer cold-start & drain bubbles
    fwd_stall = max(0.0, layer_ag_ms - fwd_layer)
    bwd_stall = max(0.0, (layer_ag_ms + layer_rs_ms) - bwd_layer)
    boundary_ms = 2.0 * layer_ag_ms + layer_rs_ms
    exposed_comm_ms = min(total_comm_ms, boundary_ms + (model.num_layers - 1) * (fwd_stall + bwd_stall))

    # FlatParameter HBM: 2x layer flat-param (active + prefetched) + 1x flat grad + 8% allocator fragmentation
    transient_gb = (3.0 * s_layer * 1.08) / 1e9
    peak_hbm_gb = static_gb + act_gb + transient_gb
    step_time_ms = total_comp_ms + exposed_comm_ms
    comm_hidden_pct = 100.0 * max(0.0, 1.0 - exposed_comm_ms / max(1e-9, total_comm_ms))
    total_flops = 6.0 * model.total_params * model.microbatch_tokens
    achieved_tflops = (total_flops / (step_time_ms * 1e-3)) / 1e12

    return ScheduleMetrics(
        strategy="FSDP1-FlatParam",
        model=model.name,
        num_gpus=cluster.num_gpus,
        prefetch_depth=1,
        step_time_ms=round(step_time_ms, 3),
        compute_time_ms=round(total_comp_ms, 3),
        exposed_comm_ms=round(exposed_comm_ms, 3),
        comm_hidden_pct=round(comm_hidden_pct, 2),
        peak_hbm_gb=round(peak_hbm_gb, 3),
        static_hbm_gb=round(static_gb, 3),
        activation_hbm_gb=round(act_gb, 3),
        transient_param_hbm_gb=round(transient_gb, 3),
        oom=peak_hbm_gb > cluster.hbm_capacity_gb,
        achieved_tflops_per_gpu=round(achieved_tflops, 2),
    )


def simulate_naive_full_prefetch(model: ModelSpec, cluster: ClusterSpec) -> ScheduleMetrics:
    """Simulate naive full-model prefetching (all layers unsharded in HBM upfront)."""
    _, _, total_comp_ms = _compute_times_ms(model)
    static_gb, act_gb = _static_and_activation_gb(model, cluster)
    s_all = model.param_bytes_bf16
    startup_ms, bw_ms = _collective_time_ms(s_all, cluster)
    # Full upfront AllGather + final ReduceScatter (no layer overlap on initial AG)
    exposed_comm_ms = (startup_ms + bw_ms) + 0.15 * (startup_ms + bw_ms)
    total_comm_ms = 2.0 * (startup_ms + bw_ms)
    # Holds entire unsharded BF16 weights + full BF16 grad buffer
    transient_gb = (2.0 * s_all) / 1e9
    peak_hbm_gb = static_gb + act_gb + transient_gb
    step_time_ms = total_comp_ms + exposed_comm_ms
    comm_hidden_pct = 100.0 * max(0.0, 1.0 - exposed_comm_ms / max(1e-9, total_comm_ms))
    total_flops = 6.0 * model.total_params * model.microbatch_tokens
    achieved_tflops = (total_flops / (step_time_ms * 1e-3)) / 1e12

    return ScheduleMetrics(
        strategy="FSDP2-FullPrefetch",
        model=model.name,
        num_gpus=cluster.num_gpus,
        prefetch_depth=model.num_layers * model.params_per_layer,
        step_time_ms=round(step_time_ms, 3),
        compute_time_ms=round(total_comp_ms, 3),
        exposed_comm_ms=round(exposed_comm_ms, 3),
        comm_hidden_pct=round(comm_hidden_pct, 2),
        peak_hbm_gb=round(peak_hbm_gb, 3),
        static_hbm_gb=round(static_gb, 3),
        activation_hbm_gb=round(act_gb, 3),
        transient_param_hbm_gb=round(transient_gb, 3),
        oom=peak_hbm_gb > cluster.hbm_capacity_gb,
        achieved_tflops_per_gpu=round(achieved_tflops, 2),
    )


def select_fsdp2_prefetch_opt(
    model: ModelSpec,
    cluster: ClusterSpec,
    depths: tuple[int, ...] = (1, 2, 3, 4),
    marginal_gain_threshold_pct: float = 0.25,
) -> ScheduleMetrics:
    """`FSDP2-PrefetchOpt`: select Pareto-optimal depth k* in `depths` that fits HBM
    and stops increasing k once step-time improvement drops below `marginal_gain_threshold_pct`.
    """
    candidates = [simulate_fsdp2_depth(model, cluster, k) for k in depths]
    feasible = [c for c in candidates if not c.oom]
    pool = feasible if feasible else candidates

    best = pool[0]
    for cand in pool[1:]:
        gain_pct = 100.0 * (best.step_time_ms - cand.step_time_ms) / max(1e-9, best.step_time_ms)
        if gain_pct >= marginal_gain_threshold_pct:
            best = cand
    return ScheduleMetrics(
        strategy=f"FSDP2-PrefetchOpt(k*={best.prefetch_depth})",
        model=best.model,
        num_gpus=best.num_gpus,
        prefetch_depth=best.prefetch_depth,
        step_time_ms=best.step_time_ms,
        compute_time_ms=best.compute_time_ms,
        exposed_comm_ms=best.exposed_comm_ms,
        comm_hidden_pct=best.comm_hidden_pct,
        peak_hbm_gb=best.peak_hbm_gb,
        static_hbm_gb=best.static_hbm_gb,
        activation_hbm_gb=best.activation_hbm_gb,
        transient_param_hbm_gb=best.transient_param_hbm_gb,
        oom=best.oom,
        achieved_tflops_per_gpu=best.achieved_tflops_per_gpu,
    )


def run_benchmark_matrix() -> dict:
    """Run deterministic evaluation across 7B/70B/405B on 64..1024 H100s."""
    models = {m.name: m for m in standard_models()}
    configs = [
        ("7B", 64),
        ("7B", 256),
        ("70B", 64),
        ("70B", 256),
        ("70B", 1024),
        ("405B", 256),
        ("405B", 1024),
    ]
    matrix = {}
    for m_name, n_gpus in configs:
        m = models[m_name]
        c = ClusterSpec(num_gpus=n_gpus)
        key = f"{m_name}_{n_gpus}xH100"
        rows = [
            asdict(simulate_fsdp2_depth(m, c, 0)),
            asdict(simulate_fsdp1_flatparam(m, c)),
            asdict(simulate_naive_full_prefetch(m, c)),
            asdict(select_fsdp2_prefetch_opt(m, c)),
        ]
        depth_sweep = [asdict(simulate_fsdp2_depth(m, c, k)) for k in (1, 2, 3, 4)]
        matrix[key] = {"comparison": rows, "depth_sweep": depth_sweep}
    return matrix


def _print_matrix(matrix: dict) -> None:
    for key, block in matrix.items():
        print(f"\n=== {key} ===")
        print(f"{'Strategy':<26} {'Step(ms)':>9} {'ExpComm':>8} {'Hide%':>7} {'PeakGB':>8} {'TransGB':>8} {'OOM':>5} {'TFLOPS':>7}")
        for r in block["comparison"]:
            print(
                f"{r['strategy']:<26} "
                f"{r['step_time_ms']:9.2f} "
                f"{r['exposed_comm_ms']:8.2f} "
                f"{r['comm_hidden_pct']:7.2f} "
                f"{r['peak_hbm_gb']:8.2f} "
                f"{r['transient_param_hbm_gb']:8.3f} "
                f"{str(r['oom']):>5} "
                f"{r['achieved_tflops_per_gpu']:7.1f}"
            )


if __name__ == "__main__":
    mat = run_benchmark_matrix()
    _print_matrix(mat)
