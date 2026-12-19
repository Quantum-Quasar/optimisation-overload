"""Hardware roofline, CUDA Graph capture HBM, and kernel launch cost models.

Models an H100 SXM5 80GB inference serving rank (default: Llama-3-8B-FP8 at TP=4,
where small-batch decode is CPU kernel-launch bound and CUDA Graph capture competes
with KV cache for HBM capacity).
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class HardwareSpec:
    """Analytical GPU execution & CUDA Graph HBM capture model."""

    name: str = "H100-SXM5-80GB-TP4-Llama3-8B-FP8"
    # HBM budget (GB / MB)
    hbm_total_gb: float = 80.0
    weights_hbm_gb: float = 2.0        # 8B FP8 sharded across TP=4
    kv_cache_reserved_gb: float = 68.0 # KV cache pool
    runtime_overhead_gb: float = 6.0   # PyTorch + NCCL + activations
    graph_hbm_cap_mb: float = 4096.0   # 4.0 GB strict cap for CUDA Graph capture pool
    per_graph_hbm_mb: float = 256.0    # Static activation pool + graph nodes per captured shape

    # Execution timing (microseconds)
    num_kernels_per_step: int = 320    # 32 layers * ~10 kernels/layer (incl. TP AllReduce)
    eager_launch_us_per_kernel: float = 6.5   # PyTorch eager host dispatch overhead
    eager_sync_overhead_us: float = 60.0      # Residual Python/CUDA dispatch overhead when GPU-bound
    graph_replay_cpu_us: float = 25.0         # Single cudaGraphLaunch host call
    gpu_base_weight_read_us: float = 750.0    # Fixed weight-read latency (2.0 GB @ ~2.68 TB/s)
    gpu_per_token_us: float = 35.0            # Marginal compute + activation bandwidth per active token
    kv_per_token_seq_us: float = 0.002        # Dynamic PagedAttention KV-read per (B * S) token-context

    @property
    def base_non_graph_hbm_gb(self) -> float:
        return self.weights_hbm_gb + self.kv_cache_reserved_gb + self.runtime_overhead_gb

    @property
    def eager_cpu_wall_us(self) -> float:
        """Total CPU launch time in eager mode (L * t_launch)."""
        return self.num_kernels_per_step * self.eager_launch_us_per_kernel

    @property
    def max_captured_graphs(self) -> int:
        """Exact maximum number of CUDA Graphs fitting within graph_hbm_cap_mb."""
        return int(math.floor(self.graph_hbm_cap_mb / self.per_graph_hbm_mb))

    def gpu_compute_time_us(self, padded_tokens: int, kv_context_tokens: int = 0) -> float:
        """GPU execution time for a step with `padded_tokens` active tokens."""
        return (
            self.gpu_base_weight_read_us
            + self.gpu_per_token_us * padded_tokens
            + self.kv_per_token_seq_us * kv_context_tokens
        )

    def eager_step_latency_us(self, actual_tokens: int, kv_context_tokens: int = 0) -> float:
        """Eager mode step latency: CPU launch-bound below crossover, GPU-bound above."""
        t_gpu = self.gpu_compute_time_us(actual_tokens, kv_context_tokens)
        t_cpu = self.eager_cpu_wall_us
        if t_gpu < t_cpu:
            return t_cpu
        return t_gpu + self.eager_sync_overhead_us

    def graph_step_latency_us(self, padded_tokens: int, kv_context_tokens: int = 0) -> float:
        """CUDA Graph replay latency for a bucket of size `padded_tokens`."""
        return self.graph_replay_cpu_us + self.gpu_compute_time_us(padded_tokens, kv_context_tokens)

    def graph_pool_hbm_mb(self, num_graphs: int) -> float:
        """Linear HBM capture memory law: M(K) = K * m_graph."""
        return num_graphs * self.per_graph_hbm_mb

    def total_hbm_gb(self, num_graphs: int) -> float:
        return self.base_non_graph_hbm_gb + self.graph_pool_hbm_mb(num_graphs) / 1024.0

    def is_oom(self, num_graphs: int) -> bool:
        """True if captured graphs exceed graph_hbm_cap_mb or total GPU HBM."""
        return (
            self.graph_pool_hbm_mb(num_graphs) > self.graph_hbm_cap_mb + 1e-9
            or self.total_hbm_gb(num_graphs) > self.hbm_total_gb + 1e-9
        )

    def crossover_tokens(self) -> float:
        """Exact token count B_cross where T_gpu(B) == T_eager_cpu (at kv_context=0)."""
        return max(0.0, (self.eager_cpu_wall_us - self.gpu_base_weight_read_us) / self.gpu_per_token_us)

    def padding_flop_waste_fraction(self, actual_tokens: int, padded_tokens: int) -> float:
        """Fraction of executed compute FLOPs wasted on padding: (B_pad - B_act) / B_pad."""
        if padded_tokens <= 0 or actual_tokens >= padded_tokens:
            return 0.0
        return (padded_tokens - actual_tokens) / float(padded_tokens)


DEFAULT_SPEC = HardwareSpec()
