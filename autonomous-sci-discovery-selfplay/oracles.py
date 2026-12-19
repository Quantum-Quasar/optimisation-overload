"""
autonomous-sci-discovery-selfplay/oracles.py

Exact analytical, roofline, and Monte-Carlo models for the three coupled
exascale scientific oracles and the cross-oracle DualAudit-Verifier-Gate:
  1. Formal Oracle: AsyncProof-PUCT-RAG (Lean 4 tactic search + transposition + hybrid RAG)
  2. Biomolecular Oracle: FlashTri-DP-Chunk + DAP-2D (O(N^2) Pairformer triangle attention)
  3. Materials / Crystal-Graph Oracle: HubSplit-BSR-GraphTC + Fused-GraphTC-Attn
  4. Cross-Oracle DualAudit-Verifier-Gate: Witness + m-mutant anti-tautology & invariance filter

Grounded in the verified primitives of Waves 15-24. Pure Python + NumPy, deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class FormalOracleConfig:
    """AsyncProof-PUCT-RAG hardware & latency parameters (grounded in formal-lean4-tactic-search-ttc)."""

    t0_ms: float = 18.0          # Fixed GPU launch/decode latency per batch (ms)
    alpha_ms: float = 0.45       # Marginal GPU decode latency per tactic (ms)
    batch_size: int = 32         # Active PUCT batch size B
    t_ver_ms: float = 120.0      # Heavy-tailed mean Lean 4 CPU verification latency (ms)
    base_pass_per_gpu_s: float = 0.224
    opt_pass_per_gpu_s: float = 2.494     # AsyncProof-PUCT-RAG monolithic
    subgoal_pass_per_gpu_s: float = 2.665 # AsyncProof-PUCT-RAG + Subgoal-LogConcave-Allocator

    def gpu_batch_time_ms(self, batch_size: int | None = None) -> float:
        b = self.batch_size if batch_size is None else batch_size
        return self.t0_ms + self.alpha_ms * b

    def min_cpu_workers_for_saturation(self, batch_size: int | None = None) -> int:
        """Exact Little's Law worker threshold W* = ceil(B * t_ver / T_gpu(B))."""
        b = self.batch_size if batch_size is None else batch_size
        return int(math.ceil((b * self.t_ver_ms) / self.gpu_batch_time_ms(b)))

    def sync_1tactic_gpu_utilization(self) -> float:
        """Synchronous B=1 GPU -> Lean-CPU round-trip utilization."""
        t_gpu_1 = self.gpu_batch_time_ms(1)
        return t_gpu_1 / (t_gpu_1 + self.t_ver_ms)

    def async_gpu_utilization(self, cpu_workers: int, batch_size: int | None = None) -> float:
        """Steady-state async pipelined GPU utilization capped at 1.0 (with 4% pipeline overhead)."""
        b = self.batch_size if batch_size is None else batch_size
        w_star = (b * self.t_ver_ms) / self.gpu_batch_time_ms(b)
        raw_sat = min(1.0, cpu_workers / w_star)
        return 0.96 * raw_sat

    def throughput_multiplier(self, use_subgoal: bool = True) -> float:
        opt = self.subgoal_pass_per_gpu_s if use_subgoal else self.opt_pass_per_gpu_s
        return opt / self.base_pass_per_gpu_s


@dataclass(frozen=True)
class BiomolecularOracleConfig:
    """FlashTri-DP-Chunk + DAP-2D Pairformer parameters (grounded in alphafold-triangle-attn-opt)."""

    n_residues: int = 5120
    c_z: int = 128
    n_heads: int = 4
    d_head: int = 32
    gpu_hbm_gb: float = 192.0       # B200-SXM-192GB
    h100_hbm_gb: float = 80.0       # H100-SXM5-80GB
    naive_ending_gb: float = 10791.0
    flashtri_ending_gb: float = 617.0
    b200_flashtri_tflops: float = 870.40
    h100_flashtri_tflops: float = 364.48
    h100_untransposed_tflops: float = 83.20

    def naive_materialized_logits_gb(self, n: int | None = None) -> float:
        """Single FP32 [H, N, N, N] triangle attention logit tensor in GB (1e9 bytes)."""
        nn = self.n_residues if n is None else n
        return (self.n_heads * (nn ** 3) * 4.0) / 1e9

    def naive_autograd_total_gb(self, n: int | None = None) -> float:
        """Full training autograd memory (~4.0245x single FP32 logit tensor at N=5120 -> 8642.62 GB)."""
        return 4.02454 * self.naive_materialized_logits_gb(n)

    def flashtri_quadratic_memory_gb(self, n: int | None = None) -> float:
        """O(N^2) FlashTri-DP-Chunk + FusedTriMul + Chunked OPM activation memory (26.35 GB at N=5120)."""
        nn = self.n_residues if n is None else n
        scale = (nn / 5120.0) ** 2
        return 26.35 * scale

    def fits_in_hbm(self, use_flashtri: bool, gpu: str = "B200", n: int | None = None) -> bool:
        cap = self.gpu_hbm_gb if gpu.upper() == "B200" else self.h100_hbm_gb
        mem = self.flashtri_quadratic_memory_gb(n) if use_flashtri else self.naive_autograd_total_gb(n)
        return mem <= cap

    def dap2d_comm_reduction(self, p_gpus: int) -> float:
        """Exact DAP-2D TriMul communication reduction factor (sqrt(P) + 1) / 2 on square meshes."""
        if p_gpus <= 1:
            return 1.0
        return (math.sqrt(float(p_gpus)) + 1.0) / 2.0

    def throughput_multiplier(self) -> float:
        """HBM traffic & compute speedup vs un-transposed / naive materialized triangle attention."""
        return self.naive_ending_gb / self.flashtri_ending_gb


@dataclass(frozen=True)
class MaterialsOracleConfig:
    """HubSplit-BSR-GraphTC + Fused-GraphTC-Attn parameters (grounded in graph-transformer-sparse-kernels)."""

    mol_bsr_density: float = 0.6037
    naive_bsr_density: float = 0.0107
    mol_edge_coverage: float = 0.999
    hub_warp_eff_opt: float = 0.975
    hub_warp_eff_raw_csr: float = 0.202
    mol_spmm_speedup: float = 14.32
    fused_attn_hbm_cut: float = 3.47
    density_gate_h100: float = 0.0677
    density_gate_b200: float = 0.0400

    def select_kernel_mode(self, block_density: float, gpu: str = "B200") -> str:
        """Hardware density gate: route dense-enough graphs to 16x8 BSR, structureless graphs to CSR."""
        gate = self.density_gate_b200 if gpu.upper() == "B200" else self.density_gate_h100
        return "HubSplit-BSR-GraphTC" if block_density >= gate else "CSR-Fallback"

    def throughput_multiplier(self, block_density: float | None = None, gpu: str = "B200") -> float:
        rho = self.mol_bsr_density if block_density is None else block_density
        if self.select_kernel_mode(rho, gpu) == "CSR-Fallback":
            return 1.0
        return self.mol_spmm_speedup


def bernoulli_variance_regret(p: np.ndarray | float) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """
    Exact Bernoulli variance v(p) = p*(1-p) and quadratic regret from p* = 0.5:
      0.25 - p*(1-p) == (p - 0.5)^2.
    Returns (lhs_regret, rhs_quadratic) for FP64 parity checking.
    """
    lhs = 0.25 - p * (1.0 - p)
    rhs = (p - 0.5) ** 2
    return lhs, rhs


def grpo_active_group_prob(p: np.ndarray | float, group_size: int) -> np.ndarray | float:
    """Exact probability that a GRPO group of size G has non-zero advantage variance."""
    return 1.0 - (p ** group_size) - ((1.0 - p) ** group_size)


def dual_audit_analytical_leakage(p_catch: float, m_probes: int) -> float:
    """Exact analytical probability that a hackable/vacuous hypothesis survives m independent probes."""
    return float((1.0 - p_catch) ** m_probes)


def dual_audit_montecarlo_leakage(
    p_catch: float,
    m_probes: int,
    n_trials: int = 25000,
    seed: int = 20261218,
) -> Dict[str, float]:
    """
    Deterministic Monte-Carlo verification of DualAudit-Verifier-Gate exponential
    anti-tautology / perturbation suppression.
    """
    rng = np.random.default_rng(seed)
    if m_probes == 0:
        emp = 1.0
    else:
        # Each probe independently catches a hackable proposal with probability p_catch.
        catches = rng.random((n_trials, m_probes)) < p_catch
        survived = ~np.any(catches, axis=1)
        emp = float(np.mean(survived))
    ana = dual_audit_analytical_leakage(p_catch, m_probes)
    upper_bound = float(2.0 ** (-m_probes)) if p_catch >= 0.5 else 1.0
    return {
        "m_probes": float(m_probes),
        "p_catch": float(p_catch),
        "analytical_leakage": ana,
        "empirical_leakage": emp,
        "abs_error": abs(emp - ana),
        "pow2_upper_bound": upper_bound,
    }


def kantorovich_ess(weights: np.ndarray) -> float:
    """Normalized Effective Sample Size ESS = (sum w_i)^2 / (N * sum w_i^2) in (0, 1]."""
    w = np.asarray(weights, dtype=np.float64)
    n = float(w.size)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    return (s1 * s1) / (n * s2)


def kantorovich_ess_floor(c_min: float, c_max: float) -> float:
    """Exact sharp Kantorovich lower bound 4 * c_min * c_max / (c_min + c_max)^2."""
    return (4.0 * c_min * c_max) / ((c_min + c_max) ** 2)
