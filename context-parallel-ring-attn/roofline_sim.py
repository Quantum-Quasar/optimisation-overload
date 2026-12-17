"""Communication-to-Compute Roofline & Overlap Simulator for Context Parallelism.

Derives and evaluates exact closed-form overlap conditions (L/CP)* and end-to-end
attention layer latencies across:
  - Sequence lengths: L in {32K, 128K, 512K, 1M}
  - Context Parallel degrees: CP in {4, 8, 16, 32, 64}
  - Interconnects: 900 GB/s NVLink (450 GB/s uni) vs. 400 Gbps IB/RoCE RDMA (50 GB/s uni)
  - Attention architectures: MHA (H_q=64, H_kv=64), GQA-8 (H_q=64, H_kv=8), MLA (DeepSeek-V3)
  - Parallelism schemes: Naive Ring, Zig-Zag Ring, DeepSpeed-Ulysses, USP 2D Hybrid
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class HardwareSpec:
    """GPU + interconnect roofline specification."""
    name: str
    peak_bf16_tflops: float        # H100 SXM5 BF16 dense Tensor Core = 989 TFLOP/s
    fa_efficiency: float           # Sustained FlashAttention-3 efficiency (e.g., 0.70)
    nvlink_uni_gb_s: float         # 900 GB/s bidir -> 450 GB/s unidirectional per GPU
    rdma_uni_gb_s: float           # 400 Gbps NDR IB -> 50 GB/s unidirectional per GPU
    gpus_per_node: int = 8
    bw_efficiency: float = 1.0     # 1.0 for analytical roofline; e.g. 0.85 for realistic

    @property
    def eff_tflops(self) -> float:
        return self.peak_bf16_tflops * self.fa_efficiency

    @property
    def eff_nvlink_gb_s(self) -> float:
        return self.nvlink_uni_gb_s * self.bw_efficiency

    @property
    def eff_rdma_gb_s(self) -> float:
        return self.rdma_uni_gb_s * self.bw_efficiency


@dataclass(frozen=True)
class AttentionArch:
    """Attention architecture specification (MHA, GQA-8, or MLA)."""
    name: str
    n_q_heads: int
    n_kv_heads: int
    d_k: int
    d_v: int
    bytes_per_elem: int = 2        # BF16 = 2 bytes
    is_mla: bool = False
    mla_latent_dim: int = 0        # d_c + d_rope (e.g., 512 + 64 = 576 for DeepSeek-V3)

    @property
    def flops_per_token_pair_fwd(self) -> float:
        """Exact forward attention matmul FLOPs (QK^T + PV) per valid (q, k) pair."""
        return 2.0 * self.n_q_heads * (self.d_k + self.d_v)

    @property
    def flops_per_token_pair_bwd(self) -> float:
        """Exact backward FlashAttention matmul FLOPs (2.5x forward: 5 GEMMs)."""
        return 2.5 * self.flops_per_token_pair_fwd

    @property
    def kv_bytes_per_token_fwd(self) -> float:
        """KV bytes transmitted per token in Ring Attention forward pass."""
        if self.is_mla:
            return float(self.mla_latent_dim * self.bytes_per_elem)
        return float(2 * self.n_kv_heads * self.d_k * self.bytes_per_elem)

    @property
    def gqa_group_size(self) -> float:
        return self.n_q_heads / self.n_kv_heads


# Standard H100 SXM5 hardware profiles
H100_ANALYTICAL = HardwareSpec(
    name="H100-SXM5-Analytical",
    peak_bf16_tflops=989.0,
    fa_efficiency=0.70,            # 692.3 TFLOP/s effective FA3
    nvlink_uni_gb_s=450.0,         # 900 GB/s bidir NVLink 4.0
    rdma_uni_gb_s=50.0,            # 400 Gbps NDR IB/RoCE
    gpus_per_node=8,
    bw_efficiency=1.0,
)

# Standard attention architectures
ARCH_MHA = AttentionArch(name="MHA-64", n_q_heads=64, n_kv_heads=64, d_k=128, d_v=128)
ARCH_GQA8 = AttentionArch(name="GQA-8", n_q_heads=64, n_kv_heads=8, d_k=128, d_v=128)
ARCH_MLA = AttentionArch(
    name="MLA-DSV3",
    n_q_heads=128,
    n_kv_heads=128,
    d_k=192,
    d_v=128,
    is_mla=True,
    mla_latent_dim=576,            # d_c=512 + d_rope=64
)


def exact_ring_overlap_threshold(
    arch: AttentionArch,
    hw: HardwareSpec,
    link: str = "rdma",
    mode: str = "fwd",
    ulysses_degree: int = 1,
) -> float:
    """Exact minimum sequence length per rank (L/CP)* to 100% hide Ring KV comms.

    Derivation (Zig-Zag causal forward):
      - Compute FLOPs per rank per remote step = 0.5 * S^2 * flops_per_pair
      - KV bytes per rank per remote step      = S * kv_bytes_per_token
      - Overlap condition: T_comp >= T_comm
          (0.5 * S^2 * F_pair) / P_eff >= (S * B_kv_tok) / B_uni
          => S* = (2 * B_kv_tok / F_pair) * (P_eff / B_uni)
      - For standard MHA/GQA (d_k = d_v = d):
          2 * B_kv_tok / F_pair = (4 * H_kv * d * b) / (4 * H_q * d) = b / g
          => S* = (b / g) * (P_eff / B_uni)
      - For USP 2D Hybrid (U intra-node Ulysses x R inter-node Ring):
          Ring shard size is U*S while inter-node KV heads are H_kv/U,
          so S* shrinks by an EXACT factor of U:
          S*_USP = S*_Ring / U.
      - For Backward pass:
          Compute is 2.5x forward, comms (K, V, dK, dV) are 2.0x forward,
          so S*_bwd = (2.0 / 2.5) * S*_fwd = 0.8 * S*_fwd.
    """
    bw_gb_s = hw.eff_nvlink_gb_s if link == "nvlink" else hw.eff_rdma_gb_s
    ridge_flops_per_byte = (hw.eff_tflops * 1e12) / (bw_gb_s * 1e9)

    f_pair = arch.flops_per_token_pair_fwd
    b_kv = arch.kv_bytes_per_token_fwd

    s_star_fwd = (2.0 * b_kv / f_pair) * ridge_flops_per_byte
    if mode == "bwd":
        s_star = 0.8 * s_star_fwd
    elif mode == "fwd":
        s_star = s_star_fwd
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return s_star / ulysses_degree


@dataclass
class RooflineResult:
    """Simulated latency, overlap, and MFU breakdown for one (scheme, L, CP, arch) point."""
    scheme: str
    arch: str
    seq_len: int
    cp_size: int
    ulysses_degree: int
    ring_degree: int
    compute_ms: float
    ideal_compute_ms: float
    comm_ms: float
    exposed_comm_ms: float
    total_ms: float
    comm_overhead_pct: float
    load_imbalance: float
    kv_replication: int
    effective_mfu: float
    is_comm_bound: bool


def _step_link_bw_gb_s(cp_size: int, hw: HardwareSpec) -> float:
    """Bottleneck link bandwidth for a collective/ring spanning cp_size GPUs."""
    return hw.eff_nvlink_gb_s if cp_size <= hw.gpus_per_node else hw.eff_rdma_gb_s


def simulate_ring_roofline(
    seq_len: int,
    cp_size: int,
    arch: AttentionArch,
    hw: HardwareSpec = H100_ANALYTICAL,
    zigzag: bool = True,
    mode: str = "fwd",
) -> RooflineResult:
    """Simulate Naive Contiguous vs. Zig-Zag Ring Attention latency & overlap."""
    S = seq_len / cp_size
    f_pair = arch.flops_per_token_pair_fwd if mode == "fwd" else arch.flops_per_token_pair_bwd
    kv_mult = 1.0 if mode == "fwd" else 2.0
    b_kv = arch.kv_bytes_per_token_fwd * kv_mult

    bw_gb_s = _step_link_bw_gb_s(cp_size, hw)
    p_eff = hw.eff_tflops * 1e12
    bw_bytes_s = bw_gb_s * 1e9

    # Ideal balanced total causal pairs per rank = L^2 / (2 * CP)
    ideal_pairs_per_rank = 0.5 * (seq_len ** 2) / cp_size
    ideal_compute_ms = (ideal_pairs_per_rank * f_pair / p_eff) * 1e3

    # Comm per remote step (1 KV block of size S tokens)
    t_comm_step_ms = (S * b_kv / bw_bytes_s) * 1e3

    if zigzag:
        # Every rank executes 0.5 * S^2 pairs in EVERY step (step 0..CP-1)
        t_comp_step_ms = (0.5 * (S ** 2) * f_pair / p_eff) * 1e3
        # Step 0..CP-2 overlap compute with next KV block transfer; final step has no comm
        total_ms = (cp_size - 1) * max(t_comp_step_ms, t_comm_step_ms) + t_comp_step_ms
        compute_ms = cp_size * t_comp_step_ms
        comm_ms = (cp_size - 1) * t_comm_step_ms
        imbalance = 1.0
    else:
        # Naive contiguous Ring:
        # Step 0 (diagonal): all ranks do 0.5 * S^2 pairs
        # Steps 1..CP-1: rank CP-1 does a FULL S^2 block while early ranks sit idle!
        # Critical-path compute = (CP - 0.5) * S^2 (exact (2 - 1/CP)x imbalance)
        t_comp_diag_ms = (0.5 * (S ** 2) * f_pair / p_eff) * 1e3
        t_comp_full_ms = (1.0 * (S ** 2) * f_pair / p_eff) * 1e3
        # Step 0 overlaps diag compute with step-1 KV send; steps 1..CP-2 overlap full with send;
        # step CP-1 executes final full compute with no send.
        if cp_size == 1:
            total_ms = t_comp_diag_ms
        else:
            total_ms = (
                max(t_comp_diag_ms, t_comm_step_ms)
                + max(0, cp_size - 2) * max(t_comp_full_ms, t_comm_step_ms)
                + t_comp_full_ms
            )
        compute_ms = t_comp_diag_ms + (cp_size - 1) * t_comp_full_ms
        comm_ms = (cp_size - 1) * t_comm_step_ms
        imbalance = (cp_size - 0.5) / (0.5 * cp_size)  # exact 2 - 1/CP

    exposed_comm_ms = max(0.0, total_ms - compute_ms)
    eff_mfu = hw.fa_efficiency * (ideal_compute_ms / total_ms)
    return RooflineResult(
        scheme="zigzag_ring" if zigzag else "naive_ring",
        arch=arch.name,
        seq_len=seq_len,
        cp_size=cp_size,
        ulysses_degree=1,
        ring_degree=cp_size,
        compute_ms=compute_ms,
        ideal_compute_ms=ideal_compute_ms,
        comm_ms=comm_ms,
        exposed_comm_ms=exposed_comm_ms,
        total_ms=total_ms,
        comm_overhead_pct=100.0 * exposed_comm_ms / total_ms,
        load_imbalance=imbalance,
        kv_replication=1,
        effective_mfu=eff_mfu,
        is_comm_bound=exposed_comm_ms > 1e-9,
    )


def simulate_ulysses_roofline(
    seq_len: int,
    cp_size: int,
    arch: AttentionArch,
    hw: HardwareSpec = H100_ANALYTICAL,
    mode: str = "fwd",
) -> RooflineResult:
    """Simulate DeepSpeed-Ulysses All-to-All roofline, including GQA KV-head replication."""
    S = seq_len / cp_size
    f_pair = arch.flops_per_token_pair_fwd if mode == "fwd" else arch.flops_per_token_pair_bwd
    p_eff = hw.eff_tflops * 1e12

    ideal_pairs_per_rank = 0.5 * (seq_len ** 2) / cp_size
    ideal_compute_ms = (ideal_pairs_per_rank * f_pair / p_eff) * 1e3

    # KV head replication when CP > n_kv_heads (hard GQA ceiling)
    if arch.is_mla:
        # MLA has 128 query heads; latent c_KV is shared across all heads, so All-to-All
        # must either expand KV before A2A (losing MLA compression) or replicate c_KV
        # across all CP ranks (All-Gather of c_KV = full replication!).
        kv_rep = cp_size
        # Q + O (head-sharded) + replicated latent c_KV (All-Gather)
        q_o_bytes_per_tok = 2 * arch.n_q_heads * arch.d_k * arch.bytes_per_elem
        kv_bytes_per_tok_eff = arch.mla_latent_dim * arch.bytes_per_elem * cp_size
    else:
        kv_rep = max(1, (cp_size + arch.n_kv_heads - 1) // arch.n_kv_heads)
        q_o_bytes_per_tok = 2 * arch.n_q_heads * arch.d_k * arch.bytes_per_elem
        kv_bytes_per_tok_eff = 2 * arch.n_kv_heads * kv_rep * arch.d_k * arch.bytes_per_elem

    # Forward has A2A #1 (Q, K, V) + A2A #2 (O); Backward has 2x A2A volume (dO -> dQ, dK, dV)
    bwd_mult = 1.0 if mode == "fwd" else 2.0
    # Each rank sends/receives (CP - 1)/CP of its local shard S
    total_a2a_bytes = ((cp_size - 1) / cp_size) * S * (q_o_bytes_per_tok + kv_bytes_per_tok_eff) * bwd_mult

    # Interconnect bottleneck: if CP <= gpus_per_node -> 100% NVLink;
    # if CP > gpus_per_node -> fraction (1 - gpus_per_node/CP) crosses 400G RDMA!
    if cp_size <= hw.gpus_per_node:
        comm_ms = (total_a2a_bytes / (hw.eff_nvlink_gb_s * 1e9)) * 1e3
    else:
        # In flat All-to-All across N = CP/8 nodes, (N-1)/N of traffic crosses RDMA
        n_nodes = cp_size / hw.gpus_per_node
        rdma_frac = (n_nodes - 1.0) / n_nodes
        rdma_bytes = total_a2a_bytes * rdma_frac
        nvlink_bytes = total_a2a_bytes * (1.0 - rdma_frac)
        # RDMA and NVLink can execute concurrently, bottlenecked by max(rdma, nvlink)
        comm_ms = max(
            rdma_bytes / (hw.eff_rdma_gb_s * 1e9),
            nvlink_bytes / (hw.eff_nvlink_gb_s * 1e9),
        ) * 1e3

    # Blocking All-to-All (synchronous transpose before/after local FlashAttention)
    total_ms = ideal_compute_ms + comm_ms
    eff_mfu = hw.fa_efficiency * (ideal_compute_ms / total_ms)

    return RooflineResult(
        scheme="ulysses",
        arch=arch.name,
        seq_len=seq_len,
        cp_size=cp_size,
        ulysses_degree=cp_size,
        ring_degree=1,
        compute_ms=ideal_compute_ms,
        ideal_compute_ms=ideal_compute_ms,
        comm_ms=comm_ms,
        exposed_comm_ms=comm_ms,
        total_ms=total_ms,
        comm_overhead_pct=100.0 * comm_ms / total_ms,
        load_imbalance=1.0,
        kv_replication=kv_rep,
        effective_mfu=eff_mfu,
        is_comm_bound=comm_ms > ideal_compute_ms,
    )


def simulate_usp_2d_roofline(
    seq_len: int,
    cp_size: int,
    arch: AttentionArch,
    hw: HardwareSpec = H100_ANALYTICAL,
    ulysses_degree: int | None = None,
    mode: str = "fwd",
) -> RooflineResult:
    """Simulate Unified 2D Hybrid CP (USP: Ulysses intra-node NVLink x Zig-Zag Ring inter-node RDMA).

    Default optimal decomposition:
      U = min(cp_size, hw.gpus_per_node, arch.n_kv_heads) (zero KV replication, 100% NVLink)
      R = cp_size // U (inter-node Zig-Zag Ring over RDMA with H_kv / U KV heads).
    For MLA, latent c_KV is shared across heads so pure Zig-Zag Ring (U=1) avoids latent replication.
    """
    if ulysses_degree is None:
        if arch.is_mla:
            # For MLA, keeping U=1 avoids replicating c_KV across U ranks while Ring RDMA is already tiny
            U = 1
        else:
            U = min(cp_size, hw.gpus_per_node, arch.n_kv_heads)
    else:
        U = ulysses_degree

    assert cp_size % U == 0
    R = cp_size // U

    f_pair = arch.flops_per_token_pair_fwd if mode == "fwd" else arch.flops_per_token_pair_bwd
    p_eff = hw.eff_tflops * 1e12
    ideal_pairs_per_rank = 0.5 * (seq_len ** 2) / cp_size
    ideal_compute_ms = (ideal_pairs_per_rank * f_pair / p_eff) * 1e3

    # 1. Intra-node Ulysses All-to-All (100% NVLink when U <= gpus_per_node)
    kv_rep = 1 if (U <= arch.n_kv_heads and not arch.is_mla) else (U if arch.is_mla else max(1, (U + arch.n_kv_heads - 1) // arch.n_kv_heads))
    bwd_mult = 1.0 if mode == "fwd" else 2.0
    S_local = seq_len / cp_size
    if U > 1:
        q_o_bytes = 2 * arch.n_q_heads * arch.d_k * arch.bytes_per_elem
        kv_bytes_eff = (
            arch.mla_latent_dim * arch.bytes_per_elem * U
            if arch.is_mla
            else 2 * arch.n_kv_heads * kv_rep * arch.d_k * arch.bytes_per_elem
        )
        a2a_bytes = ((U - 1) / U) * S_local * (q_o_bytes + kv_bytes_eff) * bwd_mult
        a2a_bw = hw.eff_nvlink_gb_s if U <= hw.gpus_per_node else hw.eff_rdma_gb_s
        t_a2a_ms = (a2a_bytes / (a2a_bw * 1e9)) * 1e3
    else:
        t_a2a_ms = 0.0

    # 2. Inter-node Zig-Zag Ring across R nodes, with H_q/U query heads & H_kv/U KV heads
    S_ring = seq_len / R  # == U * S_local
    t_comp_step_ms = (0.5 * (S_ring ** 2) * (f_pair / U) / p_eff) * 1e3
    if R > 1:
        kv_ring_mult = 1.0 if mode == "fwd" else 2.0
        # Each rank rings only (1/U) of KV heads (unless MLA where latent is unsharded)
        kv_bytes_per_tok_ring = (
            arch.kv_bytes_per_token_fwd if arch.is_mla else (arch.kv_bytes_per_token_fwd * kv_rep / U)
        ) * kv_ring_mult
        ring_bw = hw.eff_nvlink_gb_s if cp_size <= hw.gpus_per_node else hw.eff_rdma_gb_s
        t_ring_comm_step_ms = (S_ring * kv_bytes_per_tok_ring / (ring_bw * 1e9)) * 1e3
        t_ring_total_ms = (R - 1) * max(t_comp_step_ms, t_ring_comm_step_ms) + t_comp_step_ms
        t_ring_comm_total_ms = (R - 1) * t_ring_comm_step_ms
    else:
        t_ring_total_ms = t_comp_step_ms
        t_ring_comm_total_ms = 0.0

    total_ms = t_a2a_ms + t_ring_total_ms
    total_comm_ms = t_a2a_ms + t_ring_comm_total_ms
    exposed_comm_ms = max(0.0, total_ms - ideal_compute_ms)
    eff_mfu = hw.fa_efficiency * (ideal_compute_ms / total_ms)

    return RooflineResult(
        scheme=f"usp_u{U}_r{R}",
        arch=arch.name,
        seq_len=seq_len,
        cp_size=cp_size,
        ulysses_degree=U,
        ring_degree=R,
        compute_ms=ideal_compute_ms,
        ideal_compute_ms=ideal_compute_ms,
        comm_ms=total_comm_ms,
        exposed_comm_ms=exposed_comm_ms,
        total_ms=total_ms,
        comm_overhead_pct=100.0 * exposed_comm_ms / total_ms,
        load_imbalance=1.0,
        kv_replication=kv_rep,
        effective_mfu=eff_mfu,
        is_comm_bound=exposed_comm_ms > 0.05 * total_ms,
    )
