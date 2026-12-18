"""Exact LLM KV-Cache Growth & Decode-Step Budget Stress-Test Model.

Quantifies closed-form KV-cache memory growth (MiB/min), context-window capacity
(minutes in 32K tokens), decode steps/sec, and Real-Time Factor (RTF) across:
  - Frame rates f in {12.5, 25.0, 50.0, 75.0} Hz
  - Codebook depths Q in {1, 4, 8, 12}
  - Architectures:
      * 'flattened_ar': All Q codebooks unrolled sequentially into the 7B Temporal LLM
      * 'moshi_temporal_depth': 7B Temporal LLM runs at frame rate f (1 KV entry/frame),
        small Depth Transformer (~180M) decodes Q intra-frame codebooks with ephemeral KV
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    """7B-class GQA Speech-LLM + 180M Depth Transformer on H100 SXM5 (BF16)."""
    name: str = "H100_SXM5_7B_GQA_BF16"
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    bytes_per_elem: int = 2               # BF16
    temporal_weights_gb: float = 14.0     # 7B params in BF16
    depth_weights_gb: float = 0.36        # ~180M Depth Transformer in BF16
    eff_hbm_bw_gbps: float = 2680.0       # 80% of 3.35 TB/s H100 SXM5 peak
    kernel_overhead_ms: float = 0.35      # Fixed per-step launch/sync overhead
    depth_overhead_ms: float = 0.36       # Per depth-step overhead (small layers)
    context_window_tokens: int = 32768    # 32K context window
    kv_hbm_budget_gb: float = 8.0         # Per-session or shared KV HBM budget

    @property
    def kv_bytes_per_token(self) -> int:
        # 2 (K and V) * L * H_kv * d_h * bytes_per_elem
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.bytes_per_elem

    def temporal_step_ms(self, batch_size: int = 1, ctx_tokens: int = 4096) -> float:
        """Memory-bandwidth-bound latency (ms) for 1 Temporal LLM decode step."""
        kv_gb = (batch_size * ctx_tokens * self.kv_bytes_per_token) / (1024 ** 3)
        bytes_moved_gb = self.temporal_weights_gb + kv_gb
        return (bytes_moved_gb / self.eff_hbm_bw_gbps) * 1000.0 + self.kernel_overhead_ms

    def depth_frame_ms(self, num_codebooks: int, batch_size: int = 1) -> float:
        """Latency (ms) for Depth Transformer to decode `num_codebooks` intra-frame tokens."""
        if num_codebooks <= 1:
            return 0.0
        # Ephemeral intra-frame KV is tiny (<1 MB); weight streaming + launch dominates
        per_step = (self.depth_weights_gb / self.eff_hbm_bw_gbps) * 1000.0 + self.depth_overhead_ms
        # Mild batch scaling for compute/activation overhead
        batch_factor = 1.0 + 0.04 * max(0, batch_size - 1)
        return num_codebooks * per_step * batch_factor


@dataclass(frozen=True)
class KVBudgetRow:
    """Single row of the (frame_rate, Q, architecture) KV & decode budget sweep."""
    architecture: str
    frame_rate_hz: float
    num_codebooks: int
    temporal_steps_per_sec: float
    total_tokens_per_sec: float
    kv_tokens_per_min: float
    kv_mib_per_min: float
    max_audio_min_32k_ctx: float
    max_audio_min_8gb_kv: float
    frame_budget_ms: float
    compute_per_frame_ms_b1: float
    rtf_b1: float
    rtf_b4: float
    realtime_feasible_b1: bool
    realtime_feasible_b4: bool


def compute_kv_budget_row(
    frame_rate_hz: float,
    num_codebooks: int,
    architecture: str = "flattened_ar",
    hw: HardwareSpec | None = None,
    ref_ctx_tokens: int = 4096,
) -> KVBudgetRow:
    """Compute exact KV growth, context duration, and RTF for a given config."""
    if hw is None:
        hw = HardwareSpec()
    if architecture not in ("flattened_ar", "moshi_temporal_depth"):
        raise ValueError(f"Unknown architecture: {architecture}")

    frame_budget_ms = 1000.0 / frame_rate_hz
    total_tok_s = frame_rate_hz * num_codebooks

    if architecture == "flattened_ar":
        temporal_steps_s = total_tok_s
        kv_tok_min = 60.0 * total_tok_s
        step_b1 = hw.temporal_step_ms(batch_size=1, ctx_tokens=ref_ctx_tokens)
        step_b4 = hw.temporal_step_ms(batch_size=4, ctx_tokens=ref_ctx_tokens)
        compute_frame_b1 = num_codebooks * step_b1
        compute_frame_b4 = num_codebooks * step_b4
    else:
        # Moshi Temporal + Depth Transformer: 1 temporal KV entry per frame!
        temporal_steps_s = frame_rate_hz
        kv_tok_min = 60.0 * frame_rate_hz
        t_b1 = hw.temporal_step_ms(batch_size=1, ctx_tokens=ref_ctx_tokens)
        t_b4 = hw.temporal_step_ms(batch_size=4, ctx_tokens=ref_ctx_tokens)
        d_b1 = hw.depth_frame_ms(num_codebooks, batch_size=1)
        d_b4 = hw.depth_frame_ms(num_codebooks, batch_size=4)
        compute_frame_b1 = t_b1 + d_b1
        compute_frame_b4 = t_b4 + d_b4

    kv_mib_min = (kv_tok_min * hw.kv_bytes_per_token) / (1024 ** 2)
    max_min_32k = hw.context_window_tokens / kv_tok_min
    max_min_8gb = (hw.kv_hbm_budget_gb * 1024.0) / kv_mib_min

    rtf_b1 = compute_frame_b1 / frame_budget_ms
    rtf_b4 = compute_frame_b4 / frame_budget_ms

    return KVBudgetRow(
        architecture=architecture,
        frame_rate_hz=frame_rate_hz,
        num_codebooks=num_codebooks,
        temporal_steps_per_sec=temporal_steps_s,
        total_tokens_per_sec=total_tok_s,
        kv_tokens_per_min=kv_tok_min,
        kv_mib_per_min=kv_mib_min,
        max_audio_min_32k_ctx=max_min_32k,
        max_audio_min_8gb_kv=max_min_8gb,
        frame_budget_ms=frame_budget_ms,
        compute_per_frame_ms_b1=compute_frame_b1,
        rtf_b1=rtf_b1,
        rtf_b4=rtf_b4,
        realtime_feasible_b1=(rtf_b1 < 1.0),
        realtime_feasible_b4=(rtf_b4 < 1.0),
    )


def run_kv_budget_sweep(
    frame_rates: tuple[float, ...] = (12.5, 25.0, 50.0, 75.0),
    codebooks: tuple[int, ...] = (1, 4, 8, 12),
    hw: HardwareSpec | None = None,
) -> list[KVBudgetRow]:
    """Run full grid sweep across frame rates, codebook depths, and architectures."""
    if hw is None:
        hw = HardwareSpec()
    rows: list[KVBudgetRow] = []
    for arch in ("flattened_ar", "moshi_temporal_depth"):
        for f in frame_rates:
            for q in codebooks:
                rows.append(compute_kv_budget_row(f, q, architecture=arch, hw=hw))
    return rows
