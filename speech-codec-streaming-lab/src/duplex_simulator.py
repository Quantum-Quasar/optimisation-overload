"""Full-Duplex End-to-End Mouth-to-Ear Latency & Jitter Budget Simulator.

Models every latency contributor in a streaming full-duplex speech-to-speech LLM
against the 200-300 ms human conversational turn-taking SLO:
  1. Causal encoder frame stride T_frame = 1000 / f_frame ms
     (80 ms @ 12.5 Hz, 40 ms @ 25 Hz, 20 ms @ 50 Hz, 13.33 ms @ 75 Hz)
  2. Encoder/vocoder lookahead window L_lookahead (0 ms causal vs >100 ms non-causal)
  3. Neural encoder + causal vocoder compute time (t_enc + t_voc)
  4. Network RTT + stochastic packet jitter (Gamma-distributed) + adaptive jitter buffer
  5. Multi-codebook decoding delay pattern:
       - 'depth_transformer_tau0' (Moshi depth transformer, 0-frame extra delay)
       - 'depth_transformer_tau1' (Moshi 1-frame acoustic delay tau=1: +T_frame ms)
       - 'musicgen_linear_delay'  (Staggered delay Delta_q = q: +(Q-1)*T_frame ms)
       - 'flattened_ar'           (Sequential Q steps in 7B Temporal LLM)
       - 'parallel_no_depth'      (0-delay independent heads; fast but incoherent)
  6. Queueing delay over a streaming utterance when Real-Time Factor (RTF) >= 1.0
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .kv_budget import HardwareSpec


@dataclass(frozen=True)
class DuplexProfile:
    """Configuration for a full-duplex speech-to-speech pipeline."""
    name: str
    frame_rate_hz: float
    num_codebooks: int
    decoding_mode: str            # 'depth_tau0', 'depth_tau1', 'musicgen_linear', 'flattened_ar', 'parallel_no_depth'
    enc_lookahead_ms: float = 0.0
    voc_lookahead_ms: float = 0.0
    enc_compute_ms: float = 3.5
    voc_compute_ms: float = 4.5
    net_rtt_base_ms: float = 45.0       # Typical WAN/mobile RTT
    net_jitter_mean_ms: float = 12.0    # Stochastic tail jitter mean
    net_jitter_std_ms: float = 8.0      # Stochastic tail jitter std
    jitter_buf_quantile: float = 0.95   # Target p95 adaptive jitter buffer
    batch_size: int = 1
    ctx_tokens: int = 4096
    utterance_s: float = 5.0            # Duration for queueing-stability check


@dataclass
class DuplexSimResult:
    """Simulated mouth-to-ear latency breakdown & SLO compliance result."""
    profile_name: str
    frame_rate_hz: float
    num_codebooks: int
    decoding_mode: str
    frame_stride_ms: float
    lookahead_total_ms: float
    codec_compute_ms: float
    llm_compute_per_frame_ms: float
    delay_pattern_ms: float
    net_rtt_base_ms: float
    jitter_buffer_ms: float
    rtf: float
    queue_buildup_5s_ms: float
    m2e_p50_ms: float
    m2e_p95_ms: float
    m2e_p99_ms: float
    underrun_rate_pct: float
    passes_300ms_slo_p95: bool
    passes_200ms_stretch_p50: bool


def simulate_duplex_pipeline(
    profile: DuplexProfile,
    hw: HardwareSpec | None = None,
    n_packets: int = 2000,
    seed: int = 2026,
) -> DuplexSimResult:
    """Run deterministic Monte Carlo packet-jitter + queueing simulation."""
    if hw is None:
        hw = HardwareSpec()

    rng = np.random.default_rng(seed)
    t_frame = 1000.0 / profile.frame_rate_hz
    lookahead_total = profile.enc_lookahead_ms + profile.voc_lookahead_ms
    codec_compute = profile.enc_compute_ms + profile.voc_compute_ms

    # LLM compute per frame and algorithmic delay pattern
    t_temp = hw.temporal_step_ms(batch_size=profile.batch_size, ctx_tokens=profile.ctx_tokens)
    t_depth = hw.depth_frame_ms(profile.num_codebooks, batch_size=profile.batch_size)

    if profile.decoding_mode == "depth_tau0":
        llm_frame_ms = t_temp + t_depth
        delay_pattern_ms = 0.0
    elif profile.decoding_mode == "depth_tau1":
        llm_frame_ms = t_temp + t_depth
        delay_pattern_ms = 1.0 * t_frame
    elif profile.decoding_mode == "musicgen_linear":
        # Staggered codebook delay Delta_q = q -> (Q - 1) frames before full frame synthesis
        llm_frame_ms = t_temp
        delay_pattern_ms = (profile.num_codebooks - 1) * t_frame
    elif profile.decoding_mode == "flattened_ar":
        llm_frame_ms = profile.num_codebooks * t_temp
        delay_pattern_ms = 0.0
    elif profile.decoding_mode == "parallel_no_depth":
        # Single temporal step predicts all Q codebooks independently (no depth transformer)
        llm_frame_ms = t_temp
        delay_pattern_ms = 0.0
    else:
        raise ValueError(f"Unknown decoding_mode: {profile.decoding_mode}")

    # Real-time factor (including codec compute on GPU)
    total_gpu_frame_ms = llm_frame_ms + codec_compute
    rtf = total_gpu_frame_ms / t_frame

    # Queueing buildup over `utterance_s` if RTF > 1.0 (G/D/1 unstable fluid queue)
    if rtf > 1.0:
        queue_buildup_ms = (rtf - 1.0) * (profile.utterance_s * 1000.0)
    else:
        queue_buildup_ms = 0.0

    # Gamma-distributed network jitter (shape k = (mean/std)^2, scale theta = std^2/mean)
    if profile.net_jitter_std_ms > 0.0 and profile.net_jitter_mean_ms > 0.0:
        k_shape = (profile.net_jitter_mean_ms / profile.net_jitter_std_ms) ** 2
        theta_scale = (profile.net_jitter_std_ms ** 2) / profile.net_jitter_mean_ms
        jitter_samples = rng.gamma(shape=k_shape, scale=theta_scale, size=n_packets)
    else:
        jitter_samples = np.zeros(n_packets, dtype=np.float64)

    # Adaptive jitter buffer sized to target quantile (e.g. p95)
    jb_ms = float(np.quantile(jitter_samples, profile.jitter_buf_quantile))
    # Packets arriving later than jb_ms cause playout underrun/glitch
    underrun_rate_pct = float(100.0 * np.mean(jitter_samples > jb_ms))

    # Effective network + playout delay per packet:
    # packets arriving before jb_ms wait until jb_ms; late packets incur their actual jitter
    net_plus_jb = profile.net_rtt_base_ms + np.maximum(jb_ms, jitter_samples)

    # Mild GPU compute variance (+-5% Gaussian jitter clipped >= 0.85x)
    gpu_jitter = np.clip(rng.normal(1.0, 0.05, size=n_packets), 0.85, 1.25)
    compute_samples = total_gpu_frame_ms * gpu_jitter

    # If RTF > 1, packets spread across the utterance experience linearly growing queue delay
    if rtf > 1.0:
        q_samples = np.linspace(0.0, queue_buildup_ms, n_packets)
    else:
        q_samples = np.zeros(n_packets, dtype=np.float64)

    # Total Mouth-to-Ear (M2E) latency distribution:
    # T_frame (framing accumulation) + lookahead + delay_pattern + GPU compute + net_RTT + JB + queue
    m2e_samples = t_frame + lookahead_total + delay_pattern_ms + compute_samples + net_plus_jb + q_samples

    p50 = float(np.quantile(m2e_samples, 0.50))
    p95 = float(np.quantile(m2e_samples, 0.95))
    p99 = float(np.quantile(m2e_samples, 0.99))

    return DuplexSimResult(
        profile_name=profile.name,
        frame_rate_hz=profile.frame_rate_hz,
        num_codebooks=profile.num_codebooks,
        decoding_mode=profile.decoding_mode,
        frame_stride_ms=t_frame,
        lookahead_total_ms=lookahead_total,
        codec_compute_ms=codec_compute,
        llm_compute_per_frame_ms=llm_frame_ms,
        delay_pattern_ms=delay_pattern_ms,
        net_rtt_base_ms=profile.net_rtt_base_ms,
        jitter_buffer_ms=jb_ms,
        rtf=rtf,
        queue_buildup_5s_ms=queue_buildup_ms,
        m2e_p50_ms=p50,
        m2e_p95_ms=p95,
        m2e_p99_ms=p99,
        underrun_rate_pct=underrun_rate_pct,
        passes_300ms_slo_p95=(p95 <= 300.0 and rtf < 1.0),
        passes_200ms_stretch_p50=(p50 <= 200.0 and rtf < 1.0),
    )


def default_duplex_profiles() -> list[DuplexProfile]:
    """Canonical suite of promising and [NOT PROMISING] full-duplex streaming configs."""
    return [
        # 1. [PROMISING] Mimi 12.5 Hz / Q=8 + Moshi Depth Transformer (tau=0, causal)
        DuplexProfile(
            name="mimi_12.5hz_q8_depth_tau0_causal",
            frame_rate_hz=12.5,
            num_codebooks=8,
            decoding_mode="depth_tau0",
            enc_lookahead_ms=0.0,
            voc_lookahead_ms=0.0,
        ),
        # 2. [PROMISING] Mimi 12.5 Hz / Q=8 + Moshi Depth Transformer (tau=1 acoustic delay, causal)
        DuplexProfile(
            name="mimi_12.5hz_q8_depth_tau1_causal",
            frame_rate_hz=12.5,
            num_codebooks=8,
            decoding_mode="depth_tau1",
            enc_lookahead_ms=0.0,
            voc_lookahead_ms=0.0,
        ),
        # 3. [PROMISING] Hybrid 25 Hz / Q=8 + Moshi Depth Transformer (tau=0, 40 ms stride -> <150 ms M2E!)
        DuplexProfile(
            name="hybrid_25hz_q8_depth_tau0_causal",
            frame_rate_hz=25.0,
            num_codebooks=8,
            decoding_mode="depth_tau0",
            enc_lookahead_ms=0.0,
            voc_lookahead_ms=0.0,
        ),
        # 4. [PROMISING] DAC 50 Hz / Q=8 + Moshi Depth Transformer (tau=0, low stride but 4x KV!)
        DuplexProfile(
            name="dac_50hz_q8_depth_tau0_causal",
            frame_rate_hz=50.0,
            num_codebooks=8,
            decoding_mode="depth_tau0",
            enc_lookahead_ms=0.0,
            voc_lookahead_ms=0.0,
        ),
        # 5. [MIXED] Mimi 12.5 Hz / Q=8 Flattened AR (B=1 feasible, high compute & 8x KV)
        DuplexProfile(
            name="mimi_12.5hz_q8_flattened_ar_b1",
            frame_rate_hz=12.5,
            num_codebooks=8,
            decoding_mode="flattened_ar",
            batch_size=1,
        ),
        # 6. [NOT PROMISING] 75 Hz x 9 Flattened AR (675 tok/s -> RTF > 3x, queue explosion!)
        DuplexProfile(
            name="encodec_dac_75hz_q9_flattened_ar",
            frame_rate_hz=75.0,
            num_codebooks=9,
            decoding_mode="flattened_ar",
            batch_size=1,
        ),
        # 7. [NOT PROMISING] 50 Hz x 8 Flattened AR (400 tok/s -> RTF > 2x, queue explosion!)
        DuplexProfile(
            name="dac_50hz_q8_flattened_ar",
            frame_rate_hz=50.0,
            num_codebooks=8,
            decoding_mode="flattened_ar",
            batch_size=1,
        ),
        # 8. [NOT PROMISING] Non-causal Encoder/Vocoder Lookahead (160 ms total lookahead)
        DuplexProfile(
            name="mimi_12.5hz_q8_noncausal_lookahead_160ms",
            frame_rate_hz=12.5,
            num_codebooks=8,
            decoding_mode="depth_tau1",
            enc_lookahead_ms=80.0,
            voc_lookahead_ms=80.0,
        ),
        # 9. [NOT PROMISING] MusicGen Linear Delay Pattern (Delta_q = q) at 12.5 Hz / Q=8 (+560 ms!)
        DuplexProfile(
            name="mimi_12.5hz_q8_musicgen_linear_delay",
            frame_rate_hz=12.5,
            num_codebooks=8,
            decoding_mode="musicgen_linear",
            enc_lookahead_ms=0.0,
            voc_lookahead_ms=0.0,
        ),
        # 10. [NOT PROMISING — quality failure] Zero-Delay Parallel No-Depth (fast M2E, broken audio)
        DuplexProfile(
            name="mimi_12.5hz_q8_parallel_no_depth",
            frame_rate_hz=12.5,
            num_codebooks=8,
            decoding_mode="parallel_no_depth",
            enc_lookahead_ms=0.0,
            voc_lookahead_ms=0.0,
        ),
    ]
