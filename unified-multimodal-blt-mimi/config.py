"""Configuration, hardware roofline parameters, and benchmark regimes for UniDyn-TokenFree."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class BackboneSpec:
    """7B GQA multimodal global backbone + auxiliary codec/local specs (BF16)."""

    name: str = "UniDyn-7B-GQA"
    num_layers: int = 32
    d_model: int = 4096
    d_ff: int = 11008
    num_heads: int = 32
    num_kv_heads: int = 8  # GQA-4
    head_dim: int = 128
    dtype_bytes: int = 2  # BF16
    backbone_params: float = 6.74e9  # Non-embedding backbone params
    bpe_vocab_size: int = 128_000
    bpe_bytes_per_token: float = 4.2
    local_enc_dec_flops_per_byte: float = 2.0 * 180e6  # Lightweight BLT local enc+dec
    depth_transformer_params: float = 180e6  # Moshi Depth Transformer
    vit_dim: int = 1024
    vit_patches_per_frame: int = 576  # 24x24
    gop_size: int = 16

    @property
    def kv_bytes_per_token(self) -> int:
        """Exact BF16 KV cache bytes per global-backbone token across all layers."""
        # 2 (K and V) * L * H_kv * d_h * dtype_bytes
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes

    @property
    def vit_raw_bytes_per_token(self) -> int:
        """Raw FP16 ViT embedding bytes per visual patch."""
        return self.vit_dim * self.dtype_bytes

    @property
    def pre_llm_offload_ratio(self) -> float:
        """Exact ratio of full LLM KV bytes to raw ViT embedding bytes (64.0x)."""
        return self.kv_bytes_per_token / self.vit_raw_bytes_per_token


@dataclass(frozen=True)
class HardwareSpec:
    """H100 SXM5 effective roofline parameters."""

    name: str = "H100-SXM5-80GB"
    eff_hbm_bw_gb_s: float = 2680.0  # Effective HBM3 BW (GB/s)
    peak_bf16_tflops: float = 989.0  # Dense BF16 Tensor Core peak
    mfu: float = 0.55  # Achievable prefill MFU
    wan_rtt_ms: float = 45.0
    jitter_p95_ms: float = 27.0
    duplex_slo_ms: float = 300.0

    @property
    def eff_tflops(self) -> float:
        return self.peak_bf16_tflops * self.mfu


@dataclass(frozen=True)
class ModalityConstants:
    """Grounded constants from byte-latent-tokenizer-lab, speech-codec-streaming-lab, vlm-token-pruning-lab."""

    # BLT guarded monotonic patching
    blt_min_patch: int = 3
    blt_max_patch: int = 16
    blt_rel_threshold_bits: float = 0.80
    blt_global_threshold_bits: float = 1.80  # Unguarded baseline

    # Mimi 12.5 Hz / Q=8 Split Semantic-Acoustic RVQ
    mimi_frame_hz: float = 12.5
    mimi_codebooks: int = 8
    mimi_tau_delay: int = 0
    mimi_semantic_acc: float = 0.960  # RVQ-1 phoneme probe accuracy
    mimi_no_distill_acc: float = 0.200
    mimi_bitrate_kbps: float = 1.10

    # Flattened high-rate baseline (75 Hz x 9)
    flat75_hz: float = 75.0
    flat75_q: int = 9

    # Flattened 12.5 Hz x 8 baseline (naive concat)
    flat125_hz: float = 12.5
    flat125_q: int = 8

    # ST-Submod-VLM + Rev-Delta-Paging
    st_submod_window_t: int = 4
    st_submod_landmarks: int = 160
    st_submod_delta_density: float = 0.086  # Sparse delta fraction rho_delta
    st_submod_int8_bytes: int = 1
    st_submod_fp16_bytes: int = 2
    st_submod_submod_ratio: float = 0.987  # >> 1 - 1/e = 0.6321


@dataclass(frozen=True)
class WorkloadRegime:
    """A multimodal stress regime with exact byte, audio, and video inputs."""

    name: str
    description: str
    text_bytes: int
    text_entropy_bits: float
    text_is_base64: bool
    text_utf8_multibyte_frac: float
    audio_seconds: float
    video_frames: int
    video_patches_per_frame: int
    video_fast_pan_shift: int  # patches/frame spatial shift
    video_has_transient_ocr: bool
    video_has_static_ui_icons: bool
    total_token_budget: int
    # Modality-specific fidelity parameters (utility weights & hardness)
    weight_text: float
    weight_audio: float
    weight_vision: float
    text_floor_ratio: float  # min tokens relative to guarded BLT ceiling (1 / P_max)
    audio_floor_hz: float  # min temporal Hz to stay above semantic phoneme floor
    vision_floor_ocr_frac: float  # min fraction of raw visual patches for OCR needles

    @property
    def raw_video_patches(self) -> int:
        return self.video_frames * self.video_patches_per_frame


BACKBONE = BackboneSpec()
HARDWARE = HardwareSpec()
MODALITY = ModalityConstants()

REGIMES: Dict[str, WorkloadRegime] = {
    "text_code": WorkloadRegime(
        name="text_code",
        description="Mixed prose, indented Python code, and arithmetic with short voice prompt + slides",
        text_bytes=24_576,
        text_entropy_bits=1.95,
        text_is_base64=False,
        text_utf8_multibyte_frac=0.10,
        audio_seconds=20.0,
        video_frames=8,
        video_patches_per_frame=576,
        video_fast_pan_shift=0,
        video_has_transient_ocr=True,
        video_has_static_ui_icons=True,
        total_token_budget=4200,
        weight_text=1.45,
        weight_audio=0.80,
        weight_vision=1.00,
        text_floor_ratio=1.0,
        audio_floor_hz=12.5,
        vision_floor_ocr_frac=0.04,
    ),
    "base64_audio_stream": WorkloadRegime(
        name="base64_audio_stream",
        description="High-entropy base64/hex stream (H=3.46 bits) + 60s full-duplex speech + 4 UI frames",
        text_bytes=16_384,
        text_entropy_bits=3.46,
        text_is_base64=True,
        text_utf8_multibyte_frac=0.05,
        audio_seconds=60.0,
        video_frames=4,
        video_patches_per_frame=576,
        video_fast_pan_shift=0,
        video_has_transient_ocr=False,
        video_has_static_ui_icons=True,
        total_token_budget=4800,
        weight_text=0.95,
        weight_audio=1.60,
        weight_vision=0.65,
        text_floor_ratio=1.0,
        audio_floor_hz=12.5,
        vision_floor_ocr_frac=0.03,
    ),
    "fastpan_video_ocr_speech": WorkloadRegime(
        name="fastpan_video_ocr_speech",
        description="Fast-pan 16-frame video (shift=2 patches/frame) + 1-frame transient OCR + 16s speech",
        text_bytes=4_096,
        text_entropy_bits=2.05,
        text_is_base64=False,
        text_utf8_multibyte_frac=0.22,
        audio_seconds=16.0,
        video_frames=16,
        video_patches_per_frame=576,
        video_fast_pan_shift=2,
        video_has_transient_ocr=True,
        video_has_static_ui_icons=True,
        total_token_budget=2600,
        weight_text=0.80,
        weight_audio=0.90,
        weight_vision=1.80,
        text_floor_ratio=1.0,
        audio_floor_hz=12.5,
        vision_floor_ocr_frac=0.05,
    ),
    "extreme_low_budget": WorkloadRegime(
        name="extreme_low_budget",
        description="Extreme tight global budget (B=1400 tokens) across multilingual UTF-8, 30s speech, 16-frame OCR video",
        text_bytes=12_288,
        text_entropy_bits=2.40,
        text_is_base64=False,
        text_utf8_multibyte_frac=0.45,
        audio_seconds=30.0,
        video_frames=16,
        video_patches_per_frame=576,
        video_fast_pan_shift=1,
        video_has_transient_ocr=True,
        video_has_static_ui_icons=True,
        total_token_budget=1400,
        weight_text=1.15,
        weight_audio=1.10,
        weight_vision=1.45,
        text_floor_ratio=1.0,
        audio_floor_hz=8.0,  # Hard lower bound before semantic collapse
        vision_floor_ocr_frac=0.026,
    ),
}
