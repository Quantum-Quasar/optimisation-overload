#!/usr/bin/env python3
"""Programmatic Cross-Lab Graveyard Meta-Analysis v2 Extractor (Waves 1-23).

Parses all 108 committed labs in `optimisation-overload` (both `knowledge/ledgers/*.md`
and `*/claim.json`), extracts every structured/legacy graveyard dead end and
`[NOT PROMISING]` pathway verdict row, classifies each dead end into 9 Universal
Failure Archetypes (A1-A9) and 7 Hardware/System Tiers with exact integer partition
completeness, implements `Graveyard-Guard v2` (`score_graveyard_risk_v2`) enforcing
15 Universal Quantitative `breaks_at` Laws (L1-L15), and writes
`graveyard-meta-analysis-v2/graveyard_catalog_v2.json`.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
CATALOG_PATH = OUT_DIR / "graveyard_catalog_v2.json"

SELF_SLUG = "graveyard-meta-analysis-v2"

# Exact Wave 1-23 assignment for all 108 committed labs grounded in knowledge/INDEX.md
LAB_WAVE_MAP: dict[str, str] = {
    # Wave 1 (Foundational Loop 1/2)
    "engram-cpu-benchmark": "Wave 1",
    "fused-topp-xgrammar": "Wave 1",
    "gemmini-subarray-dequant": "Wave 1",
    "hybrid-wand-bounds": "Wave 1",
    "mxfp4-hadamard-training": "Wave 1",
    # Wave 2
    "muon-vs-adamw-opt": "Wave 2",
    "kv-eviction-quant-lab": "Wave 2",
    "trellis-rate-distortion": "Wave 2",
    "mpk-megakernel-sched": "Wave 2",
    # Wave 3
    "agentic-cache-speculation": "Wave 3",
    "dualpipe-zbv-scheduler": "Wave 3",
    "video-sparse-attn-lab": "Wave 3",
    "rlvr-rollout-scheduling": "Wave 3",
    # Wave 4 (4 labs upgraded in Wave 10 Loop-2)
    "diloco-demo-comms": "Wave 4 (Loop-2 W10)",
    "dvfs-energy-pareto": "Wave 4 (Loop-2 W10)",
    "rabitq-seismic-retrieval": "Wave 4 (Loop-2 W10)",
    "vlm-token-pruning-lab": "Wave 4 (Loop-2 W10)",
    "cross-problem-verifier": "Wave 4",
    # Wave 5 (mla-nsa upgraded in Wave 10 Loop-2)
    "mla-nsa-attention-lab": "Wave 5 (Loop-2 W10)",
    "disaggregated-pd-routing": "Wave 5",
    "ssm-hybrid-state-routing": "Wave 5",
    "moe-ep-alltoall-overlap": "Wave 5",
    "speculative-tree-medusa-eagle": "Wave 5",
    # Wave 6
    "ttc-budget-forcing-lab": "Wave 6",
    "latent-reasoning-coconut": "Wave 6",
    "async-checkpoint-recovery": "Wave 6",
    "activation-checkpointing-dp": "Wave 6",
    "context-parallel-ring-attn": "Wave 6",
    # Wave 7
    "byte-latent-tokenizer-lab": "Wave 7",
    "distill-onpolicy-logit-lab": "Wave 7",
    "data-mixing-scaling-laws": "Wave 7",
    "diffusion-caching-step-distill": "Wave 7",
    "speech-codec-streaming-lab": "Wave 7",
    # Wave 8
    "tmac-lut-gemv-kernel": "Wave 8",
    "structured-linear-monarch": "Wave 8",
    "fp8-fp4-microscaling-formats": "Wave 8",
    "wafer-sram-dataflow-sim": "Wave 8",
    "randomized-sketching-svd": "Wave 8",
    # Wave 9
    "tool-graph-parallel-sched": "Wave 9",
    "neural-pde-operator-lab": "Wave 9",
    "fsm-cfg-constrained-overhead": "Wave 9",
    "multi-agent-routing-cascades": "Wave 9",
    "verifier-wave-5-to-8": "Wave 9",
    # Wave 11 (Systems & Kernel Co-Design + Lean 4)
    "cuda-persistent-warp-spec": "Wave 11",
    "kv-tiering-cxl-nvme": "Wave 11",
    "zero-fsdp-comm-overlap": "Wave 11",
    "lora-multi-tenant-serving": "Wave 11",
    "quantized-comm-collectives": "Wave 11",
    # Wave 12 (Math & Algorithmic Frontiers + Lean 4)
    "fast-matmul-practical-crossover": "Wave 12",
    "subquadratic-kernel-attn": "Wave 12",
    "optimal-transport-routing": "Wave 12",
    "second-order-kfac-shampoo": "Wave 12",
    "sparse-training-rigl-24": "Wave 12",
    # Wave 13 (E2E Stack Simulators & Verifier + Lean 4)
    "e2e-inference-stack-sim": "Wave 13",
    "e2e-training-stack-sim": "Wave 13",
    "e2e-agentic-rag-stack-sim": "Wave 13",
    "e2e-rlvr-posttrain-sim": "Wave 13",
    "verifier-wave-9-to-12": "Wave 13",
    # Wave 14 (Meta-Synthesis, Audit v2 & Master Verifier)
    "final-verifier-all-labs": "Wave 14",
    "graveyard-meta-analysis": "Wave 14",
    "primitives-library-audit": "Wave 14",
    "composition-conflict-solver": "Wave 14",
    "audit-v2-synthesis": "Wave 14",
    # Wave 15 (Frontier I)
    "fp4-hybrid-bwd-quant": "Wave 15",
    "blackwell-tmem-megakernel": "Wave 15",
    "sub-1k-exact-sparse-attn": "Wave 15",
    "noniid-wan-diloco-byzantine": "Wave 15",
    "async-rlvr-beyond-tau2": "Wave 15",
    # Wave 16 (Frontier II)
    "soap-ddt24-codesign": "Wave 16",
    "cxl3-learned-kv-fabric": "Wave 16",
    "lean4-ieee754-fp-bounds": "Wave 16",
    "online-conformal-agent-ood": "Wave 16",
    "unified-byte-audio-vlm": "Wave 16",
    # Wave 17 (2027+ Silicon & Systems)
    "fp4-nvlink5-moe-alltoall": "Wave 17",
    "photonic-optical-interconnect-sim": "Wave 17",
    "memory-centric-pim-hbm4-sim": "Wave 17",
    "speculative-kv-compress-coopt": "Wave 17",
    "energy-carbon-aware-fleet-sched": "Wave 17",
    # Wave 18 (2027+ Algorithmic & Privacy)
    "diffusion-llm-parallel-decode": "Wave 18",
    "test-time-training-ttt-layers": "Wave 18",
    "verifier-free-selfplay-rlvr": "Wave 18",
    "continual-lora-merging-catastrophe": "Wave 18",
    "zero-overhead-privacy-teellm": "Wave 18",
    # Wave 19 (Compiler, Memory Hierarchy & Arithmetic Kernels)
    "mlir-triton-autotune-search": "Wave 19",
    "dynamic-shape-ragged-compiler": "Wave 19",
    "sparse-kv-paged-attention-v4": "Wave 19",
    "zero-copy-rdma-gpudirect-async": "Wave 19",
    "fp6-int3-weight-dequant-lut": "Wave 19",
    # Wave 20 (Embodied, World Models & Multimodal)
    "world-model-video-rollout-sim": "Wave 20",
    "vla-robotics-realtime-control": "Wave 20",
    "4d-gaussian-splat-neural-render": "Wave 20",
    "audio-duplex-interrupt-bargein": "Wave 20",
    "multimodal-rag-video-indexing": "Wave 20",
    # Wave 21 (Scaling, Curriculum, Post-Training & Agent Memory)
    "inference-optimal-chinchilla-v2": "Wave 21",
    "synthetic-data-curriculum-bandits": "Wave 21",
    "preference-opt-dpo-ipo-grpo-math": "Wave 21",
    "mechanistic-pruning-circuit-distill": "Wave 21",
    "long-horizon-agent-memory-gc": "Wave 21",
    # Wave 22 (Reliability, Thermal, Fleet & ZNS Storage)
    "silent-data-corruption-sdc-guard": "Wave 22",
    "cooling-liquid-thermal-throttling": "Wave 22",
    "heterogeneous-gpu-fleet-serving": "Wave 22",
    "spot-preemptible-training-mdp": "Wave 22",
    "nvme-zns-cxl-checkpoint-tiering": "Wave 22",
    # Wave 23 (Ultra-Long Context, SciAI, Formal & Speculative Trees)
    "million-token-prefill-chunk-cp": "Wave 23",
    "graph-transformer-sparse-kernels": "Wave 23",
    "alphafold-triangle-attn-opt": "Wave 23",
    "formal-lean4-tactic-search-ttc": "Wave 23",
    "causal-speculative-verification-tree": "Wave 23",
}

assert len(LAB_WAVE_MAP) == 108, f"Expected 108 labs, got {len(LAB_WAVE_MAP)}"

ARCHETYPES_V2: dict[str, str] = {
    "A1_ROOFLINE_BW_LATENCY": "Roofline / Bandwidth-Latency / Bit-Packing & Dispatch Inversion",
    "A2_NUMERICAL_PRECISION": "Numerical Precision / Outlier / Cancellation / IEEE-754 Collapse",
    "A3_CAPACITY_CLIFF": "Register / TMEM / SMEM / HBM / ZNS-Storage & Sub-Page Capacity Cliff",
    "A4_INFORMATION_LOSS": "Irreversible Information / Needle / Tail / Circuit Loss",
    "A5_COMM_SYNC_STALENESS": "Communication / Staleness / Synchronization & Collective Wall",
    "A6_DESTRUCTIVE_COMPOSITION": "Destructive Cross-Layer Composition / Multi-Stage Compounding",
    "A7_ALGORITHMIC_ASYMPTOTIC": "Algorithmic Asymptotic / Galactic Constant / Compiler-Search Trap",
    "A8_THERMAL_POWER_SECURITY": "Thermal / Power / Carbon / Privacy-TEE & Reliability (SDC/Preemption) Wall",
    "A9_ONLINE_DRIFT_COLLAPSE": "Online OOD Drift / Continual Merging / Self-Play & Reward Collapse",
}

ARCHETYPE_RULES_V2: list[tuple[str, list[str]]] = [
    (
        "A8_THERMAL_POWER_SECURITY",
        [
            r"prochot", r"thermal", r"coolant", r"manifold", r"liquid[- ]cool", r"air[- ]cool",
            r"saddle[- ]node", r"breaker", r"slew rate", r"\bkw/rack\b", r"\bdvfs\b",
            r"energy inversion", r"race[- ]to[- ]idle", r"carbon", r"gco2", r"embodied",
            r"power cap", r"static power", r"\bjoule", r"\bwatt",
            r"\btee\b", r"confidential", r"aes[- ]?256", r"aes[- ]?gcm", r"bounce[- ]buffer",
            r"attestation", r"\bfhe\b", r"ckks", r"homomorphic", r"merkle", r"privacy",
            r"\bsdc\b", r"silent data corruption", r"\babft\b", r"checksum", r"bit[- ]?flip",
            r"preempt", r"spot[- ]instance", r"eviction.*mdp", r"fault[- ]toleran",
        ],
    ),
    (
        "A9_ONLINE_DRIFT_COLLAPSE",
        [
            r"conformal", r"\bood\b", r"distribution shift", r"\baci\b", r"split[- ]crc",
            r"continual", r"catastrophic forgetting", r"forgetting", r"lora.*merg",
            r"task arithmetic", r"\bdare\b", r"subspace saturation", r"null[- ]space",
            r"self[- ]play", r"condorcet", r"proposer", r"replicator", r"mode collapse",
            r"reward.*hack", r"dpo\b", r"\bipo\b", r"\bgrpo\b", r"preference.*opt",
            r"curriculum.*bandit", r"synthetic.*collaps", r"model collapse",
            r"test[- ]time[- ]training", r"\bttt\b", r"inner learning rate", r"fast weight",
            r"agent.*memory.*gc", r"stale memory",
        ],
    ),
    (
        "A6_DESTRUCTIVE_COMPOSITION",
        [
            r"collision", r"cross[- ]layer", r"destructive", r"interference", r"stack(?:ing|ed)?\b",
            r"schema drift", r"claim\.json", r"verifier", r"backfill", r"compose", r"composition",
            r"pareto.*dominat", r"multi-stage.*cascad", r"false positive.*rate",
            r"drift.*between", r"contradict", r"audit", r"parser", r"elf binar", r"wall[- ]clock",
        ],
    ),
    (
        "A2_NUMERICAL_PRECISION",
        [
            r"\bbf16\b", r"\bfp4\b", r"\bfp8\b", r"\bfp6\b", r"\bmxfp4\b", r"\bnvfp4\b",
            r"\be2m1\b", r"\be8m0\b", r"\be3m2\b", r"\bint3\b", r"\bint4\b", r"\bint8\b",
            r"stochastic rounding", r"\bsr\b", r"\brtne\b", r"hadamard", r"ieee[- ]?754",
            r"outlier", r"cancellation", r"condition number", r"\bkappa\b", r"\\kappa",
            r"newton[- ]schulz", r"coupled[- ]newton", r"quantiz", r"underflow", r"overflow",
            r"\bnan\b", r"diverge", r"exponent", r"clipping", r"sqnr", r"perplexity",
            r"precision", r"fp16.*instab", r"rounding", r"numerical", r"variance.*explod",
            r"bias\^?2", r"catastrophic",
        ],
    ),
    (
        "A3_CAPACITY_CLIFF",
        [
            r"register", r"\b168[- ]reg", r"setmaxnreg", r"\btmem\b", r"tcgen05",
            r"\bsmem\b", r"shared memory", r"bank[- ]conflict", r"ring[- ]buffer",
            r"\boom\b", r"out of memory", r"\bhbm\b.*(?:cap|oom|limit|exhaust|exceed|gb|gib)",
            r"\bsram\b.*(?:cap|spill|overflow|limit|exhaust)", r"\bl2\b.*(?:thrash|miss|cap|spill)",
            r"\bnvme\b", r"\bzns\b", r"\bwaf\b", r"open[- ]zone", r"write[- ]amplif", r"\bftl\b",
            r"\biops\b", r"4\s*kb", r"\bcxl\b", r"tiering", r"swap", r"spilling",
            r"zombie[- ]page", r"fragmentation", r"superpage", r"page[- ]table", r"sub[- ]page",
            r"kronecker.*(?:gb|oom|state)", r"capacity cliff", r"memory footprint", r"working set",
            r"228\s*kb", r"65536", r"wafer.*sram", r"kv.*(?:cap|oom|budget|overflow)", r"page.*fault",
            r"cuda graph.*(?:budget|oom|gb)",
        ],
    ),
    (
        "A5_COMM_SYNC_STALENESS",
        [
            r"staleness", r"\\tau", r"straggler", r"allreduce", r"all[- ]?to[- ]?all", r"allgather",
            r"reduce[- ]?scatter", r"ring[- ]attn", r"context parallel", r"pipeline bubble",
            r"synchronization", r"\bsync\b", r"barrier", r"\bwan\b", r"\brtt\b", r"nccl", r"nvlink",
            r"infiniband", r"pcie", r"rdma", r"gpudirect", r"photonic", r"optical", r"ocs\b",
            r"comm(?:unication)?.*(?:wall|bound|overhead|bottleneck)",
            r"async.*rl", r"off[- ]policy", r"importance sampling", r"ess\b", r"diloco",
            r"byzantine", r"non[- ]?iid", r"fsdp", r"zero[- ]?3", r"checkpoint.*stall",
            r"recovery.*overhead", r"disaggregat", r"transfer.*latency", r"bubble",
            r"load imbal", r"tail latency", r"collective", r"heterogeneous.*fleet",
        ],
    ),
    (
        "A4_INFORMATION_LOSS",
        [
            r"needle", r"\bniah\b", r"evict", r"kv.*evict", r"token prun", r"compaction",
            r"prefix.*compact", r"recall", r"hallucinat", r"semantic.*(?:loss|collaps|degrad)",
            r"tail.*(?:fact|loss|token)", r"irreversible", r"pass@1", r"accuracy.*(?:drop|collaps|degrad)",
            r"distill.*(?:collaps|mode|loss)", r"codec", r"bitrate", r"audio.*quality", r"wer\b",
            r"psnr", r"fid\b", r"ssim", r"caching.*(?:degrad|artifact|drift)", r"latent.*reason",
            r"coconut", r"byte[- ]latent", r"patch.*bound", r"data mix",
            r"routing.*accuracy", r"cascade.*(?:miss|error|drop)", r"state.*(?:collaps|decay|forget)",
            r"ssm", r"mamba", r"recall@", r"truncat", r"lossy", r"circuit", r"mechanistic.*prun",
            r"barge[- ]?in", r"duplex", r"video.*rollout", r"world[- ]model", r"vla", r"gaussian[- ]splat",
        ],
    ),
    (
        "A7_ALGORITHMIC_ASYMPTOTIC",
        [
            r"strassen", r"winograd", r"fast matmul", r"galactic", r"crossover", r"asymptotic",
            r"\brigl\b", r"unstructured spars", r"2:4 spars", r"monarch", r"butterfly", r"kronecker",
            r"subquadratic", r"kernel attn", r"performer", r"random feature", r"linear attention",
            r"sinkhorn", r"optimal transport", r"sketch(?:ing)?", r"svd\b", r"low[- ]rank",
            r"neural pde", r"fno\b", r"spectral", r"shampoo", r"k[- ]?fac", r"second[- ]order",
            r"muon", r"newton", r"trellis", r"wand\b", r"rabitq", r"seismic", r"big[- ]?o",
            r"o\(n", r"constant factor", r"dense.*gemm.*beats", r"cublas", r"autotune",
            r"mlir", r"search space", r"chinchilla", r"scaling law", r"tactic search",
            r"triangle[- ]attn", r"graph[- ]transformer",
        ],
    ),
    (
        "A1_ROOFLINE_BW_LATENCY",
        [
            r"roofline", r"bandwidth", r"memory[- ]bound", r"compute[- ]bound", r"ridge point",
            r"arithmetic intensity", r"overhead.*exceed", r"dequant", r"lut\b", r"t[- ]?mac",
            r"bit[- ]?pack", r"straddle", r"non[- ]power[- ]of[- ]two", r"pow2", r"ragged",
            r"recompile", r"compile[- ]storm", r"jit\b",
            r"fsm\b", r"cfg\b", r"xgrammar", r"constrained", r"top[- ]?p", r"engram", r"simd",
            r"avx", r"gemmini", r"systolic", r"lora", r"multi[- ]tenant", r"sgmv", r"bgmv",
            r"megakernel", r"launch overhead", r"latency", r"throughput", r"tflops",
            r"h20\b", r"speculat", r"tree.*verif", r"draft.*model", r"budget forcing",
            r"tool[- ]graph", r"small[- ]batch", r"decode", r"prefill", r"\bpim\b", r"hbm4",
        ],
    ),
]

HARDWARE_TIER_RULES_V2: list[tuple[str, list[str]]] = [
    ("Thermal/Power/Facility/TEE", [r"prochot", r"thermal", r"coolant", r"manifold", r"carbon", r"gco2", r"dvfs", r"power", r"energy", r"watt", r"joule", r"\btee\b", r"aes[- ]?256", r"aes[- ]?gcm", r"bounce[- ]buffer", r"attestation", r"\bfhe\b", r"\bsdc\b", r"preempt", r"spot"]),
    ("GPU-SM/Registers/TMEM/SMEM", [r"register", r"\btmem\b", r"tcgen05", r"smem", r"shared memory", r"bank[- ]conflict", r"warp", r"wgmma", r"tma\b", r"tensor core", r"setmaxnreg", r"megakernel", r"persistent", r"occupancy", r"cuda", r"triton", r"bit[- ]?pack", r"straddle"]),
    ("GPU-HBM/Memory", [r"\bhbm\b", r"hbm4", r"\bpim\b", r"\bkv\b", r"oom", r"memory[- ]bound", r"bandwidth", r"activation checkpoint", r"lora", r"kronecker.*gb", r"sram.*spill", r"zombie[- ]page", r"superpage", r"page[- ]table"]),
    ("Interconnect/Network", [r"nvlink", r"infiniband", r"pcie", r"\bwan\b", r"\brtt\b", r"rdma", r"gpudirect", r"photonic", r"optical", r"allreduce", r"all[- ]?to[- ]?all", r"ring[- ]attn", r"collective", r"nccl", r"fsdp", r"zero[- ]?3", r"diloco", r"pipeline", r"disaggregat"]),
    ("Storage/CXL/ZNS/NVMe", [r"\bnvme\b", r"\bzns\b", r"\bwaf\b", r"open[- ]zone", r"\bftl\b", r"\bcxl\b", r"\biops\b", r"checkpoint.*(?:disk|storage|ssd|nvme)", r"tiering", r"4\s*kb"]),
    ("CPU/SIMD/ASIC/Wafer", [r"\bcpu\b", r"\bavx", r"\bsimd\b", r"gemmini", r"systolic", r"wafer", r"\bsram\b", r"t[- ]?mac", r"\blut\b", r"engram"]),
    ("Algorithmic/Numerical/Model", [r"bf16", r"fp4", r"fp6", r"fp8", r"mxfp4", r"hadamard", r"kappa", r"strassen", r"rigl", r"staleness", r"needle", r"distill", r"codec", r"pde", r"sinkhorn", r"sketch", r"monarch", r"fsm", r"cfg", r"verifier", r"schema", r"conformal", r"ood", r"self[- ]play", r"ttt", r"dpo", r"grpo"]),
]


def classify_archetype_v2(text: str, kind: str, lab: str) -> str:
    """Deterministically classify a dead end into one of the 9 Universal Failure Archetypes."""
    blob = f"{lab} {kind} {text}".lower()
    scores: dict[str, int] = {}
    for arch, patterns in ARCHETYPE_RULES_V2:
        score = 0
        for pat in patterns:
            if re.search(pat, blob):
                score += 1
        scores[arch] = score

    # Strong structural tie-breakers based on explicit ledger `kind` or lab domain
    if lab in {
        "cooling-liquid-thermal-throttling",
        "energy-carbon-aware-fleet-sched",
        "dvfs-energy-pareto",
        "zero-overhead-privacy-teellm",
        "silent-data-corruption-sdc-guard",
        "spot-preemptible-training-mdp",
    } and scores["A8_THERMAL_POWER_SECURITY"] > 0:
        scores["A8_THERMAL_POWER_SECURITY"] += 3

    if lab in {
        "online-conformal-agent-ood",
        "continual-lora-merging-catastrophe",
        "verifier-free-selfplay-rlvr",
        "preference-opt-dpo-ipo-grpo-math",
        "synthetic-data-curriculum-bandits",
        "long-horizon-agent-memory-gc",
    } and scores["A9_ONLINE_DRIFT_COLLAPSE"] > 0:
        scores["A9_ONLINE_DRIFT_COLLAPSE"] += 3

    if lab in {
        "cross-problem-verifier",
        "verifier-wave-5-to-8",
        "verifier-wave-9-to-12",
        "final-verifier-all-labs",
        "graveyard-meta-analysis",
        "primitives-library-audit",
        "composition-conflict-solver",
        "audit-v2-synthesis",
    }:
        scores["A6_DESTRUCTIVE_COMPOSITION"] += 3

    if lab in {
        "nvme-zns-cxl-checkpoint-tiering",
        "kv-tiering-cxl-nvme",
        "cxl3-learned-kv-fabric",
        "blackwell-tmem-megakernel",
        "sparse-kv-paged-attention-v4",
    } and scores["A3_CAPACITY_CLIFF"] > 0:
        scores["A3_CAPACITY_CLIFF"] += 2

    if lab in {"mxfp4-hadamard-training", "fp8-fp4-microscaling-formats", "fp4-hybrid-bwd-quant", "lean4-ieee754-fp-bounds"} and scores["A2_NUMERICAL_PRECISION"] > 0:
        scores["A2_NUMERICAL_PRECISION"] += 2

    if lab in {"fast-matmul-practical-crossover", "sparse-training-rigl-24", "subquadratic-kernel-attn", "structured-linear-monarch"} and scores["A7_ALGORITHMIC_ASYMPTOTIC"] > 0:
        scores["A7_ALGORITHMIC_ASYMPTOTIC"] += 2

    if kind == "overhead_exceeds_gain" and scores["A1_ROOFLINE_BW_LATENCY"] > 0 and scores["A8_THERMAL_POWER_SECURITY"] == 0:
        scores["A1_ROOFLINE_BW_LATENCY"] += 2

    best_arch = max(scores.items(), key=lambda kv: kv[1])
    if best_arch[1] == 0:
        if kind == "hardware_wall":
            return "A3_CAPACITY_CLIFF"
        if kind in {"overhead_exceeds_gain", "regime_inversion"}:
            return "A1_ROOFLINE_BW_LATENCY"
        if kind == "known_barrier":
            return "A7_ALGORITHMIC_ASYMPTOTIC"
        return "A1_ROOFLINE_BW_LATENCY"
    return best_arch[0]


def classify_hardware_tier_v2(text: str, lab: str) -> str:
    """Classify the primary hardware/system tier where the failure manifests."""
    blob = f"{lab} {text}".lower()
    best_tier = "Algorithmic/Numerical/Model"
    best_score = 0
    for tier, patterns in HARDWARE_TIER_RULES_V2:
        score = sum(1 for pat in patterns if re.search(pat, blob))
        if score > best_score:
            best_score = score
            best_tier = tier
    return best_tier


def infer_kind_for_legacy_bullet(text: str) -> str:
    """Infer canonical `kind` for Wave 1-3 legacy bulleted Dead Ends."""
    low = text.lower()
    if any(w in low for w in ["h20", "register", "smem", "oom", "bandwidth", "nvme", "sram", "capacity"]):
        return "hardware_wall"
    if any(w in low for w in ["overhead", "slower", "cost", "1.01×", "1.02×", "0.68×"]):
        return "overhead_exceeds_gain"
    if any(w in low for w in ["inversion", "worse", "worsening", "degrad", "collaps", "drops"]):
        return "regime_inversion"
    if any(w in low for w in ["counterexample", "falsified"]):
        return "counterexample"
    return "known_barrier"


def extract_numeric_thresholds(text: str) -> list[str]:
    """Extract quantitative thresholds (numbers with units, inequalities, multipliers)."""
    pats = re.findall(
        r"(?:[<>≤≥]=?\s*\d+(?:\.\d+)?(?:\s*(?:%|×|x|KB|KiB|MB|MiB|GB|GiB|TB|ms|us|µs|s|ns|C|°C|kW|W|TFLOPS|TOPS|FLOP/byte|regs?|bits?|K|M|B))?|"
        r"\d+(?:\.\d+)?\s*(?:%|×|x|KB|KiB|MB|MiB|GB|GiB|TB|ms|us|µs|C|°C|kW|TFLOPS|TOPS|FLOP/byte|regs?|IOPS|K\b|M\b)|"
        r"10\^\{?-?\d+\}?|1e-?\d+)",
        text,
    )
    seen: set[str] = set()
    out: list[str] = []
    for p in pats:
        p = p.strip()
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out[:8]


def parse_ledger(ledger_path: Path) -> dict[str, Any]:
    """Parse a single ledger markdown file."""
    slug = ledger_path.stem
    txt = ledger_path.read_text(encoding="utf-8")

    audit_match = re.search(r"\*\*Audit Section(?:\(s\))?:\*\*\s*(.+)", txt)
    audit_section = audit_match.group(1).strip().strip("`") if audit_match else "Unknown"

    verdict_counts: Counter[str] = Counter()
    not_promising_table_rows: list[dict[str, str]] = []
    for line in txt.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue
        verdict_cell = cells[1]
        if "NOT PROMISING" in verdict_cell or "NOT_PROMISING" in verdict_cell:
            verdict_counts["NOT_PROMISING"] += 1
            not_promising_table_rows.append(
                {
                    "pathway": cells[0],
                    "verdict": "NOT_PROMISING",
                    "result": cells[2] if len(cells) > 2 else "",
                    "exact": cells[3] if len(cells) > 3 else "",
                    "why_regime_limit": cells[4] if len(cells) > 4 else "",
                }
            )
        elif "[PROMISING]" in verdict_cell or "`PROMISING`" in verdict_cell:
            verdict_counts["PROMISING"] += 1
        elif "[MIXED]" in verdict_cell or "`MIXED`" in verdict_cell:
            verdict_counts["MIXED"] += 1

    m = re.search(r"^##\s+(?:Structured Graveyard|Dead Ends).*$", txt, re.M | re.I)
    graveyard_entries: list[dict[str, Any]] = []
    section_format = "none"
    if m:
        rest = txt[m.end() :]
        next_h2 = re.search(r"^##\s+", rest, re.M)
        sec = rest[: next_h2.start()] if next_h2 else rest

        kind_splits = list(
            re.finditer(
                r"(?m)^-\s+(?:\*\*`?kind`?:?\*\*|`kind`\s*:|kind\s*:)\s*`?([a-zA-Z0-9_\- /|]+)`?",
                sec,
                re.I,
            )
        )
        if kind_splits:
            section_format = "structured_5field"
            for idx, km in enumerate(kind_splits):
                start = km.start()
                end = kind_splits[idx + 1].start() if idx + 1 < len(kind_splits) else len(sec)
                block = sec[start:end].strip()
                raw_kind = km.group(1).strip().lower().split()[0].strip("`*.,;:")

                def _field(name: str) -> str:
                    fm = re.search(
                        rf"(?m)^\s*-\s+(?:\*\*`?{name}`?:?\*\*|`{name}`\s*:|{name}\s*:)\s*(.+)$",
                        block,
                        re.I,
                    )
                    return fm.group(1).strip() if fm else ""

                strategy = _field("strategy")
                breaks_at = _field("breaks_at")
                salvage = _field("salvage")
                closeness = _field("closeness")
                combined = f"{strategy} {breaks_at} {salvage} {closeness}"
                arch = classify_archetype_v2(combined, raw_kind, slug)
                hw_tier = classify_hardware_tier_v2(combined, slug)
                graveyard_entries.append(
                    {
                        "lab": slug,
                        "wave": LAB_WAVE_MAP.get(slug, "Unknown"),
                        "audit_section": audit_section,
                        "format": "structured_5field",
                        "kind": raw_kind,
                        "strategy": strategy,
                        "breaks_at": breaks_at,
                        "salvage": salvage,
                        "closeness": closeness,
                        "archetype": arch,
                        "archetype_name": ARCHETYPES_V2[arch],
                        "hardware_tier": hw_tier,
                        "thresholds": extract_numeric_thresholds(breaks_at or combined),
                    }
                )
        else:
            section_format = "legacy_bullet"
            bullets = re.findall(r"(?m)^-\s+(.+)$", sec)
            for b in bullets:
                b_clean = b.strip()
                if not b_clean:
                    continue
                tm = re.match(r"^\*\*(.+?):\*\*\s*(.+)$", b_clean)
                if tm:
                    strategy = tm.group(1).strip()
                    breaks_at = tm.group(2).strip()
                else:
                    strategy = b_clean[:100]
                    breaks_at = b_clean
                kind = infer_kind_for_legacy_bullet(b_clean)
                arch = classify_archetype_v2(b_clean, kind, slug)
                hw_tier = classify_hardware_tier_v2(b_clean, slug)
                graveyard_entries.append(
                    {
                        "lab": slug,
                        "wave": LAB_WAVE_MAP.get(slug, "Unknown"),
                        "audit_section": audit_section,
                        "format": "legacy_bullet",
                        "kind": kind,
                        "strategy": strategy,
                        "breaks_at": breaks_at,
                        "salvage": "",
                        "closeness": "",
                        "archetype": arch,
                        "archetype_name": ARCHETYPES_V2[arch],
                        "hardware_tier": hw_tier,
                        "thresholds": extract_numeric_thresholds(breaks_at),
                    }
                )

    return {
        "lab": slug,
        "wave": LAB_WAVE_MAP.get(slug, "Unknown"),
        "audit_section": audit_section,
        "section_format": section_format,
        "ledger_verdict_counts": dict(verdict_counts),
        "not_promising_table_rows": not_promising_table_rows,
        "graveyard_entries": graveyard_entries,
    }


def parse_claim_json(claim_path: Path) -> dict[str, Any]:
    """Parse a lab's claim.json (supports both canonical `claims` and legacy `verified_claims`)."""
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    claims_list = data.get("claims") or []
    verified_list = data.get("verified_claims") or []
    dead_ends_list = data.get("dead_ends_falsified") or []

    verdict_counts: Counter[str] = Counter()
    not_promising_claims: list[dict[str, Any]] = []

    for c in claims_list:
        v = str(c.get("verdict") or c.get("status") or "UNKNOWN").upper()
        verdict_counts[v] += 1
        if "NOT" in v and "PROMISING" in v:
            not_promising_claims.append(
                {
                    "id": c.get("id", ""),
                    "pathway": c.get("pathway", ""),
                    "verdict": v,
                    "metric": c.get("metric", ""),
                    "regime": c.get("regime", ""),
                }
            )

    for c in verified_list:
        if isinstance(c, dict):
            v = str(c.get("verdict") or c.get("status") or "").upper()
            if v:
                verdict_counts[v] += 1
                if "NOT" in v and "PROMISING" in v:
                    not_promising_claims.append(
                        {
                            "id": c.get("id", ""),
                            "pathway": c.get("pathway") or c.get("claim") or c.get("name") or "",
                            "verdict": v,
                            "metric": str(c.get("metric") or c.get("result") or ""),
                            "regime": str(c.get("regime") or ""),
                        }
                    )

    for d in dead_ends_list:
        verdict_counts["NOT_PROMISING"] += 1
        not_promising_claims.append(
            {
                "id": "",
                "pathway": str(d),
                "verdict": "NOT_PROMISING",
                "metric": "",
                "regime": "",
            }
        )

    return {
        "schema_version": data.get("schema_version", "legacy"),
        "has_canonical_claims": "claims" in data,
        "claim_verdict_counts": dict(verdict_counts),
        "not_promising_claims": not_promising_claims,
    }


def build_catalog_v2(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run full programmatic extraction across all 108 committed labs (Waves 1-23)."""
    ledger_dir = repo_root / "knowledge" / "ledgers"
    ledger_paths = sorted(p for p in ledger_dir.glob("*.md") if p.stem in LAB_WAVE_MAP)

    labs_summary: list[dict[str, Any]] = []
    all_graveyard_entries: list[dict[str, Any]] = []
    all_np_table_rows: list[dict[str, Any]] = []
    all_np_claim_entries: list[dict[str, Any]] = []

    archetype_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    wave_counts: Counter[str] = Counter()
    wave_lab_counts: Counter[str] = Counter()
    hw_tier_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    ledger_verdicts_total: Counter[str] = Counter()
    claim_verdicts_total: Counter[str] = Counter()

    wave_archetype_matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    archetype_labs: dict[str, set[str]] = defaultdict(set)

    for lp in ledger_paths:
        slug = lp.stem
        ledger_info = parse_ledger(lp)
        claim_path = repo_root / slug / "claim.json"
        claim_info = parse_claim_json(claim_path) if claim_path.exists() else {
            "schema_version": "missing",
            "has_canonical_claims": False,
            "claim_verdict_counts": {},
            "not_promising_claims": [],
        }

        wave = ledger_info["wave"]
        wave_lab_counts[wave] += 1
        format_counts[ledger_info["section_format"]] += 1

        for k, v in ledger_info["ledger_verdict_counts"].items():
            ledger_verdicts_total[k] += v
        for k, v in claim_info["claim_verdict_counts"].items():
            claim_verdicts_total[k] += v

        for row in ledger_info["not_promising_table_rows"]:
            all_np_table_rows.append({"lab": slug, "wave": wave, **row})
        for nc in claim_info["not_promising_claims"]:
            all_np_claim_entries.append({"lab": slug, "wave": wave, **nc})

        for entry in ledger_info["graveyard_entries"]:
            all_graveyard_entries.append(entry)
            archetype_counts[entry["archetype"]] += 1
            kind_counts[entry["kind"]] += 1
            wave_counts[wave] += 1
            hw_tier_counts[entry["hardware_tier"]] += 1
            wave_archetype_matrix[wave][entry["archetype"]] += 1
            archetype_labs[entry["archetype"]].add(slug)

        labs_summary.append(
            {
                "lab": slug,
                "wave": wave,
                "audit_section": ledger_info["audit_section"],
                "section_format": ledger_info["section_format"],
                "graveyard_count": len(ledger_info["graveyard_entries"]),
                "ledger_not_promising_rows": len(ledger_info["not_promising_table_rows"]),
                "claim_not_promising_count": len(claim_info["not_promising_claims"]),
                "ledger_verdict_counts": ledger_info["ledger_verdict_counts"],
                "claim_schema_version": claim_info["schema_version"],
            }
        )

    total_graveyard = len(all_graveyard_entries)
    assert sum(archetype_counts.values()) == total_graveyard
    assert sum(kind_counts.values()) == total_graveyard
    assert sum(wave_counts.values()) == total_graveyard
    assert sum(hw_tier_counts.values()) == total_graveyard

    wave_order = [
        "Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 4 (Loop-2 W10)",
        "Wave 5", "Wave 5 (Loop-2 W10)", "Wave 6", "Wave 7", "Wave 8",
        "Wave 9", "Wave 11", "Wave 12", "Wave 13", "Wave 14",
        "Wave 15", "Wave 16", "Wave 17", "Wave 18", "Wave 19",
        "Wave 20", "Wave 21", "Wave 22", "Wave 23",
    ]
    ordered_waves = [w for w in wave_order if w in wave_lab_counts] + sorted(
        w for w in wave_lab_counts if w not in wave_order
    )

    catalog = {
        "metadata": {
            "generated_on": "2026-12-18",
            "schema_version": "2.0",
            "source_labs_analyzed": len(ledger_paths),
            "total_graveyard_entries": total_graveyard,
            "total_ledger_not_promising_table_rows": len(all_np_table_rows),
            "total_claim_json_not_promising_entries": len(all_np_claim_entries),
            "ledger_verdicts_total": dict(ledger_verdicts_total),
            "claim_json_verdicts_total": dict(claim_verdicts_total),
            "section_format_counts": dict(format_counts),
            "archetype_count": len(ARCHETYPES_V2),
            "universal_laws_count": 15,
        },
        "archetype_summary": {
            arch: {
                "name": ARCHETYPES_V2[arch],
                "count": archetype_counts[arch],
                "share_pct": round(100.0 * archetype_counts[arch] / total_graveyard, 2)
                if total_graveyard
                else 0.0,
                "distinct_labs": len(archetype_labs[arch]),
            }
            for arch in ARCHETYPES_V2
        },
        "kind_summary": dict(kind_counts.most_common()),
        "hardware_tier_summary": {
            tier: {
                "count": cnt,
                "share_pct": round(100.0 * cnt / total_graveyard, 2) if total_graveyard else 0.0,
            }
            for tier, cnt in hw_tier_counts.most_common()
        },
        "wave_summary": {
            w: {
                "labs": wave_lab_counts[w],
                "graveyard_entries": wave_counts[w],
                "avg_dead_ends_per_lab": round(wave_counts[w] / wave_lab_counts[w], 2)
                if wave_lab_counts[w]
                else 0.0,
                "by_archetype": dict(wave_archetype_matrix[w]),
            }
            for w in ordered_waves
        },
        "labs": labs_summary,
        "entries": all_graveyard_entries,
    }
    return catalog


def score_graveyard_risk_v2(
    *,
    # Original 10 Universal Laws (L1-L10, Waves 1-13)
    overhead_ratio: float = 0.0,
    condition_number: float = 1.0,
    uses_low_precision_without_sr_or_hadamard: bool = False,
    resource_utilization_ratio: float = 0.0,
    compression_or_pruning_ratio: float = 1.0,
    async_staleness_steps: int = 0,
    message_size_mb: float | None = None,
    unstructured_sparsity: float = 0.0,
    stacked_competing_optimizations: int = 1,
    has_unaccelerated_serial_fraction: float = 0.0,
    # 5 New 2027+ Universal Laws (L11-L15, Waves 15-23)
    thermal_junction_c: float = 60.0,
    uncompensated_thermal_delay_s: float = 0.0,
    tee_bounce_chunk_kb: float | None = None,
    online_drift_instability_index: float = 0.0,
    storage_waf: float = 1.0,
    zns_open_streams: int = 0,
    has_unaligned_non_pow2_packing: bool = False,
    subpage_waste_fraction: float = 0.0,
) -> dict[str, Any]:
    """Graveyard-Guard v2: Pre-Deployment Dead-End Risk Scorer (15 Universal Laws).

    Evaluates a proposed AI compute optimization against all 15 Universal
    Quantitative `breaks_at` Laws distilled across all 108 committed labs
    (Waves 1-23) in <1 ms on CPU. Returns a monotone risk score in [0, 100],
    risk band, triggered laws, and actionable escape primitives.
    """
    triggers: list[dict[str, Any]] = []

    # L1: Roofline / Overhead Inversion
    if overhead_ratio >= 1.0:
        triggers.append({
            "law": "L1_ROOFLINE_INVERSION",
            "archetype": "A1_ROOFLINE_BW_LATENCY",
            "severity": 35,
            "reason": f"Overhead-to-savings ratio {overhead_ratio:.2f} >= 1.0 guarantees net slowdown.",
            "remediation": "Fuse dequantization/masking into register-tiled kernels or eliminate host-device sync.",
        })
    elif overhead_ratio >= 0.7:
        triggers.append({
            "law": "L1_ROOFLINE_INVERSION",
            "archetype": "A1_ROOFLINE_BW_LATENCY",
            "severity": 15,
            "reason": f"Overhead-to-savings ratio {overhead_ratio:.2f} leaves <30% net margin.",
            "remediation": "Profile arithmetic intensity against hardware ridge point before scaling.",
        })

    # L2: Numerical Conditioning Collapse
    if condition_number >= 1e4:
        triggers.append({
            "law": "L2_CONDITIONING_COLLAPSE",
            "archetype": "A2_NUMERICAL_PRECISION",
            "severity": 30,
            "reason": f"Condition number kappa={condition_number:.2e} >= 1e4 collapses BF16/low-precision iterative solvers.",
            "remediation": "Keep preconditioner state/accumulation in FP32 or apply spectral scaling + Tikhonov damping.",
        })

    # L3: FP4/MXFP4 Missing Backward SR or Hadamard
    if uses_low_precision_without_sr_or_hadamard:
        triggers.append({
            "law": "L3_FP4_NO_SR_HADAMARD",
            "archetype": "A2_NUMERICAL_PRECISION",
            "severity": 30,
            "reason": "FP4/MXFP4 training without block-32 Hadamard rotation and backward-only Stochastic Rounding collapses loss.",
            "remediation": "Use RTNE on Fprop, block-32 FWHT, and SR strictly on backward (Dgrad/Wgrad) with ceil_max/E4M3 scales.",
        })

    # L4: Discrete Capacity Cliff (168-reg / 228KB SMEM / 512-col Blackwell TMEM / HBM OOM)
    if resource_utilization_ratio > 1.0:
        triggers.append({
            "law": "L4_CAPACITY_CLIFF",
            "archetype": "A3_CAPACITY_CLIFF",
            "severity": 40,
            "reason": f"Resource utilization {resource_utilization_ratio:.2f}x > 1.0x triggers discrete cliff (reg/TMEM/SMEM/HBM).",
            "remediation": "Enforce AdaStage S* cap, setmaxnreg 4-role split, <=256-col Blackwell TMEM double-buffering, or paged tiling.",
        })
    elif resource_utilization_ratio >= 0.9:
        triggers.append({
            "law": "L4_CAPACITY_CLIFF",
            "archetype": "A3_CAPACITY_CLIFF",
            "severity": 15,
            "reason": f"Resource utilization {resource_utilization_ratio:.2f}x sits within 10% of hardware cliff.",
            "remediation": "Verify exact occupancy/TMEM/SMEM footprint on target architecture before deployment.",
        })

    # L5: Irreversible Information / Prefix Compaction / Eviction Cliff (R* >= 5.2)
    if compression_or_pruning_ratio >= 5.2:
        triggers.append({
            "law": "L5_INFORMATION_COMPACTION_CLIFF",
            "archetype": "A4_INFORMATION_LOSS",
            "severity": 28,
            "reason": f"Compression/pruning ratio {compression_or_pruning_ratio:.2f}x >= 5.2x crosses needle/tail information-loss threshold.",
            "remediation": "Retain attention sinks + high-leverage tail tokens or pair with reversible offload / retrieval.",
        })

    # L6: Async Staleness Wall (RLVR tau >= 4)
    if async_staleness_steps >= 4:
        triggers.append({
            "law": "L6_ASYNC_STALENESS_WALL",
            "archetype": "A5_COMM_SYNC_STALENESS",
            "severity": 30,
            "reason": f"Async policy staleness tau={async_staleness_steps} >= 4 steps causes ESS collapse and Pass@1 degradation.",
            "remediation": "Bound staleness tau <= 2 with partial-rollout streaming and token-level IS (or clipped trust-region IS).",
        })

    # L7: Small-Message Quantized Collective Crossover (M* < 4.5 MB)
    if message_size_mb is not None and message_size_mb < 4.5:
        triggers.append({
            "law": "L7_QUANTIZED_COMM_CROSSOVER",
            "archetype": "A5_COMM_SYNC_STALENESS",
            "severity": 25,
            "reason": f"Collective payload {message_size_mb:.2f} MB < 4.5 MB crossover: quant/dequant overhead exceeds wire savings.",
            "remediation": "Bypass quantization below 4.5 MB (or 3.4 MB on WAN/PCIe) and use direct BF16/FP16 collectives.",
        })

    # L8: Unstructured Sparsity Tensor-Core Crossover (s < 0.95)
    if 0.0 < unstructured_sparsity < 0.95:
        triggers.append({
            "law": "L8_UNSTRUCTURED_SPARSITY_TRAP",
            "archetype": "A7_ALGORITHMIC_ASYMPTOTIC",
            "severity": 25,
            "reason": f"Unstructured sparsity {unstructured_sparsity*100:.1f}% < 95% crossover loses to dense Tensor Core GEMM.",
            "remediation": "Use hardware-native transposable 2:4 structured sparsity or block-sparse tiles (>=64x64).",
        })

    # L9: Destructive Cross-Layer Composition / Contention
    if stacked_competing_optimizations >= 3:
        triggers.append({
            "law": "L9_DESTRUCTIVE_COMPOSITION",
            "archetype": "A6_DESTRUCTIVE_COMPOSITION",
            "severity": 22,
            "reason": f"Stacking {stacked_competing_optimizations} competing optimizations risks shared-resource collision or energy inversion.",
            "remediation": "Audit pairwise resource collisions via composition-conflict-solver before full-stack deployment.",
        })

    # L10: Amdahl Unaccelerated Serial Stage Ceiling
    if has_unaccelerated_serial_fraction >= 0.5:
        triggers.append({
            "law": "L10_AMDAHL_SERIAL_CEILING",
            "archetype": "A1_ROOFLINE_BW_LATENCY",
            "severity": 20,
            "reason": f"Unaccelerated serial fraction f={has_unaccelerated_serial_fraction:.2f} caps max E2E speedup at {1.0/has_unaccelerated_serial_fraction:.2f}x.",
            "remediation": "Target the dominant serial stage (straggler decode, host dispatch, or checkpoint sync) first.",
        })

    # --- 5 NEW 2027+ UNIVERSAL QUANTITATIVE LAWS (L11-L15) ---

    # L11: Thermal / Power Transient & Liquid-Manifold Delay Wall (Wave 22 / Wave 17)
    if thermal_junction_c >= 85.0 or uncompensated_thermal_delay_s >= 8.0:
        triggers.append({
            "law": "L11_THERMAL_POWER_TRANSIENT",
            "archetype": "A8_THERMAL_POWER_SECURITY",
            "severity": 35,
            "reason": (
                f"Thermal envelope breached (T_j={thermal_junction_c:.1f}C >= 85C PROCHOT or "
                f"uncompensated coolant delay {uncompensated_thermal_delay_s:.1f}s >= 8s): triggers 2.50x rack straggler or 28-33C oscillation."
            ),
            "remediation": "Deploy Smith-predictor ThermoMPC-NVL72 with top-manifold telemetry and instantaneous O(N) breaker clamping.",
        })
    elif thermal_junction_c >= 80.0 or uncompensated_thermal_delay_s >= 4.0:
        triggers.append({
            "law": "L11_THERMAL_POWER_TRANSIENT",
            "archetype": "A8_THERMAL_POWER_SECURITY",
            "severity": 15,
            "reason": f"Thermal margin tight (T_j={thermal_junction_c:.1f}C, delay={uncompensated_thermal_delay_s:.1f}s).",
            "remediation": "Add predictive thermal headroom and verify manifold resistance tail R_tot.",
        })

    # L12: Privacy / Crypto TEE Bounce-Buffer Granularity Wall (Wave 18)
    if tee_bounce_chunk_kb is not None:
        if tee_bounce_chunk_kb < 444.0:
            triggers.append({
                "law": "L12_PRIVACY_CRYPTO_BOUNCE_BUFFER",
                "archetype": "A8_THERMAL_POWER_SECURITY",
                "severity": 32,
                "reason": (
                    f"Encrypted TEE bounce-buffer chunk {tee_bounce_chunk_kb:.1f} KB < 444 KB H100 (782 KB B200) "
                    "crossover: AES-GCM/DMA setup explodes PCIe transfer 99x-162x."
                ),
                "remediation": "Coalesce KV/LoRA payloads into >=4 MB double-buffered slabs (CoalescedPipe-TEE) with session-cached attestation.",
            })
        elif tee_bounce_chunk_kb < 1024.0:
            triggers.append({
                "law": "L12_PRIVACY_CRYPTO_BOUNCE_BUFFER",
                "archetype": "A8_THERMAL_POWER_SECURITY",
                "severity": 14,
                "reason": f"TEE bounce-buffer chunk {tee_bounce_chunk_kb:.1f} KB < 1024 KB leaves sub-optimal PCIe efficiency on B200.",
                "remediation": "Increase slab size to >=4 MB to saturate 92 GB/s B200 TEE-I/O.",
            })

    # L13: Online OOD Drift / Continual Merging / Self-Play Collapse (Wave 16 / Wave 18)
    if online_drift_instability_index >= 1.0:
        triggers.append({
            "law": "L13_ONLINE_DRIFT_COLLAPSE",
            "archetype": "A9_ONLINE_DRIFT_COLLAPSE",
            "severity": 32,
            "reason": (
                f"Online drift/instability index {online_drift_instability_index:.2f} >= 1.0 breaches stability boundary "
                "(OOD conformal risk blowup, LoRA subspace saturation, Condorcet self-play inversion, or TTT eta*||k||^2 > 2)."
            ),
            "remediation": "Use Discounted-AdaCRC-KKT, OrthoMoE-LoRA bank routing, DualAudit ZoneOpt (p*=0.5), or contractive TTT step clipping.",
        })
    elif online_drift_instability_index >= 0.8:
        triggers.append({
            "law": "L13_ONLINE_DRIFT_COLLAPSE",
            "archetype": "A9_ONLINE_DRIFT_COLLAPSE",
            "severity": 15,
            "reason": f"Online drift/instability index {online_drift_instability_index:.2f} approaches collapse boundary.",
            "remediation": "Enable EWMA drift-gated adaptation and monitor rolling Peak200 risk / subspace utilization.",
        })

    # L14: Storage / ZNS Write-Amplification & Open-Zone Wall (Wave 22)
    if storage_waf >= 2.5 or zns_open_streams > 14:
        triggers.append({
            "law": "L14_STORAGE_ZNS_WAF",
            "archetype": "A3_CAPACITY_CLIFF",
            "severity": 32,
            "reason": (
                f"ZNS/NVMe storage wall breached (WAF={storage_waf:.2f} >= 2.5 or "
                f"open_streams={zns_open_streams} > 14 max_open_zones): causes 12.6x throughput collapse or <0.6 yr SSD burnout."
            ),
            "remediation": "Coalesce writes to >=256 KB ZASL via CXL 3.1 ring buffer and segregate zones by lifetime class (ZoneSeg, <=14 open zones).",
        })
    elif storage_waf >= 1.5 or zns_open_streams >= 12:
        triggers.append({
            "law": "L14_STORAGE_ZNS_WAF",
            "archetype": "A3_CAPACITY_CLIFF",
            "severity": 14,
            "reason": f"Elevated storage WAF ({storage_waf:.2f}) or open-zone pressure ({zns_open_streams}/14).",
            "remediation": "Enforce lifetime-class zone pooling and verify ZASL alignment.",
        })

    # L15: Non-Power-of-Two Bit-Packing & Sub-Page Alignment Wall (Wave 19)
    if has_unaligned_non_pow2_packing or subpage_waste_fraction >= 0.30:
        triggers.append({
            "law": "L15_NON_POW2_SUBPAGE_ALIGNMENT",
            "archetype": "A1_ROOFLINE_BW_LATENCY",
            "severity": 28,
            "reason": (
                f"Alignment wall breached (unaligned_non_pow2={has_unaligned_non_pow2_packing}, "
                f"subpage_waste={subpage_waste_fraction*100:.1f}% >= 30%): causes 2.44x FP6 straddle slowdown or 49%-70% zombie-page HBM waste."
            ),
            "remediation": "Use SplitPlane-BitPack (4+2/2+1) with WarpRecon-FP16, BuddySlab(64,8) sub-page reclamation, and DP-optimal 1D ragged bucketing.",
        })
    elif subpage_waste_fraction >= 0.15:
        triggers.append({
            "law": "L15_NON_POW2_SUBPAGE_ALIGNMENT",
            "archetype": "A1_ROOFLINE_BW_LATENCY",
            "severity": 12,
            "reason": f"Sub-page/padding waste {subpage_waste_fraction*100:.1f}% >= 15% degrades effective HBM bandwidth.",
            "remediation": "Adopt buddy sub-page allocation or DP-optimal bucket boundaries.",
        })

    raw_score = sum(t["severity"] for t in triggers)
    risk_score = min(100, raw_score)
    if risk_score >= 50:
        band = "CRITICAL_DEAD_END_RISK"
    elif risk_score >= 25:
        band = "HIGH_RISK_REVIEW_BEFORE_GPU"
    elif risk_score > 0:
        band = "MODERATE_RISK_VERIFY_REGIME"
    else:
        band = "LOW_RISK_CLEAR"

    return {
        "risk_score": risk_score,
        "risk_band": band,
        "triggered_laws": triggers,
        "triggered_count": len(triggers),
    }


# 16-Case Canonical Benchmark Suite (10 Catastrophic Dead Ends Waves 1-23 vs 6 Verified Frontier Regimes)
BENCHMARK_DEAD_ENDS_10: list[tuple[str, dict[str, Any]]] = [
    ("Hopper 168-reg / Blackwell 768-col TMEM cliff (W11/W15)", dict(resource_utilization_ratio=224 / 168)),
    ("BF16 Coupled-Newton kappa=1e4 + MXFP4 no-SR (W1/W12)", dict(condition_number=1e4, uses_low_precision_without_sr_or_hadamard=True)),
    ("H100 RigL 90% unstructured sparsity (W12)", dict(unstructured_sparsity=0.90)),
    ("Small-message 64KB QComm AllReduce (W11)", dict(message_size_mb=0.064)),
    ("RLVR unbounded async tau=6 + X1 4-layer stack (W13)", dict(async_staleness_steps=6, stacked_competing_optimizations=4)),
    ("NVL72 uncapped 86.15C PROCHOT + 12s delay-blind PI (W22)", dict(thermal_junction_c=86.15, uncompensated_thermal_delay_s=12.0)),
    ("H100/B200 TEE 4KB uncoalesced bounce-buffer KV (W18)", dict(tee_bounce_chunk_kb=4.0)),
    ("Offline Split-CRC OOD / TTT unclipped / LoRA saturation (W16/W18)", dict(online_drift_instability_index=2.27)),
    ("Uncoalesced 16KB ZNS writes WAF=13.6 + 24 open streams (W22)", dict(storage_waf=13.6, zns_open_streams=24)),
    ("Contiguous FP6 bit-packing + 62% zombie-page waste (W19)", dict(has_unaligned_non_pow2_packing=True, subpage_waste_fraction=0.62)),
]

BENCHMARK_PROMISING_6: list[tuple[str, dict[str, Any]]] = [
    ("AdaStage + setmaxnreg + Blackwell 256-col TMEM-MegaFuse (W11/W15)", dict(resource_utilization_ratio=0.82, overhead_ratio=0.10)),
    ("FP32 SR-CN SOAP + Hadamard-SR-FP4 (W12/W15/W16)", dict(condition_number=1e3, overhead_ratio=0.15)),
    ("StreamRL tau=2 + size-gated 16MB QComm (W11/W13/W15)", dict(async_staleness_steps=2, message_size_mb=16.0, has_unaccelerated_serial_fraction=0.15)),
    ("ThermoMPC-NVL72 Smith-predictor liquid cooling (W22)", dict(thermal_junction_c=74.5, uncompensated_thermal_delay_s=0.0)),
    ("CoalescedPipe-TEE 4MB slabs + Discounted-AdaCRC-KKT (W16/W18)", dict(tee_bounce_chunk_kb=4096.0, online_drift_instability_index=0.45)),
    ("ZoneSeg-CXL3 WAF=1.0 + SplitPlane-FP6 + BuddySlab(64,8) (W19/W22)", dict(storage_waf=1.0, zns_open_streams=4, has_unaligned_non_pow2_packing=False, subpage_waste_fraction=0.04)),
]


def main() -> None:
    catalog = build_catalog_v2(REPO_ROOT)
    CATALOG_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    meta = catalog["metadata"]
    print(f"Analyzed {meta['source_labs_analyzed']} committed labs (Waves 1-23).")
    print(f"Total structured/legacy graveyard entries: {meta['total_graveyard_entries']}")
    print(f"Total ledger [NOT PROMISING] table rows:   {meta['total_ledger_not_promising_table_rows']}")
    print(f"Total claim.json NOT_PROMISING entries:    {meta['total_claim_json_not_promising_entries']}")
    print(f"Ledger verdicts total:                     {meta['ledger_verdicts_total']}")
    print(f"Section formats:                           {meta['section_format_counts']}")
    print("\n--- By 9 Universal Failure Archetypes ---")
    for arch, info in sorted(catalog["archetype_summary"].items(), key=lambda kv: -kv[1]["count"]):
        print(f"  {arch:28s}: {info['count']:3d} ({info['share_pct']:5.2f}%) across {info['distinct_labs']:2d} labs | {info['name']}")
    print("\n--- By Canonical Kind ---")
    for k, v in catalog["kind_summary"].items():
        print(f"  {k:24s}: {v:3d}")
    print("\n--- By Hardware Tier ---")
    for t, info in catalog["hardware_tier_summary"].items():
        print(f"  {t:28s}: {info['count']:3d} ({info['share_pct']:5.2f}%)")
    print("\n--- By Wave ---")
    for w, info in catalog["wave_summary"].items():
        print(f"  {w:22s}: {info['labs']:2d} labs | {info['graveyard_entries']:3d} dead ends | avg {info['avg_dead_ends_per_lab']:.2f}/lab")
    print(f"\nWrote {CATALOG_PATH}")


if __name__ == "__main__":
    main()
