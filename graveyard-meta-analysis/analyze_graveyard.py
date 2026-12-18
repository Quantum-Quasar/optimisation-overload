#!/usr/bin/env python3
"""Programmatic Cross-Lab Graveyard Meta-Analysis Extractor.

Parses all 58 source labs in `optimisation-overload` (both `knowledge/ledgers/*.md`
and `*/claim.json`), extracts every structured graveyard / dead-end entry and
`[NOT PROMISING]` pathway verdict, classifies each dead end into 7 Universal
Failure Archetypes and 6 Hardware/System Tiers, and writes
`graveyard-meta-analysis/graveyard_catalog.json`.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
CATALOG_PATH = OUT_DIR / "graveyard_catalog.json"

SELF_SLUG = "graveyard-meta-analysis"

# Exact Wave 1-13 assignment grounded in knowledge/INDEX.md & knowledge/BOARD.md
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
    # Wave 4 (14-17 upgraded in Wave 10 Loop-2)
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
}

ARCHETYPES: dict[str, str] = {
    "A1_ROOFLINE_BW_LATENCY": "Roofline / Bandwidth-Latency Inversion",
    "A2_NUMERICAL_PRECISION": "Numerical Precision / Outlier / Cancellation Collapse",
    "A3_CAPACITY_CLIFF": "Register / SMEM / HBM / Storage Capacity Cliff",
    "A4_INFORMATION_LOSS": "Irreversible Information / Needle / Tail Loss",
    "A5_COMM_SYNC_STALENESS": "Communication / Staleness / Synchronization Barrier Wall",
    "A6_DESTRUCTIVE_COMPOSITION": "Destructive Cross-Layer Composition / Energy Inversion",
    "A7_ALGORITHMIC_ASYMPTOTIC": "Algorithmic Asymptotic / Galactic Constant Trap",
}

ARCHETYPE_RULES: list[tuple[str, list[str]]] = [
    (
        "A6_DESTRUCTIVE_COMPOSITION",
        [
            r"\bdvfs\b", r"energy inversion", r"race[- ]to[- ]idle", r"\bjoule", r"\bwatt",
            r"collision", r"cross[- ]layer", r"destructive", r"interference", r"stack(?:ing|ed)?\b",
            r"schema drift", r"claim\.json", r"verifier", r"backfill", r"compose", r"composition",
            r"power cap", r"static power", r"thermal", r"pareto.*dominat", r"multi-stage.*cascad",
            r"false positive.*rate", r"drift.*between", r"contradict",
        ],
    ),
    (
        "A2_NUMERICAL_PRECISION",
        [
            r"\bbf16\b", r"\bfp4\b", r"\bfp8\b", r"\bmxfp4\b", r"\bnvfp4\b", r"\be2m1\b", r"\be8m0\b",
            r"\bint4\b", r"\bint8\b", r"stochastic rounding", r"\bsr\b", r"\brtne\b", r"hadamard",
            r"outlier", r"cancellation", r"condition number", r"\bkappa\b", r"\\kappa", r"newton[- ]schulz",
            r"coupled[- ]newton", r"quantiz", r"underflow", r"overflow", r"nan\b", r"diverge",
            r"exponent", r"clipping", r"sqnr", r"perplexity", r"precision", r"fp16.*instab",
            r"rounding", r"numerical", r"variance.*explod", r"bias\^?2", r"catastrophic",
        ],
    ),
    (
        "A3_CAPACITY_CLIFF",
        [
            r"register", r"\b168[- ]reg", r"setmaxnreg", r"\bsmem\b", r"shared memory", r"ring[- ]buffer",
            r"\boom\b", r"out of memory", r"\bhbm\b.*(?:cap|oom|limit|exhaust|exceed|gb|gib)",
            r"\bsram\b.*(?:cap|spill|overflow|limit|exhaust)", r"\bl2\b.*(?:thrash|miss|cap|spill)",
            r"\bnvme\b", r"\biops\b", r"4\s*kb", r"\bcxl\b", r"tiering", r"swap", r"spilling",
            r"kronecker.*(?:gb|oom|state)", r"capacity cliff", r"memory footprint", r"working set",
            r"228\s*kb", r"65536", r"wafer.*sram", r"kv.*(?:cap|oom|budget|overflow)", r"page.*fault",
        ],
    ),
    (
        "A5_COMM_SYNC_STALENESS",
        [
            r"staleness", r"\\tau", r"straggler", r"allreduce", r"all[- ]?to[- ]?all", r"allgather",
            r"reduce[- ]?scatter", r"ring[- ]attn", r"context parallel", r"pipeline bubble",
            r"synchronization", r"\bsync\b", r"barrier", r"\bwan\b", r"\brtt\b", r"nccl", r"nvlink",
            r"infiniband", r"pcie", r"comm(?:unication)?.*(?:wall|bound|overhead|bottleneck)",
            r"async.*rl", r"off[- ]policy", r"importance sampling", r"ess\b", r"diloco",
            r"fsdp", r"zero[- ]?3", r"checkpoint.*stall", r"recovery.*overhead", r"disaggregat",
            r"transfer.*latency", r"bubble", r"load imbal", r"tail latency", r"collective",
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
            r"coconut", r"byte[- ]latent", r"patch.*bound", r"data mix", r"forgetting",
            r"routing.*accuracy", r"cascade.*(?:miss|error|drop)", r"state.*(?:collaps|decay|forget)",
            r"ssm", r"mamba", r"recall@", r"truncat", r"lossy",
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
            r"o\(n", r"constant factor", r"dense.*gemm.*beats", r"cublas",
        ],
    ),
    (
        "A1_ROOFLINE_BW_LATENCY",
        [
            r"roofline", r"bandwidth", r"memory[- ]bound", r"compute[- ]bound", r"ridge point",
            r"arithmetic intensity", r"overhead.*exceed", r"dequant", r"lut\b", r"t[- ]?mac",
            r"fsm\b", r"cfg\b", r"xgrammar", r"constrained", r"top[- ]?p", r"engram", r"simd",
            r"avx", r"gemmini", r"systolic", r"lora", r"multi[- ]tenant", r"sgmv", r"bgmv",
            r"megakernel", r"launch overhead", r"latency", r"throughput", r"tflops",
            r"h20\b", r"speculat", r"tree.*verif", r"draft.*model", r"budget forcing",
            r"tool[- ]graph", r"small[- ]batch", r"decode", r"prefill",
        ],
    ),
]

HARDWARE_TIER_RULES: list[tuple[str, list[str]]] = [
    ("GPU-SM/Registers/SMEM", [r"register", r"smem", r"shared memory", r"warp", r"wgmma", r"tma\b", r"tensor core", r"setmaxnreg", r"megakernel", r"persistent", r"occupancy", r"cuda", r"triton"]),
    ("GPU-HBM/Memory", [r"\bhbm\b", r"\bkv\b", r"oom", r"memory[- ]bound", r"bandwidth", r"activation checkpoint", r"lora", r"kronecker.*gb", r"sram.*spill"]),
    ("Interconnect/Network", [r"nvlink", r"infiniband", r"pcie", r"\bwan\b", r"\brtt\b", r"allreduce", r"all[- ]?to[- ]?all", r"ring[- ]attn", r"collective", r"nccl", r"fsdp", r"zero[- ]?3", r"diloco", r"pipeline", r"disaggregat"]),
    ("Storage/CXL/NVMe", [r"\bnvme\b", r"\bcxl\b", r"\biops\b", r"checkpoint.*(?:disk|storage|ssd|nvme)", r"tiering", r"4\s*kb"]),
    ("CPU/SIMD/ASIC/Wafer", [r"\bcpu\b", r"\bavx", r"\bsimd\b", r"gemmini", r"systolic", r"wafer", r"\bsram\b", r"t[- ]?mac", r"\blut\b", r"engram", r"dvfs", r"power", r"energy", r"watt", r"joule"]),
    ("Algorithmic/Numerical/Model", [r"bf16", r"fp4", r"fp8", r"mxfp4", r"hadamard", r"kappa", r"strassen", r"rigl", r"staleness", r"needle", r"distill", r"codec", r"pde", r"sinkhorn", r"sketch", r"monarch", r"fsm", r"cfg", r"verifier", r"schema"]),
]


def classify_archetype(text: str, kind: str, lab: str) -> str:
    """Deterministically classify a dead end into one of the 7 Universal Failure Archetypes."""
    blob = f"{lab} {kind} {text}".lower()
    scores: dict[str, int] = {}
    for arch, patterns in ARCHETYPE_RULES:
        score = 0
        for pat in patterns:
            if re.search(pat, blob):
                score += 1
        scores[arch] = score

    # Strong structural tie-breakers based on explicit ledger `kind` or lab domain
    if kind == "overhead_exceeds_gain" and scores["A1_ROOFLINE_BW_LATENCY"] > 0:
        scores["A1_ROOFLINE_BW_LATENCY"] += 2
    if lab in {"dvfs-energy-pareto", "cross-problem-verifier", "verifier-wave-5-to-8", "verifier-wave-9-to-12"}:
        scores["A6_DESTRUCTIVE_COMPOSITION"] += 2
    if lab in {"e2e-inference-stack-sim", "e2e-training-stack-sim", "e2e-agentic-rag-stack-sim", "e2e-rlvr-posttrain-sim"}:
        if scores["A6_DESTRUCTIVE_COMPOSITION"] > 0:
            scores["A6_DESTRUCTIVE_COMPOSITION"] += 2
    if lab in {"mxfp4-hadamard-training", "fp8-fp4-microscaling-formats"} and scores["A2_NUMERICAL_PRECISION"] > 0:
        scores["A2_NUMERICAL_PRECISION"] += 2
    if lab in {"fast-matmul-practical-crossover", "sparse-training-rigl-24", "subquadratic-kernel-attn", "structured-linear-monarch"} and scores["A7_ALGORITHMIC_ASYMPTOTIC"] > 0:
        scores["A7_ALGORITHMIC_ASYMPTOTIC"] += 2

    best_arch = max(scores.items(), key=lambda kv: kv[1])
    if best_arch[1] == 0:
        # Fallback by kind
        if kind in {"hardware_wall"}:
            return "A3_CAPACITY_CLIFF"
        if kind in {"overhead_exceeds_gain", "regime_inversion"}:
            return "A1_ROOFLINE_BW_LATENCY"
        if kind in {"known_barrier"}:
            return "A7_ALGORITHMIC_ASYMPTOTIC"
        return "A1_ROOFLINE_BW_LATENCY"
    return best_arch[0]


def classify_hardware_tier(text: str, lab: str) -> str:
    """Classify the primary hardware/system tier where the failure manifests."""
    blob = f"{lab} {text}".lower()
    best_tier = "Algorithmic/Numerical/Model"
    best_score = 0
    for tier, patterns in HARDWARE_TIER_RULES:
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
        r"(?:[<>≤≥]=?\s*\d+(?:\.\d+)?(?:\s*(?:%|×|x|KB|MB|GB|GiB|TB|ms|us|µs|s|ns|TFLOPS|TOPS|FLOP/byte|regs?|bits?|K|M|B))?|"
        r"\d+(?:\.\d+)?\s*(?:%|×|x|KB|MB|GB|GiB|TB|ms|us|µs|TFLOPS|TOPS|FLOP/byte|regs?|IOPS|K\b|M\b)|"
        r"10\^\{?-?\d+\}?|1e-?\d+)",
        text,
    )
    # Deduplicate preserving order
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

    # Audit section
    audit_match = re.search(r"\*\*Audit Section(?:\(s\))?:\*\*\s*(.+)", txt)
    audit_section = audit_match.group(1).strip().strip("`") if audit_match else "Unknown"

    # Extract Pathway Verdict Summary table rows
    verdict_counts: Counter[str] = Counter()
    not_promising_table_rows: list[dict[str, str]] = []
    for line in txt.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        # Skip header/separator rows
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

    # Extract Graveyard / Dead Ends section
    m = re.search(r"^##\s+(?:Structured Graveyard|Dead Ends).*$", txt, re.M | re.I)
    graveyard_entries: list[dict[str, Any]] = []
    section_format = "none"
    if m:
        rest = txt[m.end() :]
        next_h2 = re.search(r"^##\s+", rest, re.M)
        sec = rest[: next_h2.start()] if next_h2 else rest

        # Try structured kind-based entries first
        # Matches lines starting with `- **`kind`:** ...` or `- **kind:** ...` or `- `kind`: ...`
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
                arch = classify_archetype(combined, raw_kind, slug)
                hw_tier = classify_hardware_tier(combined, slug)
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
                        "archetype_name": ARCHETYPES[arch],
                        "hardware_tier": hw_tier,
                        "thresholds": extract_numeric_thresholds(breaks_at or combined),
                    }
                )
        else:
            # Legacy bulleted Dead Ends format (Wave 1-3)
            section_format = "legacy_bullet"
            bullets = re.findall(r"(?m)^-\s+(.+)$", sec)
            for b in bullets:
                b_clean = b.strip()
                if not b_clean:
                    continue
                # Split **Title:** body
                tm = re.match(r"^\*\*(.+?):\*\*\s*(.+)$", b_clean)
                if tm:
                    strategy = tm.group(1).strip()
                    breaks_at = tm.group(2).strip()
                else:
                    strategy = b_clean[:100]
                    breaks_at = b_clean
                kind = infer_kind_for_legacy_bullet(b_clean)
                arch = classify_archetype(b_clean, kind, slug)
                hw_tier = classify_hardware_tier(b_clean, slug)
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
                        "archetype_name": ARCHETYPES[arch],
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


def build_catalog(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run full programmatic extraction across all 58 source labs."""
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

    # Verify exact partition completeness
    total_graveyard = len(all_graveyard_entries)
    assert sum(archetype_counts.values()) == total_graveyard
    assert sum(kind_counts.values()) == total_graveyard
    assert sum(wave_counts.values()) == total_graveyard
    assert sum(hw_tier_counts.values()) == total_graveyard

    # Sort wave order cleanly
    wave_order = [
        "Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 4 (Loop-2 W10)",
        "Wave 5", "Wave 5 (Loop-2 W10)", "Wave 6", "Wave 7", "Wave 8",
        "Wave 9", "Wave 11", "Wave 12", "Wave 13",
    ]
    ordered_waves = [w for w in wave_order if w in wave_lab_counts] + sorted(
        w for w in wave_lab_counts if w not in wave_order
    )

    catalog = {
        "metadata": {
            "generated_on": "2026-12-18",
            "source_labs_analyzed": len(ledger_paths),
            "total_graveyard_entries": total_graveyard,
            "total_ledger_not_promising_table_rows": len(all_np_table_rows),
            "total_claim_json_not_promising_entries": len(all_np_claim_entries),
            "ledger_verdicts_total": dict(ledger_verdicts_total),
            "claim_json_verdicts_total": dict(claim_verdicts_total),
            "section_format_counts": dict(format_counts),
        },
        "archetype_summary": {
            arch: {
                "name": ARCHETYPES[arch],
                "count": archetype_counts[arch],
                "share_pct": round(100.0 * archetype_counts[arch] / total_graveyard, 2)
                if total_graveyard
                else 0.0,
                "distinct_labs": len(archetype_labs[arch]),
            }
            for arch in ARCHETYPES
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


def score_graveyard_risk(
    *,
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
) -> dict[str, Any]:
    """Graveyard-Guard: Pre-Deployment Dead-End Risk Scorer.

    Evaluates a proposed AI compute optimization against the 10 Universal
    Quantitative `breaks_at` Laws distilled from all 58 labs before spending
    GPU hours. Returns a risk score in [0, 100], triggered laws, primary
    failure archetype(s), and actionable remediation.
    """
    triggers: list[dict[str, Any]] = []

    # Law 1: Roofline / Overhead Inversion (overhead_ratio >= 1.0 means overhead >= saved compute)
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

    # Law 2: Numerical Precision / Conditioning Collapse (BF16 Coupled-Newton kappa >= 1e4)
    if condition_number >= 1e4:
        triggers.append({
            "law": "L2_CONDITIONING_COLLAPSE",
            "archetype": "A2_NUMERICAL_PRECISION",
            "severity": 30,
            "reason": f"Condition number kappa={condition_number:.2e} >= 1e4 collapses BF16/low-precision iterative solvers.",
            "remediation": "Keep preconditioner state/accumulation in FP32 or apply spectral scaling + Tikhonov damping.",
        })

    # Law 3: FP4/MXFP4 Missing Backward SR or Hadamard
    if uses_low_precision_without_sr_or_hadamard:
        triggers.append({
            "law": "L3_FP4_NO_SR_HADAMARD",
            "archetype": "A2_NUMERICAL_PRECISION",
            "severity": 30,
            "reason": "FP4/MXFP4 training without block-32 Hadamard rotation and backward-only Stochastic Rounding collapses loss.",
            "remediation": "Use RTNE on Fprop, block-32 FWHT, and SR strictly on backward (Dgrad/Wgrad) with ceil_max/E4M3 scales.",
        })

    # Law 4: Capacity Cliff (Hopper 168-reg / 228KB SMEM / HBM OOM / NVMe 4KB IOPS)
    if resource_utilization_ratio > 1.0:
        triggers.append({
            "law": "L4_CAPACITY_CLIFF",
            "archetype": "A3_CAPACITY_CLIFF",
            "severity": 40,
            "reason": f"Resource utilization {resource_utilization_ratio:.2f}x > 1.0x triggers discrete cliff (reg spill / SMEM overflow / HBM OOM).",
            "remediation": "Enforce AdaStage S* cap, setmaxnreg producer-consumer split, or block-diagonal/paged tiling.",
        })
    elif resource_utilization_ratio >= 0.9:
        triggers.append({
            "law": "L4_CAPACITY_CLIFF",
            "archetype": "A3_CAPACITY_CLIFF",
            "severity": 15,
            "reason": f"Resource utilization {resource_utilization_ratio:.2f}x sits within 10% of hardware cliff.",
            "remediation": "Verify exact occupancy/SMEM footprint on target architecture before deployment.",
        })

    # Law 5: Irreversible Information / Prefix Compaction / Eviction Cliff (R* >= 5.2)
    if compression_or_pruning_ratio >= 5.2:
        triggers.append({
            "law": "L5_INFORMATION_COMPACTION_CLIFF",
            "archetype": "A4_INFORMATION_LOSS",
            "severity": 28,
            "reason": f"Compression/pruning ratio {compression_or_pruning_ratio:.2f}x >= 5.2x crosses needle/tail information-loss threshold.",
            "remediation": "Retain attention sinks + high-leverage tail tokens or pair with lossless/verifiable retrieval.",
        })

    # Law 6: Async Staleness Cliff (RLVR tau >= 4)
    if async_staleness_steps >= 4:
        triggers.append({
            "law": "L6_ASYNC_STALENESS_WALL",
            "archetype": "A5_COMM_SYNC_STALENESS",
            "severity": 30,
            "reason": f"Async policy staleness tau={async_staleness_steps} >= 4 steps causes ESS collapse and Pass@1 degradation.",
            "remediation": "Bound staleness tau <= 2 with partial-rollout streaming and token-level (not sequence-level) IS.",
        })

    # Law 7: Small-Message Quantized Collective Inversion (M* < 4.5 MB)
    if message_size_mb is not None and message_size_mb < 4.5:
        triggers.append({
            "law": "L7_QUANTIZED_COMM_CROSSOVER",
            "archetype": "A5_COMM_SYNC_STALENESS",
            "severity": 25,
            "reason": f"Collective payload {message_size_mb:.2f} MB < 4.5 MB crossover: quant/dequant overhead exceeds wire savings.",
            "remediation": "Bypass quantization below 4.5 MB (or 3.4 MB on WAN/PCIe) and use FP16/BF16 direct collectives.",
        })

    # Law 8: Unstructured Sparsity Crossover Trap (s < 0.95)
    if 0.0 < unstructured_sparsity < 0.95:
        triggers.append({
            "law": "L8_UNSTRUCTURED_SPARSITY_TRAP",
            "archetype": "A7_ALGORITHMIC_ASYMPTOTIC",
            "severity": 25,
            "reason": f"Unstructured sparsity {unstructured_sparsity*100:.1f}% < 95% crossover loses to dense Tensor Core GEMM.",
            "remediation": "Use hardware-native 2:4 structured sparsity or block-sparse tiles (>=64x64) instead of unstructured masks.",
        })

    # Law 9: Destructive Cross-Layer Composition / Contention
    if stacked_competing_optimizations >= 3:
        triggers.append({
            "law": "L9_DESTRUCTIVE_COMPOSITION",
            "archetype": "A6_DESTRUCTIVE_COMPOSITION",
            "severity": 22,
            "reason": f"Stacking {stacked_competing_optimizations} competing optimizations risks shared-resource collision or energy inversion.",
            "remediation": "Audit pairwise resource collisions (SMEM, HBM BW, dynamic range, DVFS) before full-stack composition.",
        })

    # Law 10: Amdahl Unaccelerated Serial Stage Ceiling
    if has_unaccelerated_serial_fraction >= 0.5:
        triggers.append({
            "law": "L10_AMDAHL_SERIAL_CEILING",
            "archetype": "A1_ROOFLINE_BW_LATENCY",
            "severity": 20,
            "reason": f"Unaccelerated serial fraction f={has_unaccelerated_serial_fraction:.2f} caps maximum end-to-end speedup at {1.0/has_unaccelerated_serial_fraction:.2f}x.",
            "remediation": "Target the dominant serial stage (e.g., straggler decode, host dispatch, or checkpoint sync) first.",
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


def main() -> None:
    catalog = build_catalog(REPO_ROOT)
    CATALOG_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    meta = catalog["metadata"]
    print(f"Analyzed {meta['source_labs_analyzed']} labs.")
    print(f"Total structured/legacy graveyard entries: {meta['total_graveyard_entries']}")
    print(f"Total ledger [NOT PROMISING] table rows:   {meta['total_ledger_not_promising_table_rows']}")
    print(f"Total claim.json NOT_PROMISING entries:    {meta['total_claim_json_not_promising_entries']}")
    print("\n--- By Universal Failure Archetype ---")
    for arch, info in sorted(catalog["archetype_summary"].items(), key=lambda kv: -kv[1]["count"]):
        print(f"  {arch:28s}: {info['count']:3d} ({info['share_pct']:5.2f}%) across {info['distinct_labs']:2d} labs | {info['name']}")
    print("\n--- By Canonical Kind ---")
    for k, v in catalog["kind_summary"].items():
        print(f"  {k:24s}: {v:3d}")
    print("\n--- By Hardware Tier ---")
    for t, info in catalog["hardware_tier_summary"].items():
        print(f"  {t:28s}: {info['count']:3d} ({info['share_pct']:5.2f}%)")
    print(f"\nWrote {CATALOG_PATH}")


if __name__ == "__main__":
    main()
