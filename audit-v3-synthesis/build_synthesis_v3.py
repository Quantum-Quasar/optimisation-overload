#!/usr/bin/env python3
"""Programmatic Repository Synthesis for optimisation-overload (Wave 24 / Audit v3).

Scans all 108 committed research & verifier labs (Waves 1-23), all 108 structured
ledgers (knowledge/ledgers/*.md), all 108 claim.json contracts, all PROOFS.md
derivations, and all 70 Lean 4.36.0 proof modules (proofs.lean) to produce a
deterministic, 100%-verified audit-v3-synthesis/repo_stats_v3.json.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = Path(__file__).resolve().parent / "repo_stats_v3.json"

# Canonical wave assignment for all 108 committed labs (Waves 1-23)
LAB_WAVE: dict[str, str] = {
    # Wave 1-2 (Foundational Loop 1 + Loop 2) — 5 labs
    "engram-cpu-benchmark": "Wave 1-2",
    "fused-topp-xgrammar": "Wave 1-2",
    "gemmini-subarray-dequant": "Wave 1-2",
    "hybrid-wand-bounds": "Wave 1-2",
    "mxfp4-hadamard-training": "Wave 1-2",
    # Wave 3 (Core Systems & Algos) — 8 labs
    "muon-vs-adamw-opt": "Wave 3",
    "kv-eviction-quant-lab": "Wave 3",
    "trellis-rate-distortion": "Wave 3",
    "mpk-megakernel-sched": "Wave 3",
    "agentic-cache-speculation": "Wave 3",
    "dualpipe-zbv-scheduler": "Wave 3",
    "video-sparse-attn-lab": "Wave 3",
    "rlvr-rollout-scheduling": "Wave 3",
    # Wave 4 (+ Wave 10 Loop 2 upgrades) — 5 labs
    "diloco-demo-comms": "Wave 4 + Wave 10 (Loop 2)",
    "dvfs-energy-pareto": "Wave 4 + Wave 10 (Loop 2)",
    "rabitq-seismic-retrieval": "Wave 4 + Wave 10 (Loop 2)",
    "vlm-token-pruning-lab": "Wave 4 + Wave 10 (Loop 2)",
    "cross-problem-verifier": "Wave 4",
    # Wave 5 (+ Wave 10 Loop 2 upgrade for mla-nsa) — 5 labs
    "mla-nsa-attention-lab": "Wave 5 + Wave 10 (Loop 2)",
    "disaggregated-pd-routing": "Wave 5",
    "ssm-hybrid-state-routing": "Wave 5",
    "moe-ep-alltoall-overlap": "Wave 5",
    "speculative-tree-medusa-eagle": "Wave 5",
    # Wave 6 — 5 labs
    "ttc-budget-forcing-lab": "Wave 6",
    "latent-reasoning-coconut": "Wave 6",
    "async-checkpoint-recovery": "Wave 6",
    "activation-checkpointing-dp": "Wave 6",
    "context-parallel-ring-attn": "Wave 6",
    # Wave 7 — 5 labs
    "byte-latent-tokenizer-lab": "Wave 7",
    "distill-onpolicy-logit-lab": "Wave 7",
    "data-mixing-scaling-laws": "Wave 7",
    "diffusion-caching-step-distill": "Wave 7",
    "speech-codec-streaming-lab": "Wave 7",
    # Wave 8 — 5 labs
    "tmac-lut-gemv-kernel": "Wave 8",
    "structured-linear-monarch": "Wave 8",
    "fp8-fp4-microscaling-formats": "Wave 8",
    "wafer-sram-dataflow-sim": "Wave 8",
    "randomized-sketching-svd": "Wave 8",
    # Wave 9 — 5 labs
    "tool-graph-parallel-sched": "Wave 9",
    "neural-pde-operator-lab": "Wave 9",
    "fsm-cfg-constrained-overhead": "Wave 9",
    "multi-agent-routing-cascades": "Wave 9",
    "verifier-wave-5-to-8": "Wave 9",
    # Wave 11 (Systems & Kernel Co-Design + Lean 4) — 5 labs
    "cuda-persistent-warp-spec": "Wave 11",
    "kv-tiering-cxl-nvme": "Wave 11",
    "zero-fsdp-comm-overlap": "Wave 11",
    "lora-multi-tenant-serving": "Wave 11",
    "quantized-comm-collectives": "Wave 11",
    # Wave 12 (Math & Algorithmic Frontiers + Lean 4) — 5 labs
    "fast-matmul-practical-crossover": "Wave 12",
    "subquadratic-kernel-attn": "Wave 12",
    "optimal-transport-routing": "Wave 12",
    "second-order-kfac-shampoo": "Wave 12",
    "sparse-training-rigl-24": "Wave 12",
    # Wave 13 (End-to-End Stack Simulators + Verifier Wave 3 + Lean 4) — 5 labs
    "e2e-inference-stack-sim": "Wave 13",
    "e2e-training-stack-sim": "Wave 13",
    "e2e-agentic-rag-stack-sim": "Wave 13",
    "e2e-rlvr-posttrain-sim": "Wave 13",
    "verifier-wave-9-to-12": "Wave 13",
    # Wave 14 (Audit v2 Synthesis, Meta-Verification & Primitives) — 5 labs
    "audit-v2-synthesis": "Wave 14",
    "composition-conflict-solver": "Wave 14",
    "final-verifier-all-labs": "Wave 14",
    "graveyard-meta-analysis": "Wave 14",
    "primitives-library-audit": "Wave 14",
    # Wave 15 (2027+ Frontiers I: #1, #2, #3, #5, #9) — 5 labs
    "async-rlvr-beyond-tau2": "Wave 15",
    "blackwell-tmem-megakernel": "Wave 15",
    "fp4-hybrid-bwd-quant": "Wave 15",
    "noniid-wan-diloco-byzantine": "Wave 15",
    "sub-1k-exact-sparse-attn": "Wave 15",
    # Wave 16 (2027+ Frontiers II: #4, #6, #7, #8, #10) — 5 labs
    "cxl3-learned-kv-fabric": "Wave 16",
    "lean4-ieee754-fp-bounds": "Wave 16",
    "online-conformal-agent-ood": "Wave 16",
    "soap-ddt24-codesign": "Wave 16",
    "unified-byte-audio-vlm": "Wave 16",
    # Wave 17 (2027+ Silicon & Fabrics) — 5 labs
    "energy-carbon-aware-fleet-sched": "Wave 17",
    "fp4-nvlink5-moe-alltoall": "Wave 17",
    "memory-centric-pim-hbm4-sim": "Wave 17",
    "photonic-optical-interconnect-sim": "Wave 17",
    "speculative-kv-compress-coopt": "Wave 17",
    # Wave 18 (Algorithmic, Reasoning & Confidential ML) — 5 labs
    "continual-lora-merging-catastrophe": "Wave 18",
    "diffusion-llm-parallel-decode": "Wave 18",
    "test-time-training-ttt-layers": "Wave 18",
    "verifier-free-selfplay-rlvr": "Wave 18",
    "zero-overhead-privacy-teellm": "Wave 18",
    # Wave 19 (Compiler, Codegen, Paged KV & RDMA) — 5 labs
    "dynamic-shape-ragged-compiler": "Wave 19",
    "fp6-int3-weight-dequant-lut": "Wave 19",
    "mlir-triton-autotune-search": "Wave 19",
    "sparse-kv-paged-attention-v4": "Wave 19",
    "zero-copy-rdma-gpudirect-async": "Wave 19",
    # Wave 20 (Multimodal, Robotics, 4DGS & World Models) — 5 labs
    "4d-gaussian-splat-neural-render": "Wave 20",
    "audio-duplex-interrupt-bargein": "Wave 20",
    "multimodal-rag-video-indexing": "Wave 20",
    "vla-robotics-realtime-control": "Wave 20",
    "world-model-video-rollout-sim": "Wave 20",
    # Wave 21 (Scaling, Post-Training & Agent Memory) — 5 labs
    "inference-optimal-chinchilla-v2": "Wave 21",
    "long-horizon-agent-memory-gc": "Wave 21",
    "mechanistic-pruning-circuit-distill": "Wave 21",
    "preference-opt-dpo-ipo-grpo-math": "Wave 21",
    "synthetic-data-curriculum-bandits": "Wave 21",
    # Wave 22 (Reliability, Thermal, Fleet & Storage) — 5 labs
    "cooling-liquid-thermal-throttling": "Wave 22",
    "heterogeneous-gpu-fleet-serving": "Wave 22",
    "nvme-zns-cxl-checkpoint-tiering": "Wave 22",
    "silent-data-corruption-sdc-guard": "Wave 22",
    "spot-preemptible-training-mdp": "Wave 22",
    # Wave 23 (Ultra-Long Context, Formal TTC & SciAI) — 5 labs
    "alphafold-triangle-attn-opt": "Wave 23",
    "causal-speculative-verification-tree": "Wave 23",
    "formal-lean4-tactic-search-ttc": "Wave 23",
    "graph-transformer-sparse-kernels": "Wave 23",
    "million-token-prefill-chunk-cp": "Wave 23",
}

# Domain grouping for all 45 Wave 15-23 Frontier Labs
WAVE_15_23_DOMAINS: dict[str, list[str]] = {
    "2027+ Frontiers (Waves 15-16)": [
        "fp4-hybrid-bwd-quant",
        "blackwell-tmem-megakernel",
        "sub-1k-exact-sparse-attn",
        "noniid-wan-diloco-byzantine",
        "async-rlvr-beyond-tau2",
        "soap-ddt24-codesign",
        "cxl3-learned-kv-fabric",
        "lean4-ieee754-fp-bounds",
        "online-conformal-agent-ood",
        "unified-byte-audio-vlm",
    ],
    "Silicon & Fabrics (Wave 17)": [
        "energy-carbon-aware-fleet-sched",
        "fp4-nvlink5-moe-alltoall",
        "memory-centric-pim-hbm4-sim",
        "photonic-optical-interconnect-sim",
        "speculative-kv-compress-coopt",
    ],
    "Algorithmic & Reasoning (Wave 18)": [
        "continual-lora-merging-catastrophe",
        "diffusion-llm-parallel-decode",
        "test-time-training-ttt-layers",
        "verifier-free-selfplay-rlvr",
        "zero-overhead-privacy-teellm",
    ],
    "Compiler & Kernel (Wave 19)": [
        "dynamic-shape-ragged-compiler",
        "fp6-int3-weight-dequant-lut",
        "mlir-triton-autotune-search",
        "sparse-kv-paged-attention-v4",
        "zero-copy-rdma-gpudirect-async",
    ],
    "Multimodal & Robotics (Wave 20)": [
        "4d-gaussian-splat-neural-render",
        "audio-duplex-interrupt-bargein",
        "multimodal-rag-video-indexing",
        "vla-robotics-realtime-control",
        "world-model-video-rollout-sim",
    ],
    "Scaling & Post-Training (Wave 21)": [
        "inference-optimal-chinchilla-v2",
        "long-horizon-agent-memory-gc",
        "mechanistic-pruning-circuit-distill",
        "preference-opt-dpo-ipo-grpo-math",
        "synthetic-data-curriculum-bandits",
    ],
    "Reliability & Power (Wave 22)": [
        "cooling-liquid-thermal-throttling",
        "heterogeneous-gpu-fleet-serving",
        "nvme-zns-cxl-checkpoint-tiering",
        "silent-data-corruption-sdc-guard",
        "spot-preemptible-training-mdp",
    ],
    "Ultra-Long & SciAI (Wave 23)": [
        "alphafold-triangle-attn-opt",
        "causal-speculative-verification-tree",
        "formal-lean4-tactic-search-ttc",
        "graph-transformer-sparse-kernels",
        "million-token-prefill-chunk-cp",
    ],
}

# Canonical audit sections in docs/AI Compute Optimization Audit.md
AUDIT_SECTIONS: dict[str, str] = {
    "3": "Sec 3: Asymptotic Math vs. Practical Speed",
    "4.1": "Sec 4.1: Exact & Subquadratic Attention",
    "4.2": "Sec 4.2: Decode, KV Compression, Tiering & Serving Systems",
    "4.3": "Sec 4.3: Sequence Alternatives, Sparsity, SSMs & MoE Routing",
    "4.4": "Sec 4.4: Generation, Sampling, Constrained Decoding & TTC",
    "4.5": "Sec 4.5: Training Efficiency, Optimizers & Low-Precision",
    "4.6": "Sec 4.6: Distributed Training, Pipeline, CP, FSDP & Collectives",
    "4.7": "Sec 4.7: Data Mixing, Scaling Laws & Distillation",
    "4.8": "Sec 4.8: Tokenization & Byte-Latent Models",
    "4.9": "Sec 4.9: Embeddings & Hybrid/Sparse/Vector Retrieval",
    "4.10": "Sec 4.10: Diffusion, Video, VLM, Audio & Scientific ML",
    "4.11": "Sec 4.11: Post-Training, RLHF & RLVR Efficiency",
    "4.12": "Sec 4.12: Checkpointing, Stragglers & Elastic Fault Recovery",
    "4.13": "Sec 4.13: Agentic & Compound AI System Efficiency",
    "5.1": "Sec 5.1: Winograd & Structured Linear Operators",
    "5.2": "Sec 5.2: LUT Arithmetic, Extreme Quant, Megakernels & Warp Spec",
    "5.3": "Sec 5.3: NPUs, Wafer-SRAM, Dataflows & Energy/DVFS Co-Design",
    "5.4": "Sec 5.4: Cross-Disciplinary Mathematical & CS Baselines",
    "6": "Sec 6: Deep-Dive Case Study: DeepSeek Engram Memory",
    "8.1": "Sec 8.1: Bet 1 — CPU Engram Benchmark",
    "8.2": "Sec 8.2: Bet 2 — Fused Top-p + Grammar Sampling",
    "8.3": "Sec 8.3: Bet 3 — Gemmini Sub-Array Dequantization",
    "8.4": "Sec 8.4: Bet 4 — Certified Hybrid WAND Bounds",
    "8.5": "Sec 8.5: Bet 5 — Native MXFP4 Hadamard Training",
    "Cross-Cutting": "Cross-Cutting: End-to-End Stacks, Meta-Verification & Synthesis",
}

CODE_EXTS = {".py", ".cpp", ".hpp", ".h", ".c", ".cu", ".cuh", ".scala", ".sh"}
DOC_EXTS = {".md"}
LEAN_EXTS = {".lean"}
JSON_EXTS = {".json"}


def count_file_lines(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def parse_lean_file(path: Path) -> dict[str, int]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    no_blk = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    no_blk = re.sub(r"--.*", "", no_blk)
    thms = re.findall(r"^\s*(?:private\s+|protected\s+)?theorem\s+([A-Za-z0-9_'\.]+)", no_blk, re.M)
    lems = re.findall(r"^\s*(?:private\s+|protected\s+)?lemma\s+([A-Za-z0-9_'\.]+)", no_blk, re.M)
    sorries = re.findall(r"\bsorry\b", no_blk)
    axioms = re.findall(r"^\s*axiom\s+", no_blk, re.M)
    return {
        "lines": len(txt.splitlines()),
        "theorems": len(thms),
        "lemmas": len(lems),
        "sorries": len(sorries),
        "axioms": len(axioms),
    }


def parse_ledger(path: Path) -> dict[str, Any]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    p = mx = np = 0
    m = re.search(r"^##\s+Pathway Verdict Summary.*?(?=^##\s+|\Z)", txt, re.M | re.S)
    if m:
        for line in m.group(0).splitlines():
            if not line.strip().startswith("|"):
                continue
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if (
                len(cols) < 2
                or cols[0].startswith(":---")
                or cols[0].startswith("---")
                or cols[0].lower() in ("pathway", "claim", "check", "wave / lab", "lab")
            ):
                continue
            v = cols[1]
            v_clean = re.sub(r"\[?NOT[_ ]PROMISING\]?", "", v, flags=re.I)
            has_np = bool(re.search(r"NOT[_ ]PROMISING", v, re.I))
            has_p = bool(re.search(r"\bPROMISING\b", v_clean, re.I))
            has_m = bool(re.search(r"\bMIXED\b", v, re.I))
            if has_p and has_np:
                mx += 1
            elif has_m:
                mx += 1
            elif has_np:
                np += 1
            elif has_p:
                p += 1

    grave = 0
    gm = re.search(r"^##\s+Structured Graveyard.*?(?=^##\s+|\Z)", txt, re.M | re.S)
    if gm:
        gsec = gm.group(0)
        g_entries = re.findall(r"(?:^|\n)\s*[-*]\s+(?:\*\*)?`?kind`?(?:\*\*)?\s*:", gsec, re.I)
        if not g_entries:
            g_entries = re.findall(r"(?:^|\n)\s*###\s+", gsec)
        grave = len(g_entries)

    prim = 0
    pm = re.search(r"^##\s+Reusable Verified Primitives.*?(?=^##\s+|\Z)", txt, re.M | re.S)
    if pm:
        prim = len(re.findall(r"(?:^|\n)\s*[-*]\s+\*\*", pm.group(0)))

    sec_match = re.search(r"-\s+\*\*Audit Section(?:\(s\))?:\*\*\s*(.+)", txt)
    audit_str = sec_match.group(1).strip() if sec_match else ""

    return {
        "lines": len(txt.splitlines()),
        "promising": p,
        "mixed": mx,
        "not_promising": np,
        "total_pathways": p + mx + np,
        "graveyard_entries": grave,
        "reusable_primitives": prim,
        "audit_header": audit_str,
    }


def extract_section_keys(raw_strings: list[str]) -> list[str]:
    joined = " ; ".join(raw_strings)
    found: set[str] = set()
    if re.search(r"cross[- ]?cutting", joined, re.I):
        found.add("Cross-Cutting")
    for a, b in re.findall(r"4\.(\d+)\s*[–-]\s*4\.(\d+)", joined):
        for k in range(int(a), int(b) + 1):
            key = f"4.{k}"
            if key in AUDIT_SECTIONS:
                found.add(key)
    for m in re.findall(r"\b([458]\.\d+)(?:\.\d+)?\b", joined):
        if m in AUDIT_SECTIONS:
            found.add(m)
    if re.search(r"(?:Sec(?:tion)?s?\s*|\b)3\b(?!\.\d)", joined):
        found.add("3")
    if re.search(r"(?:Sec(?:tion)?s?\s*|\b)6\b(?!\.\d)", joined):
        found.add("6")
    return sorted(found)


def parse_claim_json(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_text(encoding="utf-8"))
    raw_secs: list[str] = []
    if "audit_section" in d and isinstance(d["audit_section"], str):
        raw_secs.append(d["audit_section"])
    if "audit_sections" in d:
        if isinstance(d["audit_sections"], list):
            raw_secs.extend(str(x) for x in d["audit_sections"])
        elif isinstance(d["audit_sections"], str):
            raw_secs.append(d["audit_sections"])

    schema = "legacy_metrics"
    cp = cm = cnp = 0
    metric_count = 0

    if isinstance(d.get("claims"), list):
        schema = "canonical_v1"
        for c in d["claims"]:
            if not isinstance(c, dict):
                continue
            v = str(c.get("verdict", "")).upper().strip()
            if v == "PROMISING":
                cp += 1
            elif v == "MIXED":
                cm += 1
            elif v in ("NOT_PROMISING", "NOT PROMISING"):
                cnp += 1
    elif isinstance(d.get("verified_claims"), list):
        schema = "list_v0"
        for c in d["verified_claims"]:
            if not isinstance(c, dict):
                continue
            v = str(c.get("verdict") or c.get("status") or "").upper().strip()
            if v in ("PROMISING", "VERIFIED"):
                cp += 1
            elif v == "MIXED":
                cm += 1
            elif v in ("NOT_PROMISING", "NOT PROMISING"):
                cnp += 1
    elif isinstance(d.get("verified_claims"), dict):
        metric_count = len(d["verified_claims"])
    elif isinstance(d.get("verified_metrics"), dict):
        metric_count = len(d["verified_metrics"])

    return {
        "schema": schema,
        "raw_audit_sections": raw_secs,
        "promising": cp,
        "mixed": cm,
        "not_promising": cnp,
        "structured_claims_total": cp + cm + cnp,
        "scalar_metric_count": metric_count,
    }


def build_stats() -> dict[str, Any]:
    lab_dirs = sorted(
        slug for slug in LAB_WAVE
        if (REPO_ROOT / slug / "claim.json").exists()
    )

    labs_detail: list[dict[str, Any]] = []
    section_coverage: dict[str, list[str]] = {k: [] for k in AUDIT_SECTIONS}
    wave_summary: dict[str, dict[str, int]] = {}

    totals: dict[str, Any] = {
        "committed_labs": len(lab_dirs),
        "wave_1_to_13_labs": 0,
        "wave_14_labs": 0,
        "wave_15_to_23_labs": 0,
        "code_lines": 0,
        "doc_lines": 0,
        "lean_lines": 0,
        "json_lines": 0,
        "total_lab_lines": 0,
        "proofs_md_modules": 0,
        "lean_modules": 0,
        "lean_theorems": 0,
        "lean_lemmas": 0,
        "lean_sorries": 0,
        "lean_axioms": 0,
        "claim_json_canonical_v1_labs": 0,
        "claim_json_list_v0_labs": 0,
        "claim_json_legacy_metrics_labs": 0,
        "claim_json_structured_promising": 0,
        "claim_json_structured_mixed": 0,
        "claim_json_structured_not_promising": 0,
        "claim_json_scalar_metrics": 0,
        "ledger_count": 0,
        "ledger_promising": 0,
        "ledger_mixed": 0,
        "ledger_not_promising": 0,
        "ledger_total_pathways": 0,
        "graveyard_entries": 0,
        "reusable_primitives": 0,
    }

    for slug in lab_dirs:
        ldir = REPO_ROOT / slug
        wave = LAB_WAVE[slug]
        if wave == "Wave 14":
            totals["wave_14_labs"] += 1
        elif any(wave == f"Wave {k}" for k in range(15, 24)):
            totals["wave_15_to_23_labs"] += 1
        else:
            totals["wave_1_to_13_labs"] += 1

        code_l = doc_l = lean_l = json_l = 0
        for root, dirs, files in os.walk(ldir):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", ".git")]
            for fn in files:
                fp = Path(root) / fn
                ext = fp.suffix.lower()
                if ext in CODE_EXTS:
                    code_l += count_file_lines(fp)
                elif ext in DOC_EXTS:
                    doc_l += count_file_lines(fp)
                elif ext in LEAN_EXTS:
                    lean_l += count_file_lines(fp)
                elif ext in JSON_EXTS:
                    json_l += count_file_lines(fp)

        claim_info = parse_claim_json(ldir / "claim.json")
        ledger_path = REPO_ROOT / "knowledge" / "ledgers" / f"{slug}.md"
        has_ledger = ledger_path.exists()
        ledger_info = parse_ledger(ledger_path) if has_ledger else {}

        proofs_md = (ldir / "PROOFS.md").exists()
        lean_path = ldir / "proofs.lean"
        lean_info = parse_lean_file(lean_path) if lean_path.exists() else None

        raw_sec_list = list(claim_info["raw_audit_sections"])
        if ledger_info.get("audit_header"):
            raw_sec_list.append(ledger_info["audit_header"])
        sec_keys = extract_section_keys(raw_sec_list)
        for sk in sec_keys:
            if slug not in section_coverage[sk]:
                section_coverage[sk].append(slug)

        totals["code_lines"] += code_l
        totals["doc_lines"] += doc_l
        totals["lean_lines"] += lean_l
        totals["json_lines"] += json_l
        totals["total_lab_lines"] += code_l + doc_l + lean_l + json_l
        if proofs_md:
            totals["proofs_md_modules"] += 1
        if lean_info:
            totals["lean_modules"] += 1
            totals["lean_theorems"] += lean_info["theorems"]
            totals["lean_lemmas"] += lean_info["lemmas"]
            totals["lean_sorries"] += lean_info["sorries"]
            totals["lean_axioms"] += lean_info["axioms"]
        if claim_info["schema"] == "canonical_v1":
            totals["claim_json_canonical_v1_labs"] += 1
        elif claim_info["schema"] == "list_v0":
            totals["claim_json_list_v0_labs"] += 1
        else:
            totals["claim_json_legacy_metrics_labs"] += 1

        totals["claim_json_structured_promising"] += claim_info["promising"]
        totals["claim_json_structured_mixed"] += claim_info["mixed"]
        totals["claim_json_structured_not_promising"] += claim_info["not_promising"]
        totals["claim_json_scalar_metrics"] += claim_info["scalar_metric_count"]

        if has_ledger:
            totals["ledger_count"] += 1
        totals["ledger_promising"] += ledger_info.get("promising", 0)
        totals["ledger_mixed"] += ledger_info.get("mixed", 0)
        totals["ledger_not_promising"] += ledger_info.get("not_promising", 0)
        totals["ledger_total_pathways"] += ledger_info.get("total_pathways", 0)
        totals["graveyard_entries"] += ledger_info.get("graveyard_entries", 0)
        totals["reusable_primitives"] += ledger_info.get("reusable_primitives", 0)

        ws = wave_summary.setdefault(
            wave,
            {
                "labs": 0,
                "code_lines": 0,
                "lean_modules": 0,
                "lean_theorems": 0,
                "pathways": 0,
                "promising": 0,
                "mixed": 0,
                "not_promising": 0,
                "graveyard_entries": 0,
                "reusable_primitives": 0,
            },
        )
        ws["labs"] += 1
        ws["code_lines"] += code_l
        ws["lean_modules"] += 1 if lean_info else 0
        ws["lean_theorems"] += lean_info["theorems"] if lean_info else 0
        ws["pathways"] += ledger_info.get("total_pathways", 0)
        ws["promising"] += ledger_info.get("promising", 0)
        ws["mixed"] += ledger_info.get("mixed", 0)
        ws["not_promising"] += ledger_info.get("not_promising", 0)
        ws["graveyard_entries"] += ledger_info.get("graveyard_entries", 0)
        ws["reusable_primitives"] += ledger_info.get("reusable_primitives", 0)

        labs_detail.append({
            "slug": slug,
            "wave": wave,
            "audit_sections": sec_keys,
            "code_lines": code_l,
            "doc_lines": doc_l,
            "lean_lines": lean_l,
            "json_lines": json_l,
            "has_proofs_md": proofs_md,
            "has_lean": lean_info is not None,
            "lean_theorems": lean_info["theorems"] if lean_info else 0,
            "lean_sorries": lean_info["sorries"] if lean_info else 0,
            "lean_axioms": lean_info["axioms"] if lean_info else 0,
            "claim_json": claim_info,
            "ledger": ledger_info,
        })

    # Shared docs & knowledge lines (excluding audit-v3-synthesis ledger)
    shared_doc_lines = 0
    for fp in [
        REPO_ROOT / "contribution.md",
        REPO_ROOT / "knowledge" / "SCHEMA.md",
        REPO_ROOT / "knowledge" / "INDEX.md",
        REPO_ROOT / "knowledge" / "BOARD.md",
        REPO_ROOT / "knowledge" / "COMPOSITION.md",
        REPO_ROOT / "docs" / "AI Compute Optimization Audit.md",
    ]:
        if fp.exists():
            shared_doc_lines += count_file_lines(fp)
    ledger_total_lines = sum(
        count_file_lines(REPO_ROOT / "knowledge" / "ledgers" / f"{slug}.md")
        for slug in lab_dirs
        if (REPO_ROOT / "knowledge" / "ledgers" / f"{slug}.md").exists()
    )
    totals["shared_registry_doc_lines"] = shared_doc_lines
    totals["ledger_doc_lines"] = ledger_total_lines
    totals["grand_total_repo_lines"] = (
        totals["total_lab_lines"] + shared_doc_lines + ledger_total_lines
    )

    covered_sections = sum(1 for v in section_coverage.values() if len(v) > 0)
    totals["audit_sections_total"] = len(AUDIT_SECTIONS)
    totals["audit_sections_covered"] = covered_sections
    totals["audit_coverage_pct"] = round(100.0 * covered_sections / len(AUDIT_SECTIONS), 2)
    totals["falsification_rate_pct"] = round(
        100.0 * totals["ledger_not_promising"] / max(1, totals["ledger_total_pathways"]), 2
    )

    # Summarize Waves 15-23 domain groups
    lab_by_slug = {item["slug"]: item for item in labs_detail}
    domain_summary: dict[str, dict[str, Any]] = {}
    for dname, slugs in WAVE_15_23_DOMAINS.items():
        domain_summary[dname] = {
            "lab_count": len(slugs),
            "labs": slugs,
            "code_lines": sum(lab_by_slug[s]["code_lines"] for s in slugs if s in lab_by_slug),
            "lean_modules": sum(1 for s in slugs if s in lab_by_slug and lab_by_slug[s]["has_lean"]),
            "lean_theorems": sum(lab_by_slug[s]["lean_theorems"] for s in slugs if s in lab_by_slug),
            "pathways": sum(lab_by_slug[s]["ledger"].get("total_pathways", 0) for s in slugs if s in lab_by_slug),
            "promising": sum(lab_by_slug[s]["ledger"].get("promising", 0) for s in slugs if s in lab_by_slug),
            "mixed": sum(lab_by_slug[s]["ledger"].get("mixed", 0) for s in slugs if s in lab_by_slug),
            "not_promising": sum(lab_by_slug[s]["ledger"].get("not_promising", 0) for s in slugs if s in lab_by_slug),
            "graveyard_entries": sum(lab_by_slug[s]["ledger"].get("graveyard_entries", 0) for s in slugs if s in lab_by_slug),
            "reusable_primitives": sum(lab_by_slug[s]["ledger"].get("reusable_primitives", 0) for s in slugs if s in lab_by_slug),
        }

    return {
        "schema_version": "1.0",
        "generated_date": "2026-12-18",
        "scope": "Waves 1-23 (108 committed labs, 70 Lean 4.36.0 modules, pre-Wave-24 synthesis)",
        "totals": totals,
        "wave_summary": wave_summary,
        "wave_15_to_23_domains": domain_summary,
        "audit_section_coverage": {
            k: {"title": AUDIT_SECTIONS[k], "lab_count": len(v), "labs": v}
            for k, v in section_coverage.items()
        },
        "labs": labs_detail,
    }


def main() -> None:
    stats = build_stats()
    OUT_JSON.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    t = stats["totals"]
    print(f"Wrote {OUT_JSON}")
    print(f"  Committed labs:          {t['committed_labs']} (W1-13={t['wave_1_to_13_labs']}, W14={t['wave_14_labs']}, W15-23={t['wave_15_to_23_labs']})")
    print(f"  Total repo lines:        {t['grand_total_repo_lines']:,} (code={t['code_lines']:,}, lab_docs={t['doc_lines']:,}, lean={t['lean_lines']:,}, json={t['json_lines']:,}, ledgers={t['ledger_doc_lines']:,}, shared={t['shared_registry_doc_lines']:,})")
    print(f"  PROOFS.md modules:       {t['proofs_md_modules']}")
    print(f"  Lean 4.36.0 corpus:      {t['lean_modules']} modules, {t['lean_theorems']} theorems ({t['lean_sorries']} sorry, {t['lean_axioms']} axioms)")
    print(f"  Ledger pathways (108):   {t['ledger_total_pathways']} ({t['ledger_promising']} PROMISING, {t['ledger_mixed']} MIXED, {t['ledger_not_promising']} NOT PROMISING | {t['falsification_rate_pct']}% falsified)")
    print(f"  claim.json structured:   {t['claim_json_structured_promising']} PROMISING, {t['claim_json_structured_mixed']} MIXED, {t['claim_json_structured_not_promising']} NOT_PROMISING (canonical_v1={t['claim_json_canonical_v1_labs']}, list_v0={t['claim_json_list_v0_labs']}, legacy={t['claim_json_legacy_metrics_labs']}, +{t['claim_json_scalar_metrics']} scalar metrics)")
    print(f"  Graveyard entries:       {t['graveyard_entries']} | Reusable primitives: {t['reusable_primitives']}")
    print(f"  Audit section coverage:  {t['audit_sections_covered']}/{t['audit_sections_total']} ({t['audit_coverage_pct']}%)")
    uncovered = [k for k, v in stats["audit_section_coverage"].items() if v["lab_count"] == 0]
    if uncovered:
        print(f"  WARNING uncovered audit sections: {uncovered}")


if __name__ == "__main__":
    main()
