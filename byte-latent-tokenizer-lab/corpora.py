"""Deterministic multi-domain byte corpora and stress-test streams for
tokenization vs. Byte Latent Transformer (BLT) entropy patching benchmarks.
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Dict, List, Tuple


def _build_english_prose() -> str:
    paragraphs = [
        (
            "In the middle of the twentieth century, information theory established "
            "a quantitative foundation for communication and data compression. "
            "Claude Shannon demonstrated that the entropy of a discrete source "
            "determines the minimum average number of bits required to represent "
            "each symbol without loss. In modern language modeling, the choice of "
            "subword vocabulary directly shapes the trade-off between sequence length, "
            "embedding table footprint, and out-of-distribution generalization."
        ),
        (
            "When a transformer processes natural language, most bytes inside familiar "
            "words are highly predictable once the first one or two characters have "
            "been observed. As a result, allocating equal compute to every byte wastes "
            "floating-point operations on low-entropy continuations, while fixed-size "
            "subword vocabularies still struggle with rare morphological inflections, "
            "typos, and character-level manipulation tasks such as spelling or counting."
        ),
        (
            "Dynamic entropy patching offers an alternative to static subword merging "
            "by grouping contiguous bytes into variable-length patches whenever the "
            "predicted next-byte entropy remains below a calibrated threshold. "
            "However, the compute advantage depends critically on the ratio between "
            "local byte-level encoding overhead and global latent transformer depth, "
            "as well as the entropy distribution of the incoming byte stream."
        ),
        (
            "At the same time, cross-whitespace superword tokenization extends byte "
            "pair encoding beyond word boundaries so that frequent multi-word phrases "
            "such as in the, of the, for the, on the, and as well as collapse into "
            "single tokens. This reduces sequence length and attention memory across "
            "long documents, though it introduces new failure modes at syntactic and "
            "numerical edit boundaries."
        ),
    ]
    # Repeat with slight deterministic variations to provide a realistic training & eval corpus
    variations = [
        "Furthermore, in the context of large-scale serving, memory bandwidth during "
        "autoregressive decoding dominates latency whenever batch sizes are small. ",
        "In addition, reducing the number of decoding steps per kilobyte of output "
        "directly improves both throughput and key-value cache capacity across "
        "long-context workloads. ",
        "Consequently, researchers evaluate tokenizers not only by CPU throughput "
        "but also by fertility, compression ratio, and end-to-end FLOPs per byte. ",
    ]
    blocks = []
    for i in range(6):
        blocks.append(paragraphs[i % len(paragraphs)])
        blocks.append(variations[i % len(variations)] + paragraphs[(i + 1) % len(paragraphs)])
    return "\n\n".join(blocks)


def _build_code_corpus() -> str:
    snippets = [
        '''def compute_attention_scores(query, key, scale_factor: float) -> list:
    """Compute scaled dot-product attention weights for a single head."""
    scores = []
    for i in range(len(query)):
        row = []
        for j in range(len(key)):
            dot_val = sum(q * k for q, k in zip(query[i], key[j]))
            row.append(dot_val * scale_factor)
        scores.append(row)
    return scores
''',
        '''class TokenCacheBuffer:
    def __init__(self, max_tokens: int, head_dim: int):
        self.max_tokens = max_tokens
        self.head_dim = head_dim
        self.length = 0
        self.keys = []
        self.values = []

    def append(self, key_vec, val_vec) -> bool:
        if self.length >= self.max_tokens:
            return False
        self.keys.append(key_vec)
        self.values.append(val_vec)
        self.length += 1
        return True
''',
        '''#include <vector>
#include <cstdint>
#include <cmath>

struct PatchBoundary {
    uint32_t start_offset;
    uint32_t patch_length;
    float mean_entropy;
};

std::vector<PatchBoundary> segment_bytes(const std::vector<float>& entropies, float threshold) {
    std::vector<PatchBoundary> patches;
    uint32_t start = 0;
    for (uint32_t i = 1; i < entropies.size(); ++i) {
        if (entropies[i] > threshold) {
            patches.push_back({start, i - start, entropies[i]});
            start = i;
        }
    }
    if (start < entropies.size()) {
        patches.push_back({start, static_cast<uint32_t>(entropies.size()) - start, 0.0f});
    }
    return patches;
}
''',
    ]
    blocks = []
    for i in range(5):
        blocks.append(snippets[i % len(snippets)])
    return "\n".join(blocks)


def _build_math_latex() -> str:
    blocks = [
        r"""\begin{theorem}[Entropy Patching Crossover]
Let $F_{\text{global}}$ denote the per-step FLOPs of the global latent transformer,
$F_{\text{local}}$ the per-byte FLOPs of the local encoder and decoder, and
$F_{\text{lm}} = 2 d V$ the vocabulary projection FLOPs.
Then dynamic patching with mean patch size $\bar{P}$ beats BPE with compression $c$ iff:
$$F_{\text{local}} + \frac{F_{\text{global}}}{\bar{P}} < \frac{F_{\text{global}} + F_{\text{lm}}}{c}.$$
\end{theorem}""",
        r"""\begin{align}
H(b_t \mid b_{<t}) &= -\sum_{v=0}^{255} p(v \mid b_{<t}) \log_2 p(v \mid b_{<t}), \\
\Delta H_t &= H(b_t \mid b_{<t}) - H(b_{t-1} \mid b_{<t-1}), \\
\mathcal{L}(\theta) &= -\frac{1}{N} \sum_{t=1}^{N} \log p_\theta(b_t \mid b_{<t}).
\end{align}""",
        (
            "Arithmetic verification examples:\n"
            "482917 + 193845 = 676762\n"
            "918273 - 456182 = 462091\n"
            "314159 * 271828 = 85397212652\n"
            "1048576 / 2048 = 512\n"
            "739201 + 847192 = 1586393\n"
            "592837 - 183920 = 408917\n"
        ),
    ]
    return "\n\n".join(blocks * 5)


def _build_multilingual_utf8() -> str:
    # Real UTF-8 multilingual text: Devanagari (Hindi, 3 bytes/char),
    # CJK (Chinese/Japanese, 3 bytes/char), Cyrillic (2 bytes/char), French/German (1-2 bytes/char)
    segments = [
        # Hindi (Devanagari)
        "भारत में कृत्रिम बुद्धिमत्ता और भाषा मॉडल का विकास तेजी से हो रहा है। "
        "टोकनाइजेशन की दक्षता बहुभाषी मॉडल के लिए अत्यंत महत्वपूर्ण है। "
        "जब शब्दकोश छोटा होता है तो हिंदी पाठ के लिए अधिक टोकन लगते हैं।",
        # Chinese (CJK)
        "在大规模语言模型中，分词效率直接决定了序列长度与推理延迟。"
        "基于字节熵的动态分块方法能够在不依赖固定词表的情况下压缩低熵片段，"
        "但在高熵多语言字节流上需要谨慎控制分块下界。",
        # Japanese
        "自然言語処理におけるトークン化は計算効率と記憶容量に大きく影響します。"
        "バイト単位の動的パッチ分割は文字レベルの精度を維持します。",
        # French & German
        "L'optimisation des modèles de langage nécessite une analyse rigoureuse de la compression. "
        "Die Effizienz der Tokenisierung beeinflusst unmittelbar den Speicherbedarf und die Latenz.",
        # Russian (Cyrillic)
        "Эффективность токенизации напрямую влияет на вычислительные затраты трансформера.",
    ]
    return "\n".join(segments * 5)


def _build_stress_streams() -> Dict[str, bytes]:
    # 1. Compressed / minified JSON with UUID-like hashes and numeric metrics
    records = []
    for i in range(45):
        h = hashlib.sha256(f"record-{i}-seed-2026".encode()).hexdigest()
        records.append({
            "id": f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}",
            "ts": 1797580800 + i * 17,
            "lat_ms": round(12.345 + (i * 7 % 19) * 0.413, 3),
            "ok": (i % 3 != 0),
            "sig": h[32:48],
        })
    compressed_json = json.dumps(records, separators=(",", ":")).encode("utf-8")

    # 2. Base64 high-entropy payload (deterministic SHA-256 chain)
    raw_chunks = []
    state = b"blt-stress-base64-seed-2026"
    for _ in range(120):
        state = hashlib.sha256(state).digest()
        raw_chunks.append(state)
    base64_stream = base64.b64encode(b"".join(raw_chunks))

    # 3. Hex hashes (SHA-256 digests)
    hex_lines = []
    for i in range(80):
        hex_lines.append(hashlib.sha256(f"hash-block-{i}".encode()).hexdigest())
    hex_hashes = "\n".join(hex_lines).encode("utf-8")

    # 4. High-entropy multilingual UTF-8 (dense unique CJK/Indic/Cyrillic codepoints)
    chars = []
    # Mix across Devanagari (0x0905-0x0939), CJK (0x4E00-0x5200), Cyrillic (0x0410-0x044F)
    rng_state = 123456789
    for _ in range(1800):
        rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
        bucket = rng_state % 3
        if bucket == 0:
            cp = 0x0905 + (rng_state // 3) % 50
        elif bucket == 1:
            cp = 0x4E00 + (rng_state // 3) % 800
        else:
            cp = 0x0410 + (rng_state // 3) % 60
        chars.append(chr(cp))
    high_entropy_utf8 = "".join(chars).encode("utf-8")

    # 5. Low-entropy boilerplate Python/JSON code
    bp_lines = []
    for i in range(80):
        bp_lines.append(
            f"    def get_field_{i:02d}(self) -> int:\n"
            f"        return self._field_{i:02d}\n"
        )
    boilerplate_code = ("class AutoGeneratedConfig:\n" + "\n".join(bp_lines)).encode("utf-8")

    return {
        "compressed_json": compressed_json,
        "base64_stream": base64_stream,
        "hex_hashes": hex_hashes,
        "high_entropy_utf8": high_entropy_utf8,
        "boilerplate_code": boilerplate_code,
    }


def get_domain_corpora() -> Dict[str, Tuple[bytes, bytes]]:
    """Return train/eval byte splits for each of the 4 core domains."""
    raw = {
        "english_prose": _build_english_prose().encode("utf-8"),
        "code": _build_code_corpus().encode("utf-8"),
        "math_latex": _build_math_latex().encode("utf-8"),
        "multilingual_utf8": _build_multilingual_utf8().encode("utf-8"),
    }
    splits: Dict[str, Tuple[bytes, bytes]] = {}
    for name, data in raw.items():
        # 70% train, 30% eval split on a clean UTF-8 boundary
        cut = int(len(data) * 0.70)
        while cut < len(data) and (data[cut] & 0xC0) == 0x80:
            cut += 1
        splits[name] = (data[:cut], data[cut:])
    return splits


def get_stress_streams() -> Dict[str, bytes]:
    """Return high-entropy and low-entropy stress-test byte streams."""
    return _build_stress_streams()


def get_probe_suites() -> Dict[str, List[str]]:
    """Return deterministic probes for character/spelling, arithmetic digit-splitting,
    and code edit-boundary preservation."""
    return {
        "spelling_probes": [
            "strawberry",
            "tokenization",
            "supercalifragilistic",
            "representation",
            "quantization",
            "backpropagation",
            "transformers",
            "multiprocessing",
            "implementation",
            "concatenation",
        ],
        "arithmetic_probes": [
            "482917 + 193845 = 676762",
            "918273 - 456182 = 462091",
            "314159 * 271828 = 85397212652",
            "1048576 / 2048 = 512",
            "739201 + 847192 = 1586393",
            "592837 - 183920 = 408917",
            "123456 + 654321 = 777777",
            "999999 - 123456 = 876543",
        ],
        "code_edit_probes": [
            ("return scores", "return weights"),
            ("if self.length >= self.max_tokens:", "if self.length >= self.capacity:"),
            ("for i in range(len(query)):", "for idx in range(len(query)):"),
            ("self.keys.append(key_vec)", "self.keys.append(new_key)"),
            ("if (entropies[i] > threshold)", "if (entropies[i] > limit)"),
            ("return True", "return False"),
            ("in the middle of the", "in the center of the"),
            ("as well as the", "as well as a"),
        ],
    }
