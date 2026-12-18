"""On-the-fly C++20 AVX-512 compiler and ctypes bridge for simd_kernel.cpp.

Compiles into a temporary directory under /tmp and cleans up automatically at exit,
ensuring zero ELF binaries are ever left inside the repository.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CPP_SRC = os.path.join(THIS_DIR, "simd_kernel.cpp")

_COMPILED_LIB: Optional[ctypes.CDLL] = None
_TMP_BUILD_DIR: Optional[str] = None


def cleanup_simd_build() -> None:
    global _TMP_BUILD_DIR
    if _TMP_BUILD_DIR and os.path.exists(_TMP_BUILD_DIR):
        shutil.rmtree(_TMP_BUILD_DIR, ignore_errors=True)
        _TMP_BUILD_DIR = None


atexit.register(cleanup_simd_build)


def load_simd_library() -> ctypes.CDLL:
    """Compile simd_kernel.cpp with g++ -std=c++20 -O3 -march=native into /tmp and load it."""
    global _COMPILED_LIB, _TMP_BUILD_DIR
    if _COMPILED_LIB is not None:
        return _COMPILED_LIB

    _TMP_BUILD_DIR = tempfile.mkdtemp(prefix="rabitq_avx512_")
    so_path = os.path.join(_TMP_BUILD_DIR, "libsimd_kernel.so")
    cmd = [
        "g++",
        "-std=c++20",
        "-O3",
        "-march=native",
        "-shared",
        "-fPIC",
        "-fno-math-errno",
        CPP_SRC,
        "-o",
        so_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile simd_kernel.cpp:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.avx512_fp32_ip.argtypes = [c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32, c_f32_p]
    lib.avx512_fp32_ip.restype = None

    lib.avx512_fp32_rerank_subset.argtypes = [
        c_f32_p, c_f32_p, c_i32_p, ctypes.c_int32, ctypes.c_int32, c_f32_p
    ]
    lib.avx512_fp32_rerank_subset.restype = None

    lib.avx512_rabitq_1bit_fastscan.argtypes = [
        c_u8_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        c_f32_p,
    ]
    lib.avx512_rabitq_1bit_fastscan.restype = None

    lib.avx512_rabitq_4bit_subset.argtypes = [
        c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        c_i32_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, c_f32_p,
    ]
    lib.avx512_rabitq_4bit_subset.restype = None

    lib.avx512_ivfpq_4bit_fastscan.argtypes = [
        c_u8_p, c_u8_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, c_f32_p,
    ]
    lib.avx512_ivfpq_4bit_fastscan.restype = None

    lib.avx512_seismic_search_query.argtypes = [
        c_i32_p, ctypes.c_int32, c_f32_p,
        c_i32_p, c_i32_p, c_i32_p,
        c_i32_p, c_i32_p, c_f32_p,
        c_i32_p, c_i32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        c_i32_p, c_f32_p, c_i32_p,
    ]
    lib.avx512_seismic_search_query.restype = None

    lib.avx512_hybrid_seismic_rabitq_query.argtypes = [
        c_i32_p, ctypes.c_int32, c_f32_p, c_f32_p,
        c_i32_p, c_i32_p, c_i32_p,
        c_i32_p, c_i32_p, c_f32_p, c_f32_p,
        c_i32_p, c_i32_p, c_f32_p,
        c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        c_i32_p, c_f32_p, c_i32_p,
    ]
    lib.avx512_hybrid_seismic_rabitq_query.restype = None

    _COMPILED_LIB = lib
    return lib


def pack_fastscan_blocks(nibbles_u8: np.ndarray) -> np.ndarray:
    """Pack (N, M) uint8 nibbles in [0..15] into AVX-512 interleaved 64-doc blocks.

    Output shape: (n_blocks, M // 2, 64) contiguous uint8, where each byte packs
    nibble 2*p in low 4 bits and nibble 2*p+1 in high 4 bits.
    """
    n_docs, m = nibbles_u8.shape
    assert m % 2 == 0, "m_nibbles must be even"
    n_blocks = (n_docs + 63) // 64
    padded_n = n_blocks * 64
    if padded_n > n_docs:
        pad = np.zeros((padded_n, m), dtype=np.uint8)
        pad[:n_docs] = nibbles_u8
    else:
        pad = np.ascontiguousarray(nibbles_u8, dtype=np.uint8)

    packed_bytes = (pad[:, 0::2] & 0x0F) | ((pad[:, 1::2] & 0x0F) << 4)
    blocks = packed_bytes.reshape(n_blocks, 64, m // 2).transpose(0, 2, 1)
    return np.ascontiguousarray(blocks, dtype=np.uint8)


def pack_rabitq_4bit_codes(msb_nibbles: np.ndarray, mag_codes: np.ndarray) -> np.ndarray:
    """Pack 4-bit RaBitQ codes (sign + 3-bit mag) into (N, D//2) uint8 for AVX-512 decoding."""
    n_docs, m_nib = msb_nibbles.shape
    dim = m_nib * 4
    b0 = (msb_nibbles & 1).astype(np.uint8)
    b1 = ((msb_nibbles >> 1) & 1).astype(np.uint8)
    b2 = ((msb_nibbles >> 2) & 1).astype(np.uint8)
    b3 = ((msb_nibbles >> 3) & 1).astype(np.uint8)
    signs = np.stack([b0, b1, b2, b3], axis=2).reshape(n_docs, dim)
    mag = mag_codes.astype(np.uint8)
    code4 = np.where(signs == 1, 8 + mag, 7 - mag).astype(np.uint8)
    packed = (code4[:, 0::2] & 0x0F) | ((code4[:, 1::2] & 0x0F) << 4)
    return np.ascontiguousarray(packed, dtype=np.uint8)


@dataclass
class FlatSeismicIndex:
    """Contiguous C++20-friendly flat representation of a fitted SeismicIndex."""
    n_docs: int
    vocab_size: int
    n_blocks: int
    term_blk_ptr: np.ndarray
    blk_doc_ptr: np.ndarray
    blk_doc_ids: np.ndarray
    blk_sum_ptr: np.ndarray
    blk_sum_terms: np.ndarray
    blk_sum_w: np.ndarray
    fwd_ptr: np.ndarray
    fwd_terms: np.ndarray
    fwd_w: np.ndarray


def flatten_seismic_index(seismic_idx) -> FlatSeismicIndex:
    """Convert Python SeismicIndex into flat contiguous NumPy arrays for C++20 AVX-512."""
    v = seismic_idx.vocab_size
    n_docs = seismic_idx.n_docs

    term_blk_ptr = np.zeros(v + 1, dtype=np.int32)
    blk_doc_ptr_list = [0]
    blk_doc_ids_list: List[np.ndarray] = []
    blk_sum_ptr_list = [0]
    blk_sum_terms_list: List[np.ndarray] = []
    blk_sum_w_list: List[np.ndarray] = []

    b_count = 0
    for t in range(v):
        blocks = seismic_idx.inverted_blocks[t]
        for blk in blocks:
            blk_doc_ids_list.append(blk.doc_ids.astype(np.int32, copy=False))
            blk_doc_ptr_list.append(blk_doc_ptr_list[-1] + len(blk.doc_ids))
            blk_sum_terms_list.append(blk.summary_terms.astype(np.int32, copy=False))
            blk_sum_w_list.append(blk.summary_max_w.astype(np.float32, copy=False))
            blk_sum_ptr_list.append(blk_sum_ptr_list[-1] + len(blk.summary_terms))
            b_count += 1
        term_blk_ptr[t + 1] = b_count

    fwd_ptr = np.zeros(n_docs + 1, dtype=np.int32)
    fwd_terms_list: List[np.ndarray] = []
    fwd_w_list: List[np.ndarray] = []
    for d in range(n_docs):
        ft = seismic_idx.forward_terms[d]
        fw = seismic_idx.forward_weights[d]
        fwd_terms_list.append(ft.astype(np.int32, copy=False))
        fwd_w_list.append(fw.astype(np.float32, copy=False))
        fwd_ptr[d + 1] = fwd_ptr[d] + len(ft)

    return FlatSeismicIndex(
        n_docs=n_docs,
        vocab_size=v,
        n_blocks=b_count,
        term_blk_ptr=np.ascontiguousarray(term_blk_ptr, dtype=np.int32),
        blk_doc_ptr=np.ascontiguousarray(blk_doc_ptr_list, dtype=np.int32),
        blk_doc_ids=np.ascontiguousarray(np.concatenate(blk_doc_ids_list) if blk_doc_ids_list else np.empty(0, dtype=np.int32)),
        blk_sum_ptr=np.ascontiguousarray(blk_sum_ptr_list, dtype=np.int32),
        blk_sum_terms=np.ascontiguousarray(np.concatenate(blk_sum_terms_list) if blk_sum_terms_list else np.empty(0, dtype=np.int32)),
        blk_sum_w=np.ascontiguousarray(np.concatenate(blk_sum_w_list) if blk_sum_w_list else np.empty(0, dtype=np.float32)),
        fwd_ptr=np.ascontiguousarray(fwd_ptr, dtype=np.int32),
        fwd_terms=np.ascontiguousarray(np.concatenate(fwd_terms_list) if fwd_terms_list else np.empty(0, dtype=np.int32)),
        fwd_w=np.ascontiguousarray(np.concatenate(fwd_w_list) if fwd_w_list else np.empty(0, dtype=np.float32)),
    )


def _f32_p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i32_p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _u8_p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


class SIMDKernel:
    """High-level wrapper around the compiled C++20 AVX-512 kernel library."""

    def __init__(self) -> None:
        self.lib = load_simd_library()

    def fp32_ip(self, docs: np.ndarray, q: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        docs_c = np.ascontiguousarray(docs, dtype=np.float32)
        q_c = np.ascontiguousarray(q, dtype=np.float32)
        if out is None:
            out = np.empty(docs_c.shape[0], dtype=np.float32)
        self.lib.avx512_fp32_ip(_f32_p(docs_c), _f32_p(q_c), docs_c.shape[0], docs_c.shape[1], _f32_p(out))
        return out

    def fp32_rerank_subset(
        self, docs: np.ndarray, q: np.ndarray, cand_ids: np.ndarray, out: Optional[np.ndarray] = None
    ) -> np.ndarray:
        docs_c = np.ascontiguousarray(docs, dtype=np.float32)
        q_c = np.ascontiguousarray(q, dtype=np.float32)
        cand_c = np.ascontiguousarray(cand_ids, dtype=np.int32)
        if out is None:
            out = np.empty(cand_c.shape[0], dtype=np.float32)
        self.lib.avx512_fp32_rerank_subset(
            _f32_p(docs_c), _f32_p(q_c), _i32_p(cand_c), cand_c.shape[0], docs_c.shape[1], _f32_p(out)
        )
        return out

    def rabitq_1bit_fastscan(
        self,
        packed_blocks: np.ndarray,
        lut_u8: np.ndarray,
        dot_oc: np.ndarray,
        res_norms: np.ndarray,
        dot_xo_1: np.ndarray,
        n_docs: int,
        m_nibbles: int,
        q_c_dot: float,
        q_norm: float,
        lut_scale: float,
        lut_lo_sum: float,
        inv_sqrt_d: float,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if out is None:
            out = np.empty(n_docs, dtype=np.float32)
        lut_c = np.ascontiguousarray(lut_u8, dtype=np.uint8)
        doc_c = np.ascontiguousarray(dot_oc, dtype=np.float32)
        rn_c = np.ascontiguousarray(res_norms, dtype=np.float32)
        dxo_c = np.ascontiguousarray(dot_xo_1, dtype=np.float32)
        self.lib.avx512_rabitq_1bit_fastscan(
            _u8_p(packed_blocks),
            _u8_p(lut_c),
            _f32_p(doc_c),
            _f32_p(rn_c),
            _f32_p(dxo_c),
            n_docs,
            m_nibbles,
            float(q_c_dot),
            float(q_norm),
            float(lut_scale),
            float(lut_lo_sum),
            float(inv_sqrt_d),
            _f32_p(out),
        )
        return out

    def rabitq_4bit_subset(
        self,
        packed_4bit: np.ndarray,
        q_rot: np.ndarray,
        dot_oc: np.ndarray,
        res_norms: np.ndarray,
        dot_xhat_o: np.ndarray,
        cand_ids: np.ndarray,
        dim: int,
        q_c_dot: float,
        q_norm: float,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        q_c = np.ascontiguousarray(q_rot, dtype=np.float32)
        cand_c = np.ascontiguousarray(cand_ids, dtype=np.int32)
        doc_c = np.ascontiguousarray(dot_oc, dtype=np.float32)
        rn_c = np.ascontiguousarray(res_norms, dtype=np.float32)
        dxh_c = np.ascontiguousarray(dot_xhat_o, dtype=np.float32)
        if out is None:
            out = np.empty(cand_c.shape[0], dtype=np.float32)
        self.lib.avx512_rabitq_4bit_subset(
            _u8_p(packed_4bit),
            _f32_p(q_c),
            _f32_p(doc_c),
            _f32_p(rn_c),
            _f32_p(dxh_c),
            _i32_p(cand_c),
            cand_c.shape[0],
            dim,
            float(q_c_dot),
            float(q_norm),
            _f32_p(out),
        )
        return out

    def ivfpq_4bit_fastscan(
        self,
        packed_blocks: np.ndarray,
        lut_u8: np.ndarray,
        n_docs: int,
        m_subspaces: int,
        lut_scale: float,
        lut_lo_sum: float,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if out is None:
            out = np.empty(n_docs, dtype=np.float32)
        lut_c = np.ascontiguousarray(lut_u8, dtype=np.uint8)
        self.lib.avx512_ivfpq_4bit_fastscan(
            _u8_p(packed_blocks),
            _u8_p(lut_c),
            n_docs,
            m_subspaces,
            float(lut_scale),
            float(lut_lo_sum),
            _f32_p(out),
        )
        return out

    def seismic_search(
        self,
        flat: FlatSeismicIndex,
        queries: List[Dict[int, float]],
        k: int = 10,
        query_cut: int = 8,
        heap_factor: float = 0.85,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        n_q = len(queries)
        out_ids = np.zeros((n_q, k), dtype=np.int32)
        q_dense = np.zeros(flat.vocab_size, dtype=np.float32)
        topk_ids = np.empty(k, dtype=np.int32)
        topk_sc = np.empty(k, dtype=np.float32)
        stats_buf = np.empty(3, dtype=np.int32)

        tot_seen = 0
        tot_skip = 0
        tot_scored = 0

        for qi, qd in enumerate(queries):
            q_items = sorted(qd.items(), key=lambda x: -x[1])[:query_cut]
            q_cut_arr = np.array([t for t, _ in q_items], dtype=np.int32)
            for tid, w in qd.items():
                q_dense[tid] = w

            self.lib.avx512_seismic_search_query(
                _i32_p(q_cut_arr),
                len(q_cut_arr),
                _f32_p(q_dense),
                _i32_p(flat.term_blk_ptr),
                _i32_p(flat.blk_doc_ptr),
                _i32_p(flat.blk_doc_ids),
                _i32_p(flat.blk_sum_ptr),
                _i32_p(flat.blk_sum_terms),
                _f32_p(flat.blk_sum_w),
                _i32_p(flat.fwd_ptr),
                _i32_p(flat.fwd_terms),
                _f32_p(flat.fwd_w),
                flat.n_docs,
                k,
                float(heap_factor),
                _i32_p(topk_ids),
                _f32_p(topk_sc),
                _i32_p(stats_buf),
            )
            out_ids[qi] = topk_ids
            tot_seen += int(stats_buf[0])
            tot_skip += int(stats_buf[1])
            tot_scored += int(stats_buf[2])

            for tid in qd:
                q_dense[tid] = 0.0

        denom = max(n_q, 1)
        return out_ids, {
            "avg_docs_scored": tot_scored / denom,
            "block_skip_rate": tot_skip / max(tot_seen, 1),
            "avg_blocks_seen": tot_seen / denom,
        }
