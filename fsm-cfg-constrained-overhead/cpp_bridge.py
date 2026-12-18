"""On-the-fly C++20 compiler & ctypes bridge for engine_cpp.cpp.

Compiles engine_cpp.cpp into a private temporary directory (/tmp/fsm_cfg_cpp_*)
and removes it automatically on process exit so zero compiled binaries ever exist
inside the repository.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from grammars import GrammarIR
from vocab import BPEVocab

_LIB_CACHE: Optional[ctypes.CDLL] = None
_TMP_DIR: Optional[str] = None


def _cleanup_tmp() -> None:
    global _TMP_DIR
    if _TMP_DIR and os.path.exists(_TMP_DIR):
        shutil.rmtree(_TMP_DIR, ignore_errors=True)
        _TMP_DIR = None


def load_cpp_library() -> ctypes.CDLL:
    """Compile engine_cpp.cpp once per process into a temp dir and load it."""
    global _LIB_CACHE, _TMP_DIR
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    src_path = Path(__file__).resolve().parent / "engine_cpp.cpp"
    _TMP_DIR = tempfile.mkdtemp(prefix="fsm_cfg_cpp_")
    atexit.register(_cleanup_tmp)
    so_path = os.path.join(_TMP_DIR, "libfsm_cfg.so")

    cmd = [
        "g++",
        "-O3",
        "-std=c++20",
        "-shared",
        "-fPIC",
        "-march=native",
        str(src_path),
        "-o",
        so_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"C++20 compilation failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)

    # Declare argument & return types
    lib.engine_create.restype = ctypes.c_void_p
    lib.engine_create.argtypes = [
        ctypes.c_int32,  # V
        ctypes.POINTER(ctypes.c_uint8),  # flat_bytes
        ctypes.c_int32,  # flat_len
        ctypes.POINTER(ctypes.c_int32),  # offsets
        ctypes.POINTER(ctypes.c_int32),  # lengths
        ctypes.c_int32,  # num_rules
        ctypes.c_int32,  # root_rule
        ctypes.c_int32,  # total_positions
        ctypes.POINTER(ctypes.c_int32),  # rule_offsets
        ctypes.POINTER(ctypes.c_uint16),  # pos_rule
        ctypes.POINTER(ctypes.c_uint16),  # pos_local
        ctypes.POINTER(ctypes.c_uint8),  # is_accept
        ctypes.POINTER(ctypes.c_int32),  # byte_next_table
        ctypes.c_int32,  # num_calls
        ctypes.POINTER(ctypes.c_int32),  # call_src_pos
        ctypes.POINTER(ctypes.c_uint16),  # call_callee
        ctypes.POINTER(ctypes.c_uint16),  # call_ret_local
        ctypes.c_int32,  # num_eps
        ctypes.POINTER(ctypes.c_int32),  # eps_src_pos
        ctypes.POINTER(ctypes.c_int32),  # eps_dst_pos
    ]
    lib.engine_destroy.argtypes = [ctypes.c_void_p]
    lib.engine_reset.argtypes = [ctypes.c_void_p]
    lib.engine_clear_prefix_cache.argtypes = [ctypes.c_void_p]
    lib.engine_advance.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.engine_advance.restype = ctypes.c_int32
    lib.engine_is_complete.argtypes = [ctypes.c_void_p]
    lib.engine_is_complete.restype = ctypes.c_int32

    for fn in (
        lib.engine_mask_naive,
        lib.engine_mask_xgrammar,
        lib.engine_mask_trie,
        lib.engine_mask_trie_cached,
    ):
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]

    lib.engine_forced_prefix.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.engine_forced_prefix.restype = ctypes.c_int32

    lib.engine_bench_trajectory.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.engine_bench_trajectory.restype = ctypes.c_double

    lib.engine_bench_speculative_k.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.engine_bench_speculative_k.restype = ctypes.c_double

    lib.engine_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]

    lib.bench_ambiguous_explosion.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
    ]

    _LIB_CACHE = lib
    return lib


@dataclass
class EngineStats:
    compile_ms: float
    adaptive_bytes: int
    dense_bytes: int
    total_cd_entries: int
    active_positions: int
    trie_nodes: int
    prefix_hits: int
    prefix_misses: int


class CppGrammarEngine:
    """Managed C++20 grammar-constrained decoding engine instance."""

    def __init__(self, grammar: GrammarIR, vocab: BPEVocab):
        self.lib = load_cpp_library()
        self.grammar = grammar
        self.vocab = vocab
        self.n_words = (vocab.size + 31) // 32

        # Pack vocabulary
        flat_arr = np.frombuffer(vocab.flat_bytes, dtype=np.uint8)
        off_arr = np.asarray(vocab.offsets, dtype=np.int32)
        len_arr = np.asarray(vocab.lengths, dtype=np.int32)

        # Pack grammar tables
        n_pos = grammar.total_positions
        rule_offsets = np.asarray(grammar.rule_offsets, dtype=np.int32)
        pos_rule = np.zeros(n_pos, dtype=np.uint16)
        pos_local = np.zeros(n_pos, dtype=np.uint16)
        is_accept = np.zeros(n_pos, dtype=np.uint8)
        byte_next = np.full(n_pos * 256, -1, dtype=np.int32)

        call_src: List[int] = []
        call_callee: List[int] = []
        call_ret: List[int] = []
        eps_src: List[int] = []
        eps_dst: List[int] = []

        for r in grammar.rules:
            base = grammar.rule_offsets[r.rule_id]
            for s in range(r.num_states):
                gp = base + s
                pos_rule[gp] = r.rule_id
                pos_local[gp] = s
                if s in r.accept_states:
                    is_accept[gp] = 1
                for b, nxts in r.byte_edges[s].items():
                    if len(nxts) != 1:
                        raise ValueError(
                            f"Non-deterministic byte edge in rule {r.name} state {s} byte {b}"
                        )
                    byte_next[gp * 256 + b] = base + nxts[0]
                for callee_id, ret_s in r.call_edges[s]:
                    call_src.append(gp)
                    call_callee.append(callee_id)
                    call_ret.append(ret_s)
                for dst_s in r.eps_edges[s]:
                    eps_src.append(gp)
                    eps_dst.append(base + dst_s)

        call_src_arr = np.asarray(call_src, dtype=np.int32)
        call_callee_arr = np.asarray(call_callee, dtype=np.uint16)
        call_ret_arr = np.asarray(call_ret, dtype=np.uint16)
        eps_src_arr = np.asarray(eps_src, dtype=np.int32)
        eps_dst_arr = np.asarray(eps_dst, dtype=np.int32)

        self._handle = self.lib.engine_create(
            vocab.size,
            flat_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(flat_arr),
            off_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(grammar.rules),
            grammar.root_rule,
            n_pos,
            rule_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pos_rule.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            pos_local.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            is_accept.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            byte_next.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(call_src),
            call_src_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            call_callee_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            call_ret_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            len(eps_src),
            eps_src_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            eps_dst_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._mask_buf = np.zeros(self.n_words, dtype=np.uint32)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.engine_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self.lib.engine_reset(self._handle)

    def clear_prefix_cache(self) -> None:
        self.lib.engine_clear_prefix_cache(self._handle)

    def advance(self, token_id: int) -> bool:
        return bool(self.lib.engine_advance(self._handle, token_id))

    def is_complete(self) -> bool:
        return bool(self.lib.engine_is_complete(self._handle))

    def mask_bytes(self, mode: str) -> bytes:
        ptr = self._mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        if mode == "naive":
            self.lib.engine_mask_naive(self._handle, ptr)
        elif mode == "xgrammar":
            self.lib.engine_mask_xgrammar(self._handle, ptr)
        elif mode == "trie":
            self.lib.engine_mask_trie(self._handle, ptr)
        elif mode == "trie_cached":
            self.lib.engine_mask_trie_cached(self._handle, ptr)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return self._mask_buf.tobytes()

    def forced_prefix(self, max_bytes: int = 64) -> bytes:
        buf = np.zeros(max_bytes, dtype=np.uint8)
        n = self.lib.engine_forced_prefix(
            self._handle,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            max_bytes,
        )
        return bytes(buf[:n].tolist())

    def bench_trajectory(
        self, mode: str, token_ids: List[int], repeats: int = 5
    ) -> Tuple[float, int, int, int]:
        """Return (us_per_token, total_valid_bits, total_trie_nodes, total_cd_evals)."""
        mode_map = {"naive": 0, "xgrammar": 1, "trie": 2, "trie_cached": 3}
        arr = np.asarray(token_ids, dtype=np.int32)
        vb = ctypes.c_uint64(0)
        tn = ctypes.c_uint64(0)
        cd = ctypes.c_uint64(0)
        total_us = self.lib.engine_bench_trajectory(
            self._handle,
            mode_map[mode],
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            repeats,
            ctypes.byref(vb),
            ctypes.byref(tn),
            ctypes.byref(cd),
        )
        return total_us / len(arr), vb.value, tn.value, cd.value

    def bench_speculative_k(
        self, token_ids: List[int], k: int, accept_len: int, mode: str = "xgrammar", repeats: int = 20
    ) -> Tuple[float, bool]:
        """Return (us_per_K_token_step, rollback_exact)."""
        mode_id = 1 if mode == "xgrammar" else 2
        arr = np.asarray(token_ids, dtype=np.int32)
        exact = ctypes.c_int32(0)
        us_per_step = self.lib.engine_bench_speculative_k(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(arr),
            k,
            accept_len,
            mode_id,
            repeats,
            ctypes.byref(exact),
        )
        return us_per_step, bool(exact.value)

    def get_stats(self) -> EngineStats:
        compile_ms = ctypes.c_double(0.0)
        adap = ctypes.c_uint64(0)
        dense = ctypes.c_uint64(0)
        cd = ctypes.c_uint64(0)
        apos = ctypes.c_int32(0)
        tn = ctypes.c_int32(0)
        hits = ctypes.c_uint64(0)
        misses = ctypes.c_uint64(0)
        self.lib.engine_get_stats(
            self._handle,
            ctypes.byref(compile_ms),
            ctypes.byref(adap),
            ctypes.byref(dense),
            ctypes.byref(cd),
            ctypes.byref(apos),
            ctypes.byref(tn),
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        return EngineStats(
            compile_ms=compile_ms.value,
            adaptive_bytes=adap.value,
            dense_bytes=dense.value,
            total_cd_entries=cd.value,
            active_positions=apos.value,
            trie_nodes=tn.value,
            prefix_hits=hits.value,
            prefix_misses=misses.value,
        )


def bench_ambiguous_state_explosion(max_depth: int = 18) -> List[Tuple[int, int, float, int, float]]:
    """Run C++20 ambiguous CFG state explosion benchmark for depths 1..max_depth."""
    lib = load_cpp_library()
    u_states = np.zeros(max_depth, dtype=np.uint64)
    u_us = np.zeros(max_depth, dtype=np.float64)
    d_states = np.zeros(max_depth, dtype=np.uint64)
    d_us = np.zeros(max_depth, dtype=np.float64)
    lib.bench_ambiguous_explosion(
        max_depth,
        u_states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        u_us.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d_states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        d_us.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return [
        (d + 1, int(u_states[d]), float(u_us[d]), int(d_states[d]), float(d_us[d]))
        for d in range(max_depth)
    ]
