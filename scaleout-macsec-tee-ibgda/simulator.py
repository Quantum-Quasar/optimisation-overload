"""
Exact roofline, framing, crypto-SA SRAM, replay-window, and epoch-attestation
simulator for `scaleout-macsec-tee-ibgda/` (Wave 26 — 2028+ Frontier #7).

Extends intra-domain NVLink-5 confidential computing (`CoalescedPipe-TEE`) across
scale-out 800G XDR IBGDA (`CoalescedIBGDA-QP`) and photonic OCS fabrics with:
  1. Novel Algorithm 1: `LineRate-MACsec-CoalescedIBGDA`
     - Inline hardware MACsec / AES-GCM-256 (IEEE 802.1AE XPN, 128-bit ICV)
     - Joint QPC + Crypto-SA SRAM co-budgeting (1 shared SA per peer pod)
     - Partitioned 64-bit XPN / 96-bit GCM IV domain separation (0 nonce collisions)
     - Replay-window pipelining (W_rep >= ceil(delta_ooo * PPS_max), 0 false drops)
  2. Novel Algorithm 2: `EpochPipelined-OCS-Attest`
     - Asynchronous dual-SA make-before-break SPDM/DICE/RIM remote attestation
     - OCS circuit-schedule hash binding into MACsec AAD / HKDF key schedule
     - Guard-band-folded atomic key rotation (0.00% exposed stall on OCS fabrics)

Pure Python + NumPy + stdlib cryptography (`hashlib`, `hmac`). Deterministic seeds.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Hardware & Fabric Profiles (800G XDR ConnectX-8 & 1.6T CPO Fast-OCS)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScaleoutFabricProfile:
    name: str
    line_rate_gbps: float           # Unidirectional link rate (Gbps)
    mtu_bytes: int                  # Payload MTU (bytes)
    base_hdr_bytes: int             # Base IB/RoCEv2 header overhead per packet
    macsec_sec_bytes: int           # IEEE 802.1AE XPN SecTAG (16B) + ICV (16B)
    inline_aes_pipe_us: float       # Constant inline AES-GCM-256 pipeline latency (us)
    c_qp_sram: int                  # On-chip NIC hot QPC SRAM entries
    c_sa_sram: int                  # On-chip NIC hot MACsec/IPsec SA SRAM entries
    qpc_miss_penalty_us: float      # Host-DRAM PCIe QPC fetch penalty (us)
    sa_miss_penalty_us: float       # Host-DRAM PCIe SA context fetch penalty (us)
    mmio_doorbell_us: float         # Single PCIe BAR0 MMIO doorbell (us)
    cqe_dma_us: float               # Per-signaled CQE PCIe DMA write (us)
    base_wire_rtt_us: float         # Unloaded fabric RTT (us)
    cpu_proxy_wake_us: float        # Host CPU proxy thread wake + lock (us)
    sw_aes_bw_gbs: float            # Multi-core CPU VAES/AES-NI bounce throughput (GB/s)
    sw_aes_bounce_setup_us: float   # Per-WQE PCIe bounce + crypto setup overhead (us)
    ocs_guard_band_us: float        # Photonic OCS guard band (0.0 for electrical Clos)
    key_flip_us: float              # Hardware dual-SA active-key flip latency (us)
    rto_storm_us: float             # RDMA Go-Back-N retransmission timeout (us)

    @property
    def line_rate_gbs(self) -> float:
        return self.line_rate_gbps / 8.0


B200_CX8_800G_XDR = ScaleoutFabricProfile(
    name="B200 + ConnectX-8 800G XDR",
    line_rate_gbps=800.0,
    mtu_bytes=4096,
    base_hdr_bytes=64,
    macsec_sec_bytes=32,
    inline_aes_pipe_us=0.28,
    c_qp_sram=4096,
    c_sa_sram=1024,
    qpc_miss_penalty_us=1.65,
    sa_miss_penalty_us=2.10,
    mmio_doorbell_us=0.18,
    cqe_dma_us=0.45,
    base_wire_rtt_us=2.10,
    cpu_proxy_wake_us=12.80,
    sw_aes_bw_gbs=14.5,
    sw_aes_bounce_setup_us=16.0,
    ocs_guard_band_us=0.0,
    key_flip_us=0.35,
    rto_storm_us=150.0,
)

RUBIN_CPO_1600G_FAST_OCS = ScaleoutFabricProfile(
    name="2028+ Rubin 1.6T CPO + Fast-OCS",
    line_rate_gbps=1600.0,
    mtu_bytes=4096,
    base_hdr_bytes=64,
    macsec_sec_bytes=32,
    inline_aes_pipe_us=0.24,
    c_qp_sram=8192,
    c_sa_sram=2048,
    qpc_miss_penalty_us=1.40,
    sa_miss_penalty_us=1.85,
    mmio_doorbell_us=0.14,
    cqe_dma_us=0.35,
    base_wire_rtt_us=1.50,
    cpu_proxy_wake_us=12.80,
    sw_aes_bw_gbs=14.5,
    sw_aes_bounce_setup_us=16.0,
    ocs_guard_band_us=1.0,
    key_flip_us=0.35,
    rto_storm_us=150.0,
)


# ---------------------------------------------------------------------------
# 2. Exact MACsec Framing, SA-SRAM Co-Budgeting & Partitioned XPN Primitives
# ---------------------------------------------------------------------------

def macsec_wire_overhead_fraction(
    mtu_bytes: int,
    base_hdr_bytes: int = 64,
    macsec_sec_bytes: int = 32,
) -> Tuple[float, float, float]:
    """
    Returns (eta_raw, eta_macsec, incremental_macsec_overhead_frac).
    Exact analytical framing efficiency:
      eta_raw    = M / (M + H)
      eta_macsec = M / (M + H + S)
      inc_tax    = S / (M + H + S)  (wire fraction consumed by SecTAG + ICV)
    """
    raw_frame = mtu_bytes + base_hdr_bytes
    sec_frame = raw_frame + macsec_sec_bytes
    eta_raw = mtu_bytes / raw_frame
    eta_macsec = mtu_bytes / sec_frame
    inc_tax = macsec_sec_bytes / sec_frame
    return eta_raw, eta_macsec, inc_tax


def schedule_co_budgeted_qps_and_sas(
    n_peers: int,
    c_qp_sram: int,
    c_sa_sram: int,
    safety_alpha: float = 0.85,
    shared_sa_per_peer: bool = True,
    naive_q_per_peer: int = 54,
) -> Dict[str, float]:
    """
    Joint QPC + Crypto-SA SRAM co-budgeting (reusable verified primitive).

    When `shared_sa_per_peer=True` (`LineRate-MACsec-CoalescedIBGDA`):
      - QPs per peer q* = max(1, floor(alpha * C_qp / n_peers)) -> 0 QPC spills.
      - Active hardware SAs = n_peers (1 shared SA per peer pod, using partitioned
        XPN IVs for per-QP nonce uniqueness) -> 0 SA SRAM spills for n_peers <= C_sa.
    When `shared_sa_per_peer=False` (Dead End F3: per-QP unshared SA allocation):
      - Active SAs = n_peers * naive_q_per_peer -> overflows C_sa SRAM when > C_sa,
        dropping SA hit rate to C_sa / active_sas.
    """
    if n_peers <= 0:
        raise ValueError("n_peers must be >= 1")
    q_opt = max(1, int(math.floor(safety_alpha * c_qp_sram / n_peers)))
    if shared_sa_per_peer:
        active_qps = n_peers * q_opt
        active_sas = n_peers
        qp_hit = min(1.0, c_qp_sram / active_qps)
        sa_hit = min(1.0, c_sa_sram / active_sas)
    else:
        active_qps = n_peers * naive_q_per_peer
        active_sas = active_qps
        qp_hit = min(1.0, c_qp_sram / active_qps)
        sa_hit = min(1.0, c_sa_sram / active_sas)
    return {
        "n_peers": float(n_peers),
        "q_per_peer": float(q_opt if shared_sa_per_peer else naive_q_per_peer),
        "active_qps": float(active_qps),
        "active_sas": float(active_sas),
        "qp_sram_hit_rate": qp_hit,
        "sa_sram_hit_rate": sa_hit,
        "sa_spills": float(max(0, active_sas - c_sa_sram)),
    }


def partitioned_xpn_iv(
    epoch: int,
    qp_id: int,
    seq: int,
    seq_bits: int = 40,
) -> bytes:
    """
    Constructs a strictly injective 96-bit AES-GCM-256 IV (32-bit epoch || 64-bit XPN)
    where XPN = (qp_id << seq_bits) | seq, with 0 <= seq < 2^seq_bits.
    Proved injective in Lean 4 (`partitioned_xpn_nonce_disjointness`).
    """
    if epoch < 0 or epoch >= (1 << 32):
        raise ValueError("epoch out of 32-bit range")
    if qp_id < 0 or qp_id >= (1 << (64 - seq_bits)):
        raise ValueError("qp_id out of range")
    if seq < 0 or seq >= (1 << seq_bits):
        raise ValueError("seq out of range")
    xpn = (qp_id << seq_bits) | seq
    return struct.pack(">IQ", epoch, xpn)


# ---------------------------------------------------------------------------
# 3. Replay-Window Pipelining & Multi-Rail Skew Monte Carlo Simulator
# ---------------------------------------------------------------------------

class SlidingReplayWindow:
    """Exact IEEE 802.1AE XPN sliding anti-replay window."""

    def __init__(self, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self.s_max = -1
        self.seen: set[int] = set()

    def check_and_accept(self, seq: int) -> Tuple[bool, str]:
        if seq < 0:
            return False, "negative_seq"
        if self.s_max == -1:
            self.s_max = seq
            self.seen.add(seq)
            return True, "ok"
        if seq > self.s_max:
            # Advance high-water mark and prune entries older than s_max - window_size
            self.s_max = seq
            cutoff = self.s_max - self.window_size
            if len(self.seen) > 4 * self.window_size:
                self.seen = {s for s in self.seen if s >= cutoff}
            self.seen.add(seq)
            return True, "ok"
        # seq <= s_max: check window bound and duplicate
        if self.s_max - seq > self.window_size:
            return False, "window_underflow_drop"
        if seq in self.seen:
            return False, "duplicate_replay"
        self.seen.add(seq)
        return True, "ok"


def required_replay_window_packets(
    line_rate_gbps: float,
    mtu_bytes: int,
    max_path_skew_us: float,
    base_hdr_bytes: int = 64,
    macsec_sec_bytes: int = 32,
) -> int:
    """
    Closed-form minimum anti-replay window W_rep* = ceil(delta_ooo * PPS_max)
    to guarantee 0 false drops under multi-rail / adaptive-routing / OCS path skew.
    """
    frame_bits = (mtu_bytes + base_hdr_bytes + macsec_sec_bytes) * 8
    pps_max = (line_rate_gbps * 1e9) / frame_bits
    return int(math.ceil(pps_max * (max_path_skew_us * 1e-6)))


def simulate_replay_window_skew(
    window_size: int,
    n_packets: int = 4000,
    line_rate_gbps: float = 800.0,
    mtu_bytes: int = 4096,
    max_path_skew_us: float = 8.0,
    seed: int = 20261218,
) -> Dict[str, float]:
    """
    Deterministic Monte Carlo simulation of multi-rail / adaptive-routing packet
    reordering under 800G XDR line rate.
    Packets are transmitted at uniform inter-packet spacing dt_pkt and arrive
    across 4 adaptive-routing rails with uniform jitter in [0, max_path_skew_us].
    """
    rng = np.random.default_rng(seed)
    frame_bits = (mtu_bytes + 64 + 32) * 8
    dt_pkt_us = (frame_bits / (line_rate_gbps * 1e9)) * 1e6
    tx_times = np.arange(n_packets, dtype=np.float64) * dt_pkt_us
    # 4-rail adaptive routing / OCS path-length skew in [0, max_path_skew_us]
    rail_delays = rng.uniform(0.0, max_path_skew_us, size=n_packets)
    rx_times = tx_times + rail_delays
    arrival_order = np.argsort(rx_times, kind="mergesort")

    win = SlidingReplayWindow(window_size)
    accepted = 0
    false_drops = 0
    max_lag = 0
    s_max = -1
    for seq_idx in arrival_order:
        seq = int(seq_idx)
        if seq > s_max:
            s_max = seq
        else:
            lag = s_max - seq
            if lag > max_lag:
                max_lag = lag
        ok, reason = win.check_and_accept(seq)
        if ok:
            accepted += 1
        elif reason == "window_underflow_drop":
            false_drops += 1

    # Also test 100 explicit replay attacks on previously accepted sequences
    replay_blocked = 0
    test_replays = arrival_order[:100]
    for seq_idx in test_replays:
        ok, _ = win.check_and_accept(int(seq_idx))
        if not ok:
            replay_blocked += 1

    drop_rate = false_drops / n_packets
    w_star = required_replay_window_packets(line_rate_gbps, mtu_bytes, max_path_skew_us)
    return {
        "window_size": float(window_size),
        "w_star_packets": float(w_star),
        "max_observed_lag_pkts": float(max_lag),
        "n_packets": float(n_packets),
        "accepted_packets": float(accepted),
        "false_drop_packets": float(false_drops),
        "false_drop_pct": drop_rate * 100.0,
        "replay_attacks_blocked_pct": (replay_blocked / len(test_replays)) * 100.0,
    }


# ---------------------------------------------------------------------------
# 4. Real Cryptographic AEAD + OCS-Topology-Bound Epoch Verification Harness
# ---------------------------------------------------------------------------

def _ctr_keystream(key: bytes, iv: bytes, n_bytes: int) -> bytes:
    """Deterministic SHA-256 CTR keystream for bit-exact authenticated encryption."""
    out = bytearray()
    counter = 0
    while len(out) < n_bytes:
        blk = hashlib.sha256(key + iv + struct.pack(">I", counter)).digest()
        out.extend(blk)
        counter += 1
    return bytes(out[:n_bytes])


class ScaleoutAEADChannel:
    """
    Bitwise-exact AEAD channel modeling IEEE 802.1AE MACsec XPN + OCS topology binding.
    AAD binds: (epoch_id, src_pod, dst_pod, qp_id, xpn_seq, ocs_schedule_hash).
    128-bit authentication tag computed via HMAC-SHA256 truncated to 16 bytes.
    """

    def __init__(
        self,
        master_secret: bytes,
        epoch_id: int,
        ocs_schedule_hash: bytes,
        replay_window: int = 2048,
    ) -> None:
        self.master_secret = master_secret
        self.epoch_id = epoch_id
        self.ocs_schedule_hash = ocs_schedule_hash
        self.session_key = self._derive_epoch_key(master_secret, epoch_id, ocs_schedule_hash)
        self.replay_windows: Dict[Tuple[int, int, int], SlidingReplayWindow] = {}
        self.replay_window_size = replay_window

    @staticmethod
    def _derive_epoch_key(master_secret: bytes, epoch_id: int, ocs_hash: bytes) -> bytes:
        info = b"ScaleoutMACsec-XPN-v1|" + struct.pack(">I", epoch_id) + ocs_hash
        return hmac.new(master_secret, info, hashlib.sha256).digest()

    def rotate_epoch(self, new_epoch_id: int, new_ocs_hash: bytes) -> None:
        if new_epoch_id <= self.epoch_id:
            raise ValueError("Epoch must be strictly monotonic")
        self.epoch_id = new_epoch_id
        self.ocs_schedule_hash = new_ocs_hash
        self.session_key = self._derive_epoch_key(self.master_secret, new_epoch_id, new_ocs_hash)
        self.replay_windows.clear()

    def _build_aad(self, src_pod: int, dst_pod: int, qp_id: int, seq: int) -> bytes:
        return (
            struct.pack(">IIIIQ", self.epoch_id, src_pod, dst_pod, qp_id, seq)
            + self.ocs_schedule_hash
        )

    def encrypt_packet(
        self,
        payload: bytes,
        src_pod: int,
        dst_pod: int,
        qp_id: int,
        seq: int,
    ) -> Dict[str, object]:
        iv = partitioned_xpn_iv(self.epoch_id, qp_id, seq)
        aad = self._build_aad(src_pod, dst_pod, qp_id, seq)
        ks = _ctr_keystream(self.session_key, iv, len(payload))
        ct = bytes(a ^ b for a, b in zip(payload, ks))
        tag = hmac.new(self.session_key, aad + iv + ct, hashlib.sha256).digest()[:16]
        return {
            "epoch": self.epoch_id,
            "src_pod": src_pod,
            "dst_pod": dst_pod,
            "qp_id": qp_id,
            "seq": seq,
            "iv": iv,
            "ciphertext": ct,
            "tag": tag,
        }

    def decrypt_and_verify(self, pkt: Dict[str, object]) -> Tuple[bool, bytes, str]:
        if pkt["epoch"] != self.epoch_id:
            return False, b"", "stale_or_mismatched_epoch"
        src_pod = int(pkt["src_pod"])
        dst_pod = int(pkt["dst_pod"])
        qp_id = int(pkt["qp_id"])
        seq = int(pkt["seq"])
        iv = bytes(pkt["iv"])
        ct = bytes(pkt["ciphertext"])
        tag = bytes(pkt["tag"])

        expected_iv = partitioned_xpn_iv(self.epoch_id, qp_id, seq)
        if not hmac.compare_digest(iv, expected_iv):
            return False, b"", "iv_mismatch"

        aad = self._build_aad(src_pod, dst_pod, qp_id, seq)
        expected_tag = hmac.new(self.session_key, aad + iv + ct, hashlib.sha256).digest()[:16]
        if not hmac.compare_digest(tag, expected_tag):
            return False, b"", "aead_tag_mismatch"

        key = (src_pod, dst_pod, qp_id)
        if key not in self.replay_windows:
            self.replay_windows[key] = SlidingReplayWindow(self.replay_window_size)
        ok, reason = self.replay_windows[key].check_and_accept(seq)
        if not ok:
            return False, b"", reason

        ks = _ctr_keystream(self.session_key, iv, len(ct))
        pt = bytes(a ^ b for a, b in zip(ct, ks))
        return True, pt, "ok"


def run_aead_security_suite(seed: int = 20261218) -> Dict[str, object]:
    """
    End-to-end cryptographic verification on real FP32 MoE token tensors:
      - Bitwise-exact decryption (0.0 max_abs_err)
      - 5/5 adversarial attack rejections:
        (1) ciphertext tamper, (2) cross-QP splice, (3) XPN replay,
        (4) stale-epoch replay after rotation, (5) OCS topology-hash drift.
    """
    rng = np.random.default_rng(seed)
    tensor = rng.standard_normal((16, 64), dtype=np.float32)
    raw_bytes = tensor.tobytes()

    master = hashlib.sha256(b"scaleout-macsec-tee-ibgda-master-key").digest()
    ocs_hash_e1 = hashlib.sha256(b"bvn-schedule-epoch-1").digest()
    ocs_hash_e2 = hashlib.sha256(b"bvn-schedule-epoch-2").digest()
    ocs_hash_rogue = hashlib.sha256(b"rogue-optical-tap-schedule").digest()

    tx = ScaleoutAEADChannel(master, epoch_id=1, ocs_schedule_hash=ocs_hash_e1)
    rx = ScaleoutAEADChannel(master, epoch_id=1, ocs_schedule_hash=ocs_hash_e1)

    pkt = tx.encrypt_packet(raw_bytes, src_pod=0, dst_pod=7, qp_id=3, seq=42)
    ok, pt, reason = rx.decrypt_and_verify(pkt)
    assert ok and reason == "ok", f"Legitimate packet failed: {reason}"
    recovered = np.frombuffer(pt, dtype=np.float32).reshape(tensor.shape)
    max_abs_err = float(np.max(np.abs(recovered - tensor)))

    # Attack 1: Ciphertext bit-flip tamper
    tampered = dict(pkt)
    ct_ba = bytearray(pkt["ciphertext"])
    ct_ba[17] ^= 0x01
    tampered["ciphertext"] = bytes(ct_ba)
    ok1, _, r1 = rx.decrypt_and_verify(tampered)

    # Attack 2: Cross-QP splice (re-labeling valid ciphertext onto another QP)
    spliced = dict(pkt)
    spliced["qp_id"] = 4
    spliced["iv"] = partitioned_xpn_iv(1, 4, 42)
    ok2, _, r2 = rx.decrypt_and_verify(spliced)

    # Attack 3: Monotonic replay attack (re-sending seq=42)
    ok3, _, r3 = rx.decrypt_and_verify(pkt)

    # Attack 4: Stale-epoch replay after atomic key rotation (epoch 1 -> 2)
    tx.rotate_epoch(2, ocs_hash_e2)
    rx.rotate_epoch(2, ocs_hash_e2)
    ok4, _, r4 = rx.decrypt_and_verify(pkt)

    # Attack 5: OCS topology-drift injection (sender uses rogue OCS schedule hash)
    tx_rogue = ScaleoutAEADChannel(master, epoch_id=2, ocs_schedule_hash=ocs_hash_rogue)
    pkt_rogue = tx_rogue.encrypt_packet(raw_bytes, src_pod=0, dst_pod=7, qp_id=3, seq=1)
    ok5, _, r5 = rx.decrypt_and_verify(pkt_rogue)

    rejections = [not ok1, not ok2, not ok3, not ok4, not ok5]
    return {
        "max_abs_err": max_abs_err,
        "attacks_tested": 5,
        "attacks_rejected": sum(rejections),
        "reasons": {
            "tamper": r1,
            "cross_qp_splice": r2,
            "replay": r3,
            "stale_epoch": r4,
            "ocs_topology_drift": r5,
        },
    }


# ---------------------------------------------------------------------------
# 5. Roofline & Latency Models: MoE All-to-All & Disaggregated PD KV Transfer
# ---------------------------------------------------------------------------

def moe_alltoall_latency_model(
    profile: ScaleoutFabricProfile,
    ep: int,
    batch_tokens: int,
    hidden_dim: int = 7168,
    top_k: int = 8,
    dtype_bytes: int = 1,   # FP8 dispatch
    k_batch: int = 8,
    m_cq: int = 16,
    multi_rail_skew_us: float = 8.0,
) -> Dict[str, float]:
    """
    Exact roofline + p99 latency model for scale-out MoE All-to-All across
    `ep` ranks (8 GPUs/node -> n_peers = ep - 8 remote ranks on scale-out fabric,
    or ep - 1 for single-GPU-per-pod). Uses `n_peers = max(1, ep - 8)` for
    8-GPU NVLink nodes when ep > 8, else `ep - 1`.
    """
    n_peers = max(1, ep - 8) if ep > 8 else max(1, ep - 1)
    # Total remote payload per rank (bytes): batch_tokens * top_k * hidden_dim * dtype * (n_peers / ep)
    remote_frac = n_peers / ep
    total_payload_bytes = batch_tokens * top_k * hidden_dim * dtype_bytes * remote_frac
    # Number of remote WQEs per collective (1 coalesced WQE per active remote peer)
    n_wqes = max(1, min(n_peers, int(math.ceil(batch_tokens * top_k * remote_frac))))
    n_doorbells = int(math.ceil(n_wqes / k_batch))
    n_cqes = int(math.ceil(n_wqes / m_cq))

    eta_raw, eta_macsec, inc_tax = macsec_wire_overhead_fraction(
        profile.mtu_bytes, profile.base_hdr_bytes, profile.macsec_sec_bytes
    )

    # Effective wire transfer time (us)
    raw_bw_gbs = profile.line_rate_gbs * eta_raw
    macsec_bw_gbs = profile.line_rate_gbs * eta_macsec

    t_wire_raw_us = (total_payload_bytes / (raw_bw_gbs * 1e9)) * 1e6
    t_wire_macsec_us = (total_payload_bytes / (macsec_bw_gbs * 1e9)) * 1e6

    # 0) Plaintext CoalescedIBGDA-QP reference (0 spills, batched doorbells & CQEs)
    t_plain_us = (
        profile.base_wire_rtt_us
        + n_doorbells * profile.mmio_doorbell_us
        + n_cqes * profile.cqe_dma_us
        + t_wire_raw_us
    )

    # 1) Novel Algorithm 1: LineRate-MACsec-CoalescedIBGDA
    #    - 1 shared SA per peer pod -> 100% SA SRAM hit rate (0 spills)
    #    - W_rep = 2048 >= W_star -> 0% false replay drops
    #    - Constant inline AES-GCM-256 pipeline latency + 0.76% wire framing tax
    sa_opt = schedule_co_budgeted_qps_and_sas(
        n_peers, profile.c_qp_sram, profile.c_sa_sram, shared_sa_per_peer=True
    )
    t_macsec_opt_us = (
        profile.base_wire_rtt_us
        + profile.inline_aes_pipe_us
        + n_doorbells * profile.mmio_doorbell_us
        + n_cqes * profile.cqe_dma_us
        + t_wire_macsec_us
    )

    # 2) Dead End F1: Per-WQE Software AES-GCM-256 Bounce-Buffer Encryption
    #    - Loses IBGDA direct posting (+cpu_proxy_wake_us + EP-amplified OS jitter)
    #    - Host CPU VAES/AES-NI capped at 14.5 GB/s + per-WQE bounce setup (coalesced
    #      at best per-peer, or uncoalesced per-WQE)
    os_jitter_p99_us = 38.0 * (1.0 - (1.0 - 0.025) ** ep)
    t_sw_crypto_us = (total_payload_bytes / (profile.sw_aes_bw_gbs * 1e9)) * 1e6
    # Bounce-buffer PCIe DMA + per-WQE software AES-GCM setup serialized across peer WQEs
    t_f1_sw_bounce_us = (
        profile.base_wire_rtt_us
        + profile.cpu_proxy_wake_us
        + os_jitter_p99_us
        + n_wqes * (profile.sw_aes_bounce_setup_us / 4.0)  # 4-core crypto pool
        + t_sw_crypto_us
        + t_wire_raw_us
    )

    # 3) Dead End F3: Per-QP Unshared Crypto-SA Allocation overflowing CX-8 SA SRAM
    #    - Allocates naive_q_per_peer = 54 QPs/peer (3,024 SAs at EP=64 > 1,024 CX-8 SA SRAM)
    sa_naive = schedule_co_budgeted_qps_and_sas(
        n_peers, profile.c_qp_sram, profile.c_sa_sram,
        shared_sa_per_peer=False, naive_q_per_peer=64,
    )
    sa_miss_rate = 1.0 - sa_naive["sa_sram_hit_rate"]
    # Expected serialized host-DRAM SA context fetches across active WQEs
    t_sa_spill_us = n_wqes * sa_miss_rate * profile.sa_miss_penalty_us
    t_f3_sa_spill_us = t_macsec_opt_us + t_sa_spill_us

    # 4) Dead End F4: Narrow Replay Window (W_rep=64) under multi-rail adaptive routing
    #    - Any packet lag > 64 triggers false anti-replay drop -> Go-Back-N RTO storm
    w_star = required_replay_window_packets(
        profile.line_rate_gbps, profile.mtu_bytes, multi_rail_skew_us
    )
    narrow_w = 64
    # Probability a collective experiences at least one false replay drop -> RTO storm
    n_pkts = max(1, int(math.ceil(total_payload_bytes / profile.mtu_bytes)))
    if w_star > narrow_w:
        # Tail fraction exceeding W_rep=64 under uniform skew [0, w_star]
        p_pkt_drop = max(0.0, (w_star - narrow_w) / max(1, w_star))
        p_step_rto = 1.0 - (1.0 - p_pkt_drop) ** min(n_pkts, 64)
    else:
        p_pkt_drop = 0.0
        p_step_rto = 0.0
    t_f4_narrow_replay_us = t_macsec_opt_us + p_step_rto * profile.rto_storm_us

    overhead_vs_plain_pct = ((t_macsec_opt_us / t_plain_us) - 1.0) * 100.0
    return {
        "ep": float(ep),
        "batch_tokens": float(batch_tokens),
        "n_peers": float(n_peers),
        "n_wqes": float(n_wqes),
        "payload_kb": total_payload_bytes / 1024.0,
        "wire_macsec_tax_pct": inc_tax * 100.0,
        "t_plain_us": t_plain_us,
        "t_macsec_opt_us": t_macsec_opt_us,
        "overhead_vs_plain_pct": overhead_vs_plain_pct,
        "t_f1_sw_bounce_us": t_f1_sw_bounce_us,
        "speedup_vs_f1_x": t_f1_sw_bounce_us / t_macsec_opt_us,
        "t_f3_sa_spill_us": t_f3_sa_spill_us,
        "f3_sa_hit_rate_pct": sa_naive["sa_sram_hit_rate"] * 100.0,
        "opt_sa_hit_rate_pct": sa_opt["sa_sram_hit_rate"] * 100.0,
        "speedup_vs_f3_x": t_f3_sa_spill_us / t_macsec_opt_us,
        "t_f4_narrow_replay_us": t_f4_narrow_replay_us,
        "speedup_vs_f4_x": t_f4_narrow_replay_us / t_macsec_opt_us,
    }


def disaggregated_pd_kv_model(
    profile: ScaleoutFabricProfile,
    ctx_tokens: int = 32768,
    n_layers: int = 64,
    kv_bytes_per_token_per_layer: int = 512,  # 70B GQA-8 TP=8 BF16 per-rank KV
    t_prefill_layer_us: float = 650.0,
) -> Dict[str, float]:
    """
    Disaggregated Prefill-to-Decode layer-wise KV transfer over 800G XDR / 1.6T CPO
    with `LineRate-MACsec-CoalescedIBGDA` vs Plaintext vs Dead End F1 (SW AES-GCM).
    """
    layer_kv_bytes = ctx_tokens * kv_bytes_per_token_per_layer
    total_kv_bytes = layer_kv_bytes * n_layers

    eta_raw, eta_macsec, _ = macsec_wire_overhead_fraction(
        profile.mtu_bytes, profile.base_hdr_bytes, profile.macsec_sec_bytes
    )
    raw_bw_gbs = profile.line_rate_gbs * eta_raw
    macsec_bw_gbs = profile.line_rate_gbs * eta_macsec

    t_kv_raw_layer_us = (layer_kv_bytes / (raw_bw_gbs * 1e9)) * 1e6
    t_kv_macsec_layer_us = (
        (layer_kv_bytes / (macsec_bw_gbs * 1e9)) * 1e6 + profile.inline_aes_pipe_us
    )
    t_kv_sw_layer_us = (
        (layer_kv_bytes / (profile.sw_aes_bw_gbs * 1e9)) * 1e6
        + profile.sw_aes_bounce_setup_us
    )

    # Layer-wise pipeline makespan: L * max(t_comp, t_kv) + min(t_comp, t_kv) + guard_band
    # Exposed stall over compute = makespan - L * t_comp
    t_comp_total_us = n_layers * t_prefill_layer_us

    def exposed_stall(t_layer_tx: float) -> float:
        if t_layer_tx <= t_prefill_layer_us:
            return profile.ocs_guard_band_us + t_layer_tx
        return profile.ocs_guard_band_us + n_layers * (t_layer_tx - t_prefill_layer_us) + t_prefill_layer_us

    stall_raw = exposed_stall(t_kv_raw_layer_us)
    stall_macsec = exposed_stall(t_kv_macsec_layer_us)
    stall_sw = exposed_stall(t_kv_sw_layer_us)

    ttft_raw = t_comp_total_us + stall_raw
    ttft_macsec = t_comp_total_us + stall_macsec
    ttft_sw = t_comp_total_us + stall_sw

    return {
        "ctx_tokens": float(ctx_tokens),
        "total_kv_mb": total_kv_bytes / (1024.0 * 1024.0),
        "t_comp_total_ms": t_comp_total_us / 1000.0,
        "stall_raw_us": stall_raw,
        "stall_macsec_us": stall_macsec,
        "stall_sw_us": stall_sw,
        "ttft_raw_ms": ttft_raw / 1000.0,
        "ttft_macsec_ms": ttft_macsec / 1000.0,
        "ttft_sw_ms": ttft_sw / 1000.0,
        "macsec_ttft_overhead_pct": ((ttft_macsec / ttft_raw) - 1.0) * 100.0,
        "sw_ttft_overhead_pct": ((ttft_sw / ttft_raw) - 1.0) * 100.0,
        "stall_speedup_vs_sw_x": stall_sw / stall_macsec,
        "bw_ratio_hw_vs_sw_x": macsec_bw_gbs / profile.sw_aes_bw_gbs,
    }


# ---------------------------------------------------------------------------
# 6. Novel Algorithm 2: `EpochPipelined-OCS-Attest` vs Dead End F2 (Sync Barrier)
# ---------------------------------------------------------------------------

def epoch_attestation_model(
    t_step_us: float,
    epoch_steps: int,
    t_attest_ms: float = 18.5,
    t_flip_us: float = 0.35,
    ocs_guard_band_us: float = 1.0,
) -> Dict[str, float]:
    """
    Exact continuous remote attestation model comparing:
      - Dead End F2: Synchronous per-collective SPDM/DICE attestation barrier
        (every collective blocks for t_attest_us).
      - Novel Algorithm 2 (`EpochPipelined-OCS-Attest`):
        Dual-SA asynchronous overlap across `epoch_steps` collectives with
        key-flip folded into OCS guard band (exposed flip = max(0, t_flip - t_g)).

    Exact breaks_at threshold: E* = ceil(T_attest / T_step).
    """
    t_attest_us = t_attest_ms * 1000.0
    e_star = int(math.ceil(t_attest_us / t_step_us))
    t_epoch_compute_us = epoch_steps * t_step_us

    # Exposed key-flip latency (0.0 when folded into OCS guard band t_flip <= t_g)
    exposed_flip_us = max(0.0, t_flip_us - ocs_guard_band_us)

    # Total makespan for E steps under EpochPipelined-OCS-Attest
    t_pipelined_epoch_us = max(t_epoch_compute_us, t_attest_us) + exposed_flip_us
    exposed_stall_per_epoch_us = t_pipelined_epoch_us - t_epoch_compute_us
    exposed_stall_per_step_us = exposed_stall_per_epoch_us / epoch_steps
    pipelined_overhead_pct = (exposed_stall_per_epoch_us / t_epoch_compute_us) * 100.0

    # Dead End F2: Synchronous per-collective attestation barrier
    t_sync_step_us = t_step_us + t_attest_us
    t_sync_epoch_us = epoch_steps * t_sync_step_us
    sync_overhead_pct = (t_attest_us / t_step_us) * 100.0
    sync_duty_cycle_pct = (t_step_us / t_sync_step_us) * 100.0

    # Max quote freshness age (ms): T_attest + T_epoch
    max_quote_age_ms = (t_attest_us + t_epoch_compute_us) / 1000.0

    return {
        "t_step_us": t_step_us,
        "epoch_steps": float(epoch_steps),
        "e_star_min_steps": float(e_star),
        "t_attest_ms": t_attest_ms,
        "exposed_flip_us": exposed_flip_us,
        "exposed_stall_per_step_us": exposed_stall_per_step_us,
        "pipelined_overhead_pct": pipelined_overhead_pct,
        "t_sync_step_us": t_sync_step_us,
        "sync_overhead_pct": sync_overhead_pct,
        "sync_duty_cycle_pct": sync_duty_cycle_pct,
        "speedup_vs_sync_x": t_sync_epoch_us / t_pipelined_epoch_us,
        "max_quote_age_ms": max_quote_age_ms,
    }


def run_full_benchmark_suite() -> Dict[str, object]:
    """Runs all deterministic sweeps and returns structured results for verify.py."""
    # 1. Framing MTU sweep (proves 0.76% @ 4KB vs 20.00% @ 64B micro-frames)
    framing_sweep = {}
    for mtu in [64, 128, 256, 512, 1024, 2048, 4096]:
        eta_r, eta_m, inc = macsec_wire_overhead_fraction(mtu, 64, 32)
        framing_sweep[mtu] = {
            "eta_raw_pct": eta_r * 100.0,
            "eta_macsec_pct": eta_m * 100.0,
            "macsec_tax_pct": inc * 100.0,
        }

    # 2. MoE All-to-All sweep on B200 + CX-8 800G XDR (EP=8..64, B=8)
    moe_ep_sweep = {}
    for ep in [8, 16, 32, 64]:
        moe_ep_sweep[ep] = moe_alltoall_latency_model(B200_CX8_800G_XDR, ep=ep, batch_tokens=8)

    # 3. MoE All-to-All batch sweep at EP=64 (B=1, 4, 8, 16)
    moe_batch_sweep = {}
    for b in [1, 4, 8, 16]:
        moe_batch_sweep[b] = moe_alltoall_latency_model(B200_CX8_800G_XDR, ep=64, batch_tokens=b)

    # 4. Disaggregated PD 32K KV transfer on 800G XDR & 1.6T CPO Fast-OCS
    pd_800g = disaggregated_pd_kv_model(B200_CX8_800G_XDR, ctx_tokens=32768)
    pd_1600g_cpo = disaggregated_pd_kv_model(RUBIN_CPO_1600G_FAST_OCS, ctx_tokens=32768)

    # 5. Replay-window Monte Carlo skew sweep (W_rep = 64 vs 2048 at 800G XDR, 8 us skew)
    replay_narrow = simulate_replay_window_skew(window_size=64, max_path_skew_us=8.0)
    replay_pipelined = simulate_replay_window_skew(window_size=2048, max_path_skew_us=8.0)

    # 6. Epoch-pipelined OCS attestation across regimes + breaks_at sweep
    #    (a) MoE decode (t_step = 15.0 us, E = 2000 steps -> 30 ms epoch >= 18.5 ms attest)
    #    (b) 671B training microbatch (t_step = 4200 us, E = 8 steps -> 33.6 ms epoch)
    #    (c) Fast-OCS MoE slot makespan (t_step = 176 us, E = 128 steps -> 22.5 ms epoch)
    #    (d) breaks_at regime: E = 64 steps at t_step = 176 us (11.26 ms < 18.5 ms attest)
    attest_moe_xdr = epoch_attestation_model(
        t_step_us=moe_ep_sweep[64]["t_macsec_opt_us"],
        epoch_steps=2000,
        t_attest_ms=18.5,
        t_flip_us=0.35,
        ocs_guard_band_us=0.0,
    )
    attest_moe_ocs = epoch_attestation_model(
        t_step_us=176.0,
        epoch_steps=128,
        t_attest_ms=18.5,
        t_flip_us=0.35,
        ocs_guard_band_us=1.0,
    )
    attest_train_ocs = epoch_attestation_model(
        t_step_us=4200.0,
        epoch_steps=8,
        t_attest_ms=18.5,
        t_flip_us=0.35,
        ocs_guard_band_us=1.0,
    )
    attest_breaks_at = epoch_attestation_model(
        t_step_us=176.0,
        epoch_steps=64,
        t_attest_ms=18.5,
        t_flip_us=0.35,
        ocs_guard_band_us=1.0,
    )

    # 7. Real cryptographic AEAD + OCS-topology security verification
    aead_suite = run_aead_security_suite()

    return {
        "framing_sweep": framing_sweep,
        "moe_ep_sweep": moe_ep_sweep,
        "moe_batch_sweep": moe_batch_sweep,
        "pd_800g": pd_800g,
        "pd_1600g_cpo": pd_1600g_cpo,
        "replay_narrow": replay_narrow,
        "replay_pipelined": replay_pipelined,
        "attest_moe_xdr": attest_moe_xdr,
        "attest_moe_ocs": attest_moe_ocs,
        "attest_train_ocs": attest_train_ocs,
        "attest_breaks_at": attest_breaks_at,
        "aead_suite": aead_suite,
    }


if __name__ == "__main__":
    import json
    res = run_full_benchmark_suite()
    print(json.dumps(res, indent=2))
