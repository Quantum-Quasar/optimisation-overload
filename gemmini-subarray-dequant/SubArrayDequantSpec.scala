// ============================================================================
// SubArrayDequantSpec.scala
// Concise Chisel RTL Interface & Microarchitecture Sketch for:
//   1. Dynamically Partitionable Gemmini Weight-Stationary Mesh
//      (Monolithic DxD for prefill vs. (D/d)x(D/d) sub-arrays for batch-1 decode)
//   2. Pipelined SRAM-to-Mesh Boundary INT4 -> FP16/BF16 Dequantizer
//   3. Cross-Sub-Array K-Reduction Adder Tree into Accumulator
//
// Target Integration: UC Berkeley Gemmini (Mesh.scala / MeshWithDelays.scala /
// ExecuteController.scala) via custom RoCC config_ex extension bits.
// ============================================================================

package gemmini.subarray

import chisel3._
import chisel3.util._

/** Partitioning modes configured dynamically via RoCC config_ex instruction. */
object SubArrayMode extends ChiselEnum {
  val MONOLITHIC = Value(0.U) // 1 x (D x D)   — Prefill / Compute-bound GEMM
  val QUAD_8X8   = Value(1.U) // (D/8)^2 x 8x8 — Balanced Decode (iso-SRAM BW on 32x32)
  val HEX_4X4    = Value(2.U) // (D/4)^2 x 4x4 — Aggressive Batch-1 Decode (iso-SRAM BW on 16x16)
}

/** Quantization precision mode at the Scratchpad-to-Mesh weight boundary. */
object WeightDequantMode extends ChiselEnum {
  val BYPASS_FP16  = Value(0.U) // Native FP16/BF16 passthrough (0-cycle bypass)
  val INT4_SYM_G64 = Value(1.U) // Signed INT4 [-8,7] + FP16 scale per 64 weights
  val INT4_ASYM    = Value(2.U) // Unsigned INT4 [0,15] + FP16 scale + 4b zero-point
}

/**
 * Single SRAM-to-Mesh boundary INT4 -> FP16/BF16 dequantization lane.
 *
 * CRITICAL-PATH NOTE:
 *   Inserting 1 pipeline register stage (pipeStages = 1) isolates the 4-bit
 *   unpack + FP16 scale multiply from the PE MAC critical path, keeping
 *   f_max degradation near 0% at the cost of +1 cycle fill latency per strip.
 */
class BoundaryDequantLaneIO extends Bundle {
  val mode      = Input(WeightDequantMode())
  val valid_in  = Input(Bool())
  val raw_word  = Input(UInt(16.W)) // Full FP16 in BYPASS, or 4-bit nibble in low bits
  val scale_f16 = Input(UInt(16.W)) // Shared group FP16 scale from scale register file
  val zp_u4     = Input(UInt(4.W))  // Optional 4-bit unsigned zero-point (INT4_ASYM)

  val valid_out = Output(Bool())
  val weight_out = Output(UInt(16.W)) // IEEE FP16 / BF16 weight fed to PE preload port
}

class BoundaryDequantLane(val pipeStages: Int = 1) extends Module {
  val io = IO(new BoundaryDequantLaneIO)

  // Step 1: Unpack 4-bit nibble -> signed 5-bit integer in [-15, +15]
  val nibble_u4 = io.raw_word(3, 0)
  val sym_s5    = nibble_u4.asSInt.pad(5)                       // 4b two's complement -> SInt(5)
  val asym_s5   = (nibble_u4.zext - io.zp_u4.zext).asSInt       // (u4 - zp_u4) in [-15, +15]
  val int_val   = Mux(io.mode === WeightDequantMode.INT4_ASYM, asym_s5, sym_s5)

  // Step 2: Small 31-entry LUT converts exact SInt(5) in [-15..+15] -> FP16 (0 logic depth)
  //         followed by FP16 multiply with group scale (placeholder blackbox/HardFloat mul).
  //         In BYPASS_FP16 mode, raw_word passes straight through.
  val dequant_comb = Wire(UInt(16.W))
  dequant_comb := Mux(
    io.mode === WeightDequantMode.BYPASS_FP16,
    io.raw_word,
    // In RTL synthesis: HardFloat MulRecFN(exp=5, sig=11) of lut_fp16(int_val) * io.scale_f16
    (int_val.asUInt ## io.scale_f16(10, 0)) // Sketch placeholder for FP16 scale product
  )

  // Step 3: Pipeline register to break critical path into PE array
  io.weight_out := ShiftRegister(dequant_comb, pipeStages)
  io.valid_out  := ShiftRegister(io.valid_in, pipeStages, false.B, true.B)
}

/**
 * Reconfigurable Weight-Stationary Mesh Interface (D x D physical PEs).
 *
 * When mode == MONOLITHIC:
 *   - Internal row/col cut muxes pass systolic activations & partial sums through.
 *   - Top boundary loads D weights/cycle; bottom boundary outputs D partial sums/cycle.
 *
 * When mode == QUAD_8X8 or HEX_4X4 (sub-array size d):
 *   - Internal row cuts (every d rows) inject independent preloaded weights from
 *     the P * d boundary dequant lanes and reset vertical partial sums to 0.
 *   - Internal col cuts (every d cols) broadcast the 1D decode activation slice
 *     to all P_N column sub-arrays simultaneously.
 *   - Bottom boundary routes P_K parallel partial-sum strips per column into a
 *     pipelined binary FP32 reduction tree (depth = log2(D/d)) before Accumulator write.
 */
class ReconfigurableMeshIO(val D: Int = 16, val dMin: Int = 4) extends Bundle {
  val maxPK = D / dMin
  val maxDequantLanes = (D * D) / dMin // e.g., 64 lanes for 16x16 with dMin=4

  // Runtime configuration (driven by Gemmini ExecuteController / RoCC config_ex)
  val subarray_mode = Input(SubArrayMode())
  val dequant_mode  = Input(WeightDequantMode())

  // Activation inputs (D rows, FP16/BF16)
  val in_a       = Input(Vec(D, UInt(16.W)))
  val in_a_valid = Input(Bool())

  // Packed weight inputs from Scratchpad SRAM banks + per-group FP16 scales
  // In INT4 mode, each 16-bit lane carries 4 packed nibbles; unpacked across cycles/lanes.
  val in_b_raw   = Input(Vec(maxDequantLanes, UInt(16.W)))
  val in_b_scale = Input(Vec(maxDequantLanes, UInt(16.W)))
  val in_b_zp    = Input(Vec(maxDequantLanes, UInt(4.W)))
  val in_b_valid = Input(Bool())

  // Per-PE-tile double-buffer control (propagate swaps active/preload weight bank)
  val in_propagate = Input(Bool())

  // Reduced FP32 partial-sum outputs to Gemmini Accumulator (D columns)
  val out_c       = Output(Vec(D, UInt(32.W)))
  val out_c_valid = Output(Bool())
}

/**
 * Balanced binary FP32 reduction tree at the bottom boundary of the mesh.
 * Reduces P_K sub-array K-partitions into a single FP32 partial sum per column.
 * Bypassed (0 latency) when subarray_mode == MONOLITHIC.
 */
class SubArrayReductionTreeIO(val D: Int = 16, val maxPK: Int = 4) extends Bundle {
  val mode      = Input(SubArrayMode())
  val valid_in  = Input(Bool())
  val psums_in  = Input(Vec(maxPK, Vec(D, UInt(32.W)))) // [subarray_k_idx][col]
  val valid_out = Output(Bool())
  val psums_out = Output(Vec(D, UInt(32.W)))
}
