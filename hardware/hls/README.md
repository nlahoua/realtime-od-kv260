# Vitis HLS 2026.2 Kernel (`kv260_od_dpu` v2.0)

Deterministic INT8 CNN accelerator IP targeting **AMD Kria K26C (`xck26-sfvc784-2LV-c`)**, synthesized for `5.00 ns` (`200.000 MHz` exact IOPLL divider target; `3.650 ns` / `273.97 MHz` HLS estimated Fmax) and instantiated twice (`Core 0` + `Core 1`) in Programmable Logic.

## Architecture & Operators

- **`OP0` — `CONV1X1` (`256` INT8 MACs/cycle = `512 OPS/cycle`):** Pointwise `1×1` engine with shared `mac16x16_step` (`16×16` DSP48E2 array) and `PT = 512` pixel spatial accumulator tile stored in on-chip UltraRAM (`acc[512][16]`, `16` URAM288 blocks per core).
- **`OP1` — `DWCONV3X3` (`48` INT8 MACs/cycle across 3 row passes, BRAM burst row-buffered):** Depthwise `3×3` engine (`stride = 1` or `2`, up to `DPU_MAX_DW_WIDTH = 320`) backed by 3-row dual-port BRAM line buffers (`lb[3][320]`) plus dedicated BRAM input/output row burst buffers (`row_buf[320]`, `out_row[320]`) and DSP48E2 multipliers, keeping flip-flop overhead compact (`11,831 FF` vs. `52,022 FF` fully unrolled).
- **`OP2` — `CONV3X3` (`256` INT8 MACs/cycle = `512 OPS/cycle`):** General dense `3×3` (`stride = 1` or `2`) sharing `mac16x16_step` and the `512`-pixel URAM tile cache (powers `conv0` RGB→feature stem and `conv14_2..conv17_2` SSD detection pyramids).
- **Per-Channel INT8 Requantizer (`quantize_pack_16`):** `16`-lane `II=1` DSP48E2 unit (`ap_int<33>`/`ap_int<49>` datapath, `((acc + bias[co]) * qmult[co] + 2^(sh-1)) >> sh`) with programmable `ReLU` / `NONE` / `CLIP6` saturation.
- **Autonomous 47-Layer Command-List Sequencer:** When `cmd_count > 0` (up to `DPU_MAX_CMDS = 128`), iterates 64-byte `kv260_od_cmd_t` descriptors directly from DDR over `m_axi_gmem_in` (`128`-bit, max burst `64`), raising a single UIO completion interrupt (`IRQ 89/90`) after all 47 layers finish and latching hardware cycle counts from the external PL `hw_timer`.

## Post-CSynth Per-Core Resource Footprint (`xck26-sfvc784-2LV-c`)

Source: [`kv260_od_dpu_csynth.rpt`](../../docs/assets/reports/kv260_od_dpu_csynth.rpt) (Vitis HLS `2026.2`, `5.00 ns` period target):

| Resource | Per Core (HLS Est.) | Dual Core (`2×` Bound) | K26C Available |
|---|---:|---:|---:|
| **CLB LUT** | `44,160` (`37%`) | `88,320` (`75%` upper bound) | `117,120` |
| **Flip-Flop (FF)** | `54,406` (`23%`) | `108,812` (`46%`) | `234,240` |
| **DSP48E2** | `385` (`30%`) | `770` (`61%`) | `1,248` |
| **URAM288** | `16` (`25%`) | `32` (`50%`) | `64` |
| **BRAM_18K** | `36` (`12%`) | `72` (`25%`) | `288` |

## Host Bit-Exact Verification & HLS Build

```bash
# Host C++17 bit-exact verification (no Xilinx license required; 0 mismatches across 8 op/chain cases)
make -C ../../tests/hls test

# Vitis HLS 2026.2 C-Sim + C-Synth + IP Catalog export -> hardware/build/ip/kv260_od_dpu_ip.zip
vitis-run --mode hls --tcl run_hls.tcl
```
