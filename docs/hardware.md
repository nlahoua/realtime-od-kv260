# Hardware Architecture, Dual-Core Overlay & Register Map

Complete Programmable Logic specification for the **`kv260-od-dpu`** Dual-Core INT8 neural co-processor overlay on the **AMD Kria KV260** (`xck26-sfvc784-2LV-c`, Vivado & Vitis HLS `2026.2`).

---

## 1. Dual-Core Zynq UltraScale+ MPSoC Block Design ([`build_overlay.tcl`](../hardware/vivado/build_overlay.tcl))

| Block / Interface | Configuration | Connection & Address |
|---|---|---|
| **PS-PL Clock (`clk_pl_0`)** | `142.857 MHz` (`7.000 ns` ZynqMP IOPLL integer divider) | Drives `kv260_od_dpu_0`, `kv260_od_dpu_1`, 5 SmartConnects, and `free_cycle_counter_0` |
| **Control (`s_axi_CTRL`)** | `32`-bit AXI4-Lite slave via `M_AXI_HPM0_FPD` -> `axi_smc_ctrl` | Core 0: `0xA000_0000` (`/dev/uio4`), Core 1: `0xA001_0000` (`/dev/uio5`) (`64 KB` each) |
| **Core 0 DMA (`m_axi_gmem_in`, `m_axi_gmem_out`)** | Dual `128`-bit AXI4 masters -> `axi_smc_in0/out0` -> `S_AXI_HP0_FPD` / `HP1` | Zero-copy `NC16HW` activations, command lists, weights, biases & QMULTs |
| **Core 1 DMA (`m_axi_gmem_in`, `m_axi_gmem_out`)** | Dual `128`-bit AXI4 masters -> `axi_smc_in1/out1` -> `S_AXI_HP2_FPD` / `HP3` | Independent parallel frame processing across HP ports `HP2` & `HP3` |
| **Interrupts (`interrupt`)** | Active-high level IRQs via `xlconcat_irq` -> `pl_ps_irq0[1:0]` | DT SPI `89` / `90` (`GICv2 121` / `122` for `kv260_od_dpu0` / `kv260_od_dpu1`) |
| **Coherent CMA (`/dev/dpu_cma`)** | Up to `64 MB` (`48 MB` runtime, `32 MB` selftest) via `dma_alloc_coherent` | Allocated by [`hardware/driver/dpu_cma.c`](../hardware/driver/dpu_cma.c); zero-copy `mmap` into C++20 engine |

### Vitis HLS Core Synthesis (`2026.2`, Per-Core Estimate)

From [`kv260_od_dpu_csynth.rpt`](assets/reports/kv260_od_dpu_csynth.rpt) (`create_clock -period 5.0`):

| Resource / Metric | Single-Core HLS Estimate | Notes |
|---|---:|---|
| **Estimated Fmax** | `273.97 MHz` (`3.650 ns`) | Single-core HLS timing estimate |
| **CLB Flip-Flops** | `54,406` (`23%`) | `run_dwconv3x3` compacted to `11,831` FFs via 3-row DSP BRAM kernel |
| **CLB LUTs** | `44,160` (`37%`) | `CONV1X1` (`256` MACs/cyc), `DWCONV3X3` (`144` MACs/cyc), `CONV3X3` (`256` MACs/cyc) |
| **DSP48E2** | `385` (`30%`) | Explicit `DSP48E2` MAC bindings (`ap_int<33>`/`<49>`/`<50>` requantizer) |
| **URAM / BRAM_18K** | `16` URAM (`25%`) / `36` BRAM_18K (`12%`) | `PT=512`-pixel on-chip activation tile ping/pong buffer |

### Vivado Post-Route Silicon Resources & Timing Closure (`xck26-sfvc784-2LV-c`)

From [`vivado_utilization.rpt`](assets/reports/vivado_utilization.rpt) & [`vivado_timing_summary.rpt`](assets/reports/vivado_timing_summary.rpt):

| Metric | Used | Available | Utilization / Slack |
|---|---:|---:|---:|
| **CLB LUTs** | `46,810` | `117,120` | `39.97%` |
| **CLB Registers (FF)** | `57,475` | `234,240` | `24.54%` |
| **Block RAM Tile (`RAMB36`)** | `28` | `144` | `19.44%` |
| **UltraRAM (`URAM`)** | `32` | `64` | `50.00%` |
| **DSP48E2** | `770` | `1,248` | `61.70%` |
| **Routed PL Clock (`clk_pl_0`)** | `142.857 MHz` (`7.000 ns`) | — | **`WNS = +0.318 ns`**, **`TNS = 0.000 ns`** (`0 / 209,538` failing endpoints) |

---

## 2. AXI4-Lite Control Register Map ([`od_dpu_hw_regs.h`](../hardware/common/od_dpu_hw_regs.h))

Core 0 is mapped at `0xA000_0000` and Core 1 at `0xA001_0000`. Word offsets address `128`-bit (`16`-byte) beats relative to the 64-bit CMA physical base address (`MEM_IN` / `MEM_OUT`):

| Offset | Macro | R/W | Description |
|---|---|---|---|
| `0x00` | `KV260_OD_REG_AP_CTRL` | R/W (`COR` on `[1],[3]`) | Bit `0`: `AP_START`, Bit `1`: `AP_DONE`, Bit `2`: `AP_IDLE`, Bit `3`: `AP_READY` |
| `0x04` | `KV260_OD_REG_GIE` | R/W | Global Interrupt Enable |
| `0x08` | `KV260_OD_REG_IER` | R/W | IP Interrupt Enable (`bit 0 = ap_done`) |
| `0x0C` | `KV260_OD_REG_ISR` | R/`TOW` | IP Interrupt Status Register (Toggle-on-Write) |
| `0x10 / 0x14` | `KV260_OD_REG_MEM_IN_LO/HI` | R/W | 64-bit physical CMA base pointer (`S_AXI_HP0/2`) |
| `0x1C / 0x20` | `KV260_OD_REG_MEM_OUT_LO/HI` | R/W | 64-bit physical CMA base pointer (`S_AXI_HP1/3`) |
| `0x28` | `KV260_OD_REG_CMD_OFFSET_WORDS` | R/W | Autonomous 47-layer Command-List start offset (`16`-byte beats) |
| `0x30` | `KV260_OD_REG_CMD_COUNT` | R/W | Number of `64`-byte `kv260_od_cmd_t` descriptors (`>0` = PL Command-List mode) |
| `0x38` | `KV260_OD_REG_OP_MODE` | R/W | `0` = `CONV1X1`, `1` = `DWCONV3X3`, `2` = `CONV3X3` (single-layer mode) |
| `0x40 / 0x48` | `KV260_OD_REG_WIDTH / HEIGHT` | R/W | Input spatial width and height (`160`, `224`, `300`, ...) |
| `0x50 / 0x58` | `KV260_OD_REG_IN_CH / OUT_CH` | R/W | Input/output channels (`16`-channel `NC16HW` aligned) |
| `0x60` | `KV260_OD_REG_STRIDE` | R/W | Spatial stride (`1` or `2`) |
| `0x68..0x88` | `ACT / WGT / BIAS / QMULT / OUT_OFFSET_WORDS` | R/W | Tensor offsets in `16`-byte beats relative to CMA base |
| `0x90` | `KV260_OD_REG_SHIFT_BITS` | R/W | Integer requantization right-shift exponent (`16..22`) |
| `0x98 / 0xA0` | `KV260_OD_REG_RELU_MODE / RELU6_MAX` | R/W | `0` = linear `[-128,127]`, `1` = ReLU `[0,127]`, `2` = ReLU6 `[0, relu6_max]` |
| `0xA8 / 0xAC` | `CYCLE_COUNT / CYCLE_COUNT_CTRL` | R (`COR` on `0xAC`) | Committed hardware cycle counter (`ap_vld` in bit `0` of `0xAC`) |

---

## 3. Rebuilding & Deploying the Overlay (`Vivado 2026.2` -> `xmutil`)

### Build Bitstream from HLS & Vivado Sources (Windows Host)

```powershell
# Export Vitis HLS 2026.2 IP, synthesize & route Dual-Core Vivado 2026.2 overlay, pack .bit.bin
$env:XILINX_ROOT = "F:\Xilinx\2026.2"
powershell -ExecutionPolicy Bypass -File hardware\package\build_ubuntu_pkg.ps1 -XilinxRoot $env:XILINX_ROOT
```

Or download the prebuilt `v1.0.0` release assets (`kv260-od-dpu.bit.bin`, `kv260-od-dpu.dtbo`, `shell.json`, `dpu_cma.ko`, `mobilenet_ssd_int8_{160,224,300}.bin`) and verify `sha256sum -c SHA256SUMS.txt`.

### Deploy & Run Bit-Exact Silicon Self-Tests on KV260

```bash
scp -r hardware/package/dist/* hardware/package/install_on_kv260.sh kv260:~/kv260_od_dpu_pkg/
scp -r hardware/driver kv260:~/kv260_od_dpu_pkg/
ssh -t kv260 'cd ~/kv260_od_dpu_pkg && chmod +x install_on_kv260.sh && sudo ./install_on_kv260.sh'
ssh kv260 'sudo xmutil listapps && ls -l /dev/dpu_cma /dev/uio4 /dev/uio5'
ssh kv260 'cd ~/realtime_od_kv260 && make -C hardware/selftest && sudo ./hardware/selftest/od_dpu_selftest'
```
