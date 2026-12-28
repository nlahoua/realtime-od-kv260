# Real-Time Dual-Core FPGA Object Detection & Tracking on AMD Kria KV260 (`realtime-od-kv260`)

[![CI](https://github.com/nlahoua/realtime-od-kv260/actions/workflows/ci.yml/badge.svg)](https://github.com/nlahoua/realtime-od-kv260/actions/workflows/ci.yml)
[![License: PolyForm Noncommercial 1.0.0 / GPL-2.0-only](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0%20%2F%20GPL--2.0--only-64748B.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-AMD%20Kria%20KV260%20(xck26)-orange.svg)](docs/hardware.md)
[![Vivado](https://img.shields.io/badge/Vivado%20%26%20HLS-2026.2-0071b2.svg)](hardware/hls/README.md)
[![C++20](https://img.shields.io/badge/Runtime-C%2B%2B20%20Zero--Copy%20%2B%20NEON-009e73.svg)](src/processing/DualDpuEngine.cpp)

End-to-end heterogeneous silicon showcase for **low-latency real-time multi-object detection and ByteTrack MOT** on the **AMD Kria KV260** (`xck26-sfvc784-2LV-c`, Ubuntu `24.04` LTS). Two custom **Vitis HLS `2026.2` INT8 `kv260_od_dpu` v2 co-processor cores** (`142.857 MHz`, `WNS = +0.318 ns`, `4× 128-bit S_AXI_HP0..HP3` DMA) execute all **47 MobileNetV1-SSD layers** autonomously from coherent CMA DDR memory via PL Command-Lists and UIO interrupts, feeding **Arm Mali-400 MP2 DRM/KMS HDMI (`1280x720`)** and an embedded **C++20 HTTP/MJPEG Command Center (`:8080`)**.

<p align="center">
  <img src="docs/media/realtime_od_kv260_preview.gif" alt="KV260 Dual-Core FPGA Live Mali-400 HUD Preview" width="880"/>
</p>

---

## Executive Summary & Measured Silicon Highlights

- **100% Real Hardware Execution & Zero Fake Detections:** Every bounding box, ByteTrack track ID, and line crossing is decoded live from physical INT8 tensors produced by Dual-Core PL DMA inside [`/dev/dpu_cma`](hardware/driver/dpu_cma.c).
- **Zero-Mismatch Silicon Verification (`141 / 141` Layers):** Both individual-layer (`CONV1X1`, `DWCONV3X3`, `CONV3X3`) and full **47-layer autonomous PL Command-List** execution on Core 0 (`0xA0000000`) & Core 1 (`0xA0010000`) achieved **`0` byte mismatches** against the bit-exact C11/NEON INT8 reference across `160x160`, `224x224`, and `300x300` (`9,275,376` verified output bytes at `300x300`).
- **`2.01x` Live Dual-Core Scaling & Up to `44.74 FPS`:** Dual-core `fpga_dual` doubles single-core throughput (`3.90 -> 7.88 FPS` @ `300x300`), reaches **`21.69 FPS`** / **`5.09 FPS/W`** (`196.4 mJ/frame`) pure neural at `160x160` (**`13.18x` more energy-efficient** than OpenCV FP32 CPU), and hits **`44.74 FPS`** (`93.81 ms` E2E P50, `30.62 GOPS`, **`10.70–11.81 FPS/W`**) with ByteTrack Kalman motion prediction (`fpga_dual_tracked`).
- **PTQ Accuracy Recovery (`48.8% -> 81.6%` mAP@0.5):** Activation-Guided Cross-Layer Equalization (`CLE`) + Softmax-Invariant Per-Anchor Logit Centering in [`scripts/export_ssd_int8_dpu.py`](scripts/export_ssd_int8_dpu.py) lifts `300x300` INT8 detection on real urban traffic ([`urban_traffic_real.mp4`](assets/streams/urban_traffic_real.mp4)) from `0.488` naive PTQ to **`0.816` mAP@0.5** (`0.9932` logit cosine similarity, `0.8287` mean IoU).

| Metric / Operating Point | Backend | Throughput | E2E P50 / P99 Latency | SOM Power (`INA260`) | Energy / Frame | Verification |
|---|---|---:|---:|---:|---:|---|
| **CPU Reference (`300x300`)** | `cpu_ssd_fp32` (OpenCV DNN) | `1.79 FPS` | `1107.26 / 1166.08 ms` | `4.62 W` | `2,588.1 mJ/f` | Live `B1` (`n=23`) |
| **ARM NEON INT8 (`300x300`)** | `cpu_neon_int8` (4x Cortex-A53) | `2.17 FPS` | `904.89 / 1015.48 ms` | `4.31 W` | `1,988.2 mJ/f` | Live `B2` (`n=23`) |
| **YOLOX-Nano FP32 (`416x416`)** | `cpu_yolox_fp32` (OpenCV ONNX) | `1.53 FPS` | `1960.70 / 1982.19 ms` | `3.70 W` | `2,425.3 mJ/f` | Companion `12s` run |
| **1x FPGA DPU (`300x300`)** | `fpga_single` (Core 0 CmdList) | `3.90 FPS` | `512.27 / 517.97 ms` | `4.13 W` | `1,059.3 mJ/f` | Live `B3` (`n=23`) |
| **2x Dual-Core DPU (`300x300`)** | `fpga_dual` (HDMI + Web + MOT) | **`7.82 FPS`** | `285.24 / 304.94 ms` | `4.54 W` | `580.6 mJ/f` | Live `B7` (`n=23`) |
| **2x Dual-Core DPU (`224x224`)** | `fpga_dual` (`uncapped`) | **`13.12 FPS`** | `186.77 / 295.04 ms` | `4.29 W` | `327.0 mJ/f` | Live `B5` (`n=23`) |
| **2x Dual-Core DPU (`160x160`)** | `fpga_dual` (Pure Neural) | **`21.69 FPS`** | `105.18 / 180.56 ms` | `4.26 W` | **`196.4 mJ/f`** (`5.09 FPS/W`) | Live `B6` (`n=23`) |
| **Hyper-FPS Peak (`160x160`)** | `fpga_dual_tracked` (`drm` + MOT) | **`44.74 FPS`** | **`93.81 / 174.04 ms`** | `4.18 W` | **`93.4 mJ/f`** (`10.70 FPS/W`) | Live `12s` HDMI run |

---

## 1. Live Silicon Gallery (Measured on KV260 Hardware)

| HDMI Mali-400 OpenGL ES 2.0 (`300x300` Dual FPGA) | HDMI Mali-400 Peak (`160x160` `44.7 FPS` Dual+MOT) |
| :---: | :---: |
| ![HDMI Dual FPGA 300x300](docs/media/01_hdmi_dual_fpga_300.png) | ![HDMI Dual FPGA 160x160 Peak](docs/media/02_hdmi_dual_fpga_160_peak.png) |
| **Web Command Center (`fpga_dual` `300x300` Live Traffic)** | **Web Command Center (Live Backend Switch `43.8 FPS`)** |
| ![Web Command Center 300x300](docs/media/03_web_command_center_dual_fpga.png) | ![Web Command Center 160x160 Tracked](docs/media/04_web_backend_ablation_cpu_vs_fpga.png) |

---

## 2. Heterogeneous K26C System Architecture

Every silicon block on the **Zynq UltraScale+ XCK26** works in parallel over lock-free SPSC rings and zero-copy contiguous DMA (`48 MB` via `/dev/dpu_cma`):

```mermaid
flowchart LR
    VID["H.264 Stream / Camera<br/>640x360..1080p FFmpeg/OpenCV<br/>CPU Core 0"] -->|SPSC Lock-Free Ring| PRE["ARMv8 NEON Preproc<br/>RGB->NC16HW INT8"]
    PRE -->|"Ping/Pong CMA (48 MB)"| DPU0["kv260_od_dpu_0 (Core 0)<br/>256/144 MAC/cyc @ 142.9 MHz<br/>S_AXI_HP0/HP1 (128-bit)<br/>UIO4 SPI 89"]
    PRE -->|"Ping/Pong CMA (48 MB)"| DPU1["kv260_od_dpu_1 (Core 1)<br/>256/144 MAC/cyc @ 142.9 MHz<br/>S_AXI_HP2/HP3 (128-bit)<br/>UIO5 SPI 90"]
    DPU0 -->|"47-Layer Autonomous CmdList"| DEC["SSD Multi-Box Decode<br/>+ ByteTrack Kalman MOT<br/>CPU Core 1"]
    DPU1 -->|"47-Layer Autonomous CmdList"| DEC
    DEC -->|SPSC UI Ring| MALI["Arm Mali-400 MP2 GPU<br/>1280x720 DRM/KMS/GBM<br/>OpenGL ES 2.0 HDMI (Core 3)"]
    MALI -->|Live MJPEG & JSON| WEB["HTTP Command Center :8080<br/>INA260 + AMS + Roofline UI"]
```

### FPGA Programmable Logic Utilization & Timing Closure (`Vivado 2026.2`)

Detailed hardware specification in [`docs/hardware.md`](docs/hardware.md) and [`hardware/hls/README.md`](hardware/hls/README.md). Post-route reports archived in [`docs/assets/reports/`](docs/assets/reports/vivado_utilization.rpt):

| Resource (`xck26-sfvc784-2LV-c`) | Dual-Core Used | Available | Utilization | Architectural Purpose |
|---|---:|---:|---:|---|
| **CLB LUTs** | `46,810` | `117,120` | **`39.97%`** | Dual PE datapaths, AXI SmartConnects & 47-layer PL Command-List FSM |
| **CLB Registers (FF)** | `57,475` | `234,240` | **`24.54%`** | Compacted via 3-row DSP BRAM depthwise kernel (`-77%` FFs vs unrolled) |
| **DSP48E2 Slices** | `770` | `1,248` | **`61.70%`** | `2 x 256` INT8 MAC arrays + pipelined per-channel requantizers |
| **UltraRAM (`URAM`)** | `32` | `64` | **`50.00%`** | `PT=512`-pixel on-chip activation tile ping/pong storage (`16` per core) |
| **Block RAM (`RAMB36`)** | `28` | `144` | **`19.44%`** | Per-channel weights, INT32 bias, `QMULT` & 3-line DWCONV window buffers |
| **Routed Clock (`clk_pl_0`)** | **`142.857 MHz`** | `7.000 ns` | **`WNS = +0.318 ns`** | **`TNS = 0.000 ns`** (`0` failing endpoints out of `209,538`) |

---

## 3. Benchmarks, 47-Layer Roofline & Resolution Limits

All measurement data (`B0..B7`, `layer_profile_47.csv`, `layer_roofline_audit.json`, `accuracy_audit.json`) is archived in [`data/measured/20261213_kv260/`](data/measured/20261213_kv260/telemetry.csv) and audited automatically by [`analysis/evaluate.py --strict`](analysis/evaluate.py). Full breakdown in [`docs/evaluation.md`](docs/evaluation.md).

| Pareto Frontier (`E2E P50` vs `FPS` & `FPS/W`) | Backend & Resolution Ablation (`B0..B7`) |
| :---: | :---: |
| ![Pareto Frontier](docs/assets/eval_pareto_frontier.png) | ![Backend Ablation](docs/assets/eval_backend_ablation.png) |
| **47-Layer Silicon Roofline (`300x300 @ 142.9 MHz`)** | **Dual-Core Scaling, Stages & Thermal/Power Trace** |
| ![47-Layer Roofline](docs/assets/eval_layer_roofline.png) | ![Dual Core Scaling](docs/assets/eval_dual_core_scaling.png) |

### Supported Resolutions & Platform Scaling Limits

| Domain | Verified Envelope | Hardware Constraint & Headroom |
|---|---|---|
| **Compiled Neural DPU Packs (`KVOD` v2)** | `160x160`, `224x224`, `300x300` | Switchable **live without bitstream reload** via `/api/backend?res=...`; `300x300` requires `26,616 KiB` inside `48 MB` `/dev/dpu_cma` |
| **DPU Spatial Tile Architecture** | Arbitrary (`PT=512` pixels/tile, max tested `300x300`; extendable to `416x416`–`640x640+`) | URAM buffers `512` pixels per `16`-channel slice -> high-res feature maps stream cleanly across tiles within the `64 MB` DMA limit |
| **Video Ingestion & OpenCV Preproc** | Arbitrary H.264/camera streams (`640x360` benchmark, `720p` / `1080p` supported) | Decoded on PS Core 0 (`FFmpeg`/`OpenCV`) and bilinear-resized with bounded backpressure to the active neural grid |
| **HDMI Display (`Arm Mali-400 MP2`)** | `1280x720 @ 60 Hz` DRM/KMS/GBM | OpenGL ES 2.0 isolated from desktop `gdm3` via `~/mali-test/lib` |

---

## 4. Reproducible Quick-Start

### A) Deploy Prebuilt `v1.0.0` Silicon Overlay on KV260 (`Ubuntu 24.04`)

```bash
# 1. Download v1.0.0 release assets (kv260-od-dpu.bit.bin, .dtbo, shell.json, dpu_cma.ko, mobilenet_ssd_int8_{160,224,300}.bin)
sha256sum -c SHA256SUMS.txt

# 2. Load dual-core PL overlay & CMA driver
sudo ./install_on_kv260.sh
sudo xmutil listapps && ls -l /dev/dpu_cma /dev/uio4 /dev/uio5

# 3. Verify 0 bit-exact hardware mismatches & profile all 47 layers across 160/224/300
make -C hardware/selftest
sudo ./hardware/selftest/od_dpu_selftest
sudo ./hardware/selftest/od_layer_profiler \
  assets/models/mobilenet_ssd_int8_160.bin \
  assets/models/mobilenet_ssd_int8_224.bin \
  assets/models/mobilenet_ssd_int8_300.bin \
  --out-csv data/measured/20261213_kv260/layer_profile_47.csv \
  --out-json data/measured/20261213_kv260/layer_roofline_audit.json

# 4. Run full live system (Mali-400 DRM HDMI + Dual FPGA + ByteTrack + Web Command Center :8080)
sudo systemctl stop gdm3 || true
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4
LD_LIBRARY_PATH=$HOME/mali-test/lib ./build/realtime_od_kv260 --config config/system_config.yaml --mode drm --backend fpga_dual --res 300
```

### B) Rebuild Bitstream from Source & Offline CI Verification

```powershell
# Windows/Linux host with Vitis HLS & Vivado 2026.2
vitis-run --mode hls --tcl hardware/hls/run_hls.tcl
vivado -mode batch -source hardware/vivado/build_overlay.tcl
powershell -ExecutionPolicy Bypass -File hardware/package/build_ubuntu_pkg.ps1 -XilinxRoot F:\Xilinx\2026.2
```

```bash
# Headless build, C++20/HLS/Python tests, and strict silicon dataset audit (no KV260 hardware needed)
make build
make test
make demo-replay
make report
```

---

## 5. Repository Map & Documentation

- [`hardware/hls/`](hardware/hls/README.md) — `kv260_od_dpu` v2 Vitis HLS C++17 datapath, autonomous PL Command-List & IP synthesis report.
- [`hardware/vivado/build_overlay.tcl`](hardware/vivado/build_overlay.tcl) — Dual-Core `xck26` block design (`HP0..HP3`, `axi_smc_*`, `xlconcat_irq`, `.xsa`/`.bit`).
- [`hardware/selftest/`](hardware/selftest/od_dpu_selftest.c) — Bit-exact silicon functional test (`od_dpu_selftest`) & 47-layer Roofline profiler (`od_layer_profiler`).
- [`scripts/export_ssd_int8_dpu.py`](scripts/export_ssd_int8_dpu.py) — Activation-Guided CLE & Softmax-Invariant PTQ compiler + `KVOD` v2 pack builder.
- [`src/`](src/main.cpp) — C++20 real-time runtime (`VideoStreamSource`, `DualDpuEngine`, `NeonKernels`, `ByteTrackMot`, `MaliDashboardRenderer`).
- [`docs/hardware.md`](docs/hardware.md) — Block design, CMA memory, AXI4-Lite register map, post-route Vivado/HLS utilization & timing closure.
- [`docs/evaluation.md`](docs/evaluation.md) — Full `B0..B7` benchmark tables, 47-layer Roofline analysis, PTQ ablation & strict invariants.
- [`docs/design-decisions.md`](docs/design-decisions.md) & [`docs/lessons-learned.md`](docs/lessons-learned.md) — Architectural rationale and real KV260 silicon bring-up lessons (`TOW` ISR, `COR` AP_DONE, FF compaction, IOPLL dividers, real-time queue bounds).
- [`CHANGELOG.md`](CHANGELOG.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md) — Release history and contribution workflow.

## 6. License

Licensed under the [**PolyForm Noncommercial License 1.0.0**](LICENSE) (`PolyForm-Noncommercial-1.0.0`; see [`NOTICE`](NOTICE)) for the userspace C++20 runtime, Vitis HLS C++, Vivado scripts, Python tools, and documentation; the out-of-tree Linux kernel module (`dpu_cma.ko`) is licensed separately under [**`GPL-2.0-only`**](hardware/driver/dpu_cma.c) (`GPL-2.0 WITH Linux-syscall-note` in [`dpu_cma.h`](hardware/driver/dpu_cma.h)). Proprietary `libMali` binaries are not redistributed in Git.

Reading, academic study, and personal noncommercial research are permitted, plus a 30-day internal non-production technical evaluation for prospective employers and clients (see [`NOTICE`](NOTICE)). Any commercial use, production deployment, or commercial product/service integration requires a separate commercial license — inquiries via [@nlahoua](https://github.com/nlahoua).
