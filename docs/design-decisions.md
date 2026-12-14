# Architecture Design Decisions (ADRs)

Key engineering trade-offs behind **Real-Time Object Detection Dual-Core DPU** on the **AMD Kria KV260** (`xck26-sfvc784-2LV-c`, Ubuntu 24.04 LTS).

---

## ADR-01: Custom Dual-Core Vitis HLS INT8 DPU (`kv260_od_dpu` v2) + `dpu_cma.ko` + `generic-uio` vs. Prebuilt VART `zocl`

- **Context:** Canonical Ubuntu 24.04 (`6.8.0-1036-xilinx`) on KV260 provides `xmutil` and `dfx-mgr`, but omits out-of-tree `xrt`/`zocl` kernel modules required by legacy Ubuntu 22.04 Vitis AI 3.5 `DPUCZDX8G` overlays. Furthermore, single-core `PT=64` v1 DPU designs only executed 26 backbone layers without `CONV3X3`, per-channel multipliers, URAM accumulation, or PL Command-Lists.
- **Decision:** Build a clean-room Dual-Core Vitis HLS 2026.2 accelerator ([`hardware/hls/kv260_od_dpu.cpp`](../hardware/hls/kv260_od_dpu.cpp)), out-of-tree `dma_alloc_coherent` CMA allocator ([`hardware/driver/dpu_cma.c`](../hardware/driver/dpu_cma.c)), and `generic-uio` DTBO ([`hardware/package/kv260-od-dpu.dtsi`](../hardware/package/kv260-od-dpu.dtsi)) over `4×` dedicated 128-bit `S_AXI_HP0..HP3` ports and dual hardware interrupts (`IRQ 89` / `IRQ 90`).
- **Consequence:** Zero vendor kernel lock-in, full end-to-end 47-layer execution (`conv0` + 13 DW/PW blocks + 4 SSD extra blocks + all 12 `loc`/`conf` head layers) directly in PL DDR/CMA with real SSD tensors decoded on every FPGA frame — zero foreground-subtraction shortcuts.

---

## ADR-02: Autonomous 47-Layer PL Command-List & UIO Hardware Interrupts (`IRQ 89` / `IRQ 90`)

- **Context:** Issuing 47 separate AXI4-Lite start/poll handshakes from Linux userspace per frame wastes CPU cycles and timer slack, while `nanosleep` busy-polling adds millisecond tail jitter.
- **Decision:** Embed an autonomous Command-List sequencer (`DPU_MAX_CMDS = 128`, 64-byte `kv260_od_cmd_t` descriptors fetched from CMA DDR) in `kv260_od_dpu` and enable `ap_done` UIO interrupt delivery (`GIE=1, IER=1`, blocking `poll()`/`read()` on `/dev/uio*`).
- **Consequence:** One MMIO write launches all 47 layers back-to-back in Programmable Logic, waking Core 0/Core 1 threads deterministically on hardware IRQ (`IRQ 89` & `IRQ 90`) with near-zero ARM idle polling load.

---

## ADR-03: UltraRAM Spatial Tiling (`PT=512`) & Compact 3-Row DSP Depthwise Engine

- **Context:** Using `PT=64` BRAM tiles caused `7×7`–`19×19` feature maps to reload `512×512` / `1024×1024` weight matrices frequently, while a fully unrolled 144-DSP `DWCONV3X3` engine exploded HLS registers to `52,022 FF` per core (exceeding host synthesis memory when instantiated twice).
- **Decision:** Move `acc[512][16]` into `16` UltraRAM288 blocks per core (`PT=512`, `8×` larger pixel tile — caching an entire `22×22` or `19×19` feature map in on-chip URAM so weights load once per `ocg×icg` tile!), and structure `DWCONV3X3` as a BRAM burst row-buffered 3-row DSP engine (`dwconv_eval_3x3`, `11,831 FF` — `-77%` FFs, `48` DSPs) sharing `quantize_pack_16`.
- **Consequence:** Both cores fit comfortably on `xck26-sfvc784-2LV-c` (`32 / 64` URAM total) at `200.000 MHz` IOPLL clock (`1000 MHz / 5` zero PLL rounding error).

---

## ADR-04: Activation-Guided Cross-Layer Equalization (`CLE` / SmoothQuant) & Softmax-Invariant Logit Centering

- **Context:** Caffe MobileNetV1-SSD uses unconstrained `ReLU` (not `ReLU6`), creating `10×` outlier channel activations (`conv1/relu` max `135.2` vs `p99 = 12.96`), while uncentered SSD `*_mbox_conf` dead-class logits down to `-338` compressed useful foreground class margins below 1 INT8 LSB (`s_out = 3.02`). Together these reduced naive PTQ to `48.8%` mAP@0.5.
- **Decision:** Implement two mathematically FP32-exact graph transforms in [`scripts/export_ssd_int8_dpu.py`](../scripts/export_ssd_int8_dpu.py) without changing any hardware logic:
  1. **Activation-Guided CLE / SmoothQuant:** Divide ReLU output channel weights/biases by `s_c` and multiply consumer weights by `s_c` (`alpha = 1.0` into depthwise layers, `alpha = 0.5` elsewhere), compressing channel dynamic-range outliers `~10×`.
  2. **Softmax-Invariant Per-Anchor Logit Centering:** Shift each anchor's 21 class biases by constant `c_a = -0.5 * (p5(max_c z) + p99.9(max_c z))` (`softmax(z + c_a) == softmax(z)`) and clamp `conf_clip` symmetrically (`~14–20`), yielding `10×–25×` finer INT8 logit resolution.
- **Consequence:** Measured `mobilenet_ssd_int8_300.bin` accuracy jumped from **`48.81%` to `81.60%` mAP@0.5** (`0.993` logit cosine similarity, `0.963` bbox loc similarity, `0.829` mean IoU) vs FP32 `cv2.dnn` on real urban traffic.

---

## ADR-05: Chronological Multi-Core Frame Ordering, ByteTrack MOT & Multi-Resolution Live Switching

- **Context:** Parallelizing alternating video frames across DPU Core 0 and Core 1 doubles throughput, but Kalman state updates in **ByteTrack** (`8`-state constant-velocity + virtual counting line) require strict frame-index ordering, while real edge deployments trade resolution (`160×160` peak FPS vs `300×300` peak accuracy).
- **Decision:** Use lock-free dual-core dispatch with next-expected `frame_id` sequencing before `ByteTrackMot::update()`, preload all three `KVOD` v2 packs (`160`, `224`, `300`) into CMA at startup for glitch-free hot switching, isolate `libMali.so` in `~/mali-test/lib` via DRM/KMS/GBM (`1280×720` HDMI), and pair with a zero-dependency `:8080` Web Command Center supporting live 6-backend switching.
