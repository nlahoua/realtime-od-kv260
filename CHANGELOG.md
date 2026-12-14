# Changelog

All notable releases and engineering milestones for **Real-Time Object Detection Dual-Core DPU — KV260**.

## [v1.0.0] - 2026-12-13

### Added
- **Dual-Core `kv260_od_dpu` v2.0 FPGA Accelerator (`200.000 MHz`):**
  - Synthesized `2×` parallel Vitis HLS `2026.2` INT8 CNN cores over 4 dedicated `128`-bit AXI4 HP ports (`HP0..HP3`), URAM `PT=512` accumulator tiles (`acc[512][16]`), `OP0=CONV1X1`, `OP1=DWCONV3X3`, `OP2=CONV3X3`, per-channel INT8 requantization (`uint16_t qmult`), and autonomous 47-layer PL Command-List execution with UIO hardware interrupts (`IRQ 89` / `IRQ 90`).
- **True 47-Layer INT8 PTQ Compiler & Accuracy Auditor (`scripts/`):**
  - `export_ssd_int8_dpu.py` (`KVOD` v2 binary format) featuring **Activation-Guided Cross-Layer Equalization (`CLE` / SmoothQuant)** and **Softmax-Invariant Per-Anchor Logit Centering**, compiling calibrated `160×160`, `224×224`, and `300×300` MobileNetV1-SSD packs (`81.60%` mAP@0.5, `0.993` logit cosine similarity, `0.829` mean IoU on `300×300` real urban traffic).
  - `verify_int8_accuracy.py` bit-exact integer simulator & VOC PR auditor against FP32 `cv2.dnn`.
- **Heterogeneous C++20 Runtime (`src/`):**
  - Concurrent Dual-Core FPGA worker orchestration preserving chronological frame order for **ByteTrack Kalman MOT** (`8`-state constant-velocity filter, 2-stage Hungarian IoU association, 16-point trajectory trails, virtual line crossing).
  - ARM NEON (`vdotq_s32` / `vcvtnq_s32_f32`) 47-layer INT8 reference engine (`cpu_neon_int8`), OpenCV DNN FP32 MobileNet-SSD (`cpu_ssd_fp32`), YOLOX-Nano (`cpu_yolox_fp32`), and `fpga_dual_tracked` high-FPS strided tracker mode.
  - Lock-free `1280×720` Arm Mali-400 MP2 DRM/KMS/GBM OpenGL ES 2.0 HUD synchronized with zero-dependency `:8080` Web Command Center (`fpga_dual | fpga_single | cpu_neon_int8 | cpu_ssd_fp32 | cpu_yolox_fp32 | fpga_dual_tracked` and `160 | 224 | 300` live switching).
- **Silicon Verification & Benchmarking Suite:**
  - `od_dpu_selftest` (Core 0, Core 1, Command-List, UIO IRQ, Concurrent stress) and `od_layer_profiler` (47-layer Roofline + byte-exact NEON INT8 comparison).
  - `analysis/logger.py` & `analysis/evaluate.py --strict` (`B0..B7` silicon campaign, 6 physical invariants, 4 pure-Pillow publication charts).
