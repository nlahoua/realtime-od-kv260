# Lessons Learned on AMD Kria KV260 Silicon

Practical hardware synthesis, INT8 quantization, kernel driver, and multi-core scheduling pitfalls discovered and resolved while building **`realtime-od-kv260`** on the **AMD Kria KV260** (`xck26-sfvc784-2LV-c`, Vivado & Vitis HLS `2026.2`, Ubuntu `24.04` LTS).

---

## 1. Vivado OOC Flip-Flop & Memory Exhaustion from Unrolled Depthwise Convolution

- **Symptom:** An initially unrolled 3x3 depthwise convolution (`run_dwconv3x3`) synthesized to **`52,022` FFs** per core (`95,569` FFs total per core), triggering Windows host virtual-memory commit exhaustion (`EXCEPTION_ACCESS_VIOLATION`) during Vivado out-of-context synthesis when instantiating dual cores.
- **Fix:** Refactored `run_dwconv3x3` into a BRAM-buffered 3-row DSP evaluation kernel (`dwconv_eval_3x3`) with explicit `DSP48E2` bindings, narrow `ap_int<33>`/`ap_int<49>`/`ap_int<50>` intermediates in `quantize_clamp_i8`, shared `quantize_pack_16`, and a `5.0 ns` (`200.0 MHz`) HLS clock constraint ([`hardware/hls/kv260_od_dpu.cpp`](../hardware/hls/kv260_od_dpu.cpp), [`hardware/hls/run_hls.tcl`](../hardware/hls/run_hls.tcl)). Per-core `run_dwconv3x3` flip-flops dropped by **`-77%`** (`52,022` -> `11,831` FFs; `54,406` FFs [`23%`] total, `385` DSPs [`30%`], `16` URAMs [`25%`], `273.97 MHz` HLS `Fmax` estimate), and [`hardware/vivado/build_overlay.tcl`](../hardware/vivado/build_overlay.tcl) pins `max_threads 1`, `jobs 1`, and `Vivado Implementation Defaults`.

---

## 2. Naive INT8 PTQ Collapse on Unconstrained ReLU MobileNetV1-SSD

- **Symptom:** Standard min-max symmetric INT8 quantization collapsed MobileNetV1-SSD detection accuracy on real urban traffic (`48.81%` mAP@0.5) due to two hardware-quantization pathologies:
  1. Unconstrained Caffe `ReLU` activation spikes (e.g., `conv1/relu` peaking at `135.2`) forced coarse input scales across `DWCONV3X3` channels.
  2. Multi-box SSD confidence heads exhibit heavily skewed negative background logits (down to `-338.3`), inflating dynamic range and crushing foreground logit resolution (`s_out = 3.02`).
- **Fix:** Implemented a calibration-guided PTQ compiler in [`scripts/export_ssd_int8_dpu.py`](../scripts/export_ssd_int8_dpu.py) combining **Activation-Guided Cross-Layer Equalization (`CLE / SmoothQuant`)** (`alpha=1.0` into depthwise layers, `0.5` elsewhere) with **Softmax-Invariant Per-Anchor Logit Centering** (shifting all 21 class biases per anchor equally, preserving exact softmax probabilities). On 15 sampled frames of [`assets/streams/urban_traffic_real.mp4`](../assets/streams/urban_traffic_real.mp4), quantized `mobilenet_ssd_int8_300.bin` jumped to **`0.816` mAP@0.5** (`0.99316` confidence-logit cosine similarity, `0.9628` box-coordinate cosine similarity, `0.8287` mean IoU).

---

## 3. Core-1 `sched_setaffinity` Inheritance Starving Multi-Threaded NEON Workers

- **Symptom:** The runtime coordinator pins its capture/dispatch thread cleanly, causing spawned `std::thread` workers inside multi-threaded CPU baselines (`cpu_neon_int8`) to inherit a single-core `CPU_SET` mask (`cpu 1`) under Linux `pthread_create`. Four NEON worker threads contended on one Cortex-A53 core, artificially throttling the 4-thread CPU baseline.
- **Fix:** [`src/processing/NeonKernels.cpp`](../src/processing/NeonKernels.cpp) explicitly resets each spawned worker's CPU affinity across Cortex-A53 cores `0..3` via `pthread_setaffinity_np`, restoring true 4-core SMP scaling while keeping real-time coordinator tasks isolated.

---

## 4. Autonomous 47-Layer PL Command-List vs. MMIO Spin-Polling

- **Symptom:** Dispatching 47 sequential layers from Cortex-A53 user space via per-layer AXI4-Lite register writes and `AP_DONE` busy-polling adds `47x` kernel/user synchronization round-trips and saturates an A53 core during inference.
- **Fix:** The v2 `kv260_od_dpu` core executes an autonomous **64-byte (`4 x 128-bit`) PL Command-List** directly from CMA DDR memory (`CMD_OFFSET_WORDS`, `CMD_COUNT`) and asserts active-high UIO interrupts (`SPI 89` / `90` on `kv260_od_dpu0` / `kv260_od_dpu1`). Host software issues **one** MMIO start per entire 47-layer frame inference and sleeps on blocking `read(uio_fd)`.

---

## 5. Mali-400 MP2 Userspace EGL Isolation vs. GNOME `gdm3`

- **Symptom:** Installing AMD's `libegl-mali-xlnx` globally overwrites Ubuntu's system Mesa `libEGL.so.1`, breaking the GNOME desktop compositor (`mutter`) because Mali-400 Utgard (`OpenGL ES 2.0`) lacks modern desktop Wayland extensions.
- **Fix:** Keep system Mesa untouched, unpack isolated `libMali.so` + `libgbm.so.1` into `~/mali-test/lib` injected via `LD_LIBRARY_PATH`, and stop `gdm3` (`sudo systemctl stop gdm3`) before acquiring `/dev/dri/card0` DRM master for zero-copy `1280x720` OpenGL ES 2.0 HDMI rendering ([`src/ui/MaliDashboardRenderer.cpp`](../src/ui/MaliDashboardRenderer.cpp)).

---

## 6. Out-of-Tree Kernel Module `Makefile` Under `sudo` (`$(CURDIR)`)

- **Symptom:** Building `dpu_cma.ko` via `sudo ./install_on_kv260.sh` can fail if the kernel build `Makefile` references `$(PWD)`, because `sudo` can preserve the caller's working directory rather than the script subdirectory.
- **Fix:** [`hardware/driver/Makefile`](../hardware/driver/Makefile) uses `M=$(CURDIR)` and [`hardware/driver/dpu_cma.c`](../hardware/driver/dpu_cma.c) enforces page-aligned `dma_alloc_coherent` allocations up to `64 MB` mapped cleanly via `/dev/dpu_cma`.

---

## 7. Vitis HLS `s_axilite` Register Semantics (`ISR` Toggle-on-Write & `AP_DONE` Clear-on-Read)

- **Symptom:** Writing `0x3` unconditionally to `KV260_OD_REG_ISR` (`0x0C`) before `AP_START` caused an immediate phantom UIO interrupt (`ctrl=0x00000001, isr=0x00000003`) while the core was still running; similarly, residual `AP_DONE` (`0x00` bit `1`) from an aborted run caused the next `wait_poll` call to return one run early with shifted `CYCLE_COUNT` values.
- **Fix:** Inspection of the synthesized `kv260_od_dpu_control_s_axi.v` RTL confirmed `ISR` is **Toggle-on-Write (`TOW`)** and `AP_DONE`/`AP_READY`/`CYCLE_COUNT_CTRL` are **Clear-on-Read (`COR`)**. `reset_ap_ctrl_before_start()` / `resetApCtrlBeforeStart()` in [`hardware/selftest/od_dpu_selftest.c`](../hardware/selftest/od_dpu_selftest.c), [`hardware/selftest/od_layer_profiler.c`](../hardware/selftest/od_layer_profiler.c), and [`src/processing/DualDpuEngine.cpp`](../src/processing/DualDpuEngine.cpp) now poll for `AP_IDLE`, read-flush `AP_CTRL` and `CYCLE_COUNT_CTRL`, and toggle-clear only bits that read `1` in `ISR`.

---

## 8. ZynqMP IOPLL Integer Divider (`142.857 MHz`) & Bounded Real-Time Frame Queues

- **Symptom:** Requesting `166 MHz` for `PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ` caused ZynqMP `1000 MHz` IOPLL to clamp down to integer divider `/7` (`142.857 MHz`, `7.000 ns`, `WNS = +0.318 ns`). Additionally, unbounded 30 FPS pre-decoding into a 16-slot SPSC ring buffer accumulated `1.7–6.1 s` of stale FIFO latency when inference ran slower than 30 FPS.
- **Fix:** Align [`hardware/package/kv260-od-dpu.dtsi`](../hardware/package/kv260-od-dpu.dtsi) (`<142857143>`), [`config/system_config.yaml`](../config/system_config.yaml), and [`analysis/evaluate.py`](../analysis/evaluate.py) to exact `/sys/kernel/debug/clk/pl0_ref/clk_rate` (`142857142 Hz`), and bound [`src/ingestion/VideoStreamSource.cpp`](../src/ingestion/VideoStreamSource.cpp) (`size < 1` in `uncapped`) + drop stale frames in [`src/processing/DualDpuEngine.cpp`](../src/processing/DualDpuEngine.cpp) (`popFreshFrame`) for minimal end-to-end latency.
