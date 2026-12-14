# Silicon Evaluation, 47-Layer Roofline & PTQ Audit

Full experimental evaluation on real **AMD Kria KV260** (`xck26-sfvc784-2LV-c`) silicon running Ubuntu `24.04` LTS (`kernel 6.8.0-1036-xilinx`, PL clock **`142.857 MHz`** verified via `/sys/kernel/debug/clk/pl0_ref/clk_rate = 142857142 Hz` and Vivado post-route timing **`WNS = +0.318 ns`**, **`TNS = 0.000 ns`**).

All telemetry datasets are marked `synthetic=False` in [`data/processed/summary.md`](../data/processed/summary.md), filtered by a **`5.0 s`** per-scenario warmup window (`180` steady-state rows kept, `80` warmup rows discarded), and validated by [`analysis/evaluate.py --strict`](../analysis/evaluate.py).

---

## 1. End-to-End Hardware & Backend Ablation (`B0..B7` + Companion Runs)

Measured with synchronized `INA260` SOM power/voltage/current (`sysfs`), Xilinx `AMS` LPD/FPD/PL die temperatures, `/proc/stat` per-core CPU utilization, hardware `CYCLE_COUNT` (`0xA8`), and pipeline E2E timestamps on [`assets/streams/urban_traffic_real.mp4`](../assets/streams/urban_traffic_real.mp4):

| Scenario | Backend | Res | Samples (`n`) | Mean FPS | E2E P50 / P99 (`ms`) | PL Infer (`ms`) | Core0 / Core1 (`GOPS`) | Energy (`mJ/f`) | Eff (`FPS/W`) | Power (`W`) | PS / PL (`C`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| **`B0`** | `IDLE` | `300` | `19` | `—` | `—` | `—` | `—` | `—` | `—` | `3.38` | `27.0 / 25.6` |
| **`B1`** | `cpu_ssd_fp32` | `300` | `23` | `1.79` | `1107.26 / 1166.08` | `—` | `—` | `2588.1` | `0.39` | `4.62` | `28.4 / 26.1` |
| **`B2`** | `cpu_neon_int8` | `300` | `23` | `2.17` | `904.89 / 1015.48` | `—` | `—` | `1988.2` | `0.51` | `4.31` | `28.4 / 26.1` |
| **`B3`** | `fpga_single` | `300` | `23` | `3.90` | `512.27 / 517.97` | `228.78` | `10.83 / —` | `1059.3` | `0.95` | `4.13` | `28.0 / 26.1` |
| **`B4`** | `fpga_dual` | `300` | `23` | `7.88` | `287.51 / 490.36` | `232.26` | `10.63 / 10.63` | `551.6` | `1.81` | `4.35` | `28.1 / 26.3` |
| **`B5`** | `fpga_dual` | `224` | `23` | `13.12` | `186.77 / 295.04` | `140.02` | `9.52 / 9.51` | `327.0` | `3.06` | `4.29` | `28.4 / 26.3` |
| **`B6`** | `fpga_dual` | `160` | `23` | `21.69` | `105.18 / 180.56` | `86.52` | `7.91 / 7.90` | `196.4` | `5.09` | `4.26` | `27.9 / 26.2` |
| **`B7`** | `fpga_dual` (`drm` Full System) | `300` | `23` | `7.82` | `285.24 / 304.94` | `233.36` | `10.59 / 10.57` | `580.6` | `1.73` | `4.54` | `28.3 / 26.3` |
| *Companion* | `cpu_yolox_fp32` | `416` | *12s run* | `1.53` | `1960.70 / 1982.19` | `—` | `—` | `2425.3` | `0.41` | `3.70` | `28.3 / 26.2` |
| *Hyper-FPS* | `fpga_dual_tracked` (`drm` HDMI) | `160` | *12s run* | **`44.74`** | **`93.81 / 174.04`** | `42.95` (avg) | `8.0 / 8.0` (PL keyframe) | **`93.4`** | **`10.70`** | `4.18` | `28.0 / 25.9` |

### Key Silicon Gains (`300x300` & `160x160`)

- **Dual-Core vs. Single-Core Scaling:** `3.90 FPS` (`fpga_single`) -> **`7.88 FPS`** (`fpga_dual`), achieving **`2.02x`** end-to-end throughput scaling (`2.01x` steady-state, `1.93x` bare Command-List).
- **FPGA vs. ARM Cortex-A53 (`300x300`):** `fpga_dual` (`7.88 FPS`, `551.6 mJ/frame`) delivers **`4.40x`** higher throughput and **`4.69x`** lower energy per frame than OpenCV `cpu_ssd_fp32` (`1.79 FPS`, `2,588.1 mJ/frame`), and **`3.63x`** higher FPS / **`3.60x`** lower energy than 4-thread `cpu_neon_int8` (`2.17 FPS`, `1,988.2 mJ/frame`).
- **Peak Energy & Latency Envelope (`160x160`):** Pure neural `fpga_dual` (`B6`) achieves **`21.69 FPS`** (`196.4 mJ/frame`, `5.09 FPS/W` — a **`13.18x` energy reduction** vs `B1`), while ByteTrack Kalman-assisted **`fpga_dual_tracked`** reaches **`44.74 FPS`** (`93.81 ms` E2E P50, `30.62 GOPS`, **`10.70–11.81 FPS/W`**).

![Latency vs FPS vs Power Pareto Frontier](assets/eval_pareto_frontier.png)

![Backend & Resolution Ablation Across B0..B7](assets/eval_backend_ablation.png)

---

## 2. 47-Layer Silicon Roofline & Bit-Exact Verification ([`od_layer_profiler`](../hardware/selftest/od_layer_profiler.c))

Every layer `0..46` of MobileNetV1-SSD and the full autonomous 47-layer PL Command-List (`CMD_COUNT=47`) on both Core 0 (`0xA0000000`) and Core 1 (`0xA0010000`) were verified bit-for-bit against the C11/NEON INT8 reference across all three compiled `.bin` packs (`141` total layer records, **`0` mismatches**):

| Resolution | MACs / Frame | Ops / Frame | Verified Bytes | Bit Mismatches | `1x` CmdList (`ms` / `FPS` / `GOPS`) | `2x` Dual-Core (`ms/f` / `FPS` / `GOPS`) | Scaling | CPU `1T / 4T` (`ms`) |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| **`160x160`** | `342,223,360` | `684.45M` | `2,601,344` | **`0`** | `83.47 ms / 11.98 FPS / 8.20 GOPS` | `43.90 ms / 22.78 FPS / 15.59 GOPS` | `1.90x` | `250.8 / 139.0 ms` |
| **`224x224`** | `666,737,152` | `1,333.47M` | `5,094,496` | **`0`** | `134.92 ms / 7.41 FPS / 9.88 GOPS` | `70.29 ms / 14.23 FPS / 18.97 GOPS` | `1.92x` | `493.1 / 219.6 ms` |
| **`300x300`** | `1,234,829,888` | `2,469.66M` | `9,275,376` | **`0`** | `222.47 ms / 4.50 FPS / 11.10 GOPS` | `115.35 ms / 8.67 FPS / 21.41 GOPS` | `1.93x` | `918.0 / 349.3 ms` |

![47-Layer Silicon Roofline Audit](assets/eval_layer_roofline.png)

![Dual-Core Scaling, Stage Breakdown, Power & Die Thermal Trace](assets/eval_dual_core_scaling.png)

---

## 3. INT8 Post-Training Quantization Accuracy (`urban_traffic_real.mp4`)

Evaluated across `15` uniformly sampled frames (`[0..1205]`) of [`urban_traffic_real.mp4`](../assets/streams/urban_traffic_real.mp4) against the full-precision FP32 `300x300` MobileNetV1-SSD Caffe reference (`gt_conf >= 0.35`, `op_conf >= 0.25`, `nms_iou = 0.45`):

| Resolution | Quantization Method | `mAP@0.5` | Loc Cosine Sim | Conf Logit Cosine Sim | Mean IoU | Recall / Precision | Class AP (`car` / `person` / `bus`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`300x300`** | Naive Min-Max PTQ (Baseline) | `0.488` | `—` | `—` | `—` | `—` | Unconstrained ReLU/negative logit collapse |
| **`300x300`** | **Activation-Guided CLE + Softmax-Invariant Logit Centering** | **`0.816`** | **`0.9628`** | **`0.9932`** | **`0.8287`** | `0.8846 / 0.6866` | `0.9551 / 0.7494 / 0.7436` |
| **`224x224`** | Activation-Guided CLE + Softmax-Invariant Logit Centering | `0.737` | `0.9784` | `0.9946` | `0.7687` | `0.7407 / 0.5556` | `0.8246 / 0.6360 / 0.7500` |
| **`160x160`** | Activation-Guided CLE + Softmax-Invariant Logit Centering | `0.788` | `0.9850` | `0.9952` | `0.7354` | `0.8036 / 0.4500` | `0.7922 / 0.5705 / 1.0000` |

---

## 4. Strict Physical Plausibility Assertions (`evaluate.py --strict`)

All `6` automated hardware/software consistency checks passed with zero violations:

1. **`latency_quantile_monotonicity`**: **PASS** — `p50 <= p95 <= p99 <= max` across `161` active rows (`0` violations).
2. **`pl_clock_cycle_agreement`**: **PASS** — `infer_pl_ms` vs `fpga_cycles / 142.857142 MHz` across `115` FPGA samples (`max err 0.0002%`, `wall_bad=0`).
3. **`ina260_power_and_sensor_bounds`**: **PASS** — `INA260 [1.0..15.0W]`, `U*I` mean error `1.40%`, die temperatures `(0..125C]`, per-core CPU `[0..100%]` (`0` violations).
4. **`roofline_bit_exact_zero_mismatches`**: **PASS** — `141` verified layer records (`3 x 47` layers), `mismatches=0`.
5. **`dual_core_scaling_positive`**: **PASS** — Live `telemetry_300: 3.90 -> 7.85 FPS (2.01x)` and bare CmdList `1.90x / 1.92x / 1.93x` across `160 / 224 / 300`.
6. **`timestamp_monotonicity`**: **PASS** — Strictly non-decreasing `t_rel_s` (`0` violations across `180` steady-state rows).
