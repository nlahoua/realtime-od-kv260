# KV260 Dual-Core INT8 Object Detection — Evaluation Summary

- **Dataset:** `data/measured/20261213_kv260/telemetry.csv` (`synthetic=False`)
- **Post-Warmup Samples:** `180` (discarded `80` warmup rows, `warmup=5.0 s`)
- **PL Clock Reference:** `142.857 MHz`

## 1. Scenario Ablation Table (Post-Warmup)

| Scenario | Backend | Res | Samples (`n`) | FPS (`mean`) | E2E P50 / P99 (`ms`) | PL Infer (`ms`) | Core0 / Core1 (`GOPS`) | Energy (`mJ/f`) | Eff (`FPS/W`) | Power (`W`) | PS / PL (`C`) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| **`B0`** | `IDLE` | `300` | `19` | `—` | `—` | `—` | `—` | `—` | `—` | `3.38` | `27.0 / 25.6` |
| **`B1`** | `cpu_ssd_fp32` | `300` | `23` | `1.79` | `1107.26 / 1166.08` | `0.00` | `0.00 / 0.00` | `2588.1` | `0.39` | `4.62` | `28.4 / 26.1` |
| **`B2`** | `cpu_neon_int8` | `300` | `23` | `2.17` | `904.89 / 1015.48` | `0.00` | `0.00 / 0.00` | `1988.2` | `0.51` | `4.31` | `28.4 / 26.1` |
| **`B3`** | `fpga_single` | `300` | `23` | `3.90` | `512.27 / 517.97` | `228.78` | `10.83 / 10.72` | `1059.3` | `0.95` | `4.13` | `28.0 / 26.1` |
| **`B4`** | `fpga_dual` | `300` | `23` | `7.88` | `287.51 / 490.36` | `232.26` | `10.63 / 10.63` | `551.6` | `1.81` | `4.35` | `28.1 / 26.3` |
| **`B5`** | `fpga_dual` | `224` | `23` | `13.12` | `186.77 / 295.04` | `140.02` | `9.52 / 9.51` | `327.0` | `3.06` | `4.29` | `28.4 / 26.3` |
| **`B6`** | `fpga_dual` | `160` | `23` | `21.69` | `105.18 / 180.56` | `86.52` | `7.91 / 7.90` | `196.4` | `5.09` | `4.26` | `27.9 / 26.2` |
| **`B7`** | `fpga_dual` | `300` | `23` | `7.82` | `285.24 / 304.94` | `233.36` | `10.59 / 10.57` | `580.6` | `1.73` | `4.54` | `28.3 / 26.3` |

## 2. 47-Layer MobileNetV1-SSD Silicon Roofline & Bit-Exact Audit

| Resolution | Layers | Mismatches | 1x CmdList (ms / FPS) | 2x Dual-Core (ms/f / FPS) | Scaling | CPU 1T / 4T (ms) |
| ---: | ---: | ---: | --- | --- | ---: | --- |
| `160x160` | `47` | `0` | `83.47 ms / 12.0` | `43.90 ms / 22.8` | `1.90x` | `250.8 / 139.0` |
| `224x224` | `47` | `0` | `134.92 ms / 7.4` | `70.29 ms / 14.2` | `1.92x` | `493.1 / 219.6` |
| `300x300` | `47` | `0` | `222.47 ms / 4.5` | `115.35 ms / 8.7` | `1.93x` | `918.0 / 349.3` |

## 3. Detection Accuracy Summary

- **Dataset:** `urban_traffic_real.mp4 (vs FP32 300p reference)`
- **mAP@0.5:** FP32 300p = `1.000` | INT8 300p = `0.816` | INT8 224p = `0.737` | INT8 160p = `0.788`

## 4. Physical Plausibility Assertions

- **`latency_quantile_monotonicity`**: **PASS** — p50 <= p95 <= p99 <= max across 161 active rows (0 violations)
- **`pl_clock_cycle_agreement`**: **PASS** — infer_pl_ms vs cycles/142.9MHz (115 samples, max err 0.0002%, wall_bad=0)
- **`ina260_power_and_sensor_bounds`**: **PASS** — INA260 [1.0..15.0W], U*I mean err 1.40%, Temps (0..125C], CPU [0..100%] (0 violations)
- **`roofline_bit_exact_zero_mismatches`**: **PASS** — 47-layer silicon vs INT8 C/NEON bit-exact audit (141 layer records, mismatches=0)
- **`dual_core_scaling_positive`**: **PASS** — telemetry_300: 1x=3.90 -> 2x=7.85 FPS (2.01x), roofline_160: 1x=11.98 -> 2x=22.78 FPS (1.90x), roofline_224: 1x=7.41 -> 2x=14.23 FPS (1.92x), roofline_300: 1x=4.50 -> 2x=8.67 FPS (1.93x)
- **`timestamp_monotonicity`**: **PASS** — Monotonic t_rel_s check (0 violations across 180 rows)
