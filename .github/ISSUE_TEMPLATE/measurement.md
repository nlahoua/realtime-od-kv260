---
name: Silicon Measurement Reproduction
about: Submit a verified S0-S3 telemetry campaign or 26-layer Roofline run from Kria hardware
title: "[MEASUREMENT] "
labels: measurement
---

## Hardware & Software Configuration
- **Board & SOM Revision:** <!-- AMD Kria KV260 Vision AI Starter Kit -->
- **Kernel & OS:** <!-- uname -srvmo -->
- **Routed PL Clock (`/sys/kernel/debug/clk/pl0_ref/clk_rate`):** <!-- 142857142 Hz -->

## Verification Checklist
- [ ] `sudo ./dpu_selftest` and `sudo ./dpu_layer_profiler` report **`0` mismatches** (`2,368,000` bytes).
- [ ] `python3 analysis/evaluate.py --input <dir> --strict` passes all 4 physical plausibility assertions.
- [ ] `meta.json` records `synthetic: false`, warmup duration, and ambient conditions without private LAN IPs.
