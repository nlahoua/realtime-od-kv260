# Telemetry Capture & Evaluation Suite (`analysis/`)

Zero-matplotlib/scipy Python 3 evaluation pipeline (depends only on standard library + `Pillow`) that captures KV260 Dual-Core Object Detection hardware telemetry, audits strict physical invariants, and renders the four publication Small-Multiples charts.

---

## 1. Files

- [`logger.py`](logger.py): Runs on the KV260, polling `--url http://localhost:8080/api/telemetry`, `/proc/stat`, `INA260` `hwmon` (`power1_input`, `in1_input`, `curr1_input`), and Xilinx `AMS` die thermals across scenarios `B0`–`B7` (supports `--mock-sysfs` for deterministic offline dry-runs).
- [`evaluate.py`](evaluate.py): Discards per-run warmup windows, audits 47-layer MobileNetV1-SSD silicon roofline results (`layer_roofline_audit.json`) and detection accuracy, enforces `--strict` physical invariants (`p50 <= p95 <= p99 <= max`, `200 MHz` PL clock cycle agreement, `INA260` `1.0..15.0 W` bounds, `0` bit mismatches, dual-core > single-core scaling), and exports:
  - `summary.md` & `summary.json` (with strict Markdown table column consistency across all scenarios including `B0` idle)
  - `eval_pareto_frontier.png` (Latency vs. FPS vs. Resolution Pareto frontier)
  - `eval_backend_ablation.png` (FPS, E2E p50/p99, mJ/frame, FPS/Watt, SOM power, Dual-Core GOPS)
  - `eval_layer_roofline.png` (K26C Silicon Roofline across 47 layers, `200 MHz` dual-core `204.8 GOPS` ceiling)
  - `eval_dual_core_scaling.png` (1x vs. 2x scaling, stage latency breakdown, and power/thermal trace)

---

## 2. Usage & Offline Replay

```bash
pip install -r analysis/requirements.txt

# 1. Offline synthetic B0..B7 + 47-layer demo replay & strict audit
python3 analysis/evaluate.py --synthetic-demo --out-dir data/processed --charts-dir docs/assets --strict

# 2. Logger dry-run with mock sysfs
python3 analysis/logger.py --scenario B4 --duration 2.0 --interval 0.5 --mock-sysfs --out-csv /tmp/telemetry.csv

# 3. Run Python evaluation unit tests
python3 -m unittest discover -s tests/python -v
```
