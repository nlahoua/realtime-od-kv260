#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for analysis/logger.py and analysis/evaluate.py."""

from __future__ import annotations

import csv
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "analysis"))

import evaluate  # noqa: E402
import logger as od_logger  # noqa: E402


def _assert_markdown_tables_aligned(test_case: unittest.TestCase, md_text: str) -> None:
    """Verify every Markdown pipe-table row has exact matching column count."""
    table_blocks = 0
    expected_cols = None
    for lineno, line in enumerate(md_text.splitlines(), start=1):
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cols = len(s.split("|")) - 2
            if expected_cols is None:
                expected_cols = cols
                table_blocks += 1
            else:
                test_case.assertEqual(
                    cols,
                    expected_cols,
                    f"Markdown table column mismatch at line {lineno}: {line}",
                )
        else:
            expected_cols = None
    test_case.assertGreaterEqual(table_blocks, 1, "Expected at least one Markdown table in summary.md")


class TestEvaluationSuite(unittest.TestCase):
    def test_synthetic_demo_strict_and_charts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            out_dir = tdir / "processed"
            charts_dir = tdir / "charts"

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "evaluate.py"),
                    "--synthetic-demo",
                    "--out-dir", str(out_dir),
                    "--charts-dir", str(charts_dir),
                    "--warmup", "1.0",
                    "--strict",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("PASS", res.stdout)

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["synthetic"])
            for sid in ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7"):
                self.assertIn(sid, summary["scenarios"])
            self.assertEqual(summary["roofline_totals"]["total_bit_exact_mismatches"], 0)
            for chk in summary["plausibility_checks"]:
                self.assertEqual(chk["status"], "PASS", f"Expected PASS for {chk}")

            md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
            _assert_markdown_tables_aligned(self, md_text)
            self.assertIn("B0", md_text)

            for chart_name in (
                "eval_pareto_frontier.png",
                "eval_backend_ablation.png",
                "eval_layer_roofline.png",
                "eval_dual_core_scaling.png",
            ):
                p = charts_dir / chart_name
                self.assertTrue(p.is_file(), f"Missing generated chart: {chart_name}")
                with Image.open(p) as im:
                    self.assertEqual(im.size[0], 1440)
                    self.assertGreaterEqual(im.size[1], 700)

    def test_logger_cli_dry_run_and_evaluate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            csv_path = tdir / "telemetry.csv"
            meta_path = tdir / "meta.json"
            out_dir = tdir / "processed"
            charts_dir = tdir / "charts"

            for idx, (scen, off) in enumerate((("B0", 0.0), ("B1", 4.0), ("B3", 8.0), ("B4", 12.0))):
                cmd = [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "logger.py"),
                    "--url", "http://localhost:8080/api/telemetry",
                    "--scenario", scen,
                    "--run-id", "run01",
                    "--duration", "0.7",
                    "--interval", "0.25",
                    "--t-offset-sec", str(off),
                    "--mock-sysfs",
                    "--out-csv", str(csv_path),
                    "--append",
                ]
                if idx == 3:
                    cmd.extend(["--meta-out", str(meta_path)])
                subprocess.run(cmd, check=True)

            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                rows = list(reader)
                self.assertGreaterEqual(len(rows), 8)
                for req_col in (
                    "timestamp_utc", "scenario", "backend", "resolution", "fps",
                    "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms", "e2e_mean_ms", "e2e_max_ms",
                    "preproc_ms", "infer_pl_ms", "decode_ms", "mot_ms",
                    "core0_gops", "core1_gops", "active_tracks",
                    "cpu0_pct", "cpu1_pct", "cpu2_pct", "cpu3_pct",
                    "ps_temp_c", "pl_temp_c", "som_power_w", "fps_per_watt", "mj_per_frame",
                ):
                    self.assertIn(req_col, reader.fieldnames or [])

            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "evaluate.py"),
                    "--input", str(tdir),
                    "--out-dir", str(out_dir),
                    "--charts-dir", str(charts_dir),
                    "--warmup", "0.2",
                    "--strict",
                ],
                check=True,
            )
            md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
            _assert_markdown_tables_aligned(self, md_text)

    def test_strict_invariants_reject_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            csv_path = tdir / "telemetry.csv"
            roof_path = tdir / "layer_roofline_audit.json"

            base_b3 = od_logger.generate_mock_row(0.0, "B3", "run01")
            base_b4 = od_logger.generate_mock_row(1.0, "B4", "run01")
            # Inject 4 physical invariant violations:
            base_b4["e2e_p50_ms"] = 50.0
            base_b4["e2e_p95_ms"] = 30.0          # p50 > p95 violation
            base_b4["infer_pl_ms"] = 10.0         # cycle-to-ms mismatch vs fpga_cycles
            base_b4["som_power_w"] = 22.5         # > 15.0 W INA260 bound violation
            base_b4["fps"] = 12.0                 # < B3 single-core 17.35 FPS violation

            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=od_logger.CSV_COLUMNS)
                w.writeheader()
                w.writerow(base_b3)
                w.writerow(base_b4)

            _, roof, _ = evaluate.build_synthetic_demo_dataset()
            roof["totals"]["total_bit_exact_mismatches"] = 3  # bit-exactness violation
            roof_path.write_text(json.dumps(roof), encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analysis" / "evaluate.py"),
                    "--input", str(csv_path),
                    "--roofline", str(roof_path),
                    "--out-dir", str(tdir / "proc"),
                    "--charts-dir", str(tdir / "charts"),
                    "--warmup", "0.0",
                    "--strict",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0, "--strict must reject physical invariant violations")
            summary = json.loads((tdir / "proc" / "summary.json").read_text(encoding="utf-8"))
            statuses = {c["name"]: c["status"] for c in summary["plausibility_checks"]}
            self.assertEqual(statuses["latency_quantile_monotonicity"], "FAIL")
            self.assertEqual(statuses["pl_clock_cycle_agreement"], "FAIL")
            self.assertEqual(statuses["ina260_power_and_sensor_bounds"], "FAIL")
            self.assertEqual(statuses["roofline_bit_exact_zero_mismatches"], "FAIL")
            self.assertEqual(statuses["dual_core_scaling_positive"], "FAIL")

    def test_parse_live_api_payload_nested_schema(self) -> None:
        row = {c: "" for c in od_logger.CSV_COLUMNS}
        payload = {
            "backend": "fpga_dual",
            "res": 300,
            "fps": 34.5,
            "p50": 28.4,
            "p95": 31.2,
            "p99": 32.8,
            "e2e_mean_ms": 29.1,
            "e2e_max_ms": 34.0,
            "stages": {"preproc_ms": 2.4, "infer_ms": 57.5, "decode_ms": 1.9, "mot_ms": 1.1},
            "fpga": {"core0_gops": 43.2, "core1_gops": 43.1, "core0_cyc": 11_400_000, "clock_mhz": 200.0},
            "mot": {"active_tracks": 9},
            "cpu": [25.0, 32.0, 18.0, 21.0],
            "som_power_w": 5.3,
            "ps_temp_c": 34.5,
            "pl_temp_c": 33.1,
        }
        od_logger.parse_live_api_payload(payload, row, 200_000_000)
        self.assertEqual(row["backend"], "fpga_dual")
        self.assertEqual(row["resolution"], 300)
        self.assertEqual(row["fps"], 34.5)
        self.assertAlmostEqual(float(row["infer_pl_ms"]), 57.0, places=3)
        self.assertEqual(row["core0_gops"], 43.2)
        self.assertEqual(row["core1_gops"], 43.1)
        self.assertEqual(row["active_tracks"], 9)
        self.assertAlmostEqual(float(row["fps_per_watt"]), 34.5 / 5.3, places=3)
        self.assertAlmostEqual(float(row["mj_per_frame"]), 5300.0 / 34.5, places=2)


if __name__ == "__main__":
    unittest.main()
