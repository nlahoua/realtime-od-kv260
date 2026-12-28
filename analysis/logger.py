#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Synchronized KV260 hardware sysfs & Dual-Core Object Detection telemetry logger.

Polls Linux /proc/stat, INA260 SOM power/voltage/current, Xilinx AMS LPD/FPD/PL
die temperatures, and the local C++20 runtime JSON telemetry endpoint
(/api/telemetry), writing timestamped CSV rows and provenance metadata (meta.json).

Supports --mock-sysfs for deterministic offline CI verification (always marked
synthetic=true so synthetic runs can never be confused with measured silicon data).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import platform
import re
import signal
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_PL_CLK_HZ = 200_000_000  # KV260 Dual-Core OD DPU PL0 clock (200 MHz)

# Exact 47-layer MobileNetV1-SSD GOPs (2 * MACs / 1e9) per frame
GOPS_PER_FRAME_BY_RES = {
    160: 0.684446720,
    224: 1.333474304,
    300: 2.469659776,
}

CSV_COLUMNS = [
    "timestamp_utc",
    "t_rel_s",
    "scenario",
    "run_id",
    "synthetic",
    "backend",
    "resolution",
    "fps",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "e2e_mean_ms",
    "e2e_max_ms",
    "preproc_ms",
    "infer_pl_ms",
    "infer_wall_ms",
    "fpga_cycles",
    "decode_ms",
    "mot_ms",
    "core0_gops",
    "core1_gops",
    "active_tracks",
    "cpu0_pct",
    "cpu1_pct",
    "cpu2_pct",
    "cpu3_pct",
    "cpu_pct",
    "ps_temp_c",
    "pl_temp_c",
    "som_power_w",
    "voltage_mv",
    "current_ma",
    "fps_per_watt",
    "mj_per_frame",
]

MOCK_SCENARIO_PROFILES: Dict[str, Dict[str, Any]] = {
    "B0": {"backend": "IDLE", "res": 300, "fps": 0.0, "cycles": 0, "wall_oh": 0.0,
           "pre": 0.0, "dec": 0.0, "mot": 0.0, "p50": 0.0, "cores": 0, "tracks": 0,
           "pwr": 3.20, "cpu": (1.2, 0.9, 0.7, 0.8)},
    "B1": {"backend": "CPU-FP32", "res": 300, "fps": 1.85, "cycles": 0, "wall_oh": 532.0,
           "pre": 4.2, "dec": 3.1, "mot": 1.4, "p50": 540.7, "cores": 0, "tracks": 6,
           "pwr": 4.18, "cpu": (28.0, 98.5, 14.0, 12.0)},
    "B2": {"backend": "CPU-INT8-4T", "res": 300, "fps": 5.82, "cycles": 0, "wall_oh": 164.0,
           "pre": 3.8, "dec": 2.6, "mot": 1.3, "p50": 171.7, "cores": 0, "tracks": 7,
           "pwr": 4.78, "cpu": (92.0, 94.0, 91.5, 93.0)},
    "B3": {"backend": "FPGA-1X", "res": 300, "cycles": 11_420_000, "wall_oh": 0.35,
           "fps": 17.35, "pre": 2.9, "dec": 2.1, "mot": 1.1, "p50": 57.6, "cores": 1, "tracks": 8,
           "pwr": 4.64, "cpu": (24.0, 31.0, 12.0, 14.0)},
    "B4": {"backend": "FPGA-2X", "res": 300, "cycles": 11_560_000, "wall_oh": 0.42,
           "fps": 33.85, "pre": 2.7, "dec": 2.0, "mot": 1.1, "p50": 31.2, "cores": 2, "tracks": 8,
           "pwr": 5.36, "cpu": (26.0, 34.0, 18.0, 19.0)},
    "B5": {"backend": "FPGA-2X", "res": 224, "cycles": 6_480_000, "wall_oh": 0.34,
           "fps": 59.80, "pre": 1.9, "dec": 1.6, "mot": 0.9, "p50": 18.4, "cores": 2, "tracks": 8,
           "pwr": 5.14, "cpu": (23.0, 30.0, 16.0, 17.0)},
    "B6": {"backend": "FPGA-2X", "res": 160, "cycles": 3_780_000, "wall_oh": 0.28,
           "fps": 96.40, "pre": 1.3, "dec": 1.2, "mot": 0.7, "p50": 11.8, "cores": 2, "tracks": 8,
           "pwr": 4.92, "cpu": (21.0, 27.0, 14.0, 15.0)},
    "B7": {"backend": "FPGA-2X-STRESS", "res": 300, "cycles": 11_720_000, "wall_oh": 0.48,
           "fps": 32.15, "pre": 3.0, "dec": 2.3, "mot": 1.6, "p50": 33.0, "cores": 2, "tracks": 14,
           "pwr": 5.64, "cpu": (34.0, 42.0, 28.0, 31.0)},
}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def read_float(path: Path, scale: float = 1.0) -> Optional[float]:
    raw = read_text(path)
    if not raw:
        return None
    try:
        return float(raw.split()[0]) * scale
    except ValueError:
        return None


def read_proc_stat() -> Dict[str, Tuple[int, int]]:
    out: Dict[str, Tuple[int, int]] = {}
    text = read_text(Path("/proc/stat"))
    if not text:
        return out
    for line in text.splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        label = parts[0]
        if label != "cpu" and not re.fullmatch(r"cpu\d+", label):
            continue
        nums = [int(x) for x in parts[1:] if x.isdigit()]
        if len(nums) < 4:
            continue
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        out[label] = (idle, sum(nums))
    return out


def compute_cpu_pcts(
    prev: Dict[str, Tuple[int, int]], curr: Dict[str, Tuple[int, int]]
) -> Dict[str, Optional[float]]:
    res: Dict[str, Optional[float]] = {}
    for key in ("cpu", "cpu0", "cpu1", "cpu2", "cpu3"):
        if key not in prev or key not in curr:
            res[key] = None
            continue
        p_idle, p_tot = prev[key]
        c_idle, c_tot = curr[key]
        d_tot = c_tot - p_tot
        d_idle = c_idle - p_idle
        if d_tot <= 0:
            res[key] = None
            continue
        pct = max(0.0, min(100.0, 100.0 * float(d_tot - d_idle) / float(d_tot)))
        res[key] = round(pct, 2)
    return res


def discover_hwmon_dirs() -> Dict[str, str]:
    paths = {"ina260_dir": "", "ams_dir": "", "thermal_fallback": ""}
    hw_root = Path("/sys/class/hwmon")
    if hw_root.is_dir():
        for hw_dir in sorted(hw_root.glob("hwmon*")):
            name = (read_text(hw_dir / "name") or "").lower()
            if not paths["ina260_dir"] and name.startswith("ina260"):
                paths["ina260_dir"] = str(hw_dir)
            if not paths["ams_dir"] and (name.startswith("ams") or "xilinx_ams" in name):
                paths["ams_dir"] = str(hw_dir)
    tz0 = Path("/sys/class/thermal/thermal_zone0/temp")
    if tz0.exists():
        paths["thermal_fallback"] = str(tz0)
    return paths


def read_ina260(ina_dir_str: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"som_power_w": None, "voltage_mv": None, "current_ma": None}
    if not ina_dir_str:
        return out
    d = Path(ina_dir_str)
    pwr_uw = read_float(d / "power1_input")
    if pwr_uw is not None and 0.0 < pwr_uw < 100_000_000.0:
        out["som_power_w"] = round(pwr_uw / 1_000_000.0, 4)
    volt_mv = read_float(d / "in1_input")
    if volt_mv is None:
        volt_mv = read_float(d / "in0_input")
    if volt_mv is not None and 0.0 < volt_mv < 50_000.0:
        out["voltage_mv"] = round(volt_mv, 2)
    curr_ma = read_float(d / "curr1_input")
    if curr_ma is not None and 0.0 <= curr_ma < 50_000.0:
        out["current_ma"] = round(curr_ma, 2)
    return out


def read_ams(ams_dir_str: str, thermal_fallback: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"ps_temp_c": None, "pl_temp_c": None}
    if ams_dir_str:
        d = Path(ams_dir_str)
        v_fpd = read_float(d / "temp2_input")
        v_lpd = read_float(d / "temp1_input")
        v_pl = read_float(d / "temp3_input")
        if v_fpd is not None and 0.0 < v_fpd < 150_000.0:
            out["ps_temp_c"] = round(v_fpd * 0.001, 2)
        elif v_lpd is not None and 0.0 < v_lpd < 150_000.0:
            out["ps_temp_c"] = round(v_lpd * 0.001, 2)
        if v_pl is not None and 0.0 < v_pl < 150_000.0:
            out["pl_temp_c"] = round(v_pl * 0.001, 2)
    if out["ps_temp_c"] is None and thermal_fallback:
        v = read_float(Path(thermal_fallback))
        if v is not None and 0.0 < v < 150_000.0:
            out["ps_temp_c"] = round(v * 0.001, 2)
    return out


def poll_demo_api(api_url: str, timeout_s: float = 0.4) -> Optional[Dict[str, Any]]:
    if not api_url:
        return None
    try:
        with urllib.request.urlopen(api_url, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def generate_mock_row(
    t_rel: float, scenario: str, run_id: str, pl_clk_hz: int = DEFAULT_PL_CLK_HZ
) -> Dict[str, Any]:
    """Generate a physically consistent synthetic telemetry row (synthetic=true)."""
    prof = MOCK_SCENARIO_PROFILES.get(scenario.upper(), MOCK_SCENARIO_PROFILES["B4"])
    osc = math.sin(t_rel * 0.85)
    aosc = abs(osc)
    is_idle = prof["backend"] == "IDLE"

    som_power_w = round(prof["pwr"] + 0.08 * osc, 4)
    voltage_mv = round(5040.0 + 5.0 * math.cos(t_rel * 0.4), 2)
    current_ma = round((som_power_w * 1_000_000.0) / voltage_mv, 2)

    res = int(prof["res"])
    cycles = int(prof["cycles"])
    if cycles > 0:
        cycles = int(round(cycles * (1.0 + 0.008 * osc)))
        infer_pl_ms = round((cycles / float(pl_clk_hz)) * 1000.0, 4)
        infer_wall_ms = round(infer_pl_ms + prof["wall_oh"] + 0.05 * aosc, 4)
    elif not is_idle:
        infer_pl_ms = 0.0
        infer_wall_ms = round(prof["wall_oh"] + 2.5 * aosc, 4)
    else:
        infer_pl_ms = ""
        infer_wall_ms = ""

    if is_idle:
        fps = ""
        p50 = p95 = p99 = mean_ms = max_ms = ""
        pre = dec = mot = ""
        c0_gops = c1_gops = ""
        fps_w = mj_f = ""
    else:
        fps_val = round(prof["fps"] * (1.0 + 0.01 * osc), 3)
        fps = fps_val
        p50_val = round(prof["p50"] * (1.0 + 0.012 * aosc), 3)
        mean_val = round(p50_val * 1.03, 3)
        p95_val = round(p50_val * 1.14 + 0.3, 3)
        p99_val = round(p95_val * 1.08 + 0.2, 3)
        max_val = round(p99_val * 1.06 + 0.2, 3)
        p50, mean_ms, p95, p99, max_ms = p50_val, mean_val, p95_val, p99_val, max_val
        pre = round(prof["pre"] + 0.05 * aosc, 3)
        dec = round(prof["dec"] + 0.04 * aosc, 3)
        mot = round(prof["mot"] + 0.03 * aosc, 3)

        gops_frame = GOPS_PER_FRAME_BY_RES.get(res, GOPS_PER_FRAME_BY_RES[300])
        if prof["cores"] == 1:
            c0_gops = round((gops_frame * 1000.0) / float(infer_wall_ms), 3)
            c1_gops = 0.0
        elif prof["cores"] == 2:
            per_core_gops = round((gops_frame * 1000.0) / float(infer_wall_ms), 3)
            c0_gops = per_core_gops
            c1_gops = per_core_gops
        else:
            c0_gops = 0.0
            c1_gops = 0.0

        fps_w = round(fps_val / som_power_w, 4)
        mj_f = round((som_power_w * 1000.0) / fps_val, 3)

    c0, c1, c2, c3 = prof["cpu"]
    cpu_mean = round((c0 + c1 + c2 + c3) / 4.0, 2)

    return {
        "timestamp_utc": utc_now_iso(),
        "t_rel_s": round(t_rel, 3),
        "scenario": scenario,
        "run_id": run_id,
        "synthetic": "true",
        "backend": prof["backend"],
        "resolution": res,
        "fps": fps,
        "e2e_p50_ms": p50,
        "e2e_p95_ms": p95,
        "e2e_p99_ms": p99,
        "e2e_mean_ms": mean_ms,
        "e2e_max_ms": max_ms,
        "preproc_ms": pre,
        "infer_pl_ms": infer_pl_ms,
        "infer_wall_ms": infer_wall_ms,
        "fpga_cycles": cycles if cycles > 0 else "",
        "decode_ms": dec,
        "mot_ms": mot,
        "core0_gops": c0_gops,
        "core1_gops": c1_gops,
        "active_tracks": prof["tracks"],
        "cpu0_pct": c0,
        "cpu1_pct": c1,
        "cpu2_pct": c2,
        "cpu3_pct": c3,
        "cpu_pct": cpu_mean,
        "ps_temp_c": round(29.5 + 0.03 * t_rel, 2),
        "pl_temp_c": round(28.2 + 0.025 * t_rel, 2),
        "som_power_w": som_power_w,
        "voltage_mv": voltage_mv,
        "current_ma": current_ma,
        "fps_per_watt": fps_w,
        "mj_per_frame": mj_f,
    }


def collect_meta(
    args: argparse.Namespace,
    sysfs_paths: Dict[str, str],
    sample_count: int,
) -> Dict[str, Any]:
    os_name = platform.platform()
    os_rel = read_text(Path("/etc/os-release"))
    if os_rel:
        m = re.search(r'^PRETTY_NAME="([^"]+)"', os_rel, re.MULTILINE)
        if m:
            os_name = m.group(1)
    model = (read_text(Path("/sys/firmware/devicetree/base/model")) or "unknown").replace("\x00", "").strip()
    bit_hash = "unknown"
    bp = Path("/lib/firmware/xilinx/kv260-od-dpu/kv260-od-dpu.bit.bin")
    if bp.is_file():
        h = hashlib.sha256()
        with bp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        bit_hash = f"sha256:{h.hexdigest()}"
    return {
        "schema_version": "2.0",
        "scenario": args.scenario,
        "run_id": args.run_id,
        "synthetic": bool(args.mock_sysfs),
        "created_utc": utc_now_iso(),
        "os": os_name,
        "kernel": platform.release(),
        "hardware_model": model,
        "bitstream_hash": bit_hash,
        "pl_clk_hz": args.pl_clk_hz,
        "interval_sec": args.interval,
        "samples_written": sample_count,
        "sysfs_paths": sysfs_paths,
        "notes": args.notes,
    }


def parse_live_api_payload(
    api: Dict[str, Any], row: Dict[str, Any], pl_clk_hz: int
) -> None:
    """Populate a telemetry CSV row from C++20 /api/telemetry JSON payload."""
    row["backend"] = str(api.get("backend", api.get("dpu_mode", "")))
    res_raw = api.get("resolution", api.get("res", api.get("input_size", "")))
    if res_raw != "":
        row["resolution"] = int(res_raw)

    fps_v = float(api.get("fps", 0.0) or 0.0)
    row["fps"] = round(fps_v, 3) if fps_v > 0 else ""

    p50 = float(api.get("e2e_p50_ms", api.get("p50", 0.0)) or 0.0)
    p95 = float(api.get("e2e_p95_ms", api.get("p95", p50)) or 0.0)
    p99 = float(api.get("e2e_p99_ms", api.get("p99", p95)) or 0.0)
    mean_ms = float(api.get("e2e_mean_ms", p50) or 0.0)
    max_ms = float(api.get("e2e_max_ms", api.get("max_ms", p99)) or 0.0)
    if p50 > 0:
        row["e2e_p50_ms"] = round(p50, 3)
        row["e2e_p95_ms"] = round(max(p50, p95), 3)
        row["e2e_p99_ms"] = round(max(p50, p95, p99), 3)
        row["e2e_mean_ms"] = round(mean_ms, 3)
        row["e2e_max_ms"] = round(max(p50, p95, p99, max_ms), 3)

    stages = api.get("stages") or {}
    row["preproc_ms"] = round(float(api.get("preproc_ms", stages.get("preproc_ms", 0.0)) or 0.0), 3)
    row["decode_ms"] = round(float(api.get("decode_ms", stages.get("decode_ms", 0.0)) or 0.0), 3)
    row["mot_ms"] = round(float(api.get("mot_ms", stages.get("mot_ms", 0.0)) or 0.0), 3)

    be_low = row["backend"].lower()
    is_cpu_or_idle = be_low.startswith("cpu") or be_low == "idle"
    fpga = api.get("fpga") or {}
    c0_cyc = 0 if is_cpu_or_idle else int(api.get("fpga_cycles", fpga.get("core0_cyc", 0)) or 0)
    clk_mhz = float(fpga.get("clock_mhz", 0.0) or 0.0)
    eff_clk_hz = (clk_mhz * 1e6) if clk_mhz > 1.0 else float(pl_clk_hz)
    if c0_cyc > 0:
        row["fpga_cycles"] = c0_cyc
        row["infer_pl_ms"] = round((c0_cyc / eff_clk_hz) * 1000.0, 4)
    elif is_cpu_or_idle:
        row["infer_pl_ms"] = 0.0
    elif api.get("infer_pl_ms") is not None:
        row["infer_pl_ms"] = round(float(api["infer_pl_ms"]), 4)

    wall_v = float(api.get("infer_wall_ms", stages.get("infer_ms", fpga.get("core0_ms", 0.0))) or 0.0)
    if wall_v > 0:
        row["infer_wall_ms"] = round(wall_v, 4)

    row["core0_gops"] = 0.0 if is_cpu_or_idle else round(float(api.get("core0_gops", fpga.get("core0_gops", 0.0)) or 0.0), 3)
    row["core1_gops"] = 0.0 if is_cpu_or_idle else round(float(api.get("core1_gops", fpga.get("core1_gops", 0.0)) or 0.0), 3)

    mot = api.get("mot") or {}
    row["active_tracks"] = int(api.get("active_tracks", mot.get("active_tracks", 0)) or 0)

    # Prefer sysfs INA260/AMS if available, else fall back to API-reported sensors
    if row.get("som_power_w") in ("", None) and api.get("som_power_w") is not None:
        row["som_power_w"] = round(float(api["som_power_w"]), 4)
    if row.get("ps_temp_c") in ("", None) and api.get("ps_temp_c") is not None:
        row["ps_temp_c"] = round(float(api["ps_temp_c"]), 2)
    if row.get("pl_temp_c") in ("", None) and api.get("pl_temp_c") is not None:
        row["pl_temp_c"] = round(float(api["pl_temp_c"]), 2)
    if row.get("cpu0_pct") in ("", None) and isinstance(api.get("cpu"), list) and len(api["cpu"]) >= 4:
        for i in range(4):
            row[f"cpu{i}_pct"] = round(float(api["cpu"][i]), 2)
        row["cpu_pct"] = round(sum(float(api["cpu"][i]) for i in range(4)) / 4.0, 2)

    pwr_w = row.get("som_power_w")
    if isinstance(pwr_w, (int, float)) and pwr_w > 0.0 and fps_v > 0.0:
        row["fps_per_watt"] = round(fps_v / float(pwr_w), 4)
        row["mj_per_frame"] = round((float(pwr_w) * 1000.0) / fps_v, 3)
    elif api.get("fps_per_w") and api.get("mj_per_frame"):
        row["fps_per_watt"] = round(float(api["fps_per_w"]), 4)
        row["mj_per_frame"] = round(float(api["mj_per_frame"]), 3)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="KV260 Object Detection synchronized sysfs & pipeline telemetry logger.")
    p.add_argument("--url", "--api-url", dest="url", default="http://localhost:8080/api/telemetry",
                   help="Local C++20 JSON telemetry URL (default: http://localhost:8080/api/telemetry)")
    p.add_argument("--scenario", required=True, help="Scenario ID (e.g. B0..B7)")
    p.add_argument("--run-id", default="run01", help="Repeat identifier (default: run01)")
    p.add_argument("--duration", "--duration-sec", dest="duration", type=float, default=20.0,
                   help="Capture duration in seconds (default: 20.0)")
    p.add_argument("--interval", type=float, default=0.5, help="Polling interval in seconds (default: 0.5)")
    p.add_argument("--out-csv", required=True, help="Output CSV path (created or appended with --append)")
    p.add_argument("--append", action="store_true", help="Append rows to existing CSV")
    p.add_argument("--meta-out", default="", help="Optional provenance meta.json output path")
    p.add_argument("--no-api", action="store_true", help="Skip polling HTTP telemetry (e.g. B0 idle)")
    p.add_argument("--t-offset-sec", type=float, default=0.0, help="Offset added to t_rel_s")
    p.add_argument("--pl-clk-hz", type=int, default=DEFAULT_PL_CLK_HZ, help="Routed PL0 clock Hz (default: 200000000)")
    p.add_argument("--mock-sysfs", action="store_true", help="Generate deterministic offline CI data (synthetic=true)")
    p.add_argument("--notes", default="", help="Optional notes stored in meta.json")
    args = p.parse_args(argv)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not (args.append and out_csv.is_file() and out_csv.stat().st_size > 0)

    stop_flag = False

    def _on_sig(_s: int, _f: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    sysfs_paths = discover_hwmon_dirs()
    period_s = max(0.05, float(args.interval))
    prev_stat = {} if args.mock_sysfs else read_proc_stat()
    if not args.mock_sysfs and prev_stat:
        time.sleep(min(0.15, period_s))

    t0 = time.monotonic()
    samples = 0
    mode = "a" if args.append else "w"
    with out_csv.open(mode, encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()

        while not stop_flag:
            tick = time.monotonic()
            t_local = tick - t0
            t_rel = args.t_offset_sec + t_local

            if args.mock_sysfs:
                row = generate_mock_row(t_rel, args.scenario, args.run_id, pl_clk_hz=args.pl_clk_hz)
            else:
                row = {c: "" for c in CSV_COLUMNS}
                row["timestamp_utc"] = utc_now_iso()
                row["t_rel_s"] = round(t_rel, 3)
                row["scenario"] = args.scenario
                row["run_id"] = args.run_id
                row["synthetic"] = "false"

                curr_stat = read_proc_stat()
                cpus = compute_cpu_pcts(prev_stat, curr_stat)
                prev_stat = curr_stat
                if cpus.get("cpu") is not None:
                    row["cpu_pct"] = cpus["cpu"]
                for idx in range(4):
                    if cpus.get(f"cpu{idx}") is not None:
                        row[f"cpu{idx}_pct"] = cpus[f"cpu{idx}"]

                for k, v in read_ina260(sysfs_paths["ina260_dir"]).items():
                    if v is not None:
                        row[k] = v
                for k, v in read_ams(sysfs_paths["ams_dir"], sysfs_paths["thermal_fallback"]).items():
                    if v is not None:
                        row[k] = v

                api = None if args.no_api else poll_demo_api(args.url)
                if api:
                    parse_live_api_payload(api, row, args.pl_clk_hz)
                else:
                    row["backend"] = "IDLE"
                    row["active_tracks"] = 0

            writer.writerow(row)
            fh.flush()
            samples += 1

            if args.duration > 0.0 and (time.monotonic() - t0) >= args.duration:
                break
            sleep_s = period_s - (time.monotonic() - tick)
            if sleep_s > 0:
                time.sleep(sleep_s)

    if args.meta_out:
        mp = Path(args.meta_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(collect_meta(args, sysfs_paths, samples), indent=2) + "\n", encoding="utf-8")
    print(f"[logger] {args.scenario}/{args.run_id}: wrote {samples} rows -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
