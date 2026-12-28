# Contributing

Contributions, bug reports, and hardware benchmark reproductions on AMD Zynq UltraScale+ MPSoC boards are welcome.

---

## Pre-Submission Checklist

Before opening a Pull Request, run the local verification targets on Ubuntu 24.04 (or compatible Linux x86_64/aarch64):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-Werror"
cmake --build build -j"$(nproc)"
./build/realtime_od_kv260 --config config/system_config.yaml --mode cli --backend cpu_neon_int8 --res 160 --duration 2
make test
make demo-replay
make report
make hygiene
```

### Engineering Standards

1. **Zero-Hardcoding Policy:** Never hardcode file paths, thresholds, clock frequencies, core affinities, or UIO device names in C++ headers/sources; add parameters to [`config/system_config.yaml`](config/system_config.yaml) and `ConfigManager`.
2. **Lock-Free Critical Path:** Do not introduce blocking synchronization (`std::mutex`, unbounded heap allocation, or disk I/O inside loops) on the real-time Ingestion, DPU+MOT, or Mali-400 Rendering threads.
3. **Zero Fake Detections & Measurement Provenance:** Every FPGA detection must originate from real decoded CMA head tensors (`loc` + `conf`). Keep measured KV260 logs (`data/measured/`, `synthetic=false`) strictly separated from synthetic CI fixtures. Never commit private RFC1918 LAN IPs, workstation paths, secrets, or proprietary `libMali` binaries (`bash tools/check_brand_and_secrets.sh`).
4. **Licensing:** Userspace C++20, Vitis HLS C++, Vivado scripts, Python tools, and documentation are licensed under **PolyForm Noncommercial 1.0.0** (`LICENSE`; see `NOTICE`); modifications to [`hardware/driver/dpu_cma.c`](hardware/driver/dpu_cma.c) fall under **`GPL-2.0-only`**.
