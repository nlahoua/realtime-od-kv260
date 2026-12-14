## Summary
<!-- Describe what this PR changes and link the related issue (e.g. Closes #4). -->

## Change Scope
- [ ] `include/` / `src/` (C++20 real-time engine, lock-free queues, vision/FFT/robotics, DRM/KMS/Web UI)
- [ ] `hardware/` (Vitis HLS `kv260_dpu`, Vivado Tcl, `dpu_cma.ko`, DTBO, C11 selftest & Roofline profiler)
- [ ] `analysis/` / `data/` (KV260 campaign logger, strict plausibility evaluator, Small-Multiples charts)
- [ ] `tests/` / `.github/` / `tools/`
- [ ] `docs/` (`README.md`, `evaluation.md`, `design-decisions.md`, `hardware.md`, `lessons-learned.md`)

## Verification Environment
- **Ubuntu 24.04 Host Build (`-Werror` + CLI smoke run):** [ ] Passed  [ ] N/A
- **AMD Kria KV260 Silicon (`6.8.0-1036-xilinx`):** [ ] Verified on hardware  [ ] Host/docs only
  - **PL Overlay (`xmutil` / UIO):** <!-- e.g. kv260-dpu loaded @ 142.857 MHz or N/A -->
  - **GPU / Web Output:** <!-- e.g. Mali-400 MP2 DRM/KMS 1280x720 + :8080 Web HQ -->

## Quality & Hygiene Checklist
- [ ] **Unit Tests:** `make test` (`tests/cpp`, `tests/hls`, `tests/python`) passes with zero warnings.
- [ ] **Measurement Audit:** `make demo-replay` and `make report` pass all 4 `--strict` physical invariants.
- [ ] **Shell Hygiene:** All `.sh` files use LF (`\n`), git mode `100755`, and pass `shellcheck -S warning`.
- [ ] **Links & Privacy:** `make hygiene` (`check_links.py` + `check_brand_and_secrets.sh`) reports 0 errors.
