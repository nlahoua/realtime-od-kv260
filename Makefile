# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Real-Time Object Detection on KV260 Dual-Core INT8 DPU — Root Build, Test, Eval & Deploy Makefile
# Compatible with Ubuntu 24.04 (KV260 & CI), Linux, WSL2, and Git Bash.

SHELL := /bin/bash
.DEFAULT_GOAL := help

WARMUP_SEC ?= 5.0
SAMPLE_WARMUP_SEC ?= 1.0
DEMO_OUT_DIR ?= /tmp/realtime_od_kv260_demo
BOARD ?= kv260
BOARD_DIR ?= ~/realtime_od_kv260
BUILD_DIR ?= build

PYTHON_BIN := $(shell \
	if command -v python3 >/dev/null 2>&1 && python3 -c "import PIL" >/dev/null 2>&1; then \
		echo "python3"; \
	elif command -v python >/dev/null 2>&1 && python -c "import PIL" >/dev/null 2>&1; then \
		echo "python"; \
	else \
		echo ""; \
	fi)

PYTHON_RAW := $(shell \
	if command -v python3 >/dev/null 2>&1; then \
		echo "python3"; \
	else \
		echo "python"; \
	fi)

MEASURED_DIR := $(shell ls -1dt data/measured/20*_kv260 2>/dev/null | head -n 1)
REPORT_INPUT ?= $(if $(INPUT),$(INPUT),$(MEASURED_DIR))

.PHONY: help build test demo-replay report logger-dry-run hygiene deploy clean

help:
	@echo "Real-Time Object Detection on KV260 Dual-Core INT8 DPU — Root Targets"
	@echo ""
	@echo "  make build           Build hardware selftests/profiler (and C++20 runtime if present)"
	@echo "  make test            Run selftest build, HLS C++17 testbench, C++20 & Python tests"
	@echo "  make demo-replay     Run offline synthetic B0..B7 evaluation -> $(DEMO_OUT_DIR)/"
	@echo "  make report          Audit measured dataset ($(REPORT_INPUT)) -> data/processed & docs/assets"
	@echo "  make logger-dry-run  Smoke-test analysis/logger.py with --mock-sysfs --out-csv"
	@echo "  make hygiene         Run Markdown link checker and secret/path hygiene scanner"
	@echo "  make deploy          Sync hardware, scripts, analysis, assets & runtime to $(BOARD):$(BOARD_DIR)"
	@echo "  make clean           Remove build artifacts and temporary evaluation outputs"

build:
	$(MAKE) -C hardware/selftest
	@if [ -f CMakeLists.txt ]; then \
		cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release && \
		cmake --build $(BUILD_DIR) -j"$$(nproc 2>/dev/null || echo 4)"; \
	fi

test:
	$(MAKE) -C hardware/selftest
	$(MAKE) -C hardware/selftest clean
	@if [ -f tests/cpp/Makefile ]; then \
		$(MAKE) -C tests/cpp test && $(MAKE) -C tests/cpp clean; \
	fi
	$(MAKE) -C tests/hls test
	$(MAKE) -C tests/hls clean
	$(PYTHON_RAW) -m unittest discover -s tests/python -v

demo-replay:
	@test -n "$(PYTHON_BIN)" || { echo "ERROR: Python 3 with Pillow not found (pip install -r analysis/requirements.txt)." >&2; exit 1; }
	@echo "[make demo-replay] Running offline synthetic B0..B7 + 47-layer evaluation -> $(DEMO_OUT_DIR)/"
	$(PYTHON_BIN) analysis/evaluate.py \
		--synthetic-demo \
		--out-dir "$(DEMO_OUT_DIR)/processed" \
		--charts-dir "$(DEMO_OUT_DIR)/assets" \
		--warmup $(SAMPLE_WARMUP_SEC) \
		--strict

report:
	@test -n "$(PYTHON_BIN)" || { echo "ERROR: Python 3 with Pillow not found (pip install -r analysis/requirements.txt)." >&2; exit 1; }
	@if [ -n "$(REPORT_INPUT)" ]; then \
		echo "[make report] Auditing measured silicon dataset $(REPORT_INPUT) -> data/processed + docs/assets"; \
		$(PYTHON_BIN) analysis/evaluate.py \
			--input "$(REPORT_INPUT)" \
			--out-dir data/processed \
			--charts-dir docs/assets \
			--warmup $(WARMUP_SEC) \
			--strict; \
	else \
		echo "[make report] No measured dataset found; running synthetic demo -> $(DEMO_OUT_DIR)/"; \
		$(MAKE) demo-replay; \
	fi

logger-dry-run:
	$(PYTHON_RAW) analysis/logger.py \
		--url http://localhost:8080/api/telemetry \
		--scenario B4 \
		--run-id dryrun \
		--duration 1.0 \
		--interval 0.5 \
		--mock-sysfs \
		--out-csv "$(DEMO_OUT_DIR)/raw/telemetry.csv" \
		--meta-out "$(DEMO_OUT_DIR)/raw/meta.json"

hygiene:
	$(PYTHON_RAW) tools/check_links.py
	bash tools/check_brand_and_secrets.sh

deploy:
	ssh $(BOARD) "mkdir -p $(BOARD_DIR) ~/kv260_od_dpu_pkg"
	@ITEMS="hardware analysis assets"; \
	for d in CMakeLists.txt config include src scripts; do \
		if [ -e "$$d" ]; then ITEMS="$$ITEMS $$d"; fi; \
	done; \
	scp -r $$ITEMS $(BOARD):$(BOARD_DIR)/
	ssh $(BOARD) "chmod +x $(BOARD_DIR)/hardware/package/*.sh 2>/dev/null || true; chmod +x $(BOARD_DIR)/scripts/*.sh 2>/dev/null || true"

clean:
	rm -rf $(BUILD_DIR) "$(DEMO_OUT_DIR)"
	$(MAKE) -C hardware/selftest clean
	$(MAKE) -C tests/hls clean
	@if [ -f tests/cpp/Makefile ]; then $(MAKE) -C tests/cpp clean; fi
