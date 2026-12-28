# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
CC      ?= gcc
ARCH    := $(shell uname -m)
ifeq ($(ARCH),aarch64)
ARCH_FLAGS := -march=armv8-a+simd
else
ARCH_FLAGS :=
endif
CFLAGS  ?= -O3 $(ARCH_FLAGS) -Wall -Wextra -Werror -std=c11

COMMON_HDRS := ../common/od_dpu_hw_regs.h ../common/od_model_pack.h ../driver/dpu_cma.h

.PHONY: all clean

all: od_dpu_selftest od_layer_profiler

od_dpu_selftest: od_dpu_selftest.c $(COMMON_HDRS)
	$(CC) $(CFLAGS) -pthread -o $@ od_dpu_selftest.c

od_layer_profiler: od_layer_profiler.c $(COMMON_HDRS)
	$(CC) $(CFLAGS) -pthread -o $@ od_layer_profiler.c

clean:
	rm -f od_dpu_selftest od_layer_profiler
