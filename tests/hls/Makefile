# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas

HLS_DIR  := ../../hardware/hls
TARGET   := tb_kv260_od_dpu_host

.PHONY: all test clean

all: $(TARGET)

$(TARGET): ap_int.h $(HLS_DIR)/kv260_od_dpu.h $(HLS_DIR)/kv260_od_dpu.cpp $(HLS_DIR)/tb_kv260_od_dpu.cpp
	$(CXX) $(CXXFLAGS) -I. -I$(HLS_DIR) $(HLS_DIR)/kv260_od_dpu.cpp $(HLS_DIR)/tb_kv260_od_dpu.cpp -o $@

test: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
