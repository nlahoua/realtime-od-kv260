# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
CXX      ?= g++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Werror -pthread

INC_DIRS := -I../../include -I../../hardware/common
SRCS     := test_od_pipeline.cpp \
            ../../src/core/TelemetryCollector.cpp \
            ../../src/processing/NeonKernels.cpp \
            ../../src/processing/ByteTrackMot.cpp
TARGET   := test_od_pipeline

.PHONY: all test clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $(INC_DIRS) $(SRCS) -o $@

test: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
