// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "core/ConfigManager.hpp"
#include "core/LockFreeRingBuffer.hpp"
#include "core/TelemetryCollector.hpp"
#include "processing/ByteTrackMot.hpp"
#include "processing/NeonKernels.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

namespace {

void testLockFreeRingBuffers() {
    kv260::core::LockFreeSpscRingBuffer<std::uint64_t, 1024> spsc;
    static_assert(alignof(decltype(spsc)) >= 64, "SPSC ring buffer must be cache-line aligned");

    constexpr std::uint64_t kCount = 50000;
    std::uint64_t prod_sum = 0;
    std::uint64_t cons_sum = 0;

    std::thread producer([&]() {
        for (std::uint64_t i = 1; i <= kCount; ++i) {
            while (!spsc.tryPush(i)) {
                std::this_thread::yield();
            }
            prod_sum += i;
        }
    });

    std::thread consumer([&]() {
        std::uint64_t received = 0;
        std::uint64_t expected = 1;
        while (received < kCount) {
            std::uint64_t v = 0;
            if (spsc.tryPop(v)) {
                assert(v == expected);
                cons_sum += v;
                ++expected;
                ++received;
            } else {
                std::this_thread::yield();
            }
        }
    });

    producer.join();
    consumer.join();
    assert(prod_sum == cons_sum);
    assert(spsc.empty());
    std::cout << "[test] LockFreeSpscRingBuffer verified (" << kCount << " messages).\n";
}

void testTelemetryCollectorExtended() {
    kv260::core::TelemetryConfig cfg{};
    cfg.sys_poll_interval_ms = 500;
    cfg.latency_window_size = 128;
    kv260::core::TelemetryCollector tc(cfg);

    tc.setActiveBackend(kv260::core::BackendId::FpgaDual);
    tc.setActiveResolution(300);
    tc.setFpgaStaticSpecs(200.0f, 36.8f, 41.6f, 18.2f, 12.5f);

    for (std::uint64_t i = 1; i <= 100; ++i) {
        tc.recordE2ELatencyNs(i * 1000000ULL);
        tc.recordDpuLatencyNs(12000000ULL);
        tc.recordStageLatenciesNs(500000ULL, 1200000ULL, 8000000ULL, 400000ULL, 300000ULL);
        tc.recordFrameCompleted(1000000000ULL + i * 16666667ULL);
    }
    tc.recordSparklineSample(60.0, 68.4);
    tc.recordSparklineSample(62.5, 71.2);
    tc.updateBackendBench(kv260::core::BackendId::FpgaDual, true, 16.0, 15.2, 71.2, 62.5, 3040000ULL, 1140.0);
    tc.updateDualCoreFpga(true, true, 0, 16.2, 35.1, 3200000ULL);
    tc.updateDualCoreFpga(true, true, 1, 15.8, 36.1, 3150000ULL);

    const auto snap = tc.snapshot(40.0, 24);
    assert(snap.active_backend == "fpga_dual");
    assert(snap.active_resolution == 300);
    assert(snap.e2e_p50_ms >= 49.0 && snap.e2e_p50_ms <= 51.0);
    assert(snap.e2e_p99_ms >= 98.0 && snap.e2e_p99_ms <= 100.0);
    assert(snap.histogram_max_ms >= 100.0);
    assert(std::abs(snap.stages.preproc_neon_ms - 1.2) < 0.01);
    assert(std::abs(snap.stages.infer_pl_ms - 8.0) < 0.01);
    assert(std::abs(snap.stages.decode_nms_ms - 0.4) < 0.01);
    assert(std::abs(snap.stages.mot_ms - 0.3) < 0.01);
    assert(snap.fpga.dual_core_available);
    assert(snap.fpga.core0_cycles == 3200000ULL);
    assert(snap.fpga.core1_cycles == 3150000ULL);
    assert(snap.fps_history.size() == 2U);
    assert(snap.gops_history.size() == 2U);
    assert(snap.cmp[0].active);
    assert(snap.cmp[0].id == "fpga_dual");
    std::cout << "[test] TelemetryCollector stage breakdown, dual-core FPGA & sparklines verified.\n";
}

void testNeonPreprocAndCpu47Layer() {
    // 1. Test RGB888 -> NC16HW INT8 conversion (BGR order, scale=1/127)
    constexpr int W = 20;
    constexpr int H = 4;
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(W) * H * 3U, 0);
    rgb[0] = 255; rgb[1] = 128; rgb[2] = 0; // R=255, G=128, B=0 -> BGR=[-127, 0, +127]
    std::vector<std::int8_t> nc16hw(static_cast<std::size_t>(W) * H * 16U, 99);
    kv260::processing::rgb888ToNc16hwInt8Neon(rgb.data(), nc16hw.data(), W, H, 1.0f / 127.0f, true);
    assert(nc16hw[0] == -127);
    assert(nc16hw[1] >= 0 && nc16hw[1] <= 1);
    assert(nc16hw[2] == 127);
    for (int k = 3; k < 16; ++k) {
        assert(nc16hw[k] == 0);
    }

    // 2. Test synthetic KVOD v2 pack (1 CONV1X1 layer + 1 head decode)
    kv260::processing::KvodPack pack{};
    pack.loaded = true;
    pack.header.magic = kv260::processing::kKvodMagic;
    pack.header.version = kv260::processing::kKvodVersion;
    pack.header.cmd_count = 1;
    pack.header.num_heads = 1;
    pack.header.input_w = 16;
    pack.header.input_h = 16;
    pack.header.input_c = 16;
    pack.header.input_scale = 1.0f / 127.0f;
    pack.header.ping_offset_words = 0;
    pack.header.pong_offset_words = 64;
    pack.header.arena_size_bytes = 4096;
    pack.header.num_classes = 21;

    // 1x1 conv: 4x4, in_ch=16 -> out_ch=16, identity weights for ch0..15, shift=8, qmult=256 (mult=1.0)
    kv260_od_cmd_t cmd{};
    cmd.op_mode = KV260_OD_OP_CONV1X1;
    cmd.width = 4;
    cmd.height = 4;
    cmd.in_ch = 16;
    cmd.out_ch = 16;
    cmd.stride = 1;
    cmd.act_offset_words = 0;
    cmd.wgt_offset_words = 0;
    cmd.bias_offset_words = 16;  // after 16 words of wgt (256B)
    cmd.qmult_offset_words = 20; // after 4 words of bias (64B)
    cmd.out_offset_words = 64;
    cmd.shift_bits = 8;
    cmd.relu_mode = KV260_OD_RELU_NONE;
    pack.cmds.push_back(cmd);

    pack.blob.assign(22 * 16, 0);
    for (int c = 0; c < 16; ++c) {
        pack.blob[c * 16 + c] = 1; // identity int8
    }
    auto* qm = reinterpret_cast<std::uint16_t*>(pack.blob.data() + 20 * 16);
    for (int c = 0; c < 16; ++c) {
        qm[c] = 256; // 256 >> 8 == 1
    }

    std::vector<std::int8_t> arena(pack.header.arena_size_bytes, 0);
    arena[0] = 42;
    arena[1] = -17;
    kv260::processing::runCpuInt8Reference47(pack, arena, 2);
    assert(arena[64 * 16 + 0] == 42);
    assert(arena[64 * 16 + 1] == -17);
    // 3. Test decodeSsdHeads with 1x1 grid head predicting a centered "car" (VOC class 7)
    kv260::processing::KvodPack dec_pack{};
    dec_pack.loaded = true;
    dec_pack.header.magic = kv260::processing::kKvodMagic;
    dec_pack.header.version = kv260::processing::kKvodVersion;
    dec_pack.header.cmd_count = 1;
    dec_pack.header.num_heads = 1;
    dec_pack.header.input_w = 300;
    dec_pack.header.input_h = 300;
    dec_pack.header.input_c = 16;
    dec_pack.header.arena_size_bytes = 8192;
    dec_pack.header.num_classes = 21;

    kv260::processing::KvodHeadMeta hm{};
    hm.grid_w = 1;
    hm.grid_h = 1;
    hm.num_anchors = 1;
    hm.loc_ch_valid = 4;
    hm.loc_ch_padded = 16;
    hm.conf_ch_valid = 21;
    hm.conf_ch_padded = 32;
    hm.loc_offset_words = 0;
    hm.conf_offset_words = 16;
    hm.loc_scale = 0.01f;
    hm.conf_scale = 0.1f;
    hm.min_size = 150.0f; // prior w=0.5, h=0.5 centered at (0.5, 0.5)
    hm.max_size = 0.0f;
    hm.aspect_ratio_0 = 0.0f;
    hm.aspect_ratio_1 = 0.0f;
    hm.flags = 0;
    dec_pack.heads.push_back(hm);
    kv260::processing::buildPriorBoxesForPack(dec_pack);

    std::vector<std::int8_t> dec_arena(dec_pack.header.arena_size_bytes, 0);
    // conf: cg 0 (ch 0..15) at word 16, cg 1 (ch 16..20) at word 17
    // Set class 7 ("car") logit to +60 * 0.1 = 6.0 -> softmax prob > 0.94
    dec_arena[16 * 16 + 7] = 60;
    std::vector<kv260::processing::RawDetection> ssd_dets;
    kv260::processing::decodeSsdHeads(dec_pack, dec_arena.data(), 0.35f, 0.45f, 32, ssd_dets);
    assert(ssd_dets.size() == 1U);
    assert(ssd_dets[0].class_id == 7U);
    assert(std::strcmp(ssd_dets[0].label.data(), "car") == 0);
    assert(std::abs(ssd_dets[0].x_min - 0.25f) < 0.01f);
    assert(std::abs(ssd_dets[0].x_max - 0.75f) < 0.01f);
    std::cout << "[test] NeonKernels RGB->NC16HW, INT8 47-layer executor & SSD head decoder verified.\n";
}

void testByteTrackMotAndLineCrossing() {
    kv260::core::MotConfig cfg{};
    cfg.enable_bytetrack = true;
    cfg.track_high_thresh = 0.40f;
    cfg.track_low_thresh = 0.18f;
    cfg.match_iou_thresh = 0.25f;
    cfg.max_time_lost = 10;
    cfg.counting_line_y = 0.50f;

    kv260::processing::ByteTrackMot mot(cfg);
    kv260::processing::MotOutput out{};

    auto makeDet = [](float cx, float cy, float w, float h, float conf, const char* lbl) {
        kv260::processing::RawDetection d{};
        d.x_min = cx - 0.5f * w;
        d.y_min = cy - 0.5f * h;
        d.x_max = cx + 0.5f * w;
        d.y_max = cy + 0.5f * h;
        d.confidence = conf;
        d.class_id = 7;
        std::strncpy(d.label.data(), lbl, d.label.size() - 1);
        return d;
    };

    std::uint32_t car_track_id = 0;
    // Simulate a car moving downward across y = 0.50 over 6 frames (with 1 low-conf dip in frame 3)
    const float ys[6] = {0.38f, 0.43f, 0.47f, 0.51f, 0.56f, 0.61f};
    const float confs[6] = {0.82f, 0.85f, 0.25f, 0.88f, 0.86f, 0.84f}; // frame 2 tests low-thresh Stage 2!

    for (int f = 0; f < 6; ++f) {
        std::vector<kv260::processing::RawDetection> dets{
            makeDet(0.50f, ys[f], 0.12f, 0.10f, confs[f], "car")
        };
        mot.update(dets, out);
        assert(out.count == 1U);
        if (f == 0) {
            car_track_id = out.boxes[0].track_id;
        } else {
            assert(out.boxes[0].track_id == car_track_id);
        }
    }
    assert(out.total_crossings == 1U);
    assert(out.class_crossings.car == 1U);
    assert(out.boxes[0].trail_len == 6U);

    // Test predictOnly() for fpga_dual_tracked
    mot.predictOnly(out);
    assert(out.count == 1U);
    assert(out.boxes[0].track_id == car_track_id);
    assert(out.boxes[0].trail_len == 7U);
    std::cout << "[test] ByteTrackMot Kalman + 2-stage matching + line crossing + predictOnly verified.\n";
}

} // namespace

int main() {
    testLockFreeRingBuffers();
    testTelemetryCollectorExtended();
    testNeonPreprocAndCpu47Layer();
    testByteTrackMotAndLineCrossing();
    std::cout << "PASS: All realtime_od_kv260 C++20 unit tests passed.\n";
    return 0;
}
