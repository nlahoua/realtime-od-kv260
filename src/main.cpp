#include "core/ConfigManager.hpp"
#include "core/TelemetryCollector.hpp"
#include "ingestion/VideoStreamSource.hpp"
#include "processing/DualDpuEngine.hpp"
#include "ui/MaliDashboardRenderer.hpp"

#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};

void handleSignal(int /*sig*/) {
    g_stop.store(true, std::memory_order_release);
}

void pinThreadToCore(std::thread& t, int core_id, const char* role_name) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    const int rc = pthread_setaffinity_np(t.native_handle(), sizeof(cpu_set_t), &cpuset);
    if (rc != 0) {
        std::cerr << "[Affinity] WARN: Failed to pin '" << role_name << "' to Core " << core_id
                  << " (" << std::strerror(rc) << ")\n";
    } else {
        std::cout << "[Affinity] Pinned '" << role_name << "' -> CPU Core " << core_id << "\n";
    }
}

void configureRealtimeFifo(std::thread& t, int priority, const char* role_name) {
    sched_param sp{};
    sp.sched_priority = priority;
    const int rc = pthread_setschedparam(t.native_handle(), SCHED_FIFO, &sp);
    if (rc != 0) {
        std::cout << "[Scheduler] Note: SCHED_FIFO (prio " << priority << ") for '" << role_name
                  << "' skipped (" << std::strerror(rc) << "; run as root/CAP_SYS_NICE for hard RT).\n";
    } else {
        std::cout << "[Scheduler] Enabled SCHED_FIFO (prio " << priority << ") for '" << role_name << "'\n";
    }
}

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --config <path>       Path to system_config.yaml (default: config/system_config.yaml)\n"
              << "  --mode <mode>         Override ui.mode: drm | wayland | mjpeg_web | cli\n"
              << "  --duration <sec>      Run duration in seconds (0 = infinite until Ctrl+C)\n"
              << "  --backend <name>      Override backend: fpga_dual | fpga_single | cpu_neon_int8 | cpu_ssd_fp32 | cpu_yolox_fp32 | fpga_dual_tracked\n"
              << "  --res <160|224|300>   Override DPU input resolution\n"
              << "  --uncapped            Disable frame pacing (max pipeline ceiling)\n"
              << "  --ram-preload         Preload all decoded video RGB frames into RAM before run\n"
              << "  --screenshot <path>   Save dashboard GPU verification screenshot\n"
              << "  --allow-sw-gl         Allow software GL renderer without warning\n"
              << "  -h, --help            Show this help\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string config_path = "config/system_config.yaml";
    std::string override_mode;
    std::string override_backend;
    int override_duration = -1;
    int override_res = -1;
    bool override_uncapped = false;
    bool override_ram_preload = false;
    std::string screenshot_path;
    bool allow_sw_gl = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            override_mode = argv[++i];
        } else if (arg == "--duration" && i + 1 < argc) {
            override_duration = std::stoi(argv[++i]);
        } else if (arg == "--backend" && i + 1 < argc) {
            override_backend = argv[++i];
        } else if (arg == "--res" && i + 1 < argc) {
            override_res = std::stoi(argv[++i]);
        } else if (arg == "--uncapped") {
            override_uncapped = true;
        } else if (arg == "--ram-preload") {
            override_ram_preload = true;
        } else if (arg == "--screenshot" && i + 1 < argc) {
            screenshot_path = argv[++i];
        } else if (arg == "--allow-sw-gl") {
            allow_sw_gl = true;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 2;
        }
    }

    kv260::core::SystemConfig cfg;
    try {
        cfg = kv260::core::ConfigManager::loadFromFile(config_path);
        if (!override_mode.empty()) {
            cfg.ui.mode = override_mode;
        }
        if (override_duration >= 0) {
            cfg.system.target_duration_sec = override_duration;
        }
        if (!override_backend.empty()) {
            cfg.dpu.default_backend = override_backend;
        }
        if (override_res > 0) {
            cfg.dpu.default_resolution = override_res;
        }
        if (override_uncapped) {
            cfg.video.uncapped_mode = true;
        }
        if (override_ram_preload) {
            cfg.video.ram_preload = true;
        }
        if (allow_sw_gl) {
            cfg.ui.allow_software_gl = true;
        }
        kv260::core::ConfigManager::validate(cfg);
    } catch (const std::exception& ex) {
        std::cerr << "[Fatal] Configuration error: " << ex.what() << "\n";
        return 1;
    }

    std::signal(SIGINT, handleSignal);
    std::signal(SIGTERM, handleSignal);

    std::cout << "====================================================================\n";
    std::cout << "  " << cfg.system.demo_name << "\n";
    std::cout << "  UI Mode: " << cfg.ui.mode
              << " | Backend: " << cfg.dpu.default_backend
              << " (" << cfg.dpu.default_resolution << "x" << cfg.dpu.default_resolution << ")"
              << " | Uncapped: " << (cfg.video.uncapped_mode ? "YES" : "NO")
              << " | RAM Preload: " << (cfg.video.ram_preload ? "YES" : "NO")
              << " | Duration: " << (cfg.system.target_duration_sec > 0 ? std::to_string(cfg.system.target_duration_sec) + "s" : "continuous")
              << "\n";
    std::cout << "====================================================================\n";

    kv260::ingestion::FrameBufferPool frame_pool(
        cfg.video.pool_size, cfg.video.frame_width, cfg.video.frame_height);

    kv260::ingestion::VideoToDpuQueue video_to_dpu_q;
    kv260::processing::DpuToUiQueue dpu_to_ui_q;

    kv260::core::TelemetryCollector telemetry(cfg.telemetry);

    kv260::ingestion::VideoStreamSource video_src(
        cfg.video, frame_pool, video_to_dpu_q, telemetry, cfg.telemetry.sys_poll_interval_ms);
    if (cfg.video.ram_preload) {
        try {
            video_src.preloadFrames();
        } catch (const std::exception& ex) {
            std::cerr << "[Fatal] " << ex.what() << "\n";
            return 1;
        }
    }

    kv260::processing::DualDpuEngine dpu_engine(
        cfg.dpu, cfg.mot, frame_pool, video_to_dpu_q, dpu_to_ui_q, telemetry);
    dpu_engine.initialize(
        cfg.video.file_path,
        cfg.threading.enable_core_pinning ? cfg.threading.core_dpu : -1);

    kv260::ui::MaliDashboardRenderer ui_renderer(
        cfg, frame_pool, dpu_to_ui_q, telemetry, screenshot_path);
    ui_renderer.setBackendResolutionCallback([&dpu_engine](const std::string& mode, int res) {
        dpu_engine.setBackendAndResolution(mode, res);
    });
    ui_renderer.setBackendQueryCallback([&dpu_engine]() {
        return std::make_pair(
            std::string(kv260::core::backendIdToString(dpu_engine.activeBackend())),
            dpu_engine.activeResolution());
    });
    ui_renderer.setUncappedCallback([&video_src](bool uncapped) {
        video_src.setUncappedMode(uncapped);
    });

    std::thread t_video([&]() {
        try {
            video_src.run(g_stop);
        } catch (const std::exception& ex) {
            std::cerr << "[VideoStreamSource] Error: " << ex.what() << "\n";
            g_stop.store(true, std::memory_order_release);
        }
    });
    std::thread t_dpu([&]() { dpu_engine.run(g_stop); });
    std::thread t_ui([&]() { ui_renderer.run(g_stop); });

    if (cfg.threading.enable_core_pinning) {
        pinThreadToCore(t_video, cfg.threading.core_ingestion, "VideoIngestion");
        pinThreadToCore(t_dpu, cfg.threading.core_dpu, "DualDpu+MOT");
        pinThreadToCore(t_ui, cfg.threading.core_ui, "MaliDashboardUI");
    }
    if (cfg.threading.enable_rt_sched_fifo) {
        configureRealtimeFifo(t_dpu, cfg.threading.rt_priority, "DualDpu+MOT");
    }

    const auto start_tp = std::chrono::steady_clock::now();
    while (!g_stop.load(std::memory_order_acquire)) {
        if (cfg.system.target_duration_sec > 0) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - start_tp).count();
            if (elapsed >= cfg.system.target_duration_sec) {
                g_stop.store(true, std::memory_order_release);
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    t_video.join();
    t_dpu.join();
    t_ui.join();

    kv260::processing::InferenceResult leftover{};
    while (dpu_to_ui_q.tryPop(leftover)) {
        if (leftover.slot_index >= 0) {
            frame_pool.release(leftover.slot_index);
        }
    }

    const auto final_snap = telemetry.snapshot(
        cfg.ui.histogram_max_ms, static_cast<std::size_t>(cfg.ui.histogram_bins));

    std::cout << "\n==================== KV260 OD VALIDATION SUMMARY ====================\n"
              << "  Active Backend        : " << final_snap.active_backend
              << " (" << final_snap.active_resolution << "x" << final_snap.active_resolution << ")\n"
              << "  Video Frames Ingested : " << video_src.framesEmitted() << "\n"
              << "  Frames Processed      : " << dpu_engine.framesProcessed()
              << " (FPGA Dual=" << (dpu_engine.isDualCoreAvailable() ? "YES" : "NO") << ")\n"
              << "  UI Frames Rendered    : " << ui_renderer.framesRendered()
              << " (Backend: " << ui_renderer.activeBackend()
              << ", GL_RENDERER: " << ui_renderer.glRendererName() << ")\n"
              << "  Pipeline Throughput   : " << final_snap.pipeline_fps << " FPS"
              << " (" << final_snap.active_gops << " GOPS)\n"
              << "  E2E Latency (ms)      : mean=" << final_snap.e2e_mean_ms
              << " | p50=" << final_snap.e2e_p50_ms
              << " | p95=" << final_snap.e2e_p95_ms
              << " | p99=" << final_snap.e2e_p99_ms
              << " | max=" << final_snap.e2e_max_ms << "\n"
              << "  Stage Breakdown (ms)  : ingest=" << final_snap.stages.ingest_ms
              << " | preproc=" << final_snap.stages.preproc_neon_ms
              << " | infer=" << final_snap.stages.infer_pl_ms
              << " | decode=" << final_snap.stages.decode_nms_ms
              << " | mot=" << final_snap.stages.mot_ms << "\n"
              << "  CPU Load (C0..C3)     : "
              << final_snap.sys.core_cpu_pct[0] << "%, "
              << final_snap.sys.core_cpu_pct[1] << "%, "
              << final_snap.sys.core_cpu_pct[2] << "%, "
              << final_snap.sys.core_cpu_pct[3] << "% (RSS " << final_snap.sys.rss_mb << " MB)\n"
              << "  Thermal & Power       : PS=" << final_snap.sys.ps_temp_c
              << "C, PL=" << final_snap.sys.pl_temp_c
              << "C, SOM=" << final_snap.sys.som_power_w << "W"
              << " (" << final_snap.sys.fps_per_watt << " FPS/W)\n"
              << "  RingBuffer Drops      : video=" << video_to_dpu_q.droppedCount()
              << ", ui=" << dpu_to_ui_q.droppedCount() << "\n"
              << "=====================================================================\n";

    return 0;
}
