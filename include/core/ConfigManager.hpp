#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kv260::core {

enum class BackendId : std::size_t {
    FpgaDual = 0,
    FpgaSingle = 1,
    CpuNeonInt8 = 2,
    CpuSsdFp32 = 3,
    CpuYoloxFp32 = 4,
    FpgaDualTracked = 5,
    Count = 6
};

inline constexpr std::size_t kBackendCount = static_cast<std::size_t>(BackendId::Count);

[[nodiscard]] inline const char* backendIdToString(BackendId id) noexcept {
    switch (id) {
        case BackendId::FpgaDual:        return "fpga_dual";
        case BackendId::FpgaSingle:      return "fpga_single";
        case BackendId::CpuNeonInt8:     return "cpu_neon_int8";
        case BackendId::CpuSsdFp32:      return "cpu_ssd_fp32";
        case BackendId::CpuYoloxFp32:    return "cpu_yolox_fp32";
        case BackendId::FpgaDualTracked: return "fpga_dual_tracked";
        default:                         return "unknown";
    }
}

[[nodiscard]] inline bool backendIdFromString(const std::string& name, BackendId& out) noexcept {
    if (name == "fpga_dual") {
        out = BackendId::FpgaDual;
        return true;
    }
    if (name == "fpga_single") {
        out = BackendId::FpgaSingle;
        return true;
    }
    if (name == "cpu_neon_int8") {
        out = BackendId::CpuNeonInt8;
        return true;
    }
    if (name == "cpu_ssd_fp32") {
        out = BackendId::CpuSsdFp32;
        return true;
    }
    if (name == "cpu_yolox_fp32") {
        out = BackendId::CpuYoloxFp32;
        return true;
    }
    if (name == "fpga_dual_tracked") {
        out = BackendId::FpgaDualTracked;
        return true;
    }
    return false;
}

[[nodiscard]] inline bool isValidDpuResolution(int res) noexcept {
    return res == 160 || res == 224 || res == 300;
}

struct SystemSectionConfig {
    std::string demo_name;
    int target_duration_sec = 0;
    int log_interval_ms = 1000;
};

struct ThreadingConfig {
    int core_ingestion = 0;
    int core_dpu = 1;
    int core_control = 2;
    int core_ui = 3;
    bool enable_core_pinning = true;
    bool enable_rt_sched_fifo = true;
    int rt_priority = 50;
};

struct VideoConfig {
    std::string file_path;
    double target_fps = 30.0;
    int frame_width = 640;
    int frame_height = 360;
    int pool_size = 16;
    bool loop_seamless = true;
    bool uncapped_mode = false;
    bool ram_preload = false;
};

struct DpuConfig {
    std::string default_backend = "fpga_dual";
    int default_resolution = 300;
    std::string pack_160_path;
    std::string pack_224_path;
    std::string pack_300_path;
    std::string ssd_caffemodel_path;
    std::string ssd_prototxt_path;
    std::string yolox_onnx_path;
    std::string fpga_cma_device;
    std::vector<std::string> fpga_uio_names;
    int fpga_cma_alloc_mb = 48;
    double fpga_pl_clock_mhz = 200.0;
    float fpga_lut_pct = 0.0f;
    float fpga_dsp_pct = 0.0f;
    float fpga_bram_pct = 0.0f;
    float fpga_uram_pct = 0.0f;
    bool use_uio_irq = true;
    float confidence_threshold = 0.35f;
    float nms_iou_threshold = 0.45f;
    int max_detections = 32;
    int dnn_threads = 4;
};

struct MotConfig {
    bool enable_bytetrack = true;
    float track_high_thresh = 0.40f;
    float track_low_thresh = 0.18f;
    float match_iou_thresh = 0.25f;
    int max_time_lost = 20;
    float counting_line_y = 0.58f;
};

struct UiConfig {
    std::string mode = "drm";
    std::string drm_device;
    int width = 1280;
    int height = 720;
    int target_fps = 60;
    int msaa_samples = 0;
    bool enable_web_server = true;
    int mjpeg_port = 8080;
    int mjpeg_quality = 85;
    bool allow_software_gl = false;
    double histogram_max_ms = 40.0;
    int histogram_bins = 24;
    std::string font_bold_path;
    std::string font_regular_path;
    std::string font_mono_path;
};

struct TelemetryConfig {
    int sys_poll_interval_ms = 500;
    int latency_window_size = 1024;
    std::string hwmon_root;
    std::string thermal_fallback_path;
    std::string proc_stat_path;
    std::string proc_statm_path;
};

struct SystemConfig {
    SystemSectionConfig system;
    ThreadingConfig threading;
    VideoConfig video;
    DpuConfig dpu;
    MotConfig mot;
    UiConfig ui;
    TelemetryConfig telemetry;
};

class ConfigManager {
public:
    static SystemConfig loadFromFile(const std::string& yaml_path);
    static void validate(const SystemConfig& cfg);
};

} // namespace kv260::core
