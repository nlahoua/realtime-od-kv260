#include "core/ConfigManager.hpp"

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <stdexcept>

namespace kv260::core {

namespace {

const YAML::Node requireNode(const YAML::Node& parent, const char* key, const std::string& path) {
    const YAML::Node node = parent[key];
    if (!node || node.IsNull()) {
        throw std::runtime_error("Missing required YAML key: " + path + "." + key);
    }
    return node;
}

template <typename T>
T requireValue(const YAML::Node& parent, const char* key, const std::string& path) {
    const YAML::Node node = requireNode(parent, key, path);
    try {
        return node.as<T>();
    } catch (const YAML::Exception& ex) {
        throw std::runtime_error("Invalid type for YAML key " + path + "." + key + ": " + ex.what());
    }
}

std::string resolveRelativePath(const std::string& raw_path, const std::filesystem::path& config_dir) {
    if (raw_path.empty()) {
        return raw_path;
    }
    const std::filesystem::path p(raw_path);
    if (p.is_absolute() || std::filesystem::exists(p)) {
        return raw_path;
    }
    const std::filesystem::path parent_candidate = config_dir.parent_path() / p;
    if (std::filesystem::exists(parent_candidate)) {
        return parent_candidate.lexically_normal().string();
    }
    const std::filesystem::path local_candidate = config_dir / p;
    if (std::filesystem::exists(local_candidate)) {
        return local_candidate.lexically_normal().string();
    }
    return parent_candidate.lexically_normal().string();
}

} // namespace

SystemConfig ConfigManager::loadFromFile(const std::string& yaml_path) {
    if (!std::filesystem::exists(yaml_path)) {
        throw std::runtime_error("Configuration file not found: " + yaml_path);
    }

    YAML::Node root;
    try {
        root = YAML::LoadFile(yaml_path);
    } catch (const YAML::Exception& ex) {
        throw std::runtime_error("Failed to parse YAML file '" + yaml_path + "': " + ex.what());
    }

    const std::filesystem::path config_abs = std::filesystem::weakly_canonical(yaml_path);
    const std::filesystem::path config_dir = config_abs.parent_path();

    SystemConfig cfg{};

    {
        const YAML::Node n = requireNode(root, "system", "root");
        cfg.system.demo_name = requireValue<std::string>(n, "demo_name", "system");
        cfg.system.target_duration_sec = requireValue<int>(n, "target_duration_sec", "system");
        cfg.system.log_interval_ms = requireValue<int>(n, "log_interval_ms", "system");
    }

    {
        const YAML::Node n = requireNode(root, "threading", "root");
        cfg.threading.core_ingestion = requireValue<int>(n, "core_ingestion", "threading");
        cfg.threading.core_dpu = requireValue<int>(n, "core_dpu", "threading");
        cfg.threading.core_control = requireValue<int>(n, "core_control", "threading");
        cfg.threading.core_ui = requireValue<int>(n, "core_ui", "threading");
        cfg.threading.enable_core_pinning = requireValue<bool>(n, "enable_core_pinning", "threading");
        cfg.threading.enable_rt_sched_fifo = requireValue<bool>(n, "enable_rt_sched_fifo", "threading");
        cfg.threading.rt_priority = requireValue<int>(n, "rt_priority", "threading");
    }

    {
        const YAML::Node n = requireNode(root, "video", "root");
        cfg.video.file_path = resolveRelativePath(requireValue<std::string>(n, "file_path", "video"), config_dir);
        cfg.video.target_fps = requireValue<double>(n, "target_fps", "video");
        cfg.video.frame_width = requireValue<int>(n, "frame_width", "video");
        cfg.video.frame_height = requireValue<int>(n, "frame_height", "video");
        cfg.video.pool_size = requireValue<int>(n, "pool_size", "video");
        cfg.video.loop_seamless = requireValue<bool>(n, "loop_seamless", "video");
        cfg.video.uncapped_mode = requireValue<bool>(n, "uncapped_mode", "video");
        cfg.video.ram_preload = requireValue<bool>(n, "ram_preload", "video");
    }

    {
        const YAML::Node n = requireNode(root, "dpu", "root");
        cfg.dpu.default_backend = requireValue<std::string>(n, "default_backend", "dpu");
        cfg.dpu.default_resolution = requireValue<int>(n, "default_resolution", "dpu");
        cfg.dpu.pack_160_path = resolveRelativePath(requireValue<std::string>(n, "pack_160_path", "dpu"), config_dir);
        cfg.dpu.pack_224_path = resolveRelativePath(requireValue<std::string>(n, "pack_224_path", "dpu"), config_dir);
        cfg.dpu.pack_300_path = resolveRelativePath(requireValue<std::string>(n, "pack_300_path", "dpu"), config_dir);
        cfg.dpu.ssd_caffemodel_path = resolveRelativePath(requireValue<std::string>(n, "ssd_caffemodel_path", "dpu"), config_dir);
        cfg.dpu.ssd_prototxt_path = resolveRelativePath(requireValue<std::string>(n, "ssd_prototxt_path", "dpu"), config_dir);
        cfg.dpu.yolox_onnx_path = resolveRelativePath(requireValue<std::string>(n, "yolox_onnx_path", "dpu"), config_dir);
        cfg.dpu.fpga_cma_device = requireValue<std::string>(n, "fpga_cma_device", "dpu");

        const YAML::Node uio_names = requireNode(n, "fpga_uio_names", "dpu");
        if (!uio_names.IsSequence() || uio_names.size() == 0) {
            throw std::runtime_error("dpu.fpga_uio_names must be a non-empty sequence");
        }
        for (const auto& item : uio_names) {
            cfg.dpu.fpga_uio_names.push_back(item.as<std::string>());
        }

        cfg.dpu.fpga_cma_alloc_mb = requireValue<int>(n, "fpga_cma_alloc_mb", "dpu");
        cfg.dpu.fpga_pl_clock_mhz = requireValue<double>(n, "fpga_pl_clock_mhz", "dpu");
        cfg.dpu.fpga_lut_pct = requireValue<float>(n, "fpga_lut_pct", "dpu");
        cfg.dpu.fpga_dsp_pct = requireValue<float>(n, "fpga_dsp_pct", "dpu");
        cfg.dpu.fpga_bram_pct = requireValue<float>(n, "fpga_bram_pct", "dpu");
        cfg.dpu.fpga_uram_pct = requireValue<float>(n, "fpga_uram_pct", "dpu");
        cfg.dpu.use_uio_irq = requireValue<bool>(n, "use_uio_irq", "dpu");
        cfg.dpu.confidence_threshold = requireValue<float>(n, "confidence_threshold", "dpu");
        cfg.dpu.nms_iou_threshold = requireValue<float>(n, "nms_iou_threshold", "dpu");
        cfg.dpu.max_detections = requireValue<int>(n, "max_detections", "dpu");
        cfg.dpu.dnn_threads = requireValue<int>(n, "dnn_threads", "dpu");
    }

    {
        const YAML::Node n = requireNode(root, "mot", "root");
        cfg.mot.enable_bytetrack = requireValue<bool>(n, "enable_bytetrack", "mot");
        cfg.mot.track_high_thresh = requireValue<float>(n, "track_high_thresh", "mot");
        cfg.mot.track_low_thresh = requireValue<float>(n, "track_low_thresh", "mot");
        cfg.mot.match_iou_thresh = requireValue<float>(n, "match_iou_thresh", "mot");
        cfg.mot.max_time_lost = requireValue<int>(n, "max_time_lost", "mot");
        cfg.mot.counting_line_y = requireValue<float>(n, "counting_line_y", "mot");
    }

    {
        const YAML::Node n = requireNode(root, "ui", "root");
        cfg.ui.mode = requireValue<std::string>(n, "mode", "ui");
        cfg.ui.drm_device = requireValue<std::string>(n, "drm_device", "ui");
        cfg.ui.width = requireValue<int>(n, "width", "ui");
        cfg.ui.height = requireValue<int>(n, "height", "ui");
        cfg.ui.target_fps = requireValue<int>(n, "target_fps", "ui");
        cfg.ui.msaa_samples = requireValue<int>(n, "msaa_samples", "ui");
        cfg.ui.enable_web_server = requireValue<bool>(n, "enable_web_server", "ui");
        cfg.ui.mjpeg_port = requireValue<int>(n, "mjpeg_port", "ui");
        cfg.ui.mjpeg_quality = requireValue<int>(n, "mjpeg_quality", "ui");
        cfg.ui.allow_software_gl = requireValue<bool>(n, "allow_software_gl", "ui");
        cfg.ui.histogram_max_ms = requireValue<double>(n, "histogram_max_ms", "ui");
        cfg.ui.histogram_bins = requireValue<int>(n, "histogram_bins", "ui");
        cfg.ui.font_bold_path = requireValue<std::string>(n, "font_bold_path", "ui");
        cfg.ui.font_regular_path = requireValue<std::string>(n, "font_regular_path", "ui");
        cfg.ui.font_mono_path = requireValue<std::string>(n, "font_mono_path", "ui");
    }

    {
        const YAML::Node n = requireNode(root, "telemetry", "root");
        cfg.telemetry.sys_poll_interval_ms = requireValue<int>(n, "sys_poll_interval_ms", "telemetry");
        cfg.telemetry.latency_window_size = requireValue<int>(n, "latency_window_size", "telemetry");
        cfg.telemetry.hwmon_root = requireValue<std::string>(n, "hwmon_root", "telemetry");
        cfg.telemetry.thermal_fallback_path = requireValue<std::string>(n, "thermal_fallback_path", "telemetry");
        cfg.telemetry.proc_stat_path = requireValue<std::string>(n, "proc_stat_path", "telemetry");
        cfg.telemetry.proc_statm_path = requireValue<std::string>(n, "proc_statm_path", "telemetry");
    }

    validate(cfg);
    return cfg;
}

void ConfigManager::validate(const SystemConfig& cfg) {
    if (cfg.system.target_duration_sec < 0) {
        throw std::runtime_error("system.target_duration_sec must be >= 0");
    }
    if (cfg.system.log_interval_ms <= 0) {
        throw std::runtime_error("system.log_interval_ms must be > 0");
    }
    if (cfg.threading.core_ingestion < 0 || cfg.threading.core_dpu < 0 ||
        cfg.threading.core_control < 0 || cfg.threading.core_ui < 0) {
        throw std::runtime_error("threading core indices must be >= 0");
    }
    if (cfg.threading.rt_priority < 1 || cfg.threading.rt_priority > 99) {
        throw std::runtime_error("threading.rt_priority must be in [1, 99]");
    }
    if (cfg.video.file_path.empty()) {
        throw std::runtime_error("video.file_path must not be empty");
    }
    if (cfg.video.target_fps <= 0.0 || cfg.video.frame_width <= 0 || cfg.video.frame_height <= 0) {
        throw std::runtime_error("video dimensions and target_fps must be > 0");
    }
    if (cfg.video.pool_size < 4) {
        throw std::runtime_error("video.pool_size must be >= 4");
    }

    BackendId bid = BackendId::FpgaDual;
    if (!backendIdFromString(cfg.dpu.default_backend, bid)) {
        throw std::runtime_error("dpu.default_backend invalid: '" + cfg.dpu.default_backend + "'");
    }
    if (!isValidDpuResolution(cfg.dpu.default_resolution)) {
        throw std::runtime_error("dpu.default_resolution must be one of: 160, 224, 300");
    }
    if (cfg.dpu.fpga_uio_names.empty()) {
        throw std::runtime_error("dpu.fpga_uio_names must contain at least one UIO device name");
    }
    if (cfg.dpu.fpga_cma_alloc_mb < 16 || cfg.dpu.fpga_pl_clock_mhz <= 0.0) {
        throw std::runtime_error("dpu FPGA parameters out of range (cma >= 16MB, clock > 0)");
    }
    if (cfg.dpu.confidence_threshold <= 0.0f || cfg.dpu.confidence_threshold >= 1.0f) {
        throw std::runtime_error("dpu.confidence_threshold must be in (0, 1)");
    }
    if (cfg.dpu.nms_iou_threshold <= 0.0f || cfg.dpu.nms_iou_threshold >= 1.0f) {
        throw std::runtime_error("dpu.nms_iou_threshold must be in (0, 1)");
    }
    if (cfg.dpu.max_detections <= 0 || cfg.dpu.dnn_threads <= 0) {
        throw std::runtime_error("dpu.max_detections and dpu.dnn_threads must be > 0");
    }

    if (cfg.mot.track_low_thresh <= 0.0f || cfg.mot.track_low_thresh >= cfg.mot.track_high_thresh ||
        cfg.mot.track_high_thresh >= 1.0f) {
        throw std::runtime_error("mot track thresholds must satisfy 0 < low < high < 1");
    }
    if (cfg.mot.match_iou_thresh <= 0.0f || cfg.mot.match_iou_thresh >= 1.0f) {
        throw std::runtime_error("mot.match_iou_thresh must be in (0, 1)");
    }
    if (cfg.mot.max_time_lost < 1) {
        throw std::runtime_error("mot.max_time_lost must be >= 1");
    }
    if (cfg.mot.counting_line_y < 0.0f || cfg.mot.counting_line_y > 1.0f) {
        throw std::runtime_error("mot.counting_line_y must be in [0, 1]");
    }

    if (cfg.ui.mode != "drm" && cfg.ui.mode != "wayland" &&
        cfg.ui.mode != "mjpeg_web" && cfg.ui.mode != "cli") {
        throw std::runtime_error("ui.mode must be one of: drm, wayland, mjpeg_web, cli");
    }
    if (cfg.ui.width <= 0 || cfg.ui.height <= 0 || cfg.ui.target_fps <= 0) {
        throw std::runtime_error("ui dimensions and target_fps must be > 0");
    }
    if (cfg.ui.mjpeg_port <= 0 || cfg.ui.mjpeg_port > 65535 ||
        cfg.ui.mjpeg_quality < 10 || cfg.ui.mjpeg_quality > 100) {
        throw std::runtime_error("ui MJPEG settings out of range");
    }
    if (cfg.ui.histogram_bins < 4 || cfg.ui.histogram_bins > 64 || cfg.ui.histogram_max_ms <= 0.0) {
        throw std::runtime_error("ui histogram parameters out of range");
    }
    if (cfg.telemetry.sys_poll_interval_ms <= 0 || cfg.telemetry.latency_window_size < 32) {
        throw std::runtime_error("telemetry settings out of range");
    }
}

} // namespace kv260::core
