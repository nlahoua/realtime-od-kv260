#pragma once

#include "core/ConfigManager.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kv260::core {

inline std::uint64_t steadyNowNs() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline std::uint64_t steadyNowUs() noexcept {
    return steadyNowNs() / 1000ULL;
}

[[nodiscard]] inline const char* backendDisplayLabel(BackendId id) noexcept {
    switch (id) {
        case BackendId::FpgaDual:        return "FPGA Dual-Core INT8";
        case BackendId::FpgaSingle:      return "FPGA Single-Core INT8";
        case BackendId::CpuNeonInt8:     return "ARM NEON INT8 (4T)";
        case BackendId::CpuSsdFp32:      return "CPU MobileNet-SSD FP32";
        case BackendId::CpuYoloxFp32:    return "CPU YOLOX-Nano FP32";
        case BackendId::FpgaDualTracked: return "FPGA Dual + ByteTrack";
        default:                         return "Unknown";
    }
}

struct SystemMetrics {
    std::array<float, 4> core_cpu_pct{0.0f, 0.0f, 0.0f, 0.0f};
    float total_cpu_pct = 0.0f;
    float rss_mb = 0.0f;
    float ps_temp_c = 0.0f;
    float pl_temp_c = 0.0f;
    float som_power_w = 0.0f;
    bool has_ps_temp = false;
    bool has_pl_temp = false;
    bool has_power = false;
    double fps_per_watt = 0.0;
    double mj_per_frame = 0.0;
};

struct StageLatencyMetrics {
    double ingest_ms = 0.0;
    double preproc_neon_ms = 0.0;
    double infer_pl_ms = 0.0;
    double decode_nms_ms = 0.0;
    double mot_ms = 0.0;
};

struct BackendBenchEntry {
    BackendId backend_id = BackendId::FpgaDual;
    std::string id;
    std::string label;
    bool available = false;
    bool active = false;
    double wall_ms = 0.0;
    double pl_ms = 0.0;
    double gops = 0.0;
    double fps = 0.0;
    std::uint64_t cycles = 0;
    double total_mops = 0.0;
};

struct DualCoreFpgaMetrics {
    bool available = false;
    bool dual_core_available = false;
    bool core0_active = false;
    double core0_ms = 0.0;
    double core0_gops = 0.0;
    std::uint64_t core0_cycles = 0;
    bool core1_active = false;
    double core1_ms = 0.0;
    double core1_gops = 0.0;
    std::uint64_t core1_cycles = 0;
    float clock_mhz = 200.0f;
    float lut_pct = 0.0f;
    float dsp_pct = 0.0f;
    float bram_pct = 0.0f;
    float uram_pct = 0.0f;
};

struct TelemetrySnapshot {
    std::string active_backend = "fpga_dual";
    BackendId active_backend_id = BackendId::FpgaDual;
    int active_resolution = 300;
    double pipeline_fps = 0.0;
    double active_gops = 0.0;
    double e2e_mean_ms = 0.0;
    double e2e_p50_ms = 0.0;
    double e2e_p95_ms = 0.0;
    double e2e_p99_ms = 0.0;
    double e2e_max_ms = 0.0;
    double dpu_avg_ms = 0.0;
    double max_jitter_ms = 0.0;
    std::uint64_t total_frames = 0;
    std::uint64_t total_latency_samples = 0;
    std::vector<std::uint32_t> latency_histogram;
    double histogram_max_ms = 40.0;
    StageLatencyMetrics stages{};
    DualCoreFpgaMetrics fpga{};
    std::array<BackendBenchEntry, kBackendCount> cmp{};
    SystemMetrics sys{};
    std::vector<float> fps_history;
    std::vector<float> gops_history;
};

class TelemetryCollector {
public:
    static constexpr std::size_t kWindowCapacity = 1024;
    static constexpr std::size_t kFpsWindow = 64;
    static constexpr std::size_t kSparklineCapacity = 60;

    explicit TelemetryCollector(const TelemetryConfig& cfg);

    void recordE2ELatencyNs(std::uint64_t latency_ns) noexcept;
    void recordDpuLatencyNs(std::uint64_t latency_ns) noexcept;
    void recordControlJitterNs(std::uint64_t jitter_ns) noexcept;
    void recordStageLatenciesNs(std::uint64_t ingest_ns,
                                std::uint64_t preproc_neon_ns,
                                std::uint64_t infer_pl_ns,
                                std::uint64_t decode_nms_ns,
                                std::uint64_t mot_ns) noexcept;
    void recordFrameCompleted(std::uint64_t timestamp_ns) noexcept;
    void recordSparklineSample(double fps, double gops) noexcept;

    void setActiveBackend(BackendId id) noexcept;
    void setActiveResolution(int resolution) noexcept;
    [[nodiscard]] BackendId activeBackend() const noexcept;
    [[nodiscard]] int activeResolution() const noexcept;

    void updateBackendBench(BackendId id,
                            bool available,
                            double wall_ms,
                            double pl_ms,
                            double gops,
                            double fps,
                            std::uint64_t cycles,
                            double total_mops = 0.0) noexcept;

    void updateDualCoreFpga(bool fpga_available,
                            bool dual_core_available,
                            int core_idx,
                            double core_ms,
                            double core_gops,
                            std::uint64_t core_cycles) noexcept;

    void setFpgaStaticSpecs(float clock_mhz,
                            float lut_pct,
                            float dsp_pct,
                            float bram_pct,
                            float uram_pct) noexcept;

    void resetLatencyWindows() noexcept;
    void pollSystemMetrics();

    [[nodiscard]] TelemetrySnapshot snapshot(double histogram_max_ms, std::size_t num_bins) const;
    [[nodiscard]] SystemMetrics latestSystemMetrics() const noexcept;
    [[nodiscard]] DualCoreFpgaMetrics latestDualCoreFpga() const noexcept;

private:
    struct alignas(64) LatencyRing {
        std::array<std::atomic<std::uint64_t>, kWindowCapacity> samples_ns{};
        std::atomic<std::uint64_t> write_idx{0};

        void reset() noexcept {
            write_idx.store(0U, std::memory_order_release);
            for (auto& s : samples_ns) {
                s.store(0U, std::memory_order_relaxed);
            }
        }
        void push(std::uint64_t val_ns, std::size_t window) noexcept {
            const std::uint64_t idx = write_idx.fetch_add(1U, std::memory_order_relaxed);
            samples_ns[idx % window].store(val_ns, std::memory_order_relaxed);
        }
        [[nodiscard]] double averageMs(std::size_t window) const noexcept;
        [[nodiscard]] double maxMs(std::size_t window) const noexcept;
    };

    struct alignas(64) AtomicBackendBench {
        std::atomic<bool> available{false};
        std::atomic<double> wall_ms{0.0};
        std::atomic<double> pl_ms{0.0};
        std::atomic<double> gops{0.0};
        std::atomic<double> fps{0.0};
        std::atomic<std::uint64_t> cycles{0};
        std::atomic<double> total_mops{0.0};
    };

    void discoverHwmon();

    TelemetryConfig cfg_;
    std::size_t effective_window_ = 1024;

    std::atomic<std::size_t> active_backend_idx_{static_cast<std::size_t>(BackendId::FpgaDual)};
    std::atomic<int> active_resolution_{300};

    LatencyRing e2e_ring_;
    LatencyRing dpu_ring_;
    LatencyRing jitter_ring_;
    LatencyRing ingest_ring_;
    LatencyRing preproc_ring_;
    LatencyRing infer_pl_ring_;
    LatencyRing decode_nms_ring_;
    LatencyRing mot_ring_;

    alignas(64) std::array<std::atomic<std::uint64_t>, kFpsWindow> frame_timestamps_ns_{};
    alignas(64) std::atomic<std::uint64_t> frame_count_{0};

    alignas(64) std::array<std::atomic<float>, kSparklineCapacity> spark_fps_{};
    alignas(64) std::array<std::atomic<float>, kSparklineCapacity> spark_gops_{};
    alignas(64) std::atomic<std::uint64_t> spark_write_idx_{0};

    std::array<AtomicBackendBench, kBackendCount> bench_table_{};

    alignas(64) std::atomic<bool> fpga_available_{false};
    std::atomic<bool> dual_core_available_{false};
    std::atomic<bool> core0_active_{false};
    std::atomic<double> core0_ms_{0.0};
    std::atomic<double> core0_gops_{0.0};
    std::atomic<std::uint64_t> core0_cycles_{0};
    std::atomic<bool> core1_active_{false};
    std::atomic<double> core1_ms_{0.0};
    std::atomic<double> core1_gops_{0.0};
    std::atomic<std::uint64_t> core1_cycles_{0};
    std::atomic<float> fpga_clock_mhz_{200.0f};
    std::atomic<float> fpga_lut_pct_{0.0f};
    std::atomic<float> fpga_dsp_pct_{0.0f};
    std::atomic<float> fpga_bram_pct_{0.0f};
    std::atomic<float> fpga_uram_pct_{0.0f};

    alignas(64) std::array<std::atomic<float>, 4> core_cpu_pct_{};
    std::atomic<float> total_cpu_pct_{0.0f};
    std::atomic<float> rss_mb_{0.0f};
    std::atomic<float> ps_temp_c_{0.0f};
    std::atomic<float> pl_temp_c_{0.0f};
    std::atomic<float> som_power_w_{0.0f};
    std::atomic<bool> has_ps_temp_{false};
    std::atomic<bool> has_pl_temp_{false};
    std::atomic<bool> has_power_{false};

    std::array<std::uint64_t, 5> prev_total_jiffies_{};
    std::array<std::uint64_t, 5> prev_idle_jiffies_{};
    std::array<bool, 5> has_prev_cpu_{};
    bool hwmon_scanned_ = false;
    std::string path_ps_temp_;
    std::string path_pl_temp_;
    std::string path_power_;
};

} // namespace kv260::core
