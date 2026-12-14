#pragma once

#include "core/ConfigManager.hpp"
#include "core/TelemetryCollector.hpp"
#include "ingestion/VideoStreamSource.hpp"
#include "processing/DualDpuEngine.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

namespace kv260::ui {

class MaliDashboardRenderer {
public:
    MaliDashboardRenderer(const kv260::core::SystemConfig& cfg,
                          kv260::ingestion::FrameBufferPool& pool,
                          kv260::processing::DpuToUiQueue& dpu_queue,
                          kv260::core::TelemetryCollector& telemetry,
                          std::string screenshot_path = "");
    ~MaliDashboardRenderer();

    MaliDashboardRenderer(const MaliDashboardRenderer&) = delete;
    MaliDashboardRenderer& operator=(const MaliDashboardRenderer&) = delete;

    void run(const std::atomic<bool>& stop_flag);

    void setBackendResolutionCallback(std::function<void(const std::string&, int)> cb);
    void setBackendSwitchCallback(std::function<void(const std::string&, int)> cb);
    void setBackendQueryCallback(std::function<std::pair<std::string, int>()> cb);
    void setUncappedCallback(std::function<void(bool)> cb);

    [[nodiscard]] const std::string& activeBackend() const noexcept { return active_backend_; }
    [[nodiscard]] const std::string& glRendererName() const noexcept { return gl_renderer_; }
    [[nodiscard]] std::uint64_t framesRendered() const noexcept {
        return frames_rendered_.load(std::memory_order_relaxed);
    }

private:
    struct Impl;

    void runCliMode(const std::atomic<bool>& stop_flag);
    void runGpuMode(const std::atomic<bool>& stop_flag);
    void drainQueues();
    std::string buildTelemetryJson(const kv260::core::TelemetrySnapshot& snap) const;

    kv260::core::SystemConfig cfg_;
    kv260::ingestion::FrameBufferPool& pool_;
    kv260::processing::DpuToUiQueue& dpu_queue_;
    kv260::core::TelemetryCollector& telemetry_;
    std::string screenshot_path_;

    std::unique_ptr<Impl> impl_;
    std::string active_backend_;
    std::string gl_renderer_ = "N/A (CLI)";
    std::atomic<std::uint64_t> frames_rendered_{0};

    kv260::processing::InferenceResult latest_infer_{};
    bool has_infer_ = false;
    std::function<void(const std::string&, int)> backend_switch_cb_;
    std::function<std::pair<std::string, int>()> backend_query_cb_;
    std::function<void(bool)> uncapped_cb_;
};

} // namespace kv260::ui
