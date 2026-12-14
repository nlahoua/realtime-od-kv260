#pragma once

#include "core/ConfigManager.hpp"
#include "core/LockFreeRingBuffer.hpp"
#include "core/TelemetryCollector.hpp"
#include "ingestion/VideoStreamSource.hpp"
#include "processing/ByteTrackMot.hpp"
#include "processing/NeonKernels.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace kv260::processing {

struct InferenceResult {
    std::uint64_t frame_id = 0;
    int slot_index = -1;
    int width = 0;
    int height = 0;
    std::uint64_t ingest_ts_ns = 0;
    std::uint64_t infer_done_ts_ns = 0;
    std::array<char, 24> backend_name{};
    int resolution = 300;
    double dpu_time_ms = 0.0;
    double pl_time_ms = 0.0;
    double preproc_neon_ms = 0.0;
    double decode_nms_ms = 0.0;
    double mot_ms = 0.0;
    int core_used = -1;
    bool hardware_dpu_active = false;
    bool cpu_only_mode = false;
    std::uint16_t detection_count = 0;
    std::array<TrackedBox, kMaxDetectionsCap> detections{};
    std::uint32_t active_tracks = 0;
    std::uint32_t total_crossings = 0;
    float counting_line_y = 0.58f;
    ClassCounts class_counts{};
    ClassCounts class_crossings{};
};

static_assert(std::is_trivially_copyable_v<InferenceResult>,
              "InferenceResult must be trivially copyable for lock-free ring buffer");

using DpuToUiQueue = kv260::core::LockFreeSpscRingBuffer<InferenceResult, 16>;

class DualDpuEngine {
public:
    DualDpuEngine(const kv260::core::DpuConfig& dpu_cfg,
                  const kv260::core::MotConfig& mot_cfg,
                  kv260::ingestion::FrameBufferPool& pool,
                  kv260::ingestion::VideoToDpuQueue& in_queue,
                  DpuToUiQueue& ui_queue,
                  kv260::core::TelemetryCollector& telemetry);
    ~DualDpuEngine();

    DualDpuEngine(const DualDpuEngine&) = delete;
    DualDpuEngine& operator=(const DualDpuEngine&) = delete;

    bool initialize(const std::string& video_path = "", int dpu_core_id = -1);
    void run(const std::atomic<bool>& stop_flag);

    void setBackendAndResolution(const std::string& mode, int res) noexcept;
    void setBackend(kv260::core::BackendId id) noexcept;
    void setBackend(const std::string& mode) noexcept;
    void setResolution(int res) noexcept;

    [[nodiscard]] kv260::core::BackendId activeBackend() const noexcept {
        return active_backend_.load(std::memory_order_acquire);
    }
    [[nodiscard]] int activeResolution() const noexcept {
        return active_resolution_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool isFpgaAvailable() const noexcept;
    [[nodiscard]] bool isDualCoreAvailable() const noexcept;
    [[nodiscard]] std::uint64_t framesProcessed() const noexcept {
        return frames_processed_.load(std::memory_order_relaxed);
    }

private:
    struct FpgaDualState;
    struct DnnState;

    int resolutionToIndex(int res) const noexcept;
    void runStartupCalibration(const std::string& video_path);
    void runSingleFrameCpu(const std::uint8_t* rgb_ptr,
                           int src_w,
                           int src_h,
                           kv260::core::BackendId backend,
                           int res,
                           std::vector<RawDetection>& out_dets,
                           double& out_preproc_ms,
                           double& out_infer_ms,
                           double& out_decode_ms);
    void finalizeAndPushResult(std::uint64_t frame_id,
                               int slot_index,
                               int src_w,
                               int src_h,
                               std::uint64_t ingest_ts_ns,
                               std::uint64_t ingest_dur_ns,
                               kv260::core::BackendId backend,
                               int res,
                               int core_used,
                               double preproc_ms,
                               double infer_wall_ms,
                               double infer_pl_ms,
                               double decode_ms,
                               std::uint64_t cycles,
                               const std::vector<RawDetection>& raw_dets,
                               bool mot_predict_only);

    kv260::core::DpuConfig cfg_;
    kv260::core::MotConfig mot_cfg_;
    kv260::ingestion::FrameBufferPool& pool_;
    kv260::ingestion::VideoToDpuQueue& in_queue_;
    DpuToUiQueue& ui_queue_;
    kv260::core::TelemetryCollector& telemetry_;

    int dpu_core_id_ = -1;
    std::array<KvodPack, 3> packs_{}; // index 0=160, 1=224, 2=300
    std::array<std::vector<std::int8_t>, 3> cpu_arenas_{};
    std::vector<std::uint8_t> resize_scratch_;

    std::unique_ptr<FpgaDualState> fpga_;
    std::unique_ptr<DnnState> dnn_;
    std::unique_ptr<ByteTrackMot> mot_;

    std::atomic<kv260::core::BackendId> active_backend_{kv260::core::BackendId::FpgaDual};
    std::atomic<int> active_resolution_{300};
    std::atomic<std::uint64_t> frames_processed_{0};
};

} // namespace kv260::processing
