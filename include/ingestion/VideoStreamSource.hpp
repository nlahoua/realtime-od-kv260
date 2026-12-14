#pragma once

#include "core/ConfigManager.hpp"
#include "core/LockFreeRingBuffer.hpp"
#include "core/TelemetryCollector.hpp"

#include <atomic>
#include <cstdint>
#include <vector>

namespace kv260::ingestion {

class FrameBufferPool {
public:
    FrameBufferPool(int pool_size, int width, int height);

    FrameBufferPool(const FrameBufferPool&) = delete;
    FrameBufferPool& operator=(const FrameBufferPool&) = delete;

    [[nodiscard]] int acquireFreeSlot() noexcept;
    void addRef(int slot_idx) noexcept;
    void release(int slot_idx) noexcept;

    [[nodiscard]] std::uint8_t* data(int slot_idx) noexcept;
    [[nodiscard]] const std::uint8_t* data(int slot_idx) const noexcept;

    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }
    [[nodiscard]] int stride() const noexcept { return stride_; }
    [[nodiscard]] int poolSize() const noexcept { return static_cast<int>(slots_.size()); }

private:
    struct alignas(64) Slot {
        std::atomic<std::uint32_t> ref_count{0};
        std::vector<std::uint8_t> rgb_data;
    };

    int width_ = 0;
    int height_ = 0;
    int stride_ = 0;
    std::vector<Slot> slots_;
    std::atomic<std::uint32_t> next_hint_{0};
};

struct VideoFramePacket {
    std::uint64_t frame_id = 0;
    int slot_index = -1;
    int width = 0;
    int height = 0;
    int stride = 0;
    std::uint64_t ingest_ts_ns = 0;
    std::uint64_t ingest_dur_ns = 0;
    std::uint32_t loop_count = 0;
};

using VideoToDpuQueue = kv260::core::LockFreeSpscRingBuffer<VideoFramePacket, 16>;

class VideoStreamSource {
public:
    VideoStreamSource(const kv260::core::VideoConfig& cfg,
                      FrameBufferPool& pool,
                      VideoToDpuQueue& out_queue,
                      kv260::core::TelemetryCollector& telemetry,
                      int sys_poll_interval_ms);

    bool preloadFrames();
    void run(const std::atomic<bool>& stop_flag);

    void setUncappedMode(bool uncapped) noexcept {
        uncapped_mode_.store(uncapped, std::memory_order_release);
    }
    [[nodiscard]] bool isUncappedMode() const noexcept {
        return uncapped_mode_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::size_t preloadedFrameCount() const noexcept {
        return ram_frames_.size();
    }
    [[nodiscard]] std::uint64_t framesEmitted() const noexcept {
        return frames_emitted_.load(std::memory_order_relaxed);
    }

private:
    kv260::core::VideoConfig cfg_;
    FrameBufferPool& pool_;
    VideoToDpuQueue& out_queue_;
    kv260::core::TelemetryCollector& telemetry_;
    int sys_poll_interval_ms_ = 500;
    std::atomic<bool> uncapped_mode_{false};
    std::atomic<std::uint64_t> frames_emitted_{0};
    std::vector<std::vector<std::uint8_t>> ram_frames_;
};

} // namespace kv260::ingestion
