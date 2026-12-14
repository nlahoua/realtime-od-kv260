#include "ingestion/VideoStreamSource.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace kv260::ingestion {

FrameBufferPool::FrameBufferPool(int pool_size, int width, int height)
    : width_(width), height_(height), stride_(width * 3), slots_(static_cast<std::size_t>(pool_size)) {
    const std::size_t frame_bytes = static_cast<std::size_t>(stride_) * static_cast<std::size_t>(height_);
    for (auto& slot : slots_) {
        slot.ref_count.store(0U, std::memory_order_relaxed);
        slot.rgb_data.resize(frame_bytes, 0U);
    }
}

int FrameBufferPool::acquireFreeSlot() noexcept {
    const std::size_t n = slots_.size();
    const std::uint32_t start = next_hint_.fetch_add(1U, std::memory_order_relaxed);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t idx = (static_cast<std::size_t>(start) + i) % n;
        std::uint32_t expected = 0U;
        if (slots_[idx].ref_count.compare_exchange_strong(
                expected, 1U, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return static_cast<int>(idx);
        }
    }
    return -1;
}

void FrameBufferPool::addRef(int slot_idx) noexcept {
    if (slot_idx >= 0 && slot_idx < static_cast<int>(slots_.size())) {
        slots_[static_cast<std::size_t>(slot_idx)].ref_count.fetch_add(1U, std::memory_order_relaxed);
    }
}

void FrameBufferPool::release(int slot_idx) noexcept {
    if (slot_idx >= 0 && slot_idx < static_cast<int>(slots_.size())) {
        slots_[static_cast<std::size_t>(slot_idx)].ref_count.fetch_sub(1U, std::memory_order_release);
    }
}

std::uint8_t* FrameBufferPool::data(int slot_idx) noexcept {
    return slots_[static_cast<std::size_t>(slot_idx)].rgb_data.data();
}

const std::uint8_t* FrameBufferPool::data(int slot_idx) const noexcept {
    return slots_[static_cast<std::size_t>(slot_idx)].rgb_data.data();
}

VideoStreamSource::VideoStreamSource(const kv260::core::VideoConfig& cfg,
                                     FrameBufferPool& pool,
                                     VideoToDpuQueue& out_queue,
                                     kv260::core::TelemetryCollector& telemetry,
                                     int sys_poll_interval_ms)
    : cfg_(cfg),
      pool_(pool),
      out_queue_(out_queue),
      telemetry_(telemetry),
      sys_poll_interval_ms_(sys_poll_interval_ms),
      uncapped_mode_(cfg.uncapped_mode) {}

bool VideoStreamSource::preloadFrames() {
    cv::VideoCapture cap(cfg_.file_path);
    if (!cap.isOpened()) {
        throw std::runtime_error("VideoStreamSource: failed to open video file for RAM preload: " + cfg_.file_path);
    }

    ram_frames_.clear();
    const std::size_t frame_bytes = static_cast<std::size_t>(cfg_.frame_width) *
                                    static_cast<std::size_t>(cfg_.frame_height) * 3U;

    const int est_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    if (est_frames > 0 && est_frames < 10000) {
        ram_frames_.reserve(static_cast<std::size_t>(est_frames));
    }

    cv::Mat decoded_bgr;
    cv::Mat resized_bgr(cfg_.frame_height, cfg_.frame_width, CV_8UC3);
    cv::Mat rgb_mat(cfg_.frame_height, cfg_.frame_width, CV_8UC3);

    while (cap.read(decoded_bgr) && !decoded_bgr.empty()) {
        if (decoded_bgr.cols != cfg_.frame_width || decoded_bgr.rows != cfg_.frame_height) {
            cv::resize(decoded_bgr, resized_bgr, cv::Size(cfg_.frame_width, cfg_.frame_height), 0, 0, cv::INTER_LINEAR);
            cv::cvtColor(resized_bgr, rgb_mat, cv::COLOR_BGR2RGB);
        } else {
            cv::cvtColor(decoded_bgr, rgb_mat, cv::COLOR_BGR2RGB);
        }
        std::vector<std::uint8_t> buf(frame_bytes);
        std::memcpy(buf.data(), rgb_mat.data, frame_bytes);
        ram_frames_.push_back(std::move(buf));
    }

    if (ram_frames_.empty()) {
        throw std::runtime_error("VideoStreamSource: RAM preload decoded 0 frames from: " + cfg_.file_path);
    }

    const double mb = static_cast<double>(ram_frames_.size() * frame_bytes) / (1024.0 * 1024.0);
    std::cout << "[VideoStreamSource] RAM preload complete: " << ram_frames_.size()
              << " RGB frames (" << mb << " MB) from " << cfg_.file_path << "\n";
    return true;
}

void VideoStreamSource::run(const std::atomic<bool>& stop_flag) {
    const bool use_ram = cfg_.ram_preload;
    if (use_ram && ram_frames_.empty()) {
        preloadFrames();
    }

    cv::VideoCapture cap;
    if (!use_ram) {
        cap.open(cfg_.file_path);
        if (!cap.isOpened()) {
            throw std::runtime_error("VideoStreamSource: failed to open video file: " + cfg_.file_path);
        }
    }

    cv::Mat decoded_bgr;
    cv::Mat resized_bgr(cfg_.frame_height, cfg_.frame_width, CV_8UC3);
    const std::size_t frame_bytes = static_cast<std::size_t>(pool_.stride()) * static_cast<std::size_t>(pool_.height());

    const auto frame_period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / cfg_.target_fps));
    const auto sys_poll_period = std::chrono::milliseconds(sys_poll_interval_ms_);

    auto next_tick = std::chrono::steady_clock::now();
    auto next_sys_poll = next_tick;
    std::uint64_t frame_id = 0;
    std::uint32_t loop_count = 0;
    std::size_t ram_idx = 0;

    telemetry_.pollSystemMetrics();

    while (!stop_flag.load(std::memory_order_relaxed)) {
        const bool uncapped = uncapped_mode_.load(std::memory_order_acquire);
        if (uncapped) {
            while (out_queue_.size() >= 1U && !stop_flag.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        const std::uint64_t t_ingest_0 = kv260::core::steadyNowNs();

        int slot = pool_.acquireFreeSlot();
        if (slot < 0 && uncapped) {
            while (slot < 0 && !stop_flag.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                slot = pool_.acquireFreeSlot();
            }
        }
        if (stop_flag.load(std::memory_order_relaxed)) {
            if (slot >= 0) {
                pool_.release(slot);
            }
            break;
        }

        bool have_frame = false;
        if (slot >= 0) {
            if (use_ram && !ram_frames_.empty()) {
                if (ram_idx >= ram_frames_.size()) {
                    if (!cfg_.loop_seamless) {
                        pool_.release(slot);
                        break;
                    }
                    ram_idx = 0;
                    loop_count++;
                }
                std::memcpy(pool_.data(slot), ram_frames_[ram_idx].data(), frame_bytes);
                ram_idx++;
                have_frame = true;
            } else {
                if (!cap.read(decoded_bgr) || decoded_bgr.empty()) {
                    if (!cfg_.loop_seamless) {
                        pool_.release(slot);
                        break;
                    }
                    cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                    if (!cap.read(decoded_bgr) || decoded_bgr.empty()) {
                        cap.release();
                        cap.open(cfg_.file_path);
                        if (!cap.isOpened() || !cap.read(decoded_bgr) || decoded_bgr.empty()) {
                            pool_.release(slot);
                            std::cerr << "[VideoStreamSource] Failed to rewind video stream\n";
                            break;
                        }
                    }
                    loop_count++;
                }
                cv::Mat dst_rgb(cfg_.frame_height, cfg_.frame_width, CV_8UC3, pool_.data(slot));
                if (decoded_bgr.cols != cfg_.frame_width || decoded_bgr.rows != cfg_.frame_height) {
                    cv::resize(decoded_bgr, resized_bgr, cv::Size(cfg_.frame_width, cfg_.frame_height),
                               0, 0, cv::INTER_LINEAR);
                    cv::cvtColor(resized_bgr, dst_rgb, cv::COLOR_BGR2RGB);
                } else {
                    cv::cvtColor(decoded_bgr, dst_rgb, cv::COLOR_BGR2RGB);
                }
                have_frame = true;
            }
        }

        if (have_frame && slot >= 0) {
            const std::uint64_t t_ingest_1 = kv260::core::steadyNowNs();
            VideoFramePacket pkt{};
            pkt.frame_id = frame_id++;
            pkt.slot_index = slot;
            pkt.width = cfg_.frame_width;
            pkt.height = cfg_.frame_height;
            pkt.stride = pool_.stride();
            pkt.ingest_ts_ns = t_ingest_0;
            pkt.ingest_dur_ns = (t_ingest_1 >= t_ingest_0) ? (t_ingest_1 - t_ingest_0) : 0ULL;
            pkt.loop_count = loop_count;

            if (uncapped) {
                bool pushed = out_queue_.tryPush(pkt);
                while (!pushed && !stop_flag.load(std::memory_order_relaxed)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(25));
                    pushed = out_queue_.tryPush(pkt);
                }
                if (!pushed) {
                    pool_.release(slot);
                } else {
                    frames_emitted_.fetch_add(1U, std::memory_order_relaxed);
                }
            } else {
                if (!out_queue_.tryPush(pkt)) {
                    pool_.release(slot);
                } else {
                    frames_emitted_.fetch_add(1U, std::memory_order_relaxed);
                }
            }
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= next_sys_poll) {
            telemetry_.pollSystemMetrics();
            next_sys_poll = now + sys_poll_period;
        }

        if (!uncapped) {
            next_tick += frame_period;
            if (next_tick < now) {
                next_tick = now + frame_period;
            }
            std::this_thread::sleep_until(next_tick);
        }
    }
}

} // namespace kv260::ingestion
