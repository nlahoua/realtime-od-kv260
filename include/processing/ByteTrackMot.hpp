#pragma once

#include "core/ConfigManager.hpp"
#include "processing/NeonKernels.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace kv260::processing {

inline constexpr std::size_t kMaxDetectionsCap = 32;
inline constexpr std::size_t kMaxTrailPoints = 16;

struct TrackedBox {
    float x_min = 0.0f;
    float y_min = 0.0f;
    float x_max = 0.0f;
    float y_max = 0.0f;
    float confidence = 0.0f;
    std::uint16_t class_id = 0;
    std::array<char, 24> label{};
    std::uint32_t track_id = 0;
    float vx = 0.0f;
    float vy = 0.0f;
    std::uint8_t trail_len = 0;
    std::array<std::array<float, 2>, kMaxTrailPoints> trail{};
    bool tracked = false;
};

struct ClassCounts {
    std::uint16_t car = 0;
    std::uint16_t person = 0;
    std::uint16_t bus = 0;
    std::uint16_t bicycle = 0;
    std::uint16_t motorbike = 0;
    std::uint16_t other = 0;
};

struct MotOutput {
    std::uint16_t count = 0;
    std::array<TrackedBox, kMaxDetectionsCap> boxes{};
    std::uint32_t active_tracks = 0;
    std::uint32_t total_crossings = 0;
    ClassCounts class_counts{};
    ClassCounts class_crossings{};
};

class KalmanBoxFilter {
public:
    void init(float cx, float cy, float w, float h) noexcept;
    void predict() noexcept;
    void update(float cx, float cy, float w, float h) noexcept;

    [[nodiscard]] float cx() const noexcept { return x_[0]; }
    [[nodiscard]] float cy() const noexcept { return x_[1]; }
    [[nodiscard]] float w() const noexcept { return x_[2]; }
    [[nodiscard]] float h() const noexcept { return x_[3]; }
    [[nodiscard]] float vx() const noexcept { return x_[4]; }
    [[nodiscard]] float vy() const noexcept { return x_[5]; }

private:
    std::array<float, 8> x_{};
    std::array<std::array<float, 8>, 8> p_{};
};

class ByteTrackMot {
public:
    explicit ByteTrackMot(const kv260::core::MotConfig& cfg);

    void reset() noexcept;

    /// Full two-stage ByteTrack update (high-conf then low-conf IoU matching + Kalman update).
    void update(const std::vector<RawDetection>& detections, MotOutput& out);

    /// Kalman predict-only step for alternating frames in `fpga_dual_tracked` mode.
    void predictOnly(MotOutput& out);

    [[nodiscard]] std::uint32_t totalCrossings() const noexcept { return total_crossings_; }
    [[nodiscard]] const ClassCounts& classCrossings() const noexcept { return class_crossings_; }

private:
    struct Track {
        std::uint32_t id = 0;
        KalmanBoxFilter kf;
        std::uint16_t class_id = 0;
        std::array<char, 24> label{};
        float confidence = 0.0f;
        int time_since_update = 0;
        int hits = 0;
        bool active = false;
        bool crossed_line = false;
        float prev_cy = 0.0f;
        std::uint8_t trail_len = 0;
        std::array<std::array<float, 2>, kMaxTrailPoints> trail{};
    };

    void appendTrailPoint(Track& tr, float cx, float cy) noexcept;
    void checkLineCrossing(Track& tr, float new_cy) noexcept;
    void emitOutput(MotOutput& out) const noexcept;
    static void accumulateClassCount(ClassCounts& counts, const char* label) noexcept;

    kv260::core::MotConfig cfg_;
    std::vector<Track> tracks_;
    std::uint32_t next_track_id_ = 1;
    std::uint32_t total_crossings_ = 0;
    ClassCounts class_crossings_{};
};

} // namespace kv260::processing
