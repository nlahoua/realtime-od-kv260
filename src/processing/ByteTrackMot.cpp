#include "processing/ByteTrackMot.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace kv260::processing {

namespace {

inline float computeTrackedIoU(float ax1, float ay1, float ax2, float ay2,
                               float bx1, float by1, float bx2, float by2) noexcept {
    const float ix1 = std::max(ax1, bx1);
    const float iy1 = std::max(ay1, by1);
    const float ix2 = std::min(ax2, bx2);
    const float iy2 = std::min(ay2, by2);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float aa = std::max(0.0f, ax2 - ax1) * std::max(0.0f, ay2 - ay1);
    const float ab = std::max(0.0f, bx2 - bx1) * std::max(0.0f, by2 - by1);
    const float denom = aa + ab - inter;
    return (denom > 1e-6f) ? (inter / denom) : 0.0f;
}

bool invert4x4(const std::array<std::array<float, 4>, 4>& m,
               std::array<std::array<float, 4>, 4>& out) noexcept {
    std::array<std::array<float, 8>, 4> aug{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            aug[i][j] = m[i][j];
            aug[i][j + 4] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        float max_v = std::abs(aug[col][col]);
        for (int row = col + 1; row < 4; ++row) {
            if (std::abs(aug[row][col]) > max_v) {
                max_v = std::abs(aug[row][col]);
                piv = row;
            }
        }
        if (max_v < 1e-9f) {
            return false;
        }
        if (piv != col) {
            std::swap(aug[piv], aug[col]);
        }
        const float inv_diag = 1.0f / aug[col][col];
        for (int j = 0; j < 8; ++j) {
            aug[col][j] *= inv_diag;
        }
        for (int row = 0; row < 4; ++row) {
            if (row == col) {
                continue;
            }
            const float f = aug[row][col];
            for (int j = 0; j < 8; ++j) {
                aug[row][j] -= f * aug[col][j];
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            out[i][j] = aug[i][j + 4];
        }
    }
    return true;
}

struct MatchPair {
    int track_idx;
    int det_idx;
};

// Optimal bipartite linear assignment (Jonker-Volgenant / Hungarian O(N^3)) on bounded arrays
void solveHungarianMaxIoU(const std::vector<std::vector<float>>& iou_mat,
                          int n_tr,
                          int n_det,
                          float min_iou,
                          std::vector<MatchPair>& matches,
                          std::vector<int>& unmatched_tracks,
                          std::vector<int>& unmatched_dets) {
    matches.clear();
    unmatched_tracks.clear();
    unmatched_dets.clear();

    if (n_tr <= 0) {
        for (int d = 0; d < n_det; ++d) unmatched_dets.push_back(d);
        return;
    }
    if (n_det <= 0) {
        for (int t = 0; t < n_tr; ++t) unmatched_tracks.push_back(t);
        return;
    }

    const int n = std::max(n_tr, n_det);
    constexpr float kBigCost = 100.0f;
    std::vector<std::vector<float>> cost(n + 1, std::vector<float>(n + 1, kBigCost));
    for (int i = 0; i < n_tr; ++i) {
        for (int j = 0; j < n_det; ++j) {
            cost[i + 1][j + 1] = (iou_mat[i][j] >= min_iou) ? (1.0f - iou_mat[i][j]) : kBigCost;
        }
    }

    std::vector<float> u(n + 1, 0.0f);
    std::vector<float> v(n + 1, 0.0f);
    std::vector<int> p(n + 1, 0);
    std::vector<int> way(n + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<float> minv(n + 1, std::numeric_limits<float>::max());
        std::vector<bool> used(n + 1, false);
        do {
            used[j0] = true;
            const int i0 = p[j0];
            float delta = std::numeric_limits<float>::max();
            int j1 = 0;
            for (int j = 1; j <= n; ++j) {
                if (!used[j]) {
                    const float cur = cost[i0][j] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<bool> tr_matched(static_cast<std::size_t>(n_tr), false);
    std::vector<bool> det_matched(static_cast<std::size_t>(n_det), false);

    for (int j = 1; j <= n_det; ++j) {
        const int tr = p[j] - 1;
        const int det = j - 1;
        if (tr >= 0 && tr < n_tr && iou_mat[tr][det] >= min_iou) {
            matches.push_back({tr, det});
            tr_matched[static_cast<std::size_t>(tr)] = true;
            det_matched[static_cast<std::size_t>(det)] = true;
        }
    }
    for (int t = 0; t < n_tr; ++t) {
        if (!tr_matched[static_cast<std::size_t>(t)]) {
            unmatched_tracks.push_back(t);
        }
    }
    for (int d = 0; d < n_det; ++d) {
        if (!det_matched[static_cast<std::size_t>(d)]) {
            unmatched_dets.push_back(d);
        }
    }
}

} // namespace

void KalmanBoxFilter::init(float cx, float cy, float w, float h) noexcept {
    x_ = {cx, cy, w, h, 0.0f, 0.0f, 0.0f, 0.0f};
    for (auto& row : p_) {
        row.fill(0.0f);
    }
    const float ref_h = std::max(h, 0.02f);
    const float std_pos = 2.0f * 0.05f * ref_h;
    const float std_vel = 10.0f * 0.00625f * ref_h;
    p_[0][0] = std_pos * std_pos;
    p_[1][1] = std_pos * std_pos;
    p_[2][2] = std_pos * std_pos;
    p_[3][3] = std_pos * std_pos;
    p_[4][4] = std_vel * std_vel;
    p_[5][5] = std_vel * std_vel;
    p_[6][6] = std_vel * std_vel;
    p_[7][7] = std_vel * std_vel;
}

void KalmanBoxFilter::predict() noexcept {
    // x = F * x (dt = 1.0)
    x_[0] += x_[4];
    x_[1] += x_[5];
    x_[2] = std::max(0.005f, x_[2] + x_[6]);
    x_[3] = std::max(0.005f, x_[3] + x_[7]);

    // F * P * F^T + Q
    std::array<std::array<float, 8>, 8> fp{};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            fp[i][j] = (i < 4) ? (p_[i][j] + p_[i + 4][j]) : p_[i][j];
        }
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            p_[i][j] = (j < 4) ? (fp[i][j] + fp[i][j + 4]) : fp[i][j];
        }
    }

    const float ref_h = std::max(x_[3], 0.02f);
    const float q_pos = (0.05f * ref_h) * (0.05f * ref_h);
    const float q_vel = (0.00625f * ref_h) * (0.00625f * ref_h);
    p_[0][0] += q_pos;
    p_[1][1] += q_pos;
    p_[2][2] += q_pos;
    p_[3][3] += q_pos;
    p_[4][4] += q_vel;
    p_[5][5] += q_vel;
    p_[6][6] += q_vel;
    p_[7][7] += q_vel;
}

void KalmanBoxFilter::update(float cx, float cy, float w, float h) noexcept {
    const std::array<float, 4> z{cx, cy, w, h};
    const float ref_h = std::max(x_[3], 0.02f);
    const float r_pos = (0.05f * ref_h) * (0.05f * ref_h);

    // S = H * P * H^T + R (top-left 4x4 of P + R)
    std::array<std::array<float, 4>, 4> s{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            s[i][j] = p_[i][j];
        }
        s[i][i] += r_pos;
    }

    std::array<std::array<float, 4>, 4> s_inv{};
    if (!invert4x4(s, s_inv)) {
        x_[0] = cx;
        x_[1] = cy;
        x_[2] = w;
        x_[3] = h;
        return;
    }

    // K = P * H^T * S^-1 (8x4)
    std::array<std::array<float, 4>, 8> k{};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            float sum = 0.0f;
            for (int m = 0; m < 4; ++m) {
                sum += p_[i][m] * s_inv[m][j];
            }
            k[i][j] = sum;
        }
    }

    // Innovation y = z - Hx
    std::array<float, 4> y{};
    for (int i = 0; i < 4; ++i) {
        y[i] = z[i] - x_[i];
    }

    // x = x + K * y
    for (int i = 0; i < 8; ++i) {
        float dx = 0.0f;
        for (int j = 0; j < 4; ++j) {
            dx += k[i][j] * y[j];
        }
        x_[i] += dx;
    }
    x_[0] = std::clamp(x_[0], 0.0f, 1.0f);
    x_[1] = std::clamp(x_[1], 0.0f, 1.0f);
    x_[2] = std::clamp(x_[2], 0.005f, 1.0f);
    x_[3] = std::clamp(x_[3], 0.005f, 1.0f);

    // P = P - K * (H * P)
    std::array<std::array<float, 8>, 8> new_p = p_;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            float sub = 0.0f;
            for (int m = 0; m < 4; ++m) {
                sub += k[i][m] * p_[m][j];
            }
            new_p[i][j] -= sub;
        }
    }
    p_ = new_p;
}

ByteTrackMot::ByteTrackMot(const kv260::core::MotConfig& cfg)
    : cfg_(cfg) {
    tracks_.reserve(64);
}

void ByteTrackMot::reset() noexcept {
    tracks_.clear();
    next_track_id_ = 1;
    total_crossings_ = 0;
    class_crossings_ = ClassCounts{};
}

void ByteTrackMot::appendTrailPoint(Track& tr, float cx, float cy) noexcept {
    if (tr.trail_len < kMaxTrailPoints) {
        tr.trail[tr.trail_len][0] = cx;
        tr.trail[tr.trail_len][1] = cy;
        tr.trail_len++;
    } else {
        for (std::size_t i = 1; i < kMaxTrailPoints; ++i) {
            tr.trail[i - 1] = tr.trail[i];
        }
        tr.trail[kMaxTrailPoints - 1][0] = cx;
        tr.trail[kMaxTrailPoints - 1][1] = cy;
    }
}

void ByteTrackMot::checkLineCrossing(Track& tr, float new_cy) noexcept {
    if (!tr.crossed_line) {
        const float line_y = cfg_.counting_line_y;
        const bool crossed_down = (tr.prev_cy < line_y && new_cy >= line_y);
        const bool crossed_up = (tr.prev_cy >= line_y && new_cy < line_y);
        if (tr.hits >= 2 && (crossed_down || crossed_up)) {
            tr.crossed_line = true;
            total_crossings_++;
            accumulateClassCount(class_crossings_, tr.label.data());
        }
    }
    tr.prev_cy = new_cy;
}

void ByteTrackMot::accumulateClassCount(ClassCounts& counts, const char* label) noexcept {
    if (!label) {
        counts.other++;
        return;
    }
    if (std::strcmp(label, "car") == 0) {
        counts.car++;
    } else if (std::strcmp(label, "person") == 0) {
        counts.person++;
    } else if (std::strcmp(label, "bus") == 0) {
        counts.bus++;
    } else if (std::strcmp(label, "bicycle") == 0) {
        counts.bicycle++;
    } else if (std::strcmp(label, "motorbike") == 0) {
        counts.motorbike++;
    } else {
        counts.other++;
    }
}

void ByteTrackMot::emitOutput(MotOutput& out) const noexcept {
    out = MotOutput{};
    out.total_crossings = total_crossings_;
    out.class_crossings = class_crossings_;

    std::uint16_t count = 0;
    std::uint32_t active_cnt = 0;
    for (const auto& tr : tracks_) {
        if (!tr.active) {
            continue;
        }
        active_cnt++;
        accumulateClassCount(out.class_counts, tr.label.data());
        if (count < kMaxDetectionsCap) {
            TrackedBox& tb = out.boxes[count++];
            const float hw = 0.5f * tr.kf.w();
            const float hh = 0.5f * tr.kf.h();
            tb.x_min = std::clamp(tr.kf.cx() - hw, 0.0f, 1.0f);
            tb.y_min = std::clamp(tr.kf.cy() - hh, 0.0f, 1.0f);
            tb.x_max = std::clamp(tr.kf.cx() + hw, 0.0f, 1.0f);
            tb.y_max = std::clamp(tr.kf.cy() + hh, 0.0f, 1.0f);
            tb.confidence = tr.confidence;
            tb.class_id = tr.class_id;
            tb.label = tr.label;
            tb.track_id = tr.id;
            tb.vx = tr.kf.vx();
            tb.vy = tr.kf.vy();
            tb.trail_len = tr.trail_len;
            tb.trail = tr.trail;
            tb.tracked = true;
        }
    }
    out.count = count;
    out.active_tracks = active_cnt;
}

void ByteTrackMot::update(const std::vector<RawDetection>& detections, MotOutput& out) {
    if (!cfg_.enable_bytetrack) {
        out = MotOutput{};
        std::uint16_t n = 0;
        for (const auto& d : detections) {
            if (n >= kMaxDetectionsCap) break;
            TrackedBox& tb = out.boxes[n++];
            tb.x_min = d.x_min;
            tb.y_min = d.y_min;
            tb.x_max = d.x_max;
            tb.y_max = d.y_max;
            tb.confidence = d.confidence;
            tb.class_id = d.class_id;
            tb.label = d.label;
            tb.tracked = false;
            accumulateClassCount(out.class_counts, d.label.data());
        }
        out.count = n;
        out.active_tracks = n;
        out.total_crossings = total_crossings_;
        out.class_crossings = class_crossings_;
        return;
    }

    // 1. Predict all existing tracks
    for (auto& tr : tracks_) {
        tr.kf.predict();
        tr.time_since_update++;
    }

    // 2. Partition detections into High and Low confidence pools
    std::vector<int> high_dets;
    std::vector<int> low_dets;
    high_dets.reserve(detections.size());
    low_dets.reserve(detections.size());
    for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
        if (detections[static_cast<std::size_t>(i)].confidence >= cfg_.track_high_thresh) {
            high_dets.push_back(i);
        } else if (detections[static_cast<std::size_t>(i)].confidence >= cfg_.track_low_thresh) {
            low_dets.push_back(i);
        }
    }

    // Helper to build IoU matrix between a track index subset and a det index subset
    auto buildIoUMat = [&](const std::vector<int>& tr_indices, const std::vector<int>& det_indices) {
        std::vector<std::vector<float>> mat(
            tr_indices.size(), std::vector<float>(det_indices.size(), 0.0f));
        for (std::size_t i = 0; i < tr_indices.size(); ++i) {
            const auto& tr = tracks_[static_cast<std::size_t>(tr_indices[i])];
            const float hw = 0.5f * tr.kf.w();
            const float hh = 0.5f * tr.kf.h();
            const float tx1 = tr.kf.cx() - hw;
            const float ty1 = tr.kf.cy() - hh;
            const float tx2 = tr.kf.cx() + hw;
            const float ty2 = tr.kf.cy() + hh;
            for (std::size_t j = 0; j < det_indices.size(); ++j) {
                const auto& det = detections[static_cast<std::size_t>(det_indices[j])];
                mat[i][j] = computeTrackedIoU(tx1, ty1, tx2, ty2,
                                              det.x_min, det.y_min, det.x_max, det.y_max);
            }
        }
        return mat;
    };

    // 3. Stage 1: Match all tracks against D_high
    std::vector<int> all_tr_idx(tracks_.size());
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        all_tr_idx[i] = static_cast<int>(i);
    }

    std::vector<MatchPair> matches1;
    std::vector<int> unm_tr1;
    std::vector<int> unm_high;
    {
        const auto iou1 = buildIoUMat(all_tr_idx, high_dets);
        solveHungarianMaxIoU(iou1,
                             static_cast<int>(all_tr_idx.size()),
                             static_cast<int>(high_dets.size()),
                             cfg_.match_iou_thresh,
                             matches1, unm_tr1, unm_high);
    }

    auto applyMatch = [&](int tr_idx, int det_idx) {
        auto& tr = tracks_[static_cast<std::size_t>(tr_idx)];
        const auto& det = detections[static_cast<std::size_t>(det_idx)];
        const float cx = 0.5f * (det.x_min + det.x_max);
        const float cy = 0.5f * (det.y_min + det.y_max);
        const float w = std::max(0.005f, det.x_max - det.x_min);
        const float h = std::max(0.005f, det.y_max - det.y_min);
        tr.kf.update(cx, cy, w, h);
        tr.class_id = det.class_id;
        tr.label = det.label;
        tr.confidence = det.confidence;
        tr.time_since_update = 0;
        tr.hits++;
        tr.active = true;
        checkLineCrossing(tr, tr.kf.cy());
        appendTrailPoint(tr, tr.kf.cx(), tr.kf.cy());
    };

    for (const auto& mp : matches1) {
        applyMatch(all_tr_idx[static_cast<std::size_t>(mp.track_idx)],
                   high_dets[static_cast<std::size_t>(mp.det_idx)]);
    }

    // 4. Stage 2: Match remaining previously-active tracks against D_low
    std::vector<int> stage2_tr;
    for (int local_idx : unm_tr1) {
        const int tr_idx = all_tr_idx[static_cast<std::size_t>(local_idx)];
        if (tracks_[static_cast<std::size_t>(tr_idx)].time_since_update <= 2) {
            stage2_tr.push_back(tr_idx);
        }
    }

    std::vector<MatchPair> matches2;
    std::vector<int> unm_tr2;
    std::vector<int> unm_low;
    if (!stage2_tr.empty() && !low_dets.empty()) {
        const auto iou2 = buildIoUMat(stage2_tr, low_dets);
        const float stage2_iou = std::max(0.15f, cfg_.match_iou_thresh);
        solveHungarianMaxIoU(iou2,
                             static_cast<int>(stage2_tr.size()),
                             static_cast<int>(low_dets.size()),
                             stage2_iou,
                             matches2, unm_tr2, unm_low);
        for (const auto& mp : matches2) {
            applyMatch(stage2_tr[static_cast<std::size_t>(mp.track_idx)],
                       low_dets[static_cast<std::size_t>(mp.det_idx)]);
        }
    }

    // 5. Mark unmatched tracks as inactive (Lost) and prune expired
    for (auto& tr : tracks_) {
        if (tr.time_since_update > 0) {
            tr.active = false;
        }
    }
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [&](const Track& tr) {
            return tr.time_since_update > cfg_.max_time_lost;
        }),
        tracks_.end());

    // 6. Spawn new tracks from unmatched D_high
    for (int local_det : unm_high) {
        const auto& det = detections[static_cast<std::size_t>(high_dets[static_cast<std::size_t>(local_det)])];
        const float cx = 0.5f * (det.x_min + det.x_max);
        const float cy = 0.5f * (det.y_min + det.y_max);
        const float w = std::max(0.005f, det.x_max - det.x_min);
        const float h = std::max(0.005f, det.y_max - det.y_min);

        Track tr{};
        tr.id = next_track_id_++;
        tr.kf.init(cx, cy, w, h);
        tr.class_id = det.class_id;
        tr.label = det.label;
        tr.confidence = det.confidence;
        tr.time_since_update = 0;
        tr.hits = 1;
        tr.active = true;
        tr.prev_cy = cy;
        appendTrailPoint(tr, cx, cy);
        tracks_.push_back(tr);
    }

    emitOutput(out);
}

void ByteTrackMot::predictOnly(MotOutput& out) {
    for (auto& tr : tracks_) {
        if (!tr.active) {
            continue;
        }
        tr.kf.predict();
        checkLineCrossing(tr, tr.kf.cy());
        appendTrailPoint(tr, tr.kf.cx(), tr.kf.cy());
    }
    emitOutput(out);
}

} // namespace kv260::processing
