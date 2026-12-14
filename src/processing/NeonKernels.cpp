#include "processing/NeonKernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace kv260::processing {

namespace {

constexpr const char* kVocLabels[21] = {
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
};

constexpr const char* kCocoLabels[80] = {
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
    "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

inline void copyLabel24(std::array<char, 24>& dst, const char* src) noexcept {
    std::memset(dst.data(), 0, dst.size());
    if (!src) {
        return;
    }
    const std::size_t n = std::min<std::size_t>(dst.size() - 1U, std::strlen(src));
    std::memcpy(dst.data(), src, n);
}

inline float boxIoU(const RawDetection& a, const RawDetection& b) noexcept {
    const float ix1 = std::max(a.x_min, b.x_min);
    const float iy1 = std::max(a.y_min, b.y_min);
    const float ix2 = std::min(a.x_max, b.x_max);
    const float iy2 = std::min(a.y_max, b.y_max);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float area_a = std::max(0.0f, a.x_max - a.x_min) * std::max(0.0f, a.y_max - a.y_min);
    const float area_b = std::max(0.0f, b.x_max - b.x_min) * std::max(0.0f, b.y_max - b.y_min);
    const float denom = area_a + area_b - inter;
    return (denom > 1e-6f) ? (inter / denom) : 0.0f;
}

// Bit-exact match with kv260_od_dpu.cpp::quantize_clamp_i8
inline std::int8_t quantizeClampI8(std::int32_t acc,
                                   std::int32_t bias,
                                   std::uint16_t qmult,
                                   std::uint32_t shift_bits,
                                   std::uint32_t relu_mode,
                                   std::int32_t relu6_max) noexcept {
    const std::int64_t sum = static_cast<std::int64_t>(acc) + static_cast<std::int64_t>(bias);
    const std::int64_t prod = sum * static_cast<std::int64_t>(qmult);
    const std::int64_t rnd = (shift_bits > 0U) ? (static_cast<std::int64_t>(1) << (shift_bits - 1U)) : 0;
    std::int64_t q = (shift_bits > 0U) ? ((prod + rnd) >> shift_bits) : prod;
    const std::int32_t lo = (relu_mode == KV260_OD_RELU_NONE) ? -128 : 0;
    const std::int32_t hi = (relu_mode == KV260_OD_RELU_CLIP6 && relu6_max > 0 && relu6_max < 127)
                                ? relu6_max
                                : 127;
    if (q < static_cast<std::int64_t>(lo)) q = static_cast<std::int64_t>(lo);
    if (q > static_cast<std::int64_t>(hi)) q = static_cast<std::int64_t>(hi);
    return static_cast<std::int8_t>(q);
}

inline std::int32_t dot16Scalar(const std::int8_t* a, const std::int8_t* w) noexcept {
#ifdef __ARM_NEON
#ifdef __ARM_FEATURE_DOTPROD
    int8x16_t va = vld1q_s8(a);
    int8x16_t vw = vld1q_s8(w);
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, va, vw);
    return vaddvq_s32(acc);
#else
    int8x16_t va = vld1q_s8(a);
    int8x16_t vw = vld1q_s8(w);
    int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vw));
    int16x8_t p_hi = vmull_high_s8(va, vw);
    int32x4_t s32 = vpaddlq_s16(p_lo);
    s32 = vpadalq_s16(s32, p_hi);
    return vaddvq_s32(s32);
#endif
#else
    std::int32_t sum = 0;
    for (int i = 0; i < 16; ++i) {
        sum += static_cast<std::int32_t>(a[i]) * static_cast<std::int32_t>(w[i]);
    }
    return sum;
#endif
}

void execConv1x1Or3x3Range(const kv260_od_cmd_t& cmd,
                           const std::int8_t* mem_base,
                           std::int8_t* mem_out,
                           const std::uint8_t* blob_base,
                           std::uint32_t ocg_begin,
                           std::uint32_t ocg_end) noexcept {
    const bool is_3x3 = (cmd.op_mode == KV260_OD_OP_CONV3X3);
    const std::uint32_t eff_stride = (is_3x3 && cmd.stride >= 2U) ? 2U : 1U;
    const std::uint32_t out_w = (eff_stride == 2U) ? ((cmd.width + 1U) >> 1) : cmd.width;
    const std::uint32_t out_h = (eff_stride == 2U) ? ((cmd.height + 1U) >> 1) : cmd.height;
    const std::uint32_t in_pix = cmd.width * cmd.height;
    const std::uint32_t out_pix = out_w * out_h;
    const std::uint32_t in_cg = cmd.in_ch >> 4;
    const std::uint32_t k_cnt = is_3x3 ? 9U : 1U;

    const auto* bias_all = reinterpret_cast<const std::int32_t*>(blob_base + cmd.bias_offset_words * 16U);
    const auto* qmult_all = reinterpret_cast<const std::uint16_t*>(blob_base + cmd.qmult_offset_words * 16U);
    const auto* wgt_all = reinterpret_cast<const std::int8_t*>(blob_base + cmd.wgt_offset_words * 16U);
    const std::int8_t* act_base = mem_base + cmd.act_offset_words * 16U;
    std::int8_t* out_base = mem_out + cmd.out_offset_words * 16U;

    std::vector<std::int32_t> acc(static_cast<std::size_t>(out_pix) * 16U, 0);

    for (std::uint32_t ocg = ocg_begin; ocg < ocg_end; ++ocg) {
        std::fill(acc.begin(), acc.end(), 0);
        const std::int32_t* bias = bias_all + ocg * 16U;
        const std::uint16_t* qmult = qmult_all + ocg * 16U;

        for (std::uint32_t icg = 0U; icg < in_cg; ++icg) {
            const std::int8_t* in_cg_ptr = act_base + static_cast<std::size_t>(icg) * in_pix * 16U;

            for (std::uint32_t k = 0U; k < k_cnt; ++k) {
                const std::uint32_t ky = is_3x3 ? (k / 3U) : 0U;
                const std::uint32_t kx = is_3x3 ? (k - ky * 3U) : 0U;
                const std::int8_t* w_block = wgt_all +
                    (static_cast<std::size_t>(ocg) * in_cg * k_cnt + icg * k_cnt + k) * 256U;

                if (!is_3x3) {
                    for (std::uint32_t p = 0U; p < out_pix; ++p) {
                        const std::int8_t* a_vec = in_cg_ptr + p * 16U;
                        std::int32_t* acc_p = acc.data() + p * 16U;
                        for (std::uint32_t co = 0U; co < 16U; ++co) {
                            acc_p[co] += dot16Scalar(a_vec, w_block + co * 16U);
                        }
                    }
                } else {
                    for (std::uint32_t oy = 0U; oy < out_h; ++oy) {
                        const std::int32_t iy = static_cast<std::int32_t>(oy * eff_stride + ky) - 1;
                        if (iy < 0 || iy >= static_cast<std::int32_t>(cmd.height)) {
                            continue;
                        }
                        for (std::uint32_t ox = 0U; ox < out_w; ++ox) {
                            const std::int32_t ix = static_cast<std::int32_t>(ox * eff_stride + kx) - 1;
                            if (ix < 0 || ix >= static_cast<std::int32_t>(cmd.width)) {
                                continue;
                            }
                            const std::uint32_t p = oy * out_w + ox;
                            const std::int8_t* a_vec = in_cg_ptr +
                                (static_cast<std::size_t>(iy) * cmd.width + static_cast<std::size_t>(ix)) * 16U;
                            std::int32_t* acc_p = acc.data() + p * 16U;
                            for (std::uint32_t co = 0U; co < 16U; ++co) {
                                acc_p[co] += dot16Scalar(a_vec, w_block + co * 16U);
                            }
                        }
                    }
                }
            }
        }

        std::int8_t* o_cg_ptr = out_base + static_cast<std::size_t>(ocg) * out_pix * 16U;
        for (std::uint32_t p = 0U; p < out_pix; ++p) {
            const std::int32_t* acc_p = acc.data() + p * 16U;
            std::int8_t* o_p = o_cg_ptr + p * 16U;
            for (std::uint32_t co = 0U; co < 16U; ++co) {
                o_p[co] = quantizeClampI8(
                    acc_p[co], bias[co], qmult[co], cmd.shift_bits, cmd.relu_mode,
                    static_cast<std::int32_t>(cmd.relu6_max));
            }
        }
    }
}

void execDwConv3x3Range(const kv260_od_cmd_t& cmd,
                        const std::int8_t* mem_base,
                        std::int8_t* mem_out,
                        const std::uint8_t* blob_base,
                        std::uint32_t cg_begin,
                        std::uint32_t cg_end) noexcept {
    const std::uint32_t eff_stride = (cmd.stride >= 2U) ? 2U : 1U;
    const std::uint32_t out_w = (eff_stride == 2U) ? ((cmd.width + 1U) >> 1) : cmd.width;
    const std::uint32_t out_h = (eff_stride == 2U) ? ((cmd.height + 1U) >> 1) : cmd.height;
    const std::uint32_t in_pix = cmd.width * cmd.height;
    const std::uint32_t out_pix = out_w * out_h;

    const auto* bias_all = reinterpret_cast<const std::int32_t*>(blob_base + cmd.bias_offset_words * 16U);
    const auto* qmult_all = reinterpret_cast<const std::uint16_t*>(blob_base + cmd.qmult_offset_words * 16U);
    const auto* wgt_all = reinterpret_cast<const std::int8_t*>(blob_base + cmd.wgt_offset_words * 16U);
    const std::int8_t* act_base = mem_base + cmd.act_offset_words * 16U;
    std::int8_t* out_base = mem_out + cmd.out_offset_words * 16U;

    for (std::uint32_t cg = cg_begin; cg < cg_end; ++cg) {
        const std::int8_t* w_cg = wgt_all + static_cast<std::size_t>(cg) * 9U * 16U;
        const std::int32_t* bias = bias_all + cg * 16U;
        const std::uint16_t* qmult = qmult_all + cg * 16U;
        const std::int8_t* in_cg = act_base + static_cast<std::size_t>(cg) * in_pix * 16U;
        std::int8_t* out_cg = out_base + static_cast<std::size_t>(cg) * out_pix * 16U;

        for (std::uint32_t oy = 0U; oy < out_h; ++oy) {
            const std::int32_t iy0 = static_cast<std::int32_t>(oy * eff_stride) - 1;
            for (std::uint32_t ox = 0U; ox < out_w; ++ox) {
                const std::int32_t ix0 = static_cast<std::int32_t>(ox * eff_stride) - 1;

#ifdef __ARM_NEON
                int32x4_t acc0 = vdupq_n_s32(0);
                int32x4_t acc1 = vdupq_n_s32(0);
                int32x4_t acc2 = vdupq_n_s32(0);
                int32x4_t acc3 = vdupq_n_s32(0);

                for (int ky = 0; ky < 3; ++ky) {
                    const std::int32_t iy = iy0 + ky;
                    if (iy < 0 || iy >= static_cast<std::int32_t>(cmd.height)) {
                        continue;
                    }
                    for (int kx = 0; kx < 3; ++kx) {
                        const std::int32_t ix = ix0 + kx;
                        if (ix < 0 || ix >= static_cast<std::int32_t>(cmd.width)) {
                            continue;
                        }
                        const std::int8_t* av = in_cg +
                            (static_cast<std::size_t>(iy) * cmd.width + static_cast<std::size_t>(ix)) * 16U;
                        const std::int8_t* wv = w_cg + (ky * 3 + kx) * 16;
                        int8x16_t a16 = vld1q_s8(av);
                        int8x16_t w16 = vld1q_s8(wv);
                        int16x8_t p_lo = vmull_s8(vget_low_s8(a16), vget_low_s8(w16));
                        int16x8_t p_hi = vmull_high_s8(a16, w16);
                        acc0 = vaddw_s16(acc0, vget_low_s16(p_lo));
                        acc1 = vaddw_high_s16(acc1, p_lo);
                        acc2 = vaddw_s16(acc2, vget_low_s16(p_hi));
                        acc3 = vaddw_high_s16(acc3, p_hi);
                    }
                }
                std::int32_t acc[16];
                vst1q_s32(acc + 0, acc0);
                vst1q_s32(acc + 4, acc1);
                vst1q_s32(acc + 8, acc2);
                vst1q_s32(acc + 12, acc3);
#else
                std::int32_t acc[16]{};
                for (int ky = 0; ky < 3; ++ky) {
                    const std::int32_t iy = iy0 + ky;
                    if (iy < 0 || iy >= static_cast<std::int32_t>(cmd.height)) {
                        continue;
                    }
                    for (int kx = 0; kx < 3; ++kx) {
                        const std::int32_t ix = ix0 + kx;
                        if (ix < 0 || ix >= static_cast<std::int32_t>(cmd.width)) {
                            continue;
                        }
                        const std::int8_t* av = in_cg +
                            (static_cast<std::size_t>(iy) * cmd.width + static_cast<std::size_t>(ix)) * 16U;
                        const std::int8_t* wv = w_cg + (ky * 3 + kx) * 16;
                        for (int c = 0; c < 16; ++c) {
                            acc[c] += static_cast<std::int32_t>(av[c]) * static_cast<std::int32_t>(wv[c]);
                        }
                    }
                }
#endif
                std::int8_t* o_p = out_cg + (static_cast<std::size_t>(oy) * out_w + ox) * 16U;
                for (int c = 0; c < 16; ++c) {
                    o_p[c] = quantizeClampI8(
                        acc[c], bias[c], qmult[c], cmd.shift_bits, cmd.relu_mode,
                        static_cast<std::int32_t>(cmd.relu6_max));
                }
            }
        }
    }
}

} // namespace

const char* vocClassName(std::uint16_t class_id) noexcept {
    return (class_id < 21U) ? kVocLabels[class_id] : "object";
}

const char* cocoClassName(std::uint16_t class_id) noexcept {
    return (class_id < 80U) ? kCocoLabels[class_id] : "object";
}

bool loadKvodPack(const std::string& path, KvodPack& out_pack, std::string& err_msg) {
    out_pack = KvodPack{};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        err_msg = "Failed to open KVOD pack: " + path;
        return false;
    }
    const std::streamsize file_sz = ifs.tellg();
    if (file_sz < static_cast<std::streamsize>(sizeof(KvodFileHeader))) {
        err_msg = "KVOD pack too small: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);

    KvodFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != kKvodMagic || hdr.version != kKvodVersion) {
        err_msg = "Invalid KVOD v2 magic/version in: " + path;
        return false;
    }
    if (hdr.cmd_count == 0U || hdr.cmd_count > kKvodMaxCommands || hdr.num_heads == 0U || hdr.num_heads > 16U) {
        err_msg = "Invalid cmd_count or num_heads in: " + path;
        return false;
    }
    if (hdr.input_w == 0U || hdr.input_h == 0U || hdr.arena_size_bytes == 0U) {
        err_msg = "Invalid input dimensions or arena size in: " + path;
        return false;
    }

    const std::size_t expected_sz = sizeof(KvodFileHeader) +
                                  static_cast<std::size_t>(hdr.num_heads) * sizeof(KvodHeadMeta) +
                                  static_cast<std::size_t>(hdr.cmd_count) * sizeof(kv260_od_cmd_t) +
                                  static_cast<std::size_t>(hdr.blob_size_bytes);
    if (static_cast<std::size_t>(file_sz) < expected_sz) {
        err_msg = "Truncated KVOD pack: " + path;
        return false;
    }

    out_pack.header = hdr;
    out_pack.source_path = path;
    out_pack.heads.resize(hdr.num_heads);
    out_pack.cmds.resize(hdr.cmd_count);
    out_pack.blob.resize(hdr.blob_size_bytes);

    ifs.read(reinterpret_cast<char*>(out_pack.heads.data()),
             static_cast<std::streamsize>(out_pack.heads.size() * sizeof(KvodHeadMeta)));
    ifs.read(reinterpret_cast<char*>(out_pack.cmds.data()),
             static_cast<std::streamsize>(out_pack.cmds.size() * sizeof(kv260_od_cmd_t)));
    if (hdr.blob_size_bytes > 0U) {
        ifs.read(reinterpret_cast<char*>(out_pack.blob.data()),
                 static_cast<std::streamsize>(hdr.blob_size_bytes));
    }
    if (!ifs) {
        err_msg = "Failed reading KVOD payload: " + path;
        return false;
    }

    std::uint64_t macs = 0;
    for (const auto& c : out_pack.cmds) {
        const std::uint32_t eff_s = (c.op_mode != KV260_OD_OP_CONV1X1 && c.stride >= 2U) ? 2U : 1U;
        const std::uint32_t ow = (eff_s == 2U) ? ((c.width + 1U) >> 1) : c.width;
        const std::uint32_t oh = (eff_s == 2U) ? ((c.height + 1U) >> 1) : c.height;
        if (c.op_mode == KV260_OD_OP_CONV1X1) {
            macs += static_cast<std::uint64_t>(ow) * oh * c.in_ch * c.out_ch;
        } else if (c.op_mode == KV260_OD_OP_DWCONV3X3) {
            macs += static_cast<std::uint64_t>(ow) * oh * c.in_ch * 9ULL;
        } else {
            macs += static_cast<std::uint64_t>(ow) * oh * c.in_ch * c.out_ch * 9ULL;
        }
    }
    out_pack.total_macs = macs;
    out_pack.total_mops = 2.0 * static_cast<double>(macs) * 1e-6;
    buildPriorBoxesForPack(out_pack);
    out_pack.loaded = true;
    return true;
}

void buildPriorBoxesForPack(KvodPack& pack) {
    // MobileNet-SSD PriorBox min_size/max_size in mobilenet_ssd.prototxt are calibrated
    // relative to the 300x300 canonical SSD reference grid.
    constexpr float kCanonicalDim = 300.0f;
    pack.head_priors.clear();
    pack.head_priors.resize(pack.heads.size());

    for (std::size_t h_idx = 0; h_idx < pack.heads.size(); ++h_idx) {
        const auto& hm = pack.heads[h_idx];
        auto& priors = pack.head_priors[h_idx];
        const std::size_t total = static_cast<std::size_t>(hm.grid_w) * hm.grid_h * hm.num_anchors;
        priors.reserve(total);

        const bool flip = (hm.flags & 1U) != 0U;
        const float min_norm = hm.min_size / kCanonicalDim;
        const float max_norm = (hm.max_size > 0.0f) ? (hm.max_size / kCanonicalDim) : 0.0f;

        for (std::uint32_t gy = 0; gy < hm.grid_h; ++gy) {
            const float cy = (static_cast<float>(gy) + 0.5f) / static_cast<float>(hm.grid_h);
            for (std::uint32_t gx = 0; gx < hm.grid_w; ++gx) {
                const float cx = (static_cast<float>(gx) + 0.5f) / static_cast<float>(hm.grid_w);

                // 1. First prior: aspect ratio 1.0, size = min_size
                priors.push_back(PriorBox{cx, cy, min_norm, min_norm});

                // 2. Second prior: sqrt(min_size * max_size)
                if (max_norm > 0.0f) {
                    const float s_mid = std::sqrt(min_norm * max_norm);
                    priors.push_back(PriorBox{cx, cy, s_mid, s_mid});
                }

                // 3. Aspect ratios (2.0, 3.0) with optional flip
                const std::array<float, 2> ars{hm.aspect_ratio_0, hm.aspect_ratio_1};
                for (float ar : ars) {
                    if (ar <= 0.0f || std::abs(ar - 1.0f) < 1e-4f) {
                        continue;
                    }
                    const float sr = std::sqrt(ar);
                    priors.push_back(PriorBox{cx, cy, min_norm * sr, min_norm / sr});
                    if (flip) {
                        priors.push_back(PriorBox{cx, cy, min_norm / sr, min_norm * sr});
                    }
                }
            }
        }
    }
}

void rgb888ToNc16hwInt8Neon(const std::uint8_t* rgb,
                             std::int8_t* dst_nc16hw,
                             int w,
                             int h,
                             float input_scale,
                             bool swap_rb) noexcept {
    if (!rgb || !dst_nc16hw || w <= 0 || h <= 0) {
        return;
    }
    const float inv_scale = 0.00784313725f / std::max(input_scale, 1e-12f);
    const std::size_t n_pix = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);

    std::array<std::int8_t, 256> lut{};
    for (int v = 0; v < 256; ++v) {
        const float q = std::round((static_cast<float>(v) - 127.5f) * inv_scale);
        lut[static_cast<std::size_t>(v)] = static_cast<std::int8_t>(std::clamp(q, -127.0f, 127.0f));
    }

    std::size_t p = 0;

#ifdef __ARM_NEON
    const float32x4_t v_mean = vdupq_n_f32(127.5f);
    const float32x4_t v_scale = vdupq_n_f32(inv_scale);
    const int8x16_t v_min = vdupq_n_s8(-127);
    const int8x16_t v_max = vdupq_n_s8(127);
    const int8x16_t v_zero = vdupq_n_s8(0);

    auto quant16 = [&](uint8x16_t u8v) -> int8x16_t {
        uint16x8_t u16_lo = vmovl_u8(vget_low_u8(u8v));
        uint16x8_t u16_hi = vmovl_high_u8(u8v);

        float32x4_t f0 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo))), v_mean), v_scale);
        float32x4_t f1 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(u16_lo)), v_mean), v_scale);
        float32x4_t f2 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi))), v_mean), v_scale);
        float32x4_t f3 = vmulq_f32(vsubq_f32(vcvtq_f32_u32(vmovl_high_u16(u16_hi)), v_mean), v_scale);

        int16x8_t s16_lo = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(f0)), vqmovn_s32(vcvtnq_s32_f32(f1)));
        int16x8_t s16_hi = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(f2)), vqmovn_s32(vcvtnq_s32_f32(f3)));
        int8x16_t q8 = vcombine_s8(vqmovn_s16(s16_lo), vqmovn_s16(s16_hi));
        return vminq_s8(vmaxq_s8(q8, v_min), v_max);
    };

    std::int8_t buf_c0[16];
    std::int8_t buf_c1[16];
    std::int8_t buf_c2[16];

    for (; p + 16U <= n_pix; p += 16U) {
        const uint8x16x3_t rgb_v = vld3q_u8(rgb + p * 3U);
        const uint8x16_t src0 = swap_rb ? rgb_v.val[2] : rgb_v.val[0];
        const uint8x16_t src1 = rgb_v.val[1];
        const uint8x16_t src2 = swap_rb ? rgb_v.val[0] : rgb_v.val[2];

        vst1q_s8(buf_c0, quant16(src0));
        vst1q_s8(buf_c1, quant16(src1));
        vst1q_s8(buf_c2, quant16(src2));

        std::int8_t* dst = dst_nc16hw + p * 16U;
        for (std::size_t k = 0; k < 16U; ++k) {
            std::int8_t* word = dst + k * 16U;
            vst1q_s8(word, v_zero);
            word[0] = buf_c0[k];
            word[1] = buf_c1[k];
            word[2] = buf_c2[k];
        }
    }
#endif

    for (; p < n_pix; ++p) {
        std::int8_t* word = dst_nc16hw + p * 16U;
        std::memset(word, 0, 16U);
        const std::uint8_t r = rgb[p * 3U + 0U];
        const std::uint8_t g = rgb[p * 3U + 1U];
        const std::uint8_t b = rgb[p * 3U + 2U];
        word[0] = lut[swap_rb ? b : r];
        word[1] = lut[g];
        word[2] = lut[swap_rb ? r : b];
    }
}

void resizeRgb888Bilinear(const std::uint8_t* src,
                          int src_w,
                          int src_h,
                          int src_stride,
                          std::uint8_t* dst,
                          int dst_w,
                          int dst_h) noexcept {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }
    if (src_w == dst_w && src_h == dst_h && src_stride == dst_w * 3) {
        std::memcpy(dst, src, static_cast<std::size_t>(dst_w) * dst_h * 3U);
        return;
    }

    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        const float fy = std::clamp((static_cast<float>(dy) + 0.5f) * scale_y - 0.5f,
                                    0.0f, static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy = fy - static_cast<float>(y0);
        const std::uint8_t* row0 = src + static_cast<std::size_t>(y0) * static_cast<std::size_t>(src_stride);
        const std::uint8_t* row1 = src + static_cast<std::size_t>(y1) * static_cast<std::size_t>(src_stride);
        std::uint8_t* dst_row = dst + static_cast<std::size_t>(dy) * static_cast<std::size_t>(dst_w) * 3U;

        for (int dx = 0; dx < dst_w; ++dx) {
            const float fx = std::clamp((static_cast<float>(dx) + 0.5f) * scale_x - 0.5f,
                                        0.0f, static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx = fx - static_cast<float>(x0);
            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w01 = wx * (1.0f - wy);
            const float w10 = (1.0f - wx) * wy;
            const float w11 = wx * wy;

            const std::uint8_t* p00 = row0 + x0 * 3;
            const std::uint8_t* p01 = row0 + x1 * 3;
            const std::uint8_t* p10 = row1 + x0 * 3;
            const std::uint8_t* p11 = row1 + x1 * 3;
            std::uint8_t* out = dst_row + dx * 3;

            for (int c = 0; c < 3; ++c) {
                const float val = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                out[c] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
            }
        }
    }
}

void applyClassAwareNms(std::vector<RawDetection>& candidates,
                        float nms_iou_threshold,
                        int max_detections) {
    std::sort(candidates.begin(), candidates.end(), [](const RawDetection& a, const RawDetection& b) {
        return a.confidence > b.confidence;
    });

    std::vector<bool> suppressed(candidates.size(), false);
    std::vector<RawDetection> kept;
    const std::size_t limit = static_cast<std::size_t>(std::max(0, max_detections));
    kept.reserve(std::min(candidates.size(), limit));

    for (std::size_t i = 0; i < candidates.size() && kept.size() < limit; ++i) {
        if (suppressed[i]) {
            continue;
        }
        const RawDetection& box = candidates[i];
        kept.push_back(box);
        for (std::size_t j = i + 1U; j < candidates.size(); ++j) {
            if (!suppressed[j] && candidates[j].class_id == box.class_id &&
                boxIoU(box, candidates[j]) > nms_iou_threshold) {
                suppressed[j] = true;
            }
        }
    }
    candidates.swap(kept);
}

void decodeSsdHeads(const KvodPack& pack,
                    const std::int8_t* arena_base,
                    float confidence_threshold,
                    float nms_iou_threshold,
                    int max_detections,
                    std::vector<RawDetection>& out_detections) {
    out_detections.clear();
    if (!pack.loaded || !arena_base) {
        return;
    }

    const std::uint32_t num_classes = pack.header.num_classes;
    if (num_classes < 2U || num_classes > kKvodNumClasses) {
        return;
    }

    std::array<float, kKvodNumClasses> probs{};
    std::vector<RawDetection> candidates;
    candidates.reserve(64);

    for (std::size_t h_idx = 0; h_idx < pack.heads.size(); ++h_idx) {
        const auto& hm = pack.heads[h_idx];
        const auto& priors = pack.head_priors[h_idx];
        const std::uint32_t gw = hm.grid_w;
        const std::uint32_t gh = hm.grid_h;
        const std::uint32_t npix = gw * gh;
        const std::int8_t* loc_base = arena_base + static_cast<std::size_t>(hm.loc_offset_words) * 16U;
        const std::int8_t* conf_base = arena_base + static_cast<std::size_t>(hm.conf_offset_words) * 16U;

        auto readNc16hw = [npix](const std::int8_t* base, std::uint32_t pix, std::uint32_t ch) -> std::int8_t {
            const std::uint32_t cg = ch >> 4;
            const std::uint32_t lane = ch & 15U;
            return base[(static_cast<std::size_t>(cg) * npix + pix) * 16U + lane];
        };

        std::size_t prior_idx = 0;
        for (std::uint32_t gy = 0; gy < gh; ++gy) {
            for (std::uint32_t gx = 0; gx < gw; ++gx) {
                const std::uint32_t pix = gy * gw + gx;
                for (std::uint32_t a = 0; a < hm.num_anchors; ++a, ++prior_idx) {
                    if (prior_idx >= priors.size()) {
                        break;
                    }

                    const std::uint32_t conf_ch0 = a * num_classes;
                    float max_logit = -1e9f;
                    for (std::uint32_t c = 0; c < num_classes; ++c) {
                        const float v = static_cast<float>(readNc16hw(conf_base, pix, conf_ch0 + c)) * hm.conf_scale;
                        probs[c] = v;
                        if (v > max_logit) {
                            max_logit = v;
                        }
                    }

                    float sum_exp = 0.0f;
                    for (std::uint32_t c = 0; c < num_classes; ++c) {
                        probs[c] = std::exp(probs[c] - max_logit);
                        sum_exp += probs[c];
                    }
                    const float inv_sum = (sum_exp > 1e-9f) ? (1.0f / sum_exp) : 0.0f;

                    // Check if any foreground class clears confidence_threshold before decoding box
                    bool any_fg = false;
                    for (std::uint32_t c = 1; c < num_classes; ++c) {
                        probs[c] *= inv_sum;
                        if (probs[c] >= confidence_threshold) {
                            any_fg = true;
                        }
                    }
                    if (!any_fg) {
                        continue;
                    }

                    const std::uint32_t loc_ch0 = a * 4U;
                    const float dx = static_cast<float>(readNc16hw(loc_base, pix, loc_ch0 + 0U)) * hm.loc_scale;
                    const float dy = static_cast<float>(readNc16hw(loc_base, pix, loc_ch0 + 1U)) * hm.loc_scale;
                    const float dw = static_cast<float>(readNc16hw(loc_base, pix, loc_ch0 + 2U)) * hm.loc_scale;
                    const float dh = static_cast<float>(readNc16hw(loc_base, pix, loc_ch0 + 3U)) * hm.loc_scale;

                    const PriorBox& pr = priors[prior_idx];
                    const float cx = pr.cx + dx * 0.1f * pr.w;
                    const float cy = pr.cy + dy * 0.1f * pr.h;
                    const float bw = pr.w * std::exp(std::clamp(dw * 0.2f, -8.0f, 8.0f));
                    const float bh = pr.h * std::exp(std::clamp(dh * 0.2f, -8.0f, 8.0f));

                    const float x1 = std::clamp(cx - 0.5f * bw, 0.0f, 1.0f);
                    const float y1 = std::clamp(cy - 0.5f * bh, 0.0f, 1.0f);
                    const float x2 = std::clamp(cx + 0.5f * bw, 0.0f, 1.0f);
                    const float y2 = std::clamp(cy + 0.5f * bh, 0.0f, 1.0f);
                    if (x2 <= x1 || y2 <= y1) {
                        continue;
                    }

                    for (std::uint32_t c = 1; c < num_classes; ++c) {
                        if (probs[c] < confidence_threshold) {
                            continue;
                        }
                        RawDetection det{};
                        det.x_min = x1;
                        det.y_min = y1;
                        det.x_max = x2;
                        det.y_max = y2;
                        det.confidence = probs[c];
                        det.class_id = static_cast<std::uint16_t>(c);
                        copyLabel24(det.label, vocClassName(det.class_id));
                        candidates.push_back(det);
                    }
                }
            }
        }
    }

    applyClassAwareNms(candidates, nms_iou_threshold, max_detections);
    out_detections.swap(candidates);
}

void runCpuInt8Reference47(const KvodPack& pack,
                            std::vector<std::int8_t>& arena_bytes,
                            int num_threads) {
    if (!pack.loaded || arena_bytes.size() < pack.header.arena_size_bytes) {
        return;
    }

    const std::int8_t* mem_in = arena_bytes.data();
    std::int8_t* mem_out = arena_bytes.data();
    const std::uint8_t* blob = pack.blob.data();
    const int eff_threads = std::max(1, num_threads);

    for (const auto& cmd : pack.cmds) {
        if (cmd.op_mode == KV260_OD_OP_DWCONV3X3) {
            const std::uint32_t n_cg = cmd.in_ch >> 4;
            if (eff_threads <= 1 || n_cg < 2U) {
                execDwConv3x3Range(cmd, mem_in, mem_out, blob, 0U, n_cg);
            } else {
                const std::uint32_t n_workers = std::min<std::uint32_t>(static_cast<std::uint32_t>(eff_threads), n_cg);
                std::vector<std::thread> workers;
                workers.reserve(n_workers - 1U);
                for (std::uint32_t t = 0; t < n_workers - 1U; ++t) {
                    const std::uint32_t b = (n_cg * t) / n_workers;
                    const std::uint32_t e = (n_cg * (t + 1U)) / n_workers;
                    workers.emplace_back([&, b, e, t]() {
#ifdef __linux__
                        cpu_set_t cpuset;
                        CPU_ZERO(&cpuset);
                        const int target_cpu = (t == 0U) ? 0 : static_cast<int>(t + 1U);
                        CPU_SET(target_cpu % 4, &cpuset);
                        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
                        (void)t;
#endif
                        execDwConv3x3Range(cmd, mem_in, mem_out, blob, b, e);
                    });
                }
                const std::uint32_t b_last = (n_cg * (n_workers - 1U)) / n_workers;
                execDwConv3x3Range(cmd, mem_in, mem_out, blob, b_last, n_cg);
                for (auto& w : workers) {
                    w.join();
                }
            }
        } else {
            const std::uint32_t out_cg = cmd.out_ch >> 4;
            if (eff_threads <= 1 || out_cg < 2U) {
                execConv1x1Or3x3Range(cmd, mem_in, mem_out, blob, 0U, out_cg);
            } else {
                const std::uint32_t n_workers = std::min<std::uint32_t>(static_cast<std::uint32_t>(eff_threads), out_cg);
                std::vector<std::thread> workers;
                workers.reserve(n_workers - 1U);
                for (std::uint32_t t = 0; t < n_workers - 1U; ++t) {
                    const std::uint32_t b = (out_cg * t) / n_workers;
                    const std::uint32_t e = (out_cg * (t + 1U)) / n_workers;
                    workers.emplace_back([&, b, e, t]() {
#ifdef __linux__
                        cpu_set_t cpuset;
                        CPU_ZERO(&cpuset);
                        const int target_cpu = (t == 0U) ? 0 : static_cast<int>(t + 1U);
                        CPU_SET(target_cpu % 4, &cpuset);
                        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
                        (void)t;
#endif
                        execConv1x1Or3x3Range(cmd, mem_in, mem_out, blob, b, e);
                    });
                }
                const std::uint32_t b_last = (out_cg * (n_workers - 1U)) / n_workers;
                execConv1x1Or3x3Range(cmd, mem_in, mem_out, blob, b_last, out_cg);
                for (auto& w : workers) {
                    w.join();
                }
            }
        }
    }
}

} // namespace kv260::processing
