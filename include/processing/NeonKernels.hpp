#pragma once

#include "od_dpu_hw_regs.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace kv260::processing {

inline constexpr std::uint32_t kKvodMagic = 0x4B564F44U;   // "KVOD"
inline constexpr std::uint32_t kKvodVersion = 2U;
inline constexpr std::size_t kKvodMaxCommands = 128U;
inline constexpr std::size_t kKvodNumClasses = 21U;

struct alignas(4) KvodFileHeader {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t cmd_count;
    std::uint32_t num_heads;
    std::uint32_t input_w;
    std::uint32_t input_h;
    std::uint32_t input_c;
    float input_scale;
    std::uint32_t ping_offset_words;
    std::uint32_t pong_offset_words;
    std::uint32_t head_offset_words;
    std::uint32_t cmd_table_offset_words;
    std::uint32_t arena_size_bytes;
    std::uint32_t blob_size_bytes;
    std::uint32_t num_classes;
    std::uint32_t reserved;
};
static_assert(sizeof(KvodFileHeader) == 64U, "KvodFileHeader must be 64 bytes");

struct alignas(4) KvodHeadMeta {
    std::uint32_t grid_w;
    std::uint32_t grid_h;
    std::uint32_t num_anchors;
    std::uint32_t loc_ch_valid;
    std::uint32_t loc_ch_padded;
    std::uint32_t conf_ch_valid;
    std::uint32_t conf_ch_padded;
    std::uint32_t loc_offset_words;
    std::uint32_t conf_offset_words;
    float loc_scale;
    float conf_scale;
    float min_size;
    float max_size;
    float aspect_ratio_0;
    float aspect_ratio_1;
    std::uint32_t flags;
};
static_assert(sizeof(KvodHeadMeta) == 64U, "KvodHeadMeta must be 64 bytes");
static_assert(sizeof(kv260_od_cmd_t) == 64U, "kv260_od_cmd_t must be 64 bytes");

struct PriorBox {
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

struct RawDetection {
    float x_min = 0.0f;
    float y_min = 0.0f;
    float x_max = 0.0f;
    float y_max = 0.0f;
    float confidence = 0.0f;
    std::uint16_t class_id = 0;
    std::array<char, 24> label{};
};

struct KvodPack {
    bool loaded = false;
    std::string source_path;
    KvodFileHeader header{};
    std::vector<KvodHeadMeta> heads;
    std::vector<kv260_od_cmd_t> cmds;
    std::vector<std::uint8_t> blob;
    std::vector<std::vector<PriorBox>> head_priors;
    std::uint64_t total_macs = 0;
    double total_mops = 0.0;
};

[[nodiscard]] const char* vocClassName(std::uint16_t class_id) noexcept;
[[nodiscard]] const char* cocoClassName(std::uint16_t class_id) noexcept;

bool loadKvodPack(const std::string& path, KvodPack& out_pack, std::string& err_msg);

void buildPriorBoxesForPack(KvodPack& pack);

/// Converts RGB888 [h][w][3] -> NC16HW INT8 [h*w][16] (channels 0..2 = BGR or RGB, 3..15 = 0).
/// Quantizes via round(((px - 127.5f) * 0.007843137f) / input_scale) clamped to [-127, 127].
/// swap_rb=true converts RGB888 -> BGR order (matching Caffe MobileNet-SSD blobFromImage swapRB=false on BGR).
void rgb888ToNc16hwInt8Neon(const std::uint8_t* rgb,
                             std::int8_t* dst_nc16hw,
                             int w,
                             int h,
                             float input_scale,
                             bool swap_rb = true) noexcept;

/// Resizes RGB888 [src_h][src_w][3] -> RGB888 [dst_h][dst_w][3] (bilinear) using NEON or fast scalar.
void resizeRgb888Bilinear(const std::uint8_t* src,
                          int src_w,
                          int src_h,
                          int src_stride,
                          std::uint8_t* dst,
                          int dst_w,
                          int dst_h) noexcept;

/// Decodes all 6 SSD heads (NC16HW INT8) in arena_base, applies softmax over 21 VOC classes,
/// center-size prior decoding, confidence thresholding, and class-aware IoU NMS.
void decodeSsdHeads(const KvodPack& pack,
                    const std::int8_t* arena_base,
                    float confidence_threshold,
                    float nms_iou_threshold,
                    int max_detections,
                    std::vector<RawDetection>& out_detections);

/// Applies class-aware IoU NMS in-place (sorts by descending confidence).
void applyClassAwareNms(std::vector<RawDetection>& candidates,
                        float nms_iou_threshold,
                        int max_detections);

/// Exact 47-layer INT8 CPU execution matching kv260_od_dpu.cpp (quantize_clamp_i8),
/// accelerated with ARM NEON SIMD when available and optional multi-threading.
/// `arena_bytes` must be sized >= pack.header.arena_size_bytes.
void runCpuInt8Reference47(const KvodPack& pack,
                            std::vector<std::int8_t>& arena_bytes,
                            int num_threads = 1);

} // namespace kv260::processing
