/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#ifndef KV260_OD_MODEL_PACK_H
#define KV260_OD_MODEL_PACK_H

#include <stdint.h>

/*
 * KVOD v2 Binary Model Pack Format (Calibrated 47-Layer MobileNetV1-SSD INT8)
 * Matches scripts/export_ssd_int8_dpu.py exactly (little-endian):
 *   [0x0000 .. 0x0040)  64 bytes   kvod_header_t (<7If8I)
 *   [0x0040 .. 0x01C0) 384 bytes   6 x kvod_head_meta_t (<9I6fI = 64 bytes each)
 *   [0x01C0 .. 0x0D80) 3008 bytes  47 x kv260_od_cmd_t (<16I = 64 bytes each)
 *   [0x0D80 .. EOF)    blob_size   16-byte-aligned W_q / b_q / qmult blob
 */
#define KVOD_MAGIC       0x4B564F44u /* "KVOD" */
#define KVOD_VERSION     2u
#define KVOD_MAX_LAYERS  128u
#define KVOD_MAX_HEADS   16u

typedef struct {
    uint32_t magic;                  /* KVOD_MAGIC */
    uint32_t version;                /* KVOD_VERSION (2) */
    uint32_t cmd_count;              /* 47 */
    uint32_t num_heads;              /* 6 */
    uint32_t input_w;                /* 160, 224, or 300 */
    uint32_t input_h;                /* 160, 224, or 300 */
    uint32_t input_c;                /* 16 (3 BGR + 13 zero-pad) */
    float    input_scale;            /* 1.0 / 127.0 */
    uint32_t ping_offset_words;      /* 0 (0 MiB) */
    uint32_t pong_offset_words;      /* 131072 (2 MiB) */
    uint32_t head_offset_words;      /* 262144 (4 MiB) */
    uint32_t cmd_table_offset_words; /* 294912 (4.5 MiB) */
    uint32_t arena_size_bytes;       /* 4734976 (~4.52 MiB) */
    uint32_t blob_size_bytes;
    uint32_t num_classes;            /* 21 */
    uint32_t reserved;
} kvod_header_t;

typedef struct {
    uint32_t grid_w;
    uint32_t grid_h;
    uint32_t num_anchors;
    uint32_t loc_ch_valid;
    uint32_t loc_ch_padded;
    uint32_t conf_ch_valid;
    uint32_t conf_ch_padded;
    uint32_t loc_offset_words;
    uint32_t conf_offset_words;
    float    loc_scale;
    float    conf_scale;
    float    min_size;
    float    max_size;
    float    aspect_ratio_0;
    float    aspect_ratio_1;
    uint32_t flags;
} kvod_head_meta_t;

#endif /* KV260_OD_MODEL_PACK_H */
