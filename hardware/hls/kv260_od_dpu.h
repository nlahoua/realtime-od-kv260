// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#ifndef KV260_OD_DPU_H
#define KV260_OD_DPU_H

#include <ap_int.h>
#include <stdint.h>

#define DPU_OP_CONV1X1   0u
#define DPU_OP_DWCONV3X3 1u
#define DPU_OP_CONV3X3   2u

#define DPU_RELU_NONE    0u
#define DPU_RELU_STD     1u
#define DPU_RELU_CLIP6   2u

#define DPU_MAX_DW_WIDTH 320u
#define DPU_PW_TILE_PX   512u
#define DPU_MAX_CMDS     128u

void kv260_od_dpu(
    const ap_uint<128> *mem_in,
    ap_uint<128>       *mem_out,
    uint32_t            cmd_offset_words,
    uint32_t            cmd_count,
    uint32_t            op_mode,
    uint32_t            width,
    uint32_t            height,
    uint32_t            in_ch,
    uint32_t            out_ch,
    uint32_t            stride,
    uint32_t            act_offset_words,
    uint32_t            wgt_offset_words,
    uint32_t            bias_offset_words,
    uint32_t            qmult_offset_words,
    uint32_t            out_offset_words,
    uint32_t            shift_bits,
    uint32_t            relu_mode,
    uint32_t            relu6_max,
    volatile uint32_t  *hw_timer,
    uint32_t           *cycle_count
);

#endif /* KV260_OD_DPU_H */
