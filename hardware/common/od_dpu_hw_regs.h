#ifndef KV260_OD_DPU_HW_REGS_H
#define KV260_OD_DPU_HW_REGS_H

/* Register map for kv260_od_dpu v2 (Vitis HLS s_axilite bundle=control) */
#define KV260_OD_REG_AP_CTRL            0x00u
#define KV260_OD_REG_GIE                0x04u
#define KV260_OD_REG_IER                0x08u
#define KV260_OD_REG_ISR                0x0Cu
#define KV260_OD_REG_MEM_IN_LO          0x10u
#define KV260_OD_REG_MEM_IN_HI          0x14u
#define KV260_OD_REG_MEM_OUT_LO         0x1Cu
#define KV260_OD_REG_MEM_OUT_HI         0x20u
#define KV260_OD_REG_CMD_OFFSET_WORDS   0x28u
#define KV260_OD_REG_CMD_COUNT          0x30u
#define KV260_OD_REG_OP_MODE            0x38u
#define KV260_OD_REG_WIDTH              0x40u
#define KV260_OD_REG_HEIGHT             0x48u
#define KV260_OD_REG_IN_CH              0x50u
#define KV260_OD_REG_OUT_CH             0x58u
#define KV260_OD_REG_STRIDE             0x60u
#define KV260_OD_REG_ACT_OFFSET_WORDS   0x68u
#define KV260_OD_REG_WGT_OFFSET_WORDS   0x70u
#define KV260_OD_REG_BIAS_OFFSET_WORDS  0x78u
#define KV260_OD_REG_QMULT_OFFSET_WORDS 0x80u
#define KV260_OD_REG_OUT_OFFSET_WORDS   0x88u
#define KV260_OD_REG_SHIFT_BITS         0x90u
#define KV260_OD_REG_RELU_MODE          0x98u
#define KV260_OD_REG_RELU6_MAX          0xA0u
#define KV260_OD_REG_CYCLE_COUNT        0xA8u
#define KV260_OD_REG_CYCLE_COUNT_CTRL   0xACu

#define KV260_OD_AP_START               (1u << 0)
#define KV260_OD_AP_DONE                (1u << 1)
#define KV260_OD_AP_IDLE                (1u << 2)
#define KV260_OD_AP_READY               (1u << 3)

#define KV260_OD_OP_CONV1X1             0u
#define KV260_OD_OP_DWCONV3X3           1u
#define KV260_OD_OP_CONV3X3             2u

#define KV260_OD_RELU_NONE              0u
#define KV260_OD_RELU_STD               1u
#define KV260_OD_RELU_CLIP6             2u

/* 64-byte (4 x 128-bit) autonomous PL Command-List entry in CMA */
typedef struct {
    unsigned int op_mode;
    unsigned int width;
    unsigned int height;
    unsigned int in_ch;
    unsigned int out_ch;
    unsigned int stride;
    unsigned int act_offset_words;
    unsigned int wgt_offset_words;
    unsigned int bias_offset_words;
    unsigned int qmult_offset_words;
    unsigned int out_offset_words;
    unsigned int shift_bits;
    unsigned int relu_mode;
    unsigned int relu6_max;
    unsigned int reserved0;
    unsigned int reserved1;
} kv260_od_cmd_t;

#endif /* KV260_OD_DPU_HW_REGS_H */
