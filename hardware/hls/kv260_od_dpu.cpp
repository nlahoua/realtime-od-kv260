// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "kv260_od_dpu.h"

static inline int8_t quantize_clamp_i8(
    int32_t  acc,
    int32_t  bias,
    uint16_t qmult,
    uint32_t shift_bits,
    uint32_t relu_mode,
    int32_t  relu6_max
) {
#pragma HLS INLINE
#ifdef __SYNTHESIS__
    ap_int<33> sum = (ap_int<33>)acc + (ap_int<33>)bias;
    ap_int<49> prod = sum * (ap_int<17>)((ap_uint<16>)qmult);
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
    ap_uint<5> sh = (ap_uint<5>)(shift_bits & 31u);
    ap_int<49> rnd = (sh > 0u) ? ((ap_int<49>)1 << (sh - 1u)) : (ap_int<49>)0;
    ap_int<50> shifted = (ap_int<50>)((prod + rnd) >> sh);
    ap_int<50> q = (sh > 0u) ? shifted : (ap_int<50>)prod;
    int32_t lo = (relu_mode == DPU_RELU_NONE) ? -128 : 0;
    int32_t hi = (relu_mode == DPU_RELU_CLIP6 && relu6_max > 0 && relu6_max < 127) ? relu6_max : 127;
    if (q < (ap_int<50>)lo) q = (ap_int<50>)lo;
    if (q > (ap_int<50>)hi) q = (ap_int<50>)hi;
    return (int8_t)(int32_t)q;
#else
    int64_t sum = (int64_t)acc + (int64_t)bias;
    int64_t prod = sum * (int64_t)qmult;
    int64_t rnd = (shift_bits > 0u) ? ((int64_t)1 << (shift_bits - 1u)) : 0;
    int64_t q = (shift_bits > 0u) ? ((prod + rnd) >> shift_bits) : prod;
    int32_t lo = (relu_mode == DPU_RELU_NONE) ? -128 : 0;
    int32_t hi = (relu_mode == DPU_RELU_CLIP6 && relu6_max > 0 && relu6_max < 127) ? relu6_max : 127;
    if (q < (int64_t)lo) q = (int64_t)lo;
    if (q > (int64_t)hi) q = (int64_t)hi;
    return (int8_t)q;
#endif
}

static ap_uint<128> quantize_pack_16(
    const int32_t  acc[16],
    const int32_t  bias[16],
    const uint16_t qmult[16],
    uint32_t       shift_bits,
    uint32_t       relu_mode,
    int32_t        relu6_max
) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#pragma HLS ARRAY_PARTITION variable=acc complete dim=1
#pragma HLS ARRAY_PARTITION variable=bias complete dim=1
#pragma HLS ARRAY_PARTITION variable=qmult complete dim=1
    ap_uint<128> ow = 0;
    for (uint32_t co = 0u; co < 16u; ++co) {
#pragma HLS UNROLL
        int8_t q = quantize_clamp_i8(
            acc[co], bias[co], qmult[co], shift_bits, relu_mode, relu6_max);
        ow.range(co * 8u + 7u, co * 8u) = (uint8_t)q;
    }
    return ow;
}

static void mac16x16_step(
    const int8_t a_vec[16],
    const int8_t wgt[16][16],
    int32_t      dots[16]
) {
#pragma HLS INLINE off
#pragma HLS PIPELINE II=1
#pragma HLS ARRAY_PARTITION variable=a_vec complete dim=1
#pragma HLS ARRAY_PARTITION variable=wgt complete dim=0
#pragma HLS ARRAY_PARTITION variable=dots complete dim=1
    for (uint32_t co = 0u; co < 16u; ++co) {
#pragma HLS UNROLL
        int32_t dot = 0;
        for (uint32_t ci = 0u; ci < 16u; ++ci) {
#pragma HLS UNROLL
            int16_t prod = (int16_t)a_vec[ci] * (int16_t)wgt[co][ci];
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
            dot += (int32_t)prod;
        }
        dots[co] = dot;
    }
}

static uint32_t run_conv1x1_or_3x3(
    const ap_uint<128> *mem_in,
    ap_uint<128>       *mem_out,
    uint32_t            is_3x3,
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
    uint32_t            relu6_max
) {
#pragma HLS ALLOCATION function instances=mac16x16_step limit=1
    const uint32_t eff_stride = (is_3x3 && stride >= 2u) ? 2u : 1u;
    const uint32_t out_w = (eff_stride == 2u) ? ((width + 1u) >> 1) : width;
    const uint32_t out_h = (eff_stride == 2u) ? ((height + 1u) >> 1) : height;
    const uint32_t in_pix = width * height;
    const uint32_t out_pix = out_w * out_h;
    const uint32_t in_cg = in_ch >> 4;
    const uint32_t out_cg = out_ch >> 4;
    const uint32_t k_cnt = is_3x3 ? 9u : 1u;

    int32_t acc[DPU_PW_TILE_PX][16];
#pragma HLS BIND_STORAGE variable=acc type=ram_s2p impl=uram latency=1
#pragma HLS ARRAY_PARTITION variable=acc complete dim=2

    int8_t wgt[16][16];
#pragma HLS ARRAY_PARTITION variable=wgt complete dim=0

    int32_t bias[16];
#pragma HLS ARRAY_PARTITION variable=bias complete dim=1

    uint16_t qmult[16];
#pragma HLS ARRAY_PARTITION variable=qmult complete dim=1

    uint32_t checksum = 0u;

    for (uint32_t ocg = 0u; ocg < out_cg; ++ocg) {
        // Load 16 output-channel biases (4x 128-bit words)
        const uint32_t b_base = bias_offset_words + (ocg << 2);
        for (uint32_t k = 0u; k < 4u; ++k) {
#pragma HLS PIPELINE II=1
            ap_uint<128> bw = mem_in[b_base + k];
            for (int m = 0; m < 4; ++m) {
#pragma HLS UNROLL
                bias[k * 4u + (uint32_t)m] = (int32_t)bw.range(m * 32 + 31, m * 32);
            }
        }

        // Load 16 output-channel uint16 multipliers (2x 128-bit words)
        const uint32_t q_base = qmult_offset_words + (ocg << 1);
        for (uint32_t k = 0u; k < 2u; ++k) {
#pragma HLS PIPELINE II=1
            ap_uint<128> qw = mem_in[q_base + k];
            for (int m = 0; m < 8; ++m) {
#pragma HLS UNROLL
                qmult[k * 8u + (uint32_t)m] = (uint16_t)qw.range(m * 16 + 15, m * 16);
            }
        }

        uint32_t tile_oy_start = 0u;
        uint32_t tile_ox_start = 0u;

        for (uint32_t p_base = 0u; p_base < out_pix; p_base += DPU_PW_TILE_PX) {
            uint32_t rem = out_pix - p_base;
            uint32_t tile_n = (rem < DPU_PW_TILE_PX) ? rem : DPU_PW_TILE_PX;
            uint32_t pipe_n = (tile_n < 16u) ? 16u : tile_n;

            for (uint32_t icg = 0u; icg < in_cg; ++icg) {
                const uint32_t in_cg_base = act_offset_words + icg * in_pix;

                for (uint32_t k = 0u; k < k_cnt; ++k) {
                    const uint32_t ky = is_3x3 ? (k / 3u) : 0u;
                    const uint32_t kx = is_3x3 ? (k - ky * 3u) : 0u;
                    const uint32_t w_base = wgt_offset_words + ((ocg * in_cg * k_cnt + icg * k_cnt + k) << 4);

                    for (uint32_t co = 0u; co < 16u; ++co) {
#pragma HLS PIPELINE II=1
                        ap_uint<128> ww = mem_in[w_base + co];
                        for (uint32_t ci = 0u; ci < 16u; ++ci) {
#pragma HLS UNROLL
                            wgt[co][ci] = (int8_t)ww.range(ci * 8u + 7u, ci * 8u);
                        }
                    }

                    uint32_t ox = tile_ox_start;
                    uint32_t oy = tile_oy_start;
                    const bool first_pass = (icg == 0u && k == 0u);

                    for (uint32_t p = 0u; p < pipe_n; ++p) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc inter false
                        ap_uint<128> aw = 0;
                        if (p < tile_n) {
                            if (!is_3x3) {
                                aw = mem_in[in_cg_base + p_base + p];
                            } else {
                                int32_t iy = (int32_t)(oy * eff_stride + ky) - 1;
                                int32_t ix = (int32_t)(ox * eff_stride + kx) - 1;
                                if (iy >= 0 && iy < (int32_t)height && ix >= 0 && ix < (int32_t)width) {
                                    aw = mem_in[in_cg_base + (uint32_t)iy * width + (uint32_t)ix];
                                }
                                if (++ox == out_w) {
                                    ox = 0u;
                                    ++oy;
                                }
                            }
                        }

                        int8_t a_vec[16];
#pragma HLS ARRAY_PARTITION variable=a_vec complete dim=1
                        for (uint32_t ci = 0u; ci < 16u; ++ci) {
#pragma HLS UNROLL
                            a_vec[ci] = (int8_t)aw.range(ci * 8u + 7u, ci * 8u);
                        }
                        int32_t dots[16];
#pragma HLS ARRAY_PARTITION variable=dots complete dim=1
                        mac16x16_step(a_vec, wgt, dots);

                        for (uint32_t co = 0u; co < 16u; ++co) {
#pragma HLS UNROLL
                            int32_t prev = first_pass ? 0 : acc[p][co];
                            acc[p][co] = prev + dots[co];
                        }
                    }
                }
            }

            // Advance incremental tile (ox, oy) to next tile start without division
            if (is_3x3) {
                for (uint32_t s = 0u; s < tile_n; ++s) {
#pragma HLS PIPELINE II=1
                    if (++tile_ox_start == out_w) {
                        tile_ox_start = 0u;
                        ++tile_oy_start;
                    }
                }
            }

            // Requantize with per-channel uint16 multiplier, shift, ReLU/ReLU6, burst-write
            const uint32_t o_base = out_offset_words + ocg * out_pix + p_base;
            for (uint32_t p = 0u; p < tile_n; ++p) {
#pragma HLS PIPELINE II=1
                int32_t lane_acc[16];
#pragma HLS ARRAY_PARTITION variable=lane_acc complete dim=1
                for (uint32_t co = 0u; co < 16u; ++co) {
#pragma HLS UNROLL
                    lane_acc[co] = acc[p][co];
                }
                ap_uint<128> ow = quantize_pack_16(
                    lane_acc, bias, qmult, shift_bits, relu_mode, (int32_t)relu6_max);
                mem_out[o_base + p] = ow;
                checksum ^= (uint32_t)ow.range(31, 0);
            }
        }
    }
    return checksum;
}

static void dwconv_eval_3x3(
    const ap_uint<128> win[3][3],
    const int8_t       wgt[9][16],
    int32_t            dw_acc[16]
) {
#pragma HLS INLINE off
#pragma HLS ARRAY_PARTITION variable=win complete dim=0
#pragma HLS ARRAY_PARTITION variable=wgt complete dim=0
#pragma HLS ARRAY_PARTITION variable=dw_acc complete dim=1
    for (uint32_t c = 0u; c < 16u; ++c) {
#pragma HLS UNROLL
        dw_acc[c] = 0;
    }
    for (int ky = 0; ky < 3; ++ky) {
#pragma HLS PIPELINE II=1
        ap_uint<128> r0 = win[ky][0];
        ap_uint<128> r1 = win[ky][1];
        ap_uint<128> r2 = win[ky][2];
        for (uint32_t c = 0u; c < 16u; ++c) {
#pragma HLS UNROLL
            int8_t a0 = (int8_t)r0.range(c * 8u + 7u, c * 8u);
            int8_t a1 = (int8_t)r1.range(c * 8u + 7u, c * 8u);
            int8_t a2 = (int8_t)r2.range(c * 8u + 7u, c * 8u);
            int8_t w0 = wgt[ky * 3 + 0][c];
            int8_t w1 = wgt[ky * 3 + 1][c];
            int8_t w2 = wgt[ky * 3 + 2][c];
            int16_t p0 = (int16_t)a0 * (int16_t)w0;
            int16_t p1 = (int16_t)a1 * (int16_t)w1;
            int16_t p2 = (int16_t)a2 * (int16_t)w2;
#pragma HLS BIND_OP variable=p0 op=mul impl=dsp
#pragma HLS BIND_OP variable=p1 op=mul impl=dsp
#pragma HLS BIND_OP variable=p2 op=mul impl=dsp
            dw_acc[c] += (int32_t)p0 + (int32_t)p1 + (int32_t)p2;
        }
    }
}

static uint32_t run_dwconv3x3(
    const ap_uint<128> *mem_in,
    ap_uint<128>       *mem_out,
    uint32_t            width,
    uint32_t            height,
    uint32_t            in_ch,
    uint32_t            stride,
    uint32_t            act_offset_words,
    uint32_t            wgt_offset_words,
    uint32_t            bias_offset_words,
    uint32_t            qmult_offset_words,
    uint32_t            out_offset_words,
    uint32_t            shift_bits,
    uint32_t            relu_mode,
    uint32_t            relu6_max
) {
    const uint32_t n_cg = in_ch >> 4;
    const uint32_t eff_w = (width <= DPU_MAX_DW_WIDTH) ? width : DPU_MAX_DW_WIDTH;
    const uint32_t eff_stride = (stride >= 2u) ? 2u : 1u;
    const uint32_t out_w = (eff_stride == 2u) ? ((eff_w + 1u) >> 1) : eff_w;
    const uint32_t out_h = (eff_stride == 2u) ? ((height + 1u) >> 1) : height;
    const uint32_t in_plane_words = eff_w * height;
    const uint32_t out_plane_words = out_w * out_h;

    ap_uint<128> lb[3][DPU_MAX_DW_WIDTH];
#pragma HLS BIND_STORAGE variable=lb type=ram_s2p impl=bram
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1

    ap_uint<128> row_buf[DPU_MAX_DW_WIDTH];
#pragma HLS BIND_STORAGE variable=row_buf type=ram_s2p impl=bram

    ap_uint<128> out_row[DPU_MAX_DW_WIDTH];
#pragma HLS BIND_STORAGE variable=out_row type=ram_s2p impl=bram

    ap_uint<128> win[3][3];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0

    int8_t wgt[9][16];
#pragma HLS ARRAY_PARTITION variable=wgt complete dim=0

    int32_t bias[16];
#pragma HLS ARRAY_PARTITION variable=bias complete dim=1

    uint16_t qmult[16];
#pragma HLS ARRAY_PARTITION variable=qmult complete dim=1

    uint32_t checksum = 0u;

    for (uint32_t cg = 0u; cg < n_cg; ++cg) {
        const uint32_t w_base = wgt_offset_words + cg * 9u;
        for (uint32_t k = 0u; k < 9u; ++k) {
#pragma HLS PIPELINE II=1
            ap_uint<128> ww = mem_in[w_base + k];
            for (uint32_t c = 0u; c < 16u; ++c) {
#pragma HLS UNROLL
                wgt[k][c] = (int8_t)ww.range(c * 8u + 7u, c * 8u);
            }
        }
        const uint32_t b_base = bias_offset_words + (cg << 2);
        for (uint32_t k = 0u; k < 4u; ++k) {
#pragma HLS PIPELINE II=1
            ap_uint<128> bw = mem_in[b_base + k];
            for (int m = 0; m < 4; ++m) {
#pragma HLS UNROLL
                bias[k * 4u + (uint32_t)m] = (int32_t)bw.range(m * 32 + 31, m * 32);
            }
        }
        const uint32_t q_base = qmult_offset_words + (cg << 1);
        for (uint32_t k = 0u; k < 2u; ++k) {
#pragma HLS PIPELINE II=1
            ap_uint<128> qw = mem_in[q_base + k];
            for (int m = 0; m < 8; ++m) {
#pragma HLS UNROLL
                qmult[k * 8u + (uint32_t)m] = (uint16_t)qw.range(m * 16 + 15, m * 16);
            }
        }

        for (uint32_t x = 0u; x < eff_w; ++x) {
#pragma HLS PIPELINE II=1
            lb[0][x] = 0;
            lb[1][x] = 0;
            lb[2][x] = 0;
        }

        const uint32_t in_cg_base = act_offset_words + cg * in_plane_words;
        const uint32_t out_cg_base = out_offset_words + cg * out_plane_words;

        uint32_t row_cur = 0u;
        uint32_t row_mid = 2u;
        uint32_t row_top = 1u;

        for (uint32_t y = 0u; y <= height; ++y) {
            if (y < height) {
                const uint32_t in_r_base = in_cg_base + y * eff_w;
                for (uint32_t x = 0u; x < eff_w; ++x) {
#pragma HLS PIPELINE II=1
                    row_buf[x] = mem_in[in_r_base + x];
                }
            }

            for (int r = 0; r < 3; ++r) {
#pragma HLS UNROLL
                win[r][0] = 0;
                win[r][1] = 0;
                win[r][2] = 0;
            }

            for (uint32_t x = 0u; x <= eff_w; ++x) {
#pragma HLS PIPELINE off
                ap_uint<128> px_in = (y < height && x < eff_w) ? row_buf[x] : (ap_uint<128>)0;
                if (x < eff_w) {
                    lb[row_cur][x] = px_in;
                }

                for (int r = 0; r < 3; ++r) {
#pragma HLS UNROLL
                    win[r][0] = win[r][1];
                    win[r][1] = win[r][2];
                }
                if (x < eff_w) {
                    win[0][2] = (y >= 2u) ? lb[row_top][x] : (ap_uint<128>)0;
                    win[1][2] = (y >= 1u) ? lb[row_mid][x] : (ap_uint<128>)0;
                    win[2][2] = px_in;
                } else {
                    win[0][2] = 0;
                    win[1][2] = 0;
                    win[2][2] = 0;
                }

                if (y >= 1u && x >= 1u) {
                    const uint32_t cy = y - 1u;
                    const uint32_t cx = x - 1u;
                    const bool emit = (eff_stride == 1u) || (((cy & 1u) == 0u) && ((cx & 1u) == 0u));
                    if (emit) {
                        const uint32_t ox = (eff_stride == 2u) ? (cx >> 1) : cx;
                        int32_t dw_acc[16];
#pragma HLS ARRAY_PARTITION variable=dw_acc complete dim=1
                        dwconv_eval_3x3(win, wgt, dw_acc);
                        ap_uint<128> ow = quantize_pack_16(
                            dw_acc, bias, qmult, shift_bits, relu_mode, (int32_t)relu6_max);
                        out_row[ox] = ow;
                        checksum ^= (uint32_t)ow.range(31, 0);
                    }
                }
            }

            if (y >= 1u) {
                const uint32_t cy = y - 1u;
                if (eff_stride == 1u || ((cy & 1u) == 0u)) {
                    const uint32_t oy = (eff_stride == 2u) ? (cy >> 1) : cy;
                    const uint32_t out_r_base = out_cg_base + oy * out_w;
                    for (uint32_t ox = 0u; ox < out_w; ++ox) {
#pragma HLS PIPELINE II=1
                        mem_out[out_r_base + ox] = out_row[ox];
                    }
                }
            }

            const uint32_t prev_top = row_top;
            row_top = row_mid;
            row_mid = row_cur;
            row_cur = prev_top;
        }
    }
    return checksum;
}

static uint32_t run_dpu_dispatch(
    const ap_uint<128> *mem_in,
    ap_uint<128>       *mem_out,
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
    uint32_t            relu6_max
) {
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=quantize_pack_16 limit=1
    if (op_mode == DPU_OP_DWCONV3X3) {
        return run_dwconv3x3(
            mem_in, mem_out, width, height, in_ch, stride,
            act_offset_words, wgt_offset_words, bias_offset_words, qmult_offset_words,
            out_offset_words, shift_bits, relu_mode, relu6_max);
    } else {
        const uint32_t is_3x3 = (op_mode == DPU_OP_CONV3X3) ? 1u : 0u;
        return run_conv1x1_or_3x3(
            mem_in, mem_out, is_3x3, width, height, in_ch, out_ch, stride,
            act_offset_words, wgt_offset_words, bias_offset_words, qmult_offset_words,
            out_offset_words, shift_bits, relu_mode, relu6_max);
    }
}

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
) {
#pragma HLS INTERFACE m_axi port=mem_in  offset=slave bundle=gmem_in  depth=131072 max_read_burst_length=64  num_read_outstanding=8  latency=64
#pragma HLS INTERFACE m_axi port=mem_out offset=slave bundle=gmem_out depth=131072 max_write_burst_length=64 num_write_outstanding=8 latency=64

#pragma HLS INTERFACE s_axilite port=return             bundle=control
#pragma HLS INTERFACE s_axilite port=mem_in             offset=0x10 bundle=control
#pragma HLS INTERFACE s_axilite port=mem_out            offset=0x1c bundle=control
#pragma HLS INTERFACE s_axilite port=cmd_offset_words   offset=0x28 bundle=control
#pragma HLS INTERFACE s_axilite port=cmd_count          offset=0x30 bundle=control
#pragma HLS INTERFACE s_axilite port=op_mode            offset=0x38 bundle=control
#pragma HLS INTERFACE s_axilite port=width              offset=0x40 bundle=control
#pragma HLS INTERFACE s_axilite port=height             offset=0x48 bundle=control
#pragma HLS INTERFACE s_axilite port=in_ch              offset=0x50 bundle=control
#pragma HLS INTERFACE s_axilite port=out_ch             offset=0x58 bundle=control
#pragma HLS INTERFACE s_axilite port=stride             offset=0x60 bundle=control
#pragma HLS INTERFACE s_axilite port=act_offset_words   offset=0x68 bundle=control
#pragma HLS INTERFACE s_axilite port=wgt_offset_words   offset=0x70 bundle=control
#pragma HLS INTERFACE s_axilite port=bias_offset_words  offset=0x78 bundle=control
#pragma HLS INTERFACE s_axilite port=qmult_offset_words offset=0x80 bundle=control
#pragma HLS INTERFACE s_axilite port=out_offset_words   offset=0x88 bundle=control
#pragma HLS INTERFACE s_axilite port=shift_bits         offset=0x90 bundle=control
#pragma HLS INTERFACE s_axilite port=relu_mode          offset=0x98 bundle=control
#pragma HLS INTERFACE s_axilite port=relu6_max          offset=0xA0 bundle=control
#pragma HLS INTERFACE s_axilite port=cycle_count        offset=0xA8 bundle=control
#pragma HLS INTERFACE ap_none   port=hw_timer

    uint32_t t0 = *hw_timer;
    uint32_t done_tok = 0u;

    if (cmd_count == 0u) {
        done_tok = run_dpu_dispatch(
            mem_in, mem_out, op_mode, width, height, in_ch, out_ch, stride,
            act_offset_words, wgt_offset_words, bias_offset_words, qmult_offset_words,
            out_offset_words, shift_bits, relu_mode, relu6_max);
    } else {
        const uint32_t eff_cmds = (cmd_count <= DPU_MAX_CMDS) ? cmd_count : DPU_MAX_CMDS;
        for (uint32_t idx = 0u; idx < eff_cmds; ++idx) {
            const uint32_t c_base = cmd_offset_words + (idx << 2);
            ap_uint<128> w0 = mem_in[c_base + 0u];
            ap_uint<128> w1 = mem_in[c_base + 1u];
            ap_uint<128> w2 = mem_in[c_base + 2u];
            ap_uint<128> w3 = mem_in[c_base + 3u];

            uint32_t c_op     = (uint32_t)w0.range(31, 0);
            uint32_t c_w      = (uint32_t)w0.range(63, 32);
            uint32_t c_h      = (uint32_t)w0.range(95, 64);
            uint32_t c_ci     = (uint32_t)w0.range(127, 96);

            uint32_t c_co     = (uint32_t)w1.range(31, 0);
            uint32_t c_st     = (uint32_t)w1.range(63, 32);
            uint32_t c_act    = (uint32_t)w1.range(95, 64);
            uint32_t c_wgt    = (uint32_t)w1.range(127, 96);

            uint32_t c_bias   = (uint32_t)w2.range(31, 0);
            uint32_t c_qmult  = (uint32_t)w2.range(63, 32);
            uint32_t c_out    = (uint32_t)w2.range(95, 64);
            uint32_t c_shift  = (uint32_t)w2.range(127, 96);

            uint32_t c_relu   = (uint32_t)w3.range(31, 0);
            uint32_t c_relu6  = (uint32_t)w3.range(63, 32);

            done_tok ^= run_dpu_dispatch(
                mem_in, mem_out, c_op, c_w, c_h, c_ci, c_co, c_st,
                c_act, c_wgt, c_bias, c_qmult, c_out, c_shift, c_relu, c_relu6);
        }
    }

    uint32_t t1 = (*hw_timer) ^ (done_tok & 0u);
    *cycle_count = t1 - t0;
}
