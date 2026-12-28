// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "kv260_od_dpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int8_t get_i8(const ap_uint<128> &w, int idx) {
    return (int8_t)w.range(idx * 8 + 7, idx * 8);
}

static void set_i8(ap_uint<128> &w, int idx, int8_t v) {
    w.range(idx * 8 + 7, idx * 8) = (uint8_t)v;
}

static uint16_t get_u16(const ap_uint<128> &w, int idx) {
    return (uint16_t)w.range(idx * 16 + 15, idx * 16);
}

static void set_u16(ap_uint<128> &w, int idx, uint16_t v) {
    w.range(idx * 16 + 15, idx * 16) = v;
}

static int8_t golden_quant(
    int32_t acc, int32_t bias, uint16_t qmult, uint32_t shift, uint32_t relu_mode, int32_t relu6_max
) {
    int64_t sum = (int64_t)acc + (int64_t)bias;
    int64_t prod = sum * (int64_t)qmult;
    int64_t rnd = (shift > 0u) ? ((int64_t)1 << (shift - 1u)) : 0;
    int64_t q = (shift > 0u) ? ((prod + rnd) >> shift) : prod;
    int32_t lo = (relu_mode == DPU_RELU_NONE) ? -128 : 0;
    int32_t hi = (relu_mode == DPU_RELU_CLIP6 && relu6_max > 0 && relu6_max < 127) ? relu6_max : 127;
    if (q < (int64_t)lo) q = (int64_t)lo;
    if (q > (int64_t)hi) q = (int64_t)hi;
    return (int8_t)q;
}

static void pack_cmd(
    ap_uint<128> *dst,
    uint32_t op, uint32_t w, uint32_t h, uint32_t ci, uint32_t co, uint32_t st,
    uint32_t act_w, uint32_t wgt_w, uint32_t bias_w, uint32_t qmult_w, uint32_t out_w,
    uint32_t shift, uint32_t relu_mode, uint32_t relu6_max
) {
    dst[0] = 0; dst[1] = 0; dst[2] = 0; dst[3] = 0;
    dst[0].range(31, 0) = op;
    dst[0].range(63, 32) = w;
    dst[0].range(95, 64) = h;
    dst[0].range(127, 96) = ci;
    dst[1].range(31, 0) = co;
    dst[1].range(63, 32) = st;
    dst[1].range(95, 64) = act_w;
    dst[1].range(127, 96) = wgt_w;
    dst[2].range(31, 0) = bias_w;
    dst[2].range(63, 32) = qmult_w;
    dst[2].range(95, 64) = out_w;
    dst[2].range(127, 96) = shift;
    dst[3].range(31, 0) = relu_mode;
    dst[3].range(63, 32) = relu6_max;
}

int main() {
    const uint32_t shift = 16u;

    // 1. Test OP 0: CONV1X1 (20x12, CI=32 -> CO=64, linear & ReLU6)
    for (uint32_t rmode = 0u; rmode <= 2u; ++rmode) {
        const uint32_t W = 20u, H = 12u, CI = 32u, CO = 64u;
        const uint32_t n_pix = W * H;
        const uint32_t act_words = (CI / 16u) * n_pix;
        const uint32_t wgt_words = (CO / 16u) * (CI / 16u) * 16u;
        const uint32_t bias_words = (CO / 16u) * 4u;
        const uint32_t qmult_words = (CO / 16u) * 2u;
        const uint32_t out_words = (CO / 16u) * n_pix;

        std::vector<ap_uint<128>> mem_in(act_words + wgt_words + bias_words + qmult_words, 0);
        std::vector<ap_uint<128>> mem_out(out_words, 0);

        for (uint32_t i = 0; i < act_words; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(mem_in[i], c, (int8_t)(((int)((i * 7 + c * 13) % 63)) - 31));
            }
        }
        const uint32_t w_off = act_words;
        for (uint32_t i = 0; i < wgt_words; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(mem_in[w_off + i], c, (int8_t)(((int)((i * 11 + c * 5) % 41)) - 20));
            }
        }
        const uint32_t b_off = w_off + wgt_words;
        for (uint32_t i = 0; i < bias_words; ++i) {
            for (int m = 0; m < 4; ++m) {
                int32_t bv = (int32_t)((i * 4 + m) * 29 - 450);
                mem_in[b_off + i].range(m * 32 + 31, m * 32) = (uint32_t)bv;
            }
        }
        const uint32_t q_off = b_off + bias_words;
        for (uint32_t i = 0; i < qmult_words; ++i) {
            for (int m = 0; m < 8; ++m) {
                set_u16(mem_in[q_off + i], m, (uint16_t)(420u + (i * 8u + (uint32_t)m) * 19u));
            }
        }

        volatile uint32_t timer = 1000u;
        uint32_t cycles = 0u;
        kv260_od_dpu(mem_in.data(), mem_out.data(), 0u, 0u, DPU_OP_CONV1X1,
                     W, H, CI, CO, 1u, 0u, w_off, b_off, q_off, 0u, shift, rmode, 96u, &timer, &cycles);

        int mismatches = 0;
        for (uint32_t ocg = 0; ocg < CO / 16u; ++ocg) {
            for (uint32_t p = 0; p < n_pix; ++p) {
                for (uint32_t co = 0; co < 16u; ++co) {
                    int32_t acc = 0;
                    for (uint32_t icg = 0; icg < CI / 16u; ++icg) {
                        ap_uint<128> aw = mem_in[icg * n_pix + p];
                        ap_uint<128> ww = mem_in[w_off + (ocg * (CI / 16u) + icg) * 16u + co];
                        for (int ci = 0; ci < 16; ++ci) {
                            acc += (int32_t)get_i8(aw, ci) * (int32_t)get_i8(ww, ci);
                        }
                    }
                    int32_t bv = (int32_t)mem_in[b_off + ocg * 4u + (co >> 2)].range((co & 3u) * 32 + 31, (co & 3u) * 32);
                    uint16_t qm = get_u16(mem_in[q_off + ocg * 2u + (co >> 3)], (int)(co & 7u));
                    int8_t exp = golden_quant(acc, bv, qm, shift, rmode, 96);
                    int8_t got = get_i8(mem_out[ocg * n_pix + p], (int)co);
                    if (exp != got) {
                        if (mismatches < 5) {
                            std::printf("CONV1X1(rmode=%u) mismatch ocg=%u p=%u co=%u exp=%d got=%d\n",
                                        rmode, ocg, p, co, exp, got);
                        }
                        mismatches++;
                    }
                }
            }
        }
        std::printf("[TB] OP 0 CONV1X1 (relu_mode=%u): mismatches=%d\n", rmode, mismatches);
        if (mismatches != 0) return 1;
    }

    // 2. Test OP 1: DWCONV3X3 (stride=1 and stride=2)
    for (uint32_t st = 1u; st <= 2u; ++st) {
        const uint32_t W = 20u, H = 12u, CI = 32u;
        const uint32_t n_pix = W * H;
        const uint32_t act_words = (CI / 16u) * n_pix;
        const uint32_t wgt_words = (CI / 16u) * 9u;
        const uint32_t bias_words = (CI / 16u) * 4u;
        const uint32_t qmult_words = (CI / 16u) * 2u;
        const uint32_t out_w = (st == 2u) ? ((W + 1u) / 2u) : W;
        const uint32_t out_h = (st == 2u) ? ((H + 1u) / 2u) : H;
        const uint32_t out_words = (CI / 16u) * out_w * out_h;

        std::vector<ap_uint<128>> mem_in(act_words + wgt_words + bias_words + qmult_words, 0);
        std::vector<ap_uint<128>> mem_out(out_words, 0);

        for (uint32_t i = 0; i < act_words; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(mem_in[i], c, (int8_t)(((int)((i * 5 + c * 9) % 51)) - 25));
            }
        }
        const uint32_t w_off = act_words;
        for (uint32_t i = 0; i < wgt_words; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(mem_in[w_off + i], c, (int8_t)(((int)((i * 3 + c * 7) % 31)) - 15));
            }
        }
        const uint32_t b_off = w_off + wgt_words;
        for (uint32_t i = 0; i < bias_words; ++i) {
            for (int m = 0; m < 4; ++m) {
                int32_t bv = (int32_t)((i * 4 + m) * 13 - 100);
                mem_in[b_off + i].range(m * 32 + 31, m * 32) = (uint32_t)bv;
            }
        }
        const uint32_t q_off = b_off + bias_words;
        for (uint32_t i = 0; i < qmult_words; ++i) {
            for (int m = 0; m < 8; ++m) {
                set_u16(mem_in[q_off + i], m, (uint16_t)(512u + (i * 8u + (uint32_t)m) * 13u));
            }
        }

        volatile uint32_t timer = 2000u;
        uint32_t cycles = 0u;
        kv260_od_dpu(mem_in.data(), mem_out.data(), 0u, 0u, DPU_OP_DWCONV3X3,
                     W, H, CI, CI, st, 0u, w_off, b_off, q_off, 0u, shift, DPU_RELU_STD, 0u, &timer, &cycles);

        int mismatches = 0;
        for (uint32_t cg = 0; cg < CI / 16u; ++cg) {
            for (uint32_t oy = 0; oy < out_h; ++oy) {
                for (uint32_t ox = 0; ox < out_w; ++ox) {
                    const int iy0 = (int)(oy * st) - 1;
                    const int ix0 = (int)(ox * st) - 1;
                    for (uint32_t c = 0; c < 16u; ++c) {
                        int32_t acc = 0;
                        for (int ky = 0; ky < 3; ++ky) {
                            for (int kx = 0; kx < 3; ++kx) {
                                int iy = iy0 + ky;
                                int ix = ix0 + kx;
                                int8_t av = 0;
                                if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W) {
                                    av = get_i8(mem_in[cg * n_pix + (uint32_t)iy * W + (uint32_t)ix], (int)c);
                                }
                                int8_t wv = get_i8(mem_in[w_off + cg * 9u + (uint32_t)(ky * 3 + kx)], (int)c);
                                acc += (int32_t)av * (int32_t)wv;
                            }
                        }
                        int32_t bv = (int32_t)mem_in[b_off + cg * 4u + (c >> 2)].range((c & 3u) * 32 + 31, (c & 3u) * 32);
                        uint16_t qm = get_u16(mem_in[q_off + cg * 2u + (c >> 3)], (int)(c & 7u));
                        int8_t exp = golden_quant(acc, bv, qm, shift, DPU_RELU_STD, 0);
                        int8_t got = get_i8(mem_out[cg * (out_w * out_h) + oy * out_w + ox], (int)c);
                        if (exp != got) {
                            if (mismatches < 5) {
                                std::printf("DWCONV(s=%u) mismatch cg=%u oy=%u ox=%u c=%u exp=%d got=%d\n",
                                            st, cg, oy, ox, c, exp, got);
                            }
                            mismatches++;
                        }
                    }
                }
            }
        }
        std::printf("[TB] OP 1 DWCONV3X3 (stride=%u): mismatches=%d\n", st, mismatches);
        if (mismatches != 0) return 1;
    }

    // 3. Test OP 2: CONV3X3 (stride=1 and stride=2, plus multi-tile out_pix > 512)
    for (uint32_t st = 1u; st <= 2u; ++st) {
        const uint32_t W = 28u, H = 22u, CI = 16u, CO = 32u;
        const uint32_t n_pix = W * H;
        const uint32_t out_w = (st == 2u) ? ((W + 1u) / 2u) : W;
        const uint32_t out_h = (st == 2u) ? ((H + 1u) / 2u) : H;
        const uint32_t out_pix = out_w * out_h;
        const uint32_t act_words = (CI / 16u) * n_pix;
        const uint32_t wgt_words = (CO / 16u) * (CI / 16u) * 9u * 16u;
        const uint32_t bias_words = (CO / 16u) * 4u;
        const uint32_t qmult_words = (CO / 16u) * 2u;
        const uint32_t out_words = (CO / 16u) * out_pix;

        std::vector<ap_uint<128>> mem_in(act_words + wgt_words + bias_words + qmult_words, 0);
        std::vector<ap_uint<128>> mem_out(out_words, 0);

        for (uint32_t i = 0; i < act_words; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(mem_in[i], c, (int8_t)(((int)((i * 9 + c * 3) % 47)) - 23));
            }
        }
        const uint32_t w_off = act_words;
        for (uint32_t i = 0; i < wgt_words; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(mem_in[w_off + i], c, (int8_t)(((int)((i * 7 + c * 11) % 35)) - 17));
            }
        }
        const uint32_t b_off = w_off + wgt_words;
        for (uint32_t i = 0; i < bias_words; ++i) {
            for (int m = 0; m < 4; ++m) {
                int32_t bv = (int32_t)((i * 4 + m) * 23 - 300);
                mem_in[b_off + i].range(m * 32 + 31, m * 32) = (uint32_t)bv;
            }
        }
        const uint32_t q_off = b_off + bias_words;
        for (uint32_t i = 0; i < qmult_words; ++i) {
            for (int m = 0; m < 8; ++m) {
                set_u16(mem_in[q_off + i], m, (uint16_t)(380u + (i * 8u + (uint32_t)m) * 17u));
            }
        }

        volatile uint32_t timer = 3000u;
        uint32_t cycles = 0u;
        kv260_od_dpu(mem_in.data(), mem_out.data(), 0u, 0u, DPU_OP_CONV3X3,
                     W, H, CI, CO, st, 0u, w_off, b_off, q_off, 0u, shift, DPU_RELU_STD, 0u, &timer, &cycles);

        int mismatches = 0;
        for (uint32_t ocg = 0; ocg < CO / 16u; ++ocg) {
            for (uint32_t oy = 0; oy < out_h; ++oy) {
                for (uint32_t ox = 0; ox < out_w; ++ox) {
                    for (uint32_t co = 0; co < 16u; ++co) {
                        int32_t acc = 0;
                        for (uint32_t icg = 0; icg < CI / 16u; ++icg) {
                            for (int ky = 0; ky < 3; ++ky) {
                                for (int kx = 0; kx < 3; ++kx) {
                                    int iy = (int)(oy * st) + ky - 1;
                                    int ix = (int)(ox * st) + kx - 1;
                                    if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W) {
                                        ap_uint<128> aw = mem_in[icg * n_pix + (uint32_t)iy * W + (uint32_t)ix];
                                        ap_uint<128> ww = mem_in[w_off + (ocg * (CI / 16u) * 9u + icg * 9u + (uint32_t)(ky * 3 + kx)) * 16u + co];
                                        for (int ci = 0; ci < 16; ++ci) {
                                            acc += (int32_t)get_i8(aw, ci) * (int32_t)get_i8(ww, ci);
                                        }
                                    }
                                }
                            }
                        }
                        int32_t bv = (int32_t)mem_in[b_off + ocg * 4u + (co >> 2)].range((co & 3u) * 32 + 31, (co & 3u) * 32);
                        uint16_t qm = get_u16(mem_in[q_off + ocg * 2u + (co >> 3)], (int)(co & 7u));
                        int8_t exp = golden_quant(acc, bv, qm, shift, DPU_RELU_STD, 0);
                        int8_t got = get_i8(mem_out[ocg * out_pix + oy * out_w + ox], (int)co);
                        if (exp != got) {
                            if (mismatches < 5) {
                                std::printf("CONV3X3(s=%u) mismatch ocg=%u oy=%u ox=%u co=%u exp=%d got=%d\n",
                                            st, ocg, oy, ox, co, exp, got);
                            }
                            mismatches++;
                        }
                    }
                }
            }
        }
        std::printf("[TB] OP 2 CONV3X3 (stride=%u, out_pix=%u): mismatches=%d\n", st, out_pix, mismatches);
        if (mismatches != 0) return 1;
    }

    // 4. Test Autonomous 3-Layer Command-List Mode (CONV3X3 -> DWCONV3X3 -> CONV1X1)
    {
        // Shared ping-pong memory buffer (simulating unified CMA DDR)
        std::vector<ap_uint<128>> cma(16384, 0);
        const uint32_t ping_w = 0u;
        const uint32_t pong_w = 4096u;
        const uint32_t cmd_w  = 8192u;
        const uint32_t blob_w = 8256u;

        // Input: 16x16x16 -> CONV3X3(s=2, 16->32) -> 8x8x32 -> DWCONV3X3(s=1, 32) -> 8x8x32 -> CONV1X1(32->16, linear)
        for (uint32_t i = 0; i < 256u; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(cma[ping_w + i], c, (int8_t)(((int)((i * 3 + c * 5) % 41)) - 20));
            }
        }

        uint32_t cur = blob_w;
        const uint32_t w0_off = cur; cur += 2u * 1u * 9u * 16u;
        const uint32_t b0_off = cur; cur += 2u * 4u;
        const uint32_t q0_off = cur; cur += 2u * 2u;

        const uint32_t w1_off = cur; cur += 2u * 9u;
        const uint32_t b1_off = cur; cur += 2u * 4u;
        const uint32_t q1_off = cur; cur += 2u * 2u;

        const uint32_t w2_off = cur; cur += 1u * 2u * 16u;
        const uint32_t b2_off = cur; cur += 1u * 4u;
        const uint32_t q2_off = cur; cur += 1u * 2u;

        for (uint32_t i = blob_w; i < cur; ++i) {
            for (int c = 0; c < 16; ++c) {
                set_i8(cma[i], c, (int8_t)(((int)((i + c * 3) % 21)) - 10));
            }
        }
        for (uint32_t qoff : {q0_off, q1_off, q2_off}) {
            for (uint32_t k = 0; k < 4u; ++k) {
                for (int m = 0; m < 8; ++m) set_u16(cma[qoff + k], m, 600u);
            }
        }

        pack_cmd(&cma[cmd_w + 0u], DPU_OP_CONV3X3,   16u, 16u, 16u, 32u, 2u, ping_w, w0_off, b0_off, q0_off, pong_w, shift, DPU_RELU_STD, 0u);
        pack_cmd(&cma[cmd_w + 4u], DPU_OP_DWCONV3X3,  8u,  8u, 32u, 32u, 1u, pong_w, w1_off, b1_off, q1_off, ping_w, shift, DPU_RELU_STD, 0u);
        pack_cmd(&cma[cmd_w + 8u], DPU_OP_CONV1X1,    8u,  8u, 32u, 16u, 1u, ping_w, w2_off, b2_off, q2_off, pong_w, shift, DPU_RELU_NONE, 0u);

        std::vector<ap_uint<128>> cma_ref = cma;

        volatile uint32_t timer = 4000u;
        uint32_t cyc_cmd = 0u, cyc_seq = 0u;
        kv260_od_dpu(cma.data(), cma.data(), cmd_w, 3u,
                     0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, &timer, &cyc_cmd);

        kv260_od_dpu(cma_ref.data(), cma_ref.data(), 0u, 0u, DPU_OP_CONV3X3,   16u, 16u, 16u, 32u, 2u, ping_w, w0_off, b0_off, q0_off, pong_w, shift, DPU_RELU_STD, 0u, &timer, &cyc_seq);
        kv260_od_dpu(cma_ref.data(), cma_ref.data(), 0u, 0u, DPU_OP_DWCONV3X3,  8u,  8u, 32u, 32u, 1u, pong_w, w1_off, b1_off, q1_off, ping_w, shift, DPU_RELU_STD, 0u, &timer, &cyc_seq);
        kv260_od_dpu(cma_ref.data(), cma_ref.data(), 0u, 0u, DPU_OP_CONV1X1,    8u,  8u, 32u, 16u, 1u, ping_w, w2_off, b2_off, q2_off, pong_w, shift, DPU_RELU_NONE, 0u, &timer, &cyc_seq);

        int mismatches = 0;
        for (uint32_t i = 0; i < 64u; ++i) {
            for (int c = 0; c < 16; ++c) {
                if (get_i8(cma[pong_w + i], c) != get_i8(cma_ref[pong_w + i], c)) {
                    mismatches++;
                }
            }
        }
        std::printf("[TB] Command-List 3-layer chain: mismatches=%d\n", mismatches);
        if (mismatches != 0) return 1;
    }

    std::printf("PASS: All kv260_od_dpu v2 bit-exact tests passed with 0 mismatches.\n");
    return 0;
}
