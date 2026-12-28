// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Hardware Silicon Selftest for Dual-Core kv260_od_dpu v2 (0xA0000000 & 0xA0010000)
#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "../common/od_dpu_hw_regs.h"
#include "../driver/dpu_cma.h"

_Static_assert(sizeof(kv260_od_cmd_t) == 64, "kv260_od_cmd_t must be 64 bytes (4x128-bit words)");

#define CORE0_PHYS_ADDR  0xA0000000ULL
#define CORE1_PHYS_ADDR  0xA0010000ULL
#define CORE_MMIO_SIZE   0x10000UL
#define CMA_TOTAL_BYTES  (32UL << 20)
#define CORE_CMA_SLICE   (16UL << 20)
#define DEFAULT_PL_MHZ   200.0

struct dpu_core {
    int               id;
    int               uio_fd;
    char              uio_path[128];
    volatile uint8_t *regs;
    uint32_t          phys_base;
    uint8_t          *cma_base;
};

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline void wr32(volatile uint8_t *base, uint32_t off, uint32_t val) {
    *(volatile uint32_t *)(base + off) = val;
}

static inline uint32_t rd32(volatile uint8_t *base, uint32_t off) {
    return *(volatile uint32_t *)(base + off);
}

static inline void clear_isr(volatile uint8_t *base) {
    /* Vitis HLS s_axilite ISR (0x0C) is Toggle-on-Write (TOW): writing 1 when
     * the bit is 0 sets it to 1 and triggers an immediate phantom IRQ! */
    uint32_t pending = rd32(base, KV260_OD_REG_ISR);
    if (pending != 0u) {
        wr32(base, KV260_OD_REG_ISR, pending);
    }
}

static inline void reset_ap_ctrl_before_start(volatile uint8_t *base) {
    wr32(base, KV260_OD_REG_IER, 0x0u);
    wr32(base, KV260_OD_REG_GIE, 0x0u);
    for (uint32_t i = 0; i < 1000000u; ++i) {
        if (rd32(base, KV260_OD_REG_AP_CTRL) & KV260_OD_AP_IDLE) break;
    }
    /* AP_DONE/AP_READY/CYCLE_COUNT_CTRL are clear-on-read; flush stale status before AP_START */
    (void)rd32(base, KV260_OD_REG_AP_CTRL);
    (void)rd32(base, KV260_OD_REG_CYCLE_COUNT_CTRL);
    clear_isr(base);
}

static int find_uio_dev(const char *target_name, uint64_t expected_addr,
                        char *out_path, size_t out_sz) {
    DIR *d = opendir("/sys/class/uio");
    if (!d) return -1;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strncmp(de->d_name, "uio", 3) != 0) continue;
        char npath[512], buf[128];
        snprintf(npath, sizeof(npath), "/sys/class/uio/%s/name", de->d_name);
        FILE *fp = fopen(npath, "r");
        if (!fp) continue;
        int matched = 0;
        if (fgets(buf, (int)sizeof(buf), fp)) {
            buf[strcspn(buf, "\r\n")] = '\0';
            if (strcmp(buf, target_name) == 0) matched = 1;
        }
        fclose(fp);
        if (!matched) continue;

        /* Verify physical map0 address when exposed by sysfs */
        char apath[512], abuf[64];
        snprintf(apath, sizeof(apath), "/sys/class/uio/%s/maps/map0/addr", de->d_name);
        FILE *afp = fopen(apath, "r");
        if (afp) {
            if (fgets(abuf, (int)sizeof(abuf), afp)) {
                unsigned long long addr = strtoull(abuf, NULL, 0);
                if (expected_addr != 0ULL && addr != (unsigned long long)expected_addr) {
                    fclose(afp);
                    continue;
                }
            }
            fclose(afp);
        }

        snprintf(out_path, out_sz, "/dev/%.64s", de->d_name);
        closedir(d);
        return 0;
    }
    closedir(d);
    return -1;
}

static inline int8_t golden_quant(int32_t acc, int32_t bias, uint16_t qmult,
                                  uint32_t shift, uint32_t relu_mode, int32_t relu6_max) {
    int64_t sum = (int64_t)acc + (int64_t)bias;
    int64_t prod = sum * (int64_t)qmult;
    int64_t rnd = (shift > 0u) ? ((int64_t)1 << (shift - 1u)) : 0;
    int64_t q = (shift > 0u) ? ((prod + rnd) >> shift) : prod;
    int32_t lo = (relu_mode == KV260_OD_RELU_NONE) ? -128 : 0;
    int32_t hi = (relu_mode == KV260_OD_RELU_CLIP6 && relu6_max > 0 && relu6_max < 127)
                 ? relu6_max : 127;
    if (q < (int64_t)lo) q = (int64_t)lo;
    if (q > (int64_t)hi) q = (int64_t)hi;
    return (int8_t)q;
}

static int wait_poll(volatile uint8_t *regs, uint32_t *out_cycles) {
    for (uint32_t iter = 0; iter < 100000000u; ++iter) {
        uint32_t ctrl = rd32(regs, KV260_OD_REG_AP_CTRL);
        if (ctrl & KV260_OD_AP_DONE) {
            if (out_cycles) *out_cycles = rd32(regs, KV260_OD_REG_CYCLE_COUNT);
            return 0;
        }
    }
    return -1;
}

static int wait_uio_irq(struct dpu_core *core, uint32_t *out_cycles) {
    struct pollfd pfd;
    pfd.fd = core->uio_fd;
    pfd.events = POLLIN;
    pfd.revents = 0;

    int rc = poll(&pfd, 1, 5000);
    if (rc <= 0 || !(pfd.revents & POLLIN)) {
        fprintf(stderr, "[selftest] Core %d UIO poll() failed/timeout (rc=%d, revents=0x%x, errno=%d)\n",
                core->id, rc, pfd.revents, errno);
        return -1;
    }

    uint32_t irq_count = 0;
    ssize_t nr = read(core->uio_fd, &irq_count, sizeof(irq_count));
    if (nr != (ssize_t)sizeof(irq_count)) {
        perror("[selftest] UIO read() irq_count");
        return -1;
    }

    uint32_t isr = rd32(core->regs, KV260_OD_REG_ISR);
    wr32(core->regs, KV260_OD_REG_IER, 0x0u);
    wr32(core->regs, KV260_OD_REG_GIE, 0x0u);
    clear_isr(core->regs);

    uint32_t ctrl = rd32(core->regs, KV260_OD_REG_AP_CTRL);
    if (!(ctrl & (KV260_OD_AP_DONE | KV260_OD_AP_IDLE))) {
        fprintf(stderr, "[selftest] Core %d IRQ fired but ctrl=0x%08x isr=0x%08x\n",
                core->id, ctrl, isr);
        return -1;
    }
    if (out_cycles) *out_cycles = rd32(core->regs, KV260_OD_REG_CYCLE_COUNT);
    return 0;
}

static int run_dpu_single(struct dpu_core *core, int use_irq,
                          uint32_t op_mode, uint32_t w, uint32_t h,
                          uint32_t ci, uint32_t co, uint32_t stride,
                          uint32_t act_off_w, uint32_t wgt_off_w,
                          uint32_t bias_off_w, uint32_t qmult_off_w,
                          uint32_t out_off_w, uint32_t shift,
                          uint32_t relu_mode, uint32_t relu6_max,
                          uint32_t *out_cycles) {
    volatile uint8_t *regs = core->regs;
    reset_ap_ctrl_before_start(regs);
    wr32(regs, KV260_OD_REG_MEM_IN_LO, core->phys_base);
    wr32(regs, KV260_OD_REG_MEM_IN_HI, 0u);
    wr32(regs, KV260_OD_REG_MEM_OUT_LO, core->phys_base);
    wr32(regs, KV260_OD_REG_MEM_OUT_HI, 0u);
    wr32(regs, KV260_OD_REG_CMD_OFFSET_WORDS, 0u);
    wr32(regs, KV260_OD_REG_CMD_COUNT, 0u);
    wr32(regs, KV260_OD_REG_OP_MODE, op_mode);
    wr32(regs, KV260_OD_REG_WIDTH, w);
    wr32(regs, KV260_OD_REG_HEIGHT, h);
    wr32(regs, KV260_OD_REG_IN_CH, ci);
    wr32(regs, KV260_OD_REG_OUT_CH, co);
    wr32(regs, KV260_OD_REG_STRIDE, stride);
    wr32(regs, KV260_OD_REG_ACT_OFFSET_WORDS, act_off_w);
    wr32(regs, KV260_OD_REG_WGT_OFFSET_WORDS, wgt_off_w);
    wr32(regs, KV260_OD_REG_BIAS_OFFSET_WORDS, bias_off_w);
    wr32(regs, KV260_OD_REG_QMULT_OFFSET_WORDS, qmult_off_w);
    wr32(regs, KV260_OD_REG_OUT_OFFSET_WORDS, out_off_w);
    wr32(regs, KV260_OD_REG_SHIFT_BITS, shift);
    wr32(regs, KV260_OD_REG_RELU_MODE, relu_mode);
    wr32(regs, KV260_OD_REG_RELU6_MAX, relu6_max);

    wr32(regs, KV260_OD_REG_IER, 0x0u);
    wr32(regs, KV260_OD_REG_GIE, 0x0u);
    clear_isr(regs);
    if (use_irq) {
        wr32(regs, KV260_OD_REG_IER, 0x1u);
        wr32(regs, KV260_OD_REG_GIE, 0x1u);
        uint32_t unmask = 1u;
        if (write(core->uio_fd, &unmask, sizeof(unmask)) != (ssize_t)sizeof(unmask)) {
            perror("[selftest] UIO write(1) unmask");
            return -1;
        }
    }

    wr32(regs, KV260_OD_REG_AP_CTRL, KV260_OD_AP_START);

    if (use_irq) return wait_uio_irq(core, out_cycles);
    if (wait_poll(regs, out_cycles) != 0) {
        fprintf(stderr, "[selftest] ERROR: Core %d timeout (ctrl=0x%08x)\n",
                core->id, rd32(regs, KV260_OD_REG_AP_CTRL));
        return -1;
    }
    return 0;
}

static int run_dpu_cmdlist(struct dpu_core *core, int use_irq,
                           uint32_t cmd_offset_words, uint32_t cmd_count,
                           uint32_t *out_cycles) {
    volatile uint8_t *regs = core->regs;
    reset_ap_ctrl_before_start(regs);
    wr32(regs, KV260_OD_REG_MEM_IN_LO, core->phys_base);
    wr32(regs, KV260_OD_REG_MEM_IN_HI, 0u);
    wr32(regs, KV260_OD_REG_MEM_OUT_LO, core->phys_base);
    wr32(regs, KV260_OD_REG_MEM_OUT_HI, 0u);
    wr32(regs, KV260_OD_REG_CMD_OFFSET_WORDS, cmd_offset_words);
    wr32(regs, KV260_OD_REG_CMD_COUNT, cmd_count);

    wr32(regs, KV260_OD_REG_IER, 0x0u);
    wr32(regs, KV260_OD_REG_GIE, 0x0u);
    clear_isr(regs);
    if (use_irq) {
        wr32(regs, KV260_OD_REG_IER, 0x1u);
        wr32(regs, KV260_OD_REG_GIE, 0x1u);
        uint32_t unmask = 1u;
        if (write(core->uio_fd, &unmask, sizeof(unmask)) != (ssize_t)sizeof(unmask)) {
            perror("[selftest] UIO write(1) unmask");
            return -1;
        }
    }

    wr32(regs, KV260_OD_REG_AP_CTRL, KV260_OD_AP_START);

    if (use_irq) return wait_uio_irq(core, out_cycles);
    if (wait_poll(regs, out_cycles) != 0) {
        fprintf(stderr, "[selftest] ERROR: Core %d cmdlist timeout (ctrl=0x%08x)\n",
                core->id, rd32(regs, KV260_OD_REG_AP_CTRL));
        return -1;
    }
    return 0;
}

static void ref_conv_1x1_or_3x3(const int8_t *act_in, const int8_t *wgt,
                                const int32_t *bias, const uint16_t *qmult,
                                int8_t *act_out, uint32_t is_3x3,
                                uint32_t w, uint32_t h, uint32_t ci, uint32_t co,
                                uint32_t stride, uint32_t shift,
                                uint32_t relu_mode, uint32_t relu6_max) {
    const uint32_t eff_st = (is_3x3 && stride >= 2u) ? 2u : 1u;
    const uint32_t ow = (eff_st == 2u) ? ((w + 1u) / 2u) : w;
    const uint32_t oh = (eff_st == 2u) ? ((h + 1u) / 2u) : h;
    const uint32_t in_pix = w * h;
    const uint32_t out_pix = ow * oh;
    const uint32_t icg_cnt = ci / 16u;
    const uint32_t ocg_cnt = co / 16u;
    const uint32_t k_cnt = is_3x3 ? 9u : 1u;

    for (uint32_t ocg = 0; ocg < ocg_cnt; ++ocg) {
        for (uint32_t oy = 0; oy < oh; ++oy) {
            for (uint32_t ox = 0; ox < ow; ++ox) {
                for (uint32_t c_o = 0; c_o < 16u; ++c_o) {
                    int32_t acc = 0;
                    for (uint32_t icg = 0; icg < icg_cnt; ++icg) {
                        for (uint32_t k = 0; k < k_cnt; ++k) {
                            int ky = is_3x3 ? (int)(k / 3u) : 0;
                            int kx = is_3x3 ? (int)(k % 3u) : 0;
                            int iy = is_3x3 ? ((int)(oy * eff_st) + ky - 1) : (int)oy;
                            int ix = is_3x3 ? ((int)(ox * eff_st) + kx - 1) : (int)ox;
                            if (iy >= 0 && iy < (int)h && ix >= 0 && ix < (int)w) {
                                const int8_t *ap = act_in + (icg * in_pix + (uint32_t)iy * w + (uint32_t)ix) * 16u;
                                const int8_t *wp = wgt + ((ocg * icg_cnt * k_cnt + icg * k_cnt + k) * 16u + c_o) * 16u;
                                for (uint32_t c_i = 0; c_i < 16u; ++c_i) {
                                    acc += (int32_t)ap[c_i] * (int32_t)wp[c_i];
                                }
                            }
                        }
                    }
                    uint32_t ch = ocg * 16u + c_o;
                    act_out[(ocg * out_pix + oy * ow + ox) * 16u + c_o] =
                        golden_quant(acc, bias[ch], qmult[ch], shift, relu_mode, (int32_t)relu6_max);
                }
            }
        }
    }
}

static void ref_dwconv3x3(const int8_t *act_in, const int8_t *wgt,
                          const int32_t *bias, const uint16_t *qmult,
                          int8_t *act_out, uint32_t w, uint32_t h, uint32_t ci,
                          uint32_t stride, uint32_t shift,
                          uint32_t relu_mode, uint32_t relu6_max) {
    const uint32_t eff_st = (stride >= 2u) ? 2u : 1u;
    const uint32_t ow = (eff_st == 2u) ? ((w + 1u) / 2u) : w;
    const uint32_t oh = (eff_st == 2u) ? ((h + 1u) / 2u) : h;
    const uint32_t in_pix = w * h;
    const uint32_t out_pix = ow * oh;
    const uint32_t cg_cnt = ci / 16u;

    for (uint32_t cg = 0; cg < cg_cnt; ++cg) {
        for (uint32_t oy = 0; oy < oh; ++oy) {
            for (uint32_t ox = 0; ox < ow; ++ox) {
                int iy0 = (int)(oy * eff_st) - 1;
                int ix0 = (int)(ox * eff_st) - 1;
                for (uint32_t c = 0; c < 16u; ++c) {
                    int32_t acc = 0;
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            int iy = iy0 + ky;
                            int ix = ix0 + kx;
                            if (iy >= 0 && iy < (int)h && ix >= 0 && ix < (int)w) {
                                int8_t av = act_in[(cg * in_pix + (uint32_t)iy * w + (uint32_t)ix) * 16u + c];
                                int8_t wv = wgt[(cg * 9u + (uint32_t)(ky * 3 + kx)) * 16u + c];
                                acc += (int32_t)av * (int32_t)wv;
                            }
                        }
                    }
                    uint32_t ch = cg * 16u + c;
                    act_out[(cg * out_pix + oy * ow + ox) * 16u + c] =
                        golden_quant(acc, bias[ch], qmult[ch], shift, relu_mode, (int32_t)relu6_max);
                }
            }
        }
    }
}

static int test_single_ops_on_core(struct dpu_core *core) {
    const uint32_t shift = 16u;
    const uint32_t out_off_w = (4U << 20) >> 4;
    int8_t *buf_in = (int8_t *)core->cma_base;
    int8_t *buf_out = (int8_t *)(core->cma_base + (4U << 20));
    int8_t *ref_buf = (int8_t *)malloc(2U << 20);
    if (!ref_buf) return -1;

    /* (a.1) CONV1X1 across relu_mode 0, 1, 2 */
    for (uint32_t rmode = 0u; rmode <= 2u; ++rmode) {
        const uint32_t W = 20u, H = 12u, CI = 32u, CO = 64u;
        const uint32_t act_w = (CI / 16u) * W * H;
        const uint32_t wgt_w = (CO / 16u) * (CI / 16u) * 16u;
        const uint32_t bias_w = (CO / 16u) * 4u;
        const uint32_t qmult_w = (CO / 16u) * 2u;
        const uint32_t w_off = act_w;
        const uint32_t b_off = w_off + wgt_w;
        const uint32_t q_off = b_off + bias_w;
        const size_t out_bytes = (size_t)W * H * CO;

        for (uint32_t i = 0; i < act_w; ++i)
            for (int c = 0; c < 16; ++c)
                buf_in[i * 16u + (uint32_t)c] = (int8_t)(((int)((i * 7u + (uint32_t)c * 13u + (uint32_t)core->id) % 63u)) - 31);
        for (uint32_t i = 0; i < wgt_w; ++i)
            for (int c = 0; c < 16; ++c)
                buf_in[(w_off + i) * 16u + (uint32_t)c] = (int8_t)(((int)((i * 11u + (uint32_t)c * 5u) % 41u)) - 20);
        int32_t *bias_i32 = (int32_t *)(buf_in + b_off * 16u);
        for (uint32_t c = 0; c < CO; ++c) bias_i32[c] = (int32_t)(c * 29u) - 450;
        uint16_t *qm_u16 = (uint16_t *)(buf_in + q_off * 16u);
        for (uint32_t c = 0; c < CO; ++c) qm_u16[c] = (uint16_t)(420u + c * 19u);

        memset(buf_out, 0x5A, out_bytes);
        uint32_t cyc = 0;
        if (run_dpu_single(core, 0, KV260_OD_OP_CONV1X1, W, H, CI, CO, 1u,
                           0u, w_off, b_off, q_off, out_off_w, shift, rmode, 96u, &cyc) != 0) {
            free(ref_buf);
            return -1;
        }
        ref_conv_1x1_or_3x3(buf_in, buf_in + w_off * 16u, bias_i32, qm_u16, ref_buf,
                            0u, W, H, CI, CO, 1u, shift, rmode, 96u);
        size_t mismatches = 0;
        for (size_t i = 0; i < out_bytes; ++i) {
            if (buf_out[i] != ref_buf[i]) mismatches++;
        }
        printf("[selftest] Core %d CONV1X1 (20x12, 32->64, relu=%u): cycles=%u (%.2f us @ 200MHz) | mismatches=%zu\n",
               core->id, rmode, cyc, (double)cyc / DEFAULT_PL_MHZ, mismatches);
        if (mismatches != 0) { free(ref_buf); return -1; }
        (void)qmult_w;
    }

    /* (a.2) DWCONV3X3 stride=1 & stride=2 */
    for (uint32_t st = 1u; st <= 2u; ++st) {
        const uint32_t W = 20u, H = 12u, CI = 32u;
        const uint32_t ow = (st == 2u) ? ((W + 1u) / 2u) : W;
        const uint32_t oh = (st == 2u) ? ((H + 1u) / 2u) : H;
        const uint32_t act_w = (CI / 16u) * W * H;
        const uint32_t wgt_w = (CI / 16u) * 9u;
        const uint32_t bias_w = (CI / 16u) * 4u;
        const uint32_t w_off = act_w;
        const uint32_t b_off = w_off + wgt_w;
        const uint32_t q_off = b_off + bias_w;
        const size_t out_bytes = (size_t)ow * oh * CI;

        for (uint32_t i = 0; i < act_w; ++i)
            for (int c = 0; c < 16; ++c)
                buf_in[i * 16u + (uint32_t)c] = (int8_t)(((int)((i * 5u + (uint32_t)c * 9u) % 51u)) - 25);
        for (uint32_t i = 0; i < wgt_w; ++i)
            for (int c = 0; c < 16; ++c)
                buf_in[(w_off + i) * 16u + (uint32_t)c] = (int8_t)(((int)((i * 3u + (uint32_t)c * 7u) % 31u)) - 15);
        int32_t *bias_i32 = (int32_t *)(buf_in + b_off * 16u);
        for (uint32_t c = 0; c < CI; ++c) bias_i32[c] = (int32_t)(c * 13u) - 100;
        uint16_t *qm_u16 = (uint16_t *)(buf_in + q_off * 16u);
        for (uint32_t c = 0; c < CI; ++c) qm_u16[c] = (uint16_t)(512u + c * 13u);

        memset(buf_out, 0x5A, out_bytes);
        uint32_t cyc = 0;
        if (run_dpu_single(core, 0, KV260_OD_OP_DWCONV3X3, W, H, CI, CI, st,
                           0u, w_off, b_off, q_off, out_off_w, shift, KV260_OD_RELU_STD, 0u, &cyc) != 0) {
            free(ref_buf);
            return -1;
        }
        ref_dwconv3x3(buf_in, buf_in + w_off * 16u, bias_i32, qm_u16, ref_buf,
                      W, H, CI, st, shift, KV260_OD_RELU_STD, 0u);
        size_t mismatches = 0;
        for (size_t i = 0; i < out_bytes; ++i) {
            if (buf_out[i] != ref_buf[i]) mismatches++;
        }
        printf("[selftest] Core %d DWCONV3X3 (20x12, 32ch, s=%u): cycles=%u (%.2f us @ 200MHz) | mismatches=%zu\n",
               core->id, st, cyc, (double)cyc / DEFAULT_PL_MHZ, mismatches);
        if (mismatches != 0) { free(ref_buf); return -1; }
    }

    /* (a.3) CONV3X3 stride=1 & stride=2 (28x22 exercises multi-tile >512px) */
    for (uint32_t st = 1u; st <= 2u; ++st) {
        const uint32_t W = 28u, H = 22u, CI = 16u, CO = 32u;
        const uint32_t ow = (st == 2u) ? ((W + 1u) / 2u) : W;
        const uint32_t oh = (st == 2u) ? ((H + 1u) / 2u) : H;
        const uint32_t act_w = (CI / 16u) * W * H;
        const uint32_t wgt_w = (CO / 16u) * (CI / 16u) * 9u * 16u;
        const uint32_t bias_w = (CO / 16u) * 4u;
        const uint32_t w_off = act_w;
        const uint32_t b_off = w_off + wgt_w;
        const uint32_t q_off = b_off + bias_w;
        const size_t out_bytes = (size_t)ow * oh * CO;

        for (uint32_t i = 0; i < act_w; ++i)
            for (int c = 0; c < 16; ++c)
                buf_in[i * 16u + (uint32_t)c] = (int8_t)(((int)((i * 9u + (uint32_t)c * 3u) % 47u)) - 23);
        for (uint32_t i = 0; i < wgt_w; ++i)
            for (int c = 0; c < 16; ++c)
                buf_in[(w_off + i) * 16u + (uint32_t)c] = (int8_t)(((int)((i * 7u + (uint32_t)c * 11u) % 35u)) - 17);
        int32_t *bias_i32 = (int32_t *)(buf_in + b_off * 16u);
        for (uint32_t c = 0; c < CO; ++c) bias_i32[c] = (int32_t)(c * 23u) - 300;
        uint16_t *qm_u16 = (uint16_t *)(buf_in + q_off * 16u);
        for (uint32_t c = 0; c < CO; ++c) qm_u16[c] = (uint16_t)(380u + c * 17u);

        memset(buf_out, 0x5A, out_bytes);
        uint32_t cyc = 0;
        if (run_dpu_single(core, 0, KV260_OD_OP_CONV3X3, W, H, CI, CO, st,
                           0u, w_off, b_off, q_off, out_off_w, shift, KV260_OD_RELU_STD, 0u, &cyc) != 0) {
            free(ref_buf);
            return -1;
        }
        ref_conv_1x1_or_3x3(buf_in, buf_in + w_off * 16u, bias_i32, qm_u16, ref_buf,
                            1u, W, H, CI, CO, st, shift, KV260_OD_RELU_STD, 0u);
        size_t mismatches = 0;
        for (size_t i = 0; i < out_bytes; ++i) {
            if (buf_out[i] != ref_buf[i]) mismatches++;
        }
        printf("[selftest] Core %d CONV3X3 (28x22, 16->32, s=%u): cycles=%u (%.2f us @ 200MHz) | mismatches=%zu\n",
               core->id, st, cyc, (double)cyc / DEFAULT_PL_MHZ, mismatches);
        if (mismatches != 0) { free(ref_buf); return -1; }
    }

    free(ref_buf);
    return 0;
}

static void setup_3layer_cmd_chain(struct dpu_core *core, uint32_t seed,
                                   int8_t *ref_out, size_t *out_bytes_p,
                                   uint32_t *cmd_off_w_p, uint32_t *final_out_off_b_p) {
    const uint32_t shift = 16u;
    const uint32_t ping_w = 0u;
    const uint32_t pong_w = (2U << 20) >> 4;
    const uint32_t cmd_w  = (4U << 20) >> 4;
    const uint32_t blob_w = (5U << 20) >> 4;

    uint8_t *base = core->cma_base;
    int8_t *ping_ptr = (int8_t *)(base + (ping_w << 4));
    int8_t *pong_ptr = (int8_t *)(base + (pong_w << 4));

    /* Input: 16x16x16 */
    for (uint32_t i = 0; i < 256u; ++i) {
        for (int c = 0; c < 16; ++c) {
            ping_ptr[i * 16u + (uint32_t)c] = (int8_t)(((int)((i * 3u + (uint32_t)c * 5u + seed) % 41u)) - 20);
        }
    }

    uint32_t cur = blob_w;
    /* L0: CONV3X3 16x16 16->32 s=2 -> 8x8x32 */
    const uint32_t w0_off = cur; const uint32_t w0_len = 2u * 1u * 9u * 16u; cur += w0_len;
    const uint32_t b0_off = cur; const uint32_t b0_len = 2u * 4u; cur += b0_len;
    const uint32_t q0_off = cur; const uint32_t q0_len = 2u * 2u; cur += q0_len;
    /* L1: DWCONV3X3 8x8 32 s=1 -> 8x8x32 */
    const uint32_t w1_off = cur; const uint32_t w1_len = 2u * 9u; cur += w1_len;
    const uint32_t b1_off = cur; const uint32_t b1_len = 2u * 4u; cur += b1_len;
    const uint32_t q1_off = cur; const uint32_t q1_len = 2u * 2u; cur += q1_len;
    /* L2: CONV1X1 8x8 32->16 s=1 -> 8x8x16 */
    const uint32_t w2_off = cur; const uint32_t w2_len = 1u * 2u * 16u; cur += w2_len;
    const uint32_t b2_off = cur; const uint32_t b2_len = 1u * 4u; cur += b2_len;
    const uint32_t q2_off = cur; const uint32_t q2_len = 1u * 2u; cur += q2_len;

    for (uint32_t i = blob_w; i < cur; ++i) {
        for (int c = 0; c < 16; ++c) {
            base[i * 16u + (uint32_t)c] = (uint8_t)(int8_t)(((int)((i + (uint32_t)c * 3u + seed) % 21u)) - 10);
        }
    }
    int32_t *b0_i32 = (int32_t *)(base + (b0_off << 4));
    int32_t *b1_i32 = (int32_t *)(base + (b1_off << 4));
    int32_t *b2_i32 = (int32_t *)(base + (b2_off << 4));
    for (uint32_t c = 0; c < 32u; ++c) b0_i32[c] = (int32_t)(c * 17u) - 180;
    for (uint32_t c = 0; c < 32u; ++c) b1_i32[c] = (int32_t)(c * 11u) - 90;
    for (uint32_t c = 0; c < 16u; ++c) b2_i32[c] = (int32_t)(c * 29u) - 150;

    uint16_t *q0_u16 = (uint16_t *)(base + (q0_off << 4));
    uint16_t *q1_u16 = (uint16_t *)(base + (q1_off << 4));
    uint16_t *q2_u16 = (uint16_t *)(base + (q2_off << 4));
    for (uint32_t c = 0; c < 32u; ++c) q0_u16[c] = (uint16_t)(600u + c * 7u);
    for (uint32_t c = 0; c < 32u; ++c) q1_u16[c] = (uint16_t)(580u + c * 9u);
    for (uint32_t c = 0; c < 16u; ++c) q2_u16[c] = (uint16_t)(620u + c * 11u);

    kv260_od_cmd_t *cmds = (kv260_od_cmd_t *)(base + (cmd_w << 4));
    memset(cmds, 0, 3u * sizeof(kv260_od_cmd_t));
    cmds[0] = (kv260_od_cmd_t){
        KV260_OD_OP_CONV3X3, 16u, 16u, 16u, 32u, 2u,
        ping_w, w0_off, b0_off, q0_off, pong_w, shift, KV260_OD_RELU_STD, 0u, 0u, 0u
    };
    cmds[1] = (kv260_od_cmd_t){
        KV260_OD_OP_DWCONV3X3, 8u, 8u, 32u, 32u, 1u,
        pong_w, w1_off, b1_off, q1_off, ping_w, shift, KV260_OD_RELU_STD, 0u, 0u, 0u
    };
    cmds[2] = (kv260_od_cmd_t){
        KV260_OD_OP_CONV1X1, 8u, 8u, 32u, 16u, 1u,
        ping_w, w2_off, b2_off, q2_off, pong_w, shift, KV260_OD_RELU_NONE, 0u, 0u, 0u
    };

    /* Compute golden 3-layer chain output in host memory */
    int8_t *tmp0 = (int8_t *)malloc(8u * 8u * 32u);
    int8_t *tmp1 = (int8_t *)malloc(8u * 8u * 32u);
    ref_conv_1x1_or_3x3(ping_ptr, (const int8_t *)(base + (w0_off << 4)), b0_i32, q0_u16, tmp0,
                        1u, 16u, 16u, 16u, 32u, 2u, shift, KV260_OD_RELU_STD, 0u);
    ref_dwconv3x3(tmp0, (const int8_t *)(base + (w1_off << 4)), b1_i32, q1_u16, tmp1,
                  8u, 8u, 32u, 1u, shift, KV260_OD_RELU_STD, 0u);
    ref_conv_1x1_or_3x3(tmp1, (const int8_t *)(base + (w2_off << 4)), b2_i32, q2_u16, ref_out,
                        0u, 8u, 8u, 32u, 16u, 1u, shift, KV260_OD_RELU_NONE, 0u);
    free(tmp0);
    free(tmp1);

    memset(pong_ptr, 0xA5, 8u * 8u * 16u);
    *out_bytes_p = 8u * 8u * 16u;
    *cmd_off_w_p = cmd_w;
    *final_out_off_b_p = pong_w << 4;
}

static int test_cmdlist_and_irq_on_core(struct dpu_core *core, int use_irq) {
    int8_t *ref_out = (int8_t *)malloc(4096);
    if (!ref_out) return -1;
    size_t out_bytes = 0;
    uint32_t cmd_w = 0, out_b = 0, cyc = 0;

    setup_3layer_cmd_chain(core, (uint32_t)(core->id * 17 + (use_irq ? 5 : 0)),
                           ref_out, &out_bytes, &cmd_w, &out_b);
    if (run_dpu_cmdlist(core, use_irq, cmd_w, 3u, &cyc) != 0) {
        free(ref_out);
        return -1;
    }

    const int8_t *got = (const int8_t *)(core->cma_base + out_b);
    size_t mismatches = 0;
    for (size_t i = 0; i < out_bytes; ++i) {
        if (got[i] != ref_out[i]) mismatches++;
    }
    printf("[selftest] Core %d 3-layer Command-List (%s): cycles=%u (%.2f us @ 200MHz) | mismatches=%zu\n",
           core->id, use_irq ? "UIO IRQ" : "poll", cyc, (double)cyc / DEFAULT_PL_MHZ, mismatches);
    free(ref_out);
    return (mismatches == 0) ? 0 : -1;
}

struct stress_arg {
    struct dpu_core *core;
    int              rounds;
    int              use_irq;
    int              failed;
    size_t           total_mismatches;
    uint64_t         total_cycles;
};

static void *dual_core_stress_worker(void *ptr) {
    struct stress_arg *a = (struct stress_arg *)ptr;
    int8_t *ref_out = (int8_t *)malloc(4096);
    if (!ref_out) {
        a->failed = 1;
        return NULL;
    }
    for (int r = 0; r < a->rounds; ++r) {
        size_t out_bytes = 0;
        uint32_t cmd_w = 0, out_b = 0, cyc = 0;
        setup_3layer_cmd_chain(a->core, (uint32_t)(a->core->id * 100 + r),
                               ref_out, &out_bytes, &cmd_w, &out_b);
        if (run_dpu_cmdlist(a->core, a->use_irq, cmd_w, 3u, &cyc) != 0) {
            a->failed = 1;
            break;
        }
        const int8_t *got = (const int8_t *)(a->core->cma_base + out_b);
        for (size_t i = 0; i < out_bytes; ++i) {
            if (got[i] != ref_out[i]) a->total_mismatches++;
        }
        a->total_cycles += cyc;
    }
    free(ref_out);
    if (a->total_mismatches != 0) a->failed = 1;
    return NULL;
}

static int test_concurrent_dual_core(struct dpu_core *core0, struct dpu_core *core1) {
    const int ROUNDS = 16;
    struct stress_arg a0 = {core0, ROUNDS, 1, 0, 0, 0};
    struct stress_arg a1 = {core1, ROUNDS, 1, 0, 0, 0};
    pthread_t t0, t1;

    double ts0 = now_ms();
    pthread_create(&t0, NULL, dual_core_stress_worker, &a0);
    pthread_create(&t1, NULL, dual_core_stress_worker, &a1);
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);
    double wall_ms = now_ms() - ts0;

    printf("[selftest] Concurrent Dual-Core Stress (%d rounds x 2 cores, UIO IRQ): wall=%.2f ms | "
           "C0(cyc=%llu, mis=%zu) C1(cyc=%llu, mis=%zu)\n",
           ROUNDS, wall_ms,
           (unsigned long long)a0.total_cycles, a0.total_mismatches,
           (unsigned long long)a1.total_cycles, a1.total_mismatches);
    return (a0.failed || a1.failed) ? -1 : 0;
}

int main(void) {
    struct dpu_core cores[2];
    memset(cores, 0, sizeof(cores));
    cores[0].id = 0;
    cores[1].id = 1;

    if (find_uio_dev("kv260_od_dpu0", CORE0_PHYS_ADDR, cores[0].uio_path, sizeof(cores[0].uio_path)) != 0 ||
        find_uio_dev("kv260_od_dpu1", CORE1_PHYS_ADDR, cores[1].uio_path, sizeof(cores[1].uio_path)) != 0) {
        fprintf(stderr, "[selftest] ERROR: Could not locate both UIO devices 'kv260_od_dpu0' (0xA0000000) and 'kv260_od_dpu1' (0xA0010000).\n");
        return 1;
    }

    cores[0].uio_fd = open(cores[0].uio_path, O_RDWR | O_SYNC);
    cores[1].uio_fd = open(cores[1].uio_path, O_RDWR | O_SYNC);
    int cma_fd = open("/dev/dpu_cma", O_RDWR);
    if (cores[0].uio_fd < 0 || cores[1].uio_fd < 0 || cma_fd < 0) {
        perror("[selftest] open uio/cma failed");
        return 1;
    }

    struct dpu_cma_alloc alloc = {CMA_TOTAL_BYTES, 0};
    if (ioctl(cma_fd, DPU_CMA_IOC_ALLOC, &alloc) < 0) {
        perror("[selftest] DPU_CMA_IOC_ALLOC");
        return 1;
    }

    uint8_t *cma = (uint8_t *)mmap(NULL, (size_t)alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED, cma_fd, 0);
    cores[0].regs = (volatile uint8_t *)mmap(NULL, CORE_MMIO_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, cores[0].uio_fd, 0);
    cores[1].regs = (volatile uint8_t *)mmap(NULL, CORE_MMIO_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, cores[1].uio_fd, 0);
    if (cma == MAP_FAILED || cores[0].regs == MAP_FAILED || cores[1].regs == MAP_FAILED) {
        perror("[selftest] mmap failed");
        return 1;
    }

    cores[0].phys_base = (uint32_t)alloc.phys_addr;
    cores[0].cma_base  = cma;
    cores[1].phys_base = (uint32_t)(alloc.phys_addr + CORE_CMA_SLICE);
    cores[1].cma_base  = cma + CORE_CMA_SLICE;

    printf("[selftest] Mapped %s (0xA0000000) + %s (0xA0010000) + /dev/dpu_cma (32 MB @ phys=0x%llx)\n",
           cores[0].uio_path, cores[1].uio_path, (unsigned long long)alloc.phys_addr);

    int rc = 0;
    for (int i = 0; i < 2; ++i) {
        if (test_single_ops_on_core(&cores[i]) != 0) { rc = 1; goto out; }
        if (test_cmdlist_and_irq_on_core(&cores[i], 0) != 0) { rc = 1; goto out; }
        if (test_cmdlist_and_irq_on_core(&cores[i], 1) != 0) { rc = 1; goto out; }
    }
    if (test_concurrent_dual_core(&cores[0], &cores[1]) != 0) { rc = 1; goto out; }

    printf("PASS: Dual-Core kv260_od_dpu selftest passed (CONV1X1, DWCONV3X3, CONV3X3, Command-List, UIO IRQ, Concurrent 2x Stress = 0 mismatches).\n");

out:
    munmap((void *)cores[0].regs, CORE_MMIO_SIZE);
    munmap((void *)cores[1].regs, CORE_MMIO_SIZE);
    munmap(cma, (size_t)alloc.size);
    close(cma_fd);
    close(cores[0].uio_fd);
    close(cores[1].uio_fd);
    return rc;
}
