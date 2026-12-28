// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// KV260 Dual-Core INT8 Object Detection DPU (47-Layer MobileNetV1-SSD) Silicon Profiler & Roofline Audit
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "../common/od_dpu_hw_regs.h"
#include "../common/od_model_pack.h"
#include "../driver/dpu_cma.h"

_Static_assert(sizeof(kv260_od_cmd_t) == 64, "kv260_od_cmd_t must be 64 bytes");
_Static_assert(sizeof(kvod_header_t) == 64, "kvod_header_t must be 64 bytes");
_Static_assert(sizeof(kvod_head_meta_t) == 64, "kvod_head_meta_t must be 64 bytes");

#define DEFAULT_PL_CLK_HZ 200000000.0
#define CORE0_PHYS_ADDR   0xA0000000ULL
#define CORE1_PHYS_ADDR   0xA0010000ULL
#define CORE_MMIO_SIZE    0x10000UL
#define CMA_TOTAL_BYTES   (32UL << 20)
#define ARENA0_OFF_BYTES  (0UL << 20)
#define ARENA1_OFF_BYTES  (8UL << 20)
#define BLOB_OFF_BYTES    (16UL << 20)
#define BLOB_MAX_BYTES    (16UL << 20)
#define PW_TILE_PIXELS    512u

static const char *MOBILENET_SSD_47_NAMES[47] = {
    "conv0",
    "conv1/dw", "conv1",
    "conv2/dw", "conv2",
    "conv3/dw", "conv3",
    "conv4/dw", "conv4",
    "conv5/dw", "conv5",
    "conv6/dw", "conv6",
    "conv7/dw", "conv7",
    "conv8/dw", "conv8",
    "conv9/dw", "conv9",
    "conv10/dw", "conv10",
    "conv11/dw", "conv11",
    "conv11_mbox_loc", "conv11_mbox_conf",
    "conv12/dw", "conv12",
    "conv13/dw", "conv13",
    "conv13_mbox_loc", "conv13_mbox_conf",
    "conv14_1", "conv14_2",
    "conv14_2_mbox_loc", "conv14_2_mbox_conf",
    "conv15_1", "conv15_2",
    "conv15_2_mbox_loc", "conv15_2_mbox_conf",
    "conv16_1", "conv16_2",
    "conv16_2_mbox_loc", "conv16_2_mbox_conf",
    "conv17_1", "conv17_2",
    "conv17_2_mbox_loc", "conv17_2_mbox_conf"
};

struct dpu_core {
    int               id;
    int               uio_fd;
    char              uio_path[128];
    volatile uint8_t *regs;
    uint32_t          phys_cma_base;
    uint32_t          arena_off_bytes;
    uint32_t          arena_base_words;
    uint8_t          *cma_root;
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
    (void)rd32(base, KV260_OD_REG_AP_CTRL);
    (void)rd32(base, KV260_OD_REG_CYCLE_COUNT_CTRL);
    clear_isr(base);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t ua = *(const uint32_t *)a;
    uint32_t ub = *(const uint32_t *)b;
    return (ua > ub) - (ua < ub);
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

static double detect_pl_clk_hz(void) {
    const char *cands[] = {
        "/sys/kernel/debug/clk/pl0_ref/clk_rate",
        "/sys/kernel/debug/clk/fclk0/clk_rate",
        NULL
    };
    for (int i = 0; cands[i] != NULL; ++i) {
        FILE *fp = fopen(cands[i], "r");
        if (fp) {
            unsigned long long hz = 0;
            if (fscanf(fp, "%llu", &hz) == 1 && hz > 1000000ULL) {
                fclose(fp);
                return (double)hz;
            }
            fclose(fp);
        }
    }
    return DEFAULT_PL_CLK_HZ;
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

static int run_dpu_single(const struct dpu_core *core, const kv260_od_cmd_t *patched_cmd,
                          uint32_t *out_cycles) {
    volatile uint8_t *regs = core->regs;
    reset_ap_ctrl_before_start(regs);
    wr32(regs, KV260_OD_REG_MEM_IN_LO, core->phys_cma_base);
    wr32(regs, KV260_OD_REG_MEM_IN_HI, 0u);
    wr32(regs, KV260_OD_REG_MEM_OUT_LO, core->phys_cma_base);
    wr32(regs, KV260_OD_REG_MEM_OUT_HI, 0u);
    wr32(regs, KV260_OD_REG_CMD_OFFSET_WORDS, 0u);
    wr32(regs, KV260_OD_REG_CMD_COUNT, 0u);
    wr32(regs, KV260_OD_REG_OP_MODE, patched_cmd->op_mode);
    wr32(regs, KV260_OD_REG_WIDTH, patched_cmd->width);
    wr32(regs, KV260_OD_REG_HEIGHT, patched_cmd->height);
    wr32(regs, KV260_OD_REG_IN_CH, patched_cmd->in_ch);
    wr32(regs, KV260_OD_REG_OUT_CH, patched_cmd->out_ch);
    wr32(regs, KV260_OD_REG_STRIDE, patched_cmd->stride);
    wr32(regs, KV260_OD_REG_ACT_OFFSET_WORDS, patched_cmd->act_offset_words);
    wr32(regs, KV260_OD_REG_WGT_OFFSET_WORDS, patched_cmd->wgt_offset_words);
    wr32(regs, KV260_OD_REG_BIAS_OFFSET_WORDS, patched_cmd->bias_offset_words);
    wr32(regs, KV260_OD_REG_QMULT_OFFSET_WORDS, patched_cmd->qmult_offset_words);
    wr32(regs, KV260_OD_REG_OUT_OFFSET_WORDS, patched_cmd->out_offset_words);
    wr32(regs, KV260_OD_REG_SHIFT_BITS, patched_cmd->shift_bits);
    wr32(regs, KV260_OD_REG_RELU_MODE, patched_cmd->relu_mode);
    wr32(regs, KV260_OD_REG_RELU6_MAX, patched_cmd->relu6_max);

    wr32(regs, KV260_OD_REG_IER, 0x0u);
    wr32(regs, KV260_OD_REG_GIE, 0x0u);
    clear_isr(regs);
    wr32(regs, KV260_OD_REG_AP_CTRL, KV260_OD_AP_START);

    for (uint32_t iter = 0; iter < 100000000u; ++iter) {
        if (rd32(regs, KV260_OD_REG_AP_CTRL) & KV260_OD_AP_DONE) {
            if (out_cycles) *out_cycles = rd32(regs, KV260_OD_REG_CYCLE_COUNT);
            return 0;
        }
    }
    return -1;
}

static int run_dpu_cmdlist(const struct dpu_core *core, uint32_t cmd_off_w,
                           uint32_t cmd_count, uint32_t *out_cycles) {
    volatile uint8_t *regs = core->regs;
    reset_ap_ctrl_before_start(regs);
    wr32(regs, KV260_OD_REG_MEM_IN_LO, core->phys_cma_base);
    wr32(regs, KV260_OD_REG_MEM_IN_HI, 0u);
    wr32(regs, KV260_OD_REG_MEM_OUT_LO, core->phys_cma_base);
    wr32(regs, KV260_OD_REG_MEM_OUT_HI, 0u);
    wr32(regs, KV260_OD_REG_CMD_OFFSET_WORDS, cmd_off_w);
    wr32(regs, KV260_OD_REG_CMD_COUNT, cmd_count);
    wr32(regs, KV260_OD_REG_IER, 0x0u);
    wr32(regs, KV260_OD_REG_GIE, 0x0u);
    clear_isr(regs);
    wr32(regs, KV260_OD_REG_AP_CTRL, KV260_OD_AP_START);

    for (uint32_t iter = 0; iter < 200000000u; ++iter) {
        if (rd32(regs, KV260_OD_REG_AP_CTRL) & KV260_OD_AP_DONE) {
            if (out_cycles) *out_cycles = rd32(regs, KV260_OD_REG_CYCLE_COUNT);
            return 0;
        }
    }
    return -1;
}

struct cpu_worker_arg {
    const kv260_od_cmd_t *cmd;
    const int8_t         *act_in;
    const int8_t         *weights;
    const int32_t        *biases;
    const uint16_t       *qmults;
    int8_t               *act_out;
    uint32_t              tid;
    uint32_t              nthreads;
};

static inline int32_t dot16_i8(const int8_t *ap, const int8_t *wp) {
#ifdef __ARM_NEON
    int8x16_t va = vld1q_s8(ap);
    int8x16_t vw = vld1q_s8(wp);
    int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vw));
    int16x8_t p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vw));
    int32x4_t sum32 = vaddq_s32(vpaddlq_s16(p_lo), vpaddlq_s16(p_hi));
    return vaddvq_s32(sum32);
#else
    int32_t s = 0;
    for (uint32_t ci = 0; ci < 16u; ++ci) {
        s += (int32_t)ap[ci] * (int32_t)wp[ci];
    }
    return s;
#endif
}

static void *cpu_layer_worker(void *arg_ptr) {
    const struct cpu_worker_arg *a = (const struct cpu_worker_arg *)arg_ptr;
    const kv260_od_cmd_t *c = a->cmd;

    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET((int)(a->tid % 4u), &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

    if (c->op_mode == KV260_OD_OP_CONV1X1 || c->op_mode == KV260_OD_OP_CONV3X3) {
        const uint32_t is_3x3 = (c->op_mode == KV260_OD_OP_CONV3X3) ? 1u : 0u;
        const uint32_t eff_st = (is_3x3 && c->stride >= 2u) ? 2u : 1u;
        const uint32_t ow = (eff_st == 2u) ? ((c->width + 1u) / 2u) : c->width;
        const uint32_t oh = (eff_st == 2u) ? ((c->height + 1u) / 2u) : c->height;
        const uint32_t in_pix = c->width * c->height;
        const uint32_t out_pix = ow * oh;
        const uint32_t icg_cnt = c->in_ch / 16u;
        const uint32_t ocg_cnt = c->out_ch / 16u;
        const uint32_t k_cnt = is_3x3 ? 9u : 1u;

        for (uint32_t ocg = a->tid; ocg < ocg_cnt; ocg += a->nthreads) {
            for (uint32_t oy = 0; oy < oh; ++oy) {
                for (uint32_t ox = 0; ox < ow; ++ox) {
                    int32_t acc[16] = {0};
                    for (uint32_t icg = 0; icg < icg_cnt; ++icg) {
                        for (uint32_t k = 0; k < k_cnt; ++k) {
                            const int ky = is_3x3 ? (int)(k / 3u) : 0;
                            const int kx = is_3x3 ? (int)(k % 3u) : 0;
                            const int iy = is_3x3 ? ((int)(oy * eff_st) + ky - 1) : (int)oy;
                            const int ix = is_3x3 ? ((int)(ox * eff_st) + kx - 1) : (int)ox;
                            if (iy >= 0 && iy < (int)c->height && ix >= 0 && ix < (int)c->width) {
                                const int8_t *ap = a->act_in + (icg * in_pix + (uint32_t)iy * c->width + (uint32_t)ix) * 16u;
                                const int8_t *w_blk = a->weights + (ocg * icg_cnt * k_cnt + icg * k_cnt + k) * 256u;
                                for (uint32_t co = 0; co < 16u; ++co) {
                                    acc[co] += dot16_i8(ap, w_blk + co * 16u);
                                }
                            }
                        }
                    }
                    int8_t *op = a->act_out + (ocg * out_pix + oy * ow + ox) * 16u;
                    for (uint32_t co = 0; co < 16u; ++co) {
                        const uint32_t ch = ocg * 16u + co;
                        op[co] = golden_quant(acc[co], a->biases[ch], a->qmults[ch],
                                              c->shift_bits, c->relu_mode, (int32_t)c->relu6_max);
                    }
                }
            }
        }
    } else {
        const uint32_t in_pix = c->width * c->height;
        const uint32_t eff_st = (c->stride >= 2u) ? 2u : 1u;
        const uint32_t ow = (eff_st == 2u) ? ((c->width + 1u) / 2u) : c->width;
        const uint32_t oh = (eff_st == 2u) ? ((c->height + 1u) / 2u) : c->height;
        const uint32_t out_pix = ow * oh;
        const uint32_t cg_cnt = c->in_ch / 16u;

        for (uint32_t cg = a->tid; cg < cg_cnt; cg += a->nthreads) {
            for (uint32_t oy = 0; oy < oh; ++oy) {
                for (uint32_t ox = 0; ox < ow; ++ox) {
                    const int iy0 = (int)(oy * eff_st) - 1;
                    const int ix0 = (int)(ox * eff_st) - 1;
#ifdef __ARM_NEON
                    int32x4_t acc0 = vdupq_n_s32(0);
                    int32x4_t acc1 = vdupq_n_s32(0);
                    int32x4_t acc2 = vdupq_n_s32(0);
                    int32x4_t acc3 = vdupq_n_s32(0);
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = iy0 + ky;
                            const int ix = ix0 + kx;
                            if (iy >= 0 && iy < (int)c->height && ix >= 0 && ix < (int)c->width) {
                                const int8_t *ap = a->act_in + (cg * in_pix + (uint32_t)iy * c->width + (uint32_t)ix) * 16u;
                                const int8_t *wp = a->weights + (cg * 9u + (uint32_t)(ky * 3 + kx)) * 16u;
                                int8x16_t va = vld1q_s8(ap);
                                int8x16_t vw = vld1q_s8(wp);
                                int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vw));
                                int16x8_t p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vw));
                                acc0 = vaddw_s16(acc0, vget_low_s16(p_lo));
                                acc1 = vaddw_s16(acc1, vget_high_s16(p_lo));
                                acc2 = vaddw_s16(acc2, vget_low_s16(p_hi));
                                acc3 = vaddw_s16(acc3, vget_high_s16(p_hi));
                            }
                        }
                    }
                    int32_t acc[16];
                    vst1q_s32(acc + 0, acc0);
                    vst1q_s32(acc + 4, acc1);
                    vst1q_s32(acc + 8, acc2);
                    vst1q_s32(acc + 12, acc3);
#else
                    int32_t acc[16] = {0};
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = iy0 + ky;
                            const int ix = ix0 + kx;
                            if (iy >= 0 && iy < (int)c->height && ix >= 0 && ix < (int)c->width) {
                                const int8_t *ap = a->act_in + (cg * in_pix + (uint32_t)iy * c->width + (uint32_t)ix) * 16u;
                                const int8_t *wp = a->weights + (cg * 9u + (uint32_t)(ky * 3 + kx)) * 16u;
                                for (uint32_t ch_i = 0; ch_i < 16u; ++ch_i) {
                                    acc[ch_i] += (int32_t)ap[ch_i] * (int32_t)wp[ch_i];
                                }
                            }
                        }
                    }
#endif
                    int8_t *op = a->act_out + (cg * out_pix + oy * ow + ox) * 16u;
                    for (uint32_t ch_i = 0; ch_i < 16u; ++ch_i) {
                        const uint32_t ch = cg * 16u + ch_i;
                        op[ch_i] = golden_quant(acc[ch_i], a->biases[ch], a->qmults[ch],
                                                c->shift_bits, c->relu_mode, (int32_t)c->relu6_max);
                    }
                }
            }
        }
    }
    return NULL;
}

static void run_cpu_layer(const kv260_od_cmd_t *cmd,
                          const int8_t *act_in, const int8_t *weights,
                          const int32_t *biases, const uint16_t *qmults,
                          int8_t *act_out, uint32_t nthreads) {
    if (nthreads <= 1u) {
        struct cpu_worker_arg a = {cmd, act_in, weights, biases, qmults, act_out, 0u, 1u};
        cpu_layer_worker(&a);
        return;
    }
    pthread_t th[4];
    struct cpu_worker_arg args[4];
    const uint32_t nt = (nthreads > 4u) ? 4u : nthreads;
    for (uint32_t t = 0; t < nt; ++t) {
        args[t].cmd = cmd;
        args[t].act_in = act_in;
        args[t].weights = weights;
        args[t].biases = biases;
        args[t].qmults = qmults;
        args[t].act_out = act_out;
        args[t].tid = t;
        args[t].nthreads = nt;
        pthread_create(&th[t], NULL, cpu_layer_worker, &args[t]);
    }
    for (uint32_t t = 0; t < nt; ++t) {
        pthread_join(th[t], NULL);
    }
}

struct dual_cmd_arg {
    const struct dpu_core *core;
    uint32_t               cmd_off_w;
    uint32_t               cmd_count;
    uint32_t               cycles;
    int                    rc;
};

static void *dual_cmd_worker(void *ptr) {
    struct dual_cmd_arg *a = (struct dual_cmd_arg *)ptr;
    a->rc = run_dpu_cmdlist(a->core, a->cmd_off_w, a->cmd_count, &a->cycles);
    return NULL;
}

static const char *op_name_str(uint32_t op) {
    if (op == KV260_OD_OP_CONV1X1) return "CONV1X1";
    if (op == KV260_OD_OP_DWCONV3X3) return "DWCONV3X3";
    return "CONV3X3";
}

struct res_summary {
    uint32_t resolution;
    uint32_t layer_count;
    uint64_t total_macs;
    double   total_ops;
    uint64_t total_logical_bytes;
    uint64_t total_axi_bytes;
    uint64_t total_verified_bytes;
    uint64_t total_mismatches;
    uint64_t fpga_cycles_sum;
    double   fpga_hw_ms;
    double   fpga_wall_ms;
    double   fpga_gops_hw;
    double   fpga_gops_wall;
    uint32_t cmd_1x_cycles;
    double   cmd_1x_hw_ms;
    double   cmd_1x_wall_ms;
    double   cmd_1x_gops;
    double   cmd_1x_fps;
    double   cmd_2x_pair_wall_ms;
    double   cmd_2x_per_frame_ms;
    double   cmd_2x_gops;
    double   cmd_2x_fps;
    double   dual_core_scaling;
    double   cpu_1t_ms;
    double   cpu_4t_ms;
    double   cpu_1t_gops;
    double   cpu_4t_gops;
};

static int profile_model_pack(const char *pack_path, struct dpu_core *cores,
                              double pl_clk_hz, FILE *fcsv, FILE *fjson,
                              int is_last_res, struct res_summary *out_sum) {
    FILE *fp = fopen(pack_path, "rb");
    if (!fp) {
        fprintf(stderr, "[profiler] ERROR: Cannot open '%s': %s\n", pack_path, strerror(errno));
        return -1;
    }

    kvod_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        fprintf(stderr, "[profiler] ERROR: Short header in '%s'\n", pack_path);
        fclose(fp);
        return -1;
    }
    if (hdr.magic != KVOD_MAGIC || hdr.version != KVOD_VERSION ||
        hdr.cmd_count == 0u || hdr.cmd_count > KVOD_MAX_LAYERS ||
        hdr.num_heads > KVOD_MAX_HEADS) {
        fprintf(stderr, "[profiler] ERROR: Invalid KVOD v2 header in '%s' (magic=0x%08x ver=%u cmds=%u heads=%u)\n",
                pack_path, hdr.magic, hdr.version, hdr.cmd_count, hdr.num_heads);
        fclose(fp);
        return -1;
    }

    kvod_head_meta_t *heads = (kvod_head_meta_t *)calloc(hdr.num_heads ? hdr.num_heads : 1u, sizeof(kvod_head_meta_t));
    kv260_od_cmd_t *tmpl_cmds = (kv260_od_cmd_t *)calloc(hdr.cmd_count, sizeof(kv260_od_cmd_t));
    uint8_t *wgt_blob = (uint8_t *)malloc(hdr.blob_size_bytes);
    if (!heads || !tmpl_cmds || !wgt_blob) {
        fclose(fp);
        free(heads);
        free(tmpl_cmds);
        free(wgt_blob);
        return -1;
    }

    if (hdr.num_heads > 0u && fread(heads, sizeof(kvod_head_meta_t), hdr.num_heads, fp) != hdr.num_heads) {
        fprintf(stderr, "[profiler] ERROR: Short HeadMeta table in '%s'\n", pack_path);
        fclose(fp); free(heads); free(tmpl_cmds); free(wgt_blob);
        return -1;
    }
    if (fread(tmpl_cmds, sizeof(kv260_od_cmd_t), hdr.cmd_count, fp) != hdr.cmd_count) {
        fprintf(stderr, "[profiler] ERROR: Short command list in '%s'\n", pack_path);
        fclose(fp); free(heads); free(tmpl_cmds); free(wgt_blob);
        return -1;
    }
    if (fread(wgt_blob, 1, hdr.blob_size_bytes, fp) != hdr.blob_size_bytes) {
        fprintf(stderr, "[profiler] ERROR: Short weight blob in '%s'\n", pack_path);
        fclose(fp); free(heads); free(tmpl_cmds); free(wgt_blob);
        return -1;
    }
    fclose(fp);

    if (hdr.blob_size_bytes > BLOB_MAX_BYTES || hdr.arena_size_bytes > (ARENA1_OFF_BYTES - ARENA0_OFF_BYTES)) {
        fprintf(stderr, "[profiler] ERROR: Arena (%u B) or blob (%u B) exceeds CMA partition\n",
                hdr.arena_size_bytes, hdr.blob_size_bytes);
        free(heads); free(tmpl_cmds); free(wgt_blob);
        return -1;
    }

    /* Copy shared read-only blob once into CMA at BLOB_OFF_BYTES */
    memcpy(cores[0].cma_root + BLOB_OFF_BYTES, wgt_blob, hdr.blob_size_bytes);
    const uint32_t blob_base_words = BLOB_OFF_BYTES >> 4;

    /* Prepare patched command tables in Core 0 and Core 1 CMA arenas */
    for (int c = 0; c < 2; ++c) {
        kv260_od_cmd_t *dst_cmds = (kv260_od_cmd_t *)(cores[c].cma_root + cores[c].arena_off_bytes + (hdr.cmd_table_offset_words << 4));
        for (uint32_t i = 0; i < hdr.cmd_count; ++i) {
            kv260_od_cmd_t pc = tmpl_cmds[i];
            pc.act_offset_words += cores[c].arena_base_words;
            pc.out_offset_words += cores[c].arena_base_words;
            pc.wgt_offset_words += blob_base_words;
            pc.bias_offset_words += blob_base_words;
            pc.qmult_offset_words += blob_base_words;
            dst_cmds[i] = pc;
        }
    }

    int8_t *cpu_arena = (int8_t *)calloc(hdr.arena_size_bytes, 1);
    int8_t *cmd_cpu_ref = (int8_t *)calloc(hdr.arena_size_bytes, 1);
    if (!cpu_arena || !cmd_cpu_ref) {
        free(cpu_arena); free(cmd_cpu_ref);
        free(heads); free(tmpl_cmds); free(wgt_blob);
        return -1;
    }

    const size_t in0_bytes = (size_t)hdr.input_w * hdr.input_h * hdr.input_c;
    const uint32_t ping_off_bytes = hdr.ping_offset_words << 4;
    for (size_t i = 0; i < in0_bytes; ++i) {
        int8_t v = (int8_t)(((int)((i * 37u + 19u) % 97u)) - 48);
        ((int8_t *)(cores[0].cma_root + cores[0].arena_off_bytes + ping_off_bytes))[i] = v;
        ((int8_t *)(cores[1].cma_root + cores[1].arena_off_bytes + ping_off_bytes))[i] = v;
        cpu_arena[ping_off_bytes + i] = v;
        cmd_cpu_ref[ping_off_bytes + i] = v;
    }

    memset(out_sum, 0, sizeof(*out_sum));
    out_sum->resolution = hdr.input_w;
    out_sum->layer_count = hdr.cmd_count;

    fprintf(fjson, "    {\n      \"resolution\": %u,\n      \"pack_path\": \"%s\",\n      \"layers\": [\n",
            hdr.input_w, pack_path);

    enum { N_FPGA_RUNS = 21, N_CPU_RUNS = 9 };
    const kv260_od_cmd_t *core0_patched = (const kv260_od_cmd_t *)(cores[0].cma_root + cores[0].arena_off_bytes + (hdr.cmd_table_offset_words << 4));

    /* 1. Profile all 47 layers individually on Core 0 + exact C11/NEON CPU 1T/4T reference */
    for (uint32_t idx = 0; idx < hdr.cmd_count; ++idx) {
        const kv260_od_cmd_t *tc = &tmpl_cmds[idx];
        const kv260_od_cmd_t *pc = &core0_patched[idx];
        char lname[32];
        if (hdr.cmd_count == 47u) {
            snprintf(lname, sizeof(lname), "%s", MOBILENET_SSD_47_NAMES[idx]);
        } else {
            snprintf(lname, sizeof(lname), "layer_%02u", idx);
        }

        const int8_t *w_ptr = (const int8_t *)(wgt_blob + (tc->wgt_offset_words << 4));
        const int32_t *b_ptr = (const int32_t *)(wgt_blob + (tc->bias_offset_words << 4));
        const uint16_t *q_ptr = (const uint16_t *)(wgt_blob + (tc->qmult_offset_words << 4));
        const int8_t *cpu_in = cpu_arena + (tc->act_offset_words << 4);
        int8_t *cpu_out = cpu_arena + (tc->out_offset_words << 4);

        uint32_t cyc_dummy = 0;
        if (run_dpu_single(&cores[0], pc, &cyc_dummy) != 0) {
            fprintf(stderr, "[profiler] ERROR: Core 0 timeout on layer %u (%s)\n", idx, lname);
            free(cpu_arena); free(cmd_cpu_ref); free(heads); free(tmpl_cmds); free(wgt_blob);
            return -1;
        }

        uint32_t cyc_arr[N_FPGA_RUNS];
        double wall_arr[N_FPGA_RUNS];
        for (int r = 0; r < N_FPGA_RUNS; ++r) {
            double t0 = now_ms();
            if (run_dpu_single(&cores[0], pc, &cyc_arr[r]) != 0) {
                free(cpu_arena); free(cmd_cpu_ref); free(heads); free(tmpl_cmds); free(wgt_blob);
                return -1;
            }
            wall_arr[r] = now_ms() - t0;
        }
        qsort(cyc_arr, N_FPGA_RUNS, sizeof(uint32_t), cmp_u32);
        qsort(wall_arr, N_FPGA_RUNS, sizeof(double), cmp_double);
        const uint32_t cyc_med = cyc_arr[N_FPGA_RUNS / 2];
        const double wall_ms = wall_arr[N_FPGA_RUNS / 2];

        double c1_arr[N_CPU_RUNS];
        for (int r = 0; r < N_CPU_RUNS; ++r) {
            double t0 = now_ms();
            run_cpu_layer(tc, cpu_in, w_ptr, b_ptr, q_ptr, cpu_out, 1u);
            c1_arr[r] = now_ms() - t0;
        }
        qsort(c1_arr, N_CPU_RUNS, sizeof(double), cmp_double);
        const double cpu_1t_ms = c1_arr[N_CPU_RUNS / 2];

        double c4_arr[N_CPU_RUNS];
        for (int r = 0; r < N_CPU_RUNS; ++r) {
            double t0 = now_ms();
            run_cpu_layer(tc, cpu_in, w_ptr, b_ptr, q_ptr, cpu_out, 4u);
            c4_arr[r] = now_ms() - t0;
        }
        qsort(c4_arr, N_CPU_RUNS, sizeof(double), cmp_double);
        const double cpu_4t_ms = c4_arr[N_CPU_RUNS / 2];

        const uint32_t eff_st = (tc->op_mode != KV260_OD_OP_CONV1X1 && tc->stride >= 2u) ? 2u : 1u;
        const uint32_t ow = (eff_st == 2u) ? ((tc->width + 1u) / 2u) : tc->width;
        const uint32_t oh = (eff_st == 2u) ? ((tc->height + 1u) / 2u) : tc->height;
        const size_t in_bytes = (size_t)tc->width * tc->height * tc->in_ch;
        const size_t out_bytes = (size_t)ow * oh * tc->out_ch;
        const uint64_t w_sz = (tc->op_mode == KV260_OD_OP_CONV1X1)
            ? ((uint64_t)(tc->out_ch / 16u) * (tc->in_ch / 16u) * 256ULL)
            : ((tc->op_mode == KV260_OD_OP_CONV3X3)
                ? ((uint64_t)(tc->out_ch / 16u) * (tc->in_ch / 16u) * 9ULL * 256ULL)
                : ((uint64_t)(tc->in_ch / 16u) * 9ULL * 16ULL));
        const uint64_t b_sz = (uint64_t)tc->out_ch * 4ULL;
        const uint64_t q_sz = (uint64_t)tc->out_ch * 2ULL;

        const uint64_t macs = (tc->op_mode == KV260_OD_OP_CONV1X1)
            ? ((uint64_t)ow * oh * tc->in_ch * tc->out_ch)
            : ((tc->op_mode == KV260_OD_OP_CONV3X3)
                ? ((uint64_t)ow * oh * tc->in_ch * tc->out_ch * 9ULL)
                : ((uint64_t)ow * oh * tc->in_ch * 9ULL));
        const uint64_t ops = macs * 2ULL;
        const uint64_t logical_b = (uint64_t)in_bytes + out_bytes + w_sz + b_sz + q_sz;
        uint64_t axi_b = logical_b;
        if (tc->op_mode == KV260_OD_OP_CONV1X1) {
            const uint32_t out_pix = ow * oh;
            const uint32_t n_tiles = (out_pix + PW_TILE_PIXELS - 1u) / PW_TILE_PIXELS;
            const uint32_t ocg_cnt = tc->out_ch / 16u;
            axi_b = (uint64_t)in_bytes * ocg_cnt + w_sz * n_tiles + b_sz + q_sz + out_bytes;
        } else if (tc->op_mode == KV260_OD_OP_CONV3X3) {
            const uint32_t out_pix = ow * oh;
            const uint32_t n_tiles = (out_pix + PW_TILE_PIXELS - 1u) / PW_TILE_PIXELS;
            const uint32_t ocg_cnt = tc->out_ch / 16u;
            const uint32_t icg_cnt = tc->in_ch / 16u;
            axi_b = (uint64_t)out_pix * 16ULL * 9ULL * icg_cnt * ocg_cnt + w_sz * n_tiles + b_sz + q_sz + out_bytes;
        }

        const double hw_ms = ((double)cyc_med / pl_clk_hz) * 1000.0;
        const double peak_macs = (tc->op_mode == KV260_OD_OP_DWCONV3X3) ? 144.0 : 256.0;
        const double peak_gops = (2.0 * peak_macs * pl_clk_hz) * 1e-9;
        const double gops = ((double)ops * 1e-6) / hw_ms;
        const double eff_pct = 100.0 * gops / peak_gops;
        const double ai_log = (double)ops / (double)logical_b;
        const double ai_axi = (double)ops / (double)axi_b;
        const double sp_1t = cpu_1t_ms / hw_ms;
        const double sp_4t = cpu_4t_ms / hw_ms;

        const int8_t *fpga_out = (const int8_t *)(cores[0].cma_root + cores[0].arena_off_bytes + (tc->out_offset_words << 4));
        uint64_t layer_mis = 0;
        for (size_t b = 0; b < out_bytes; ++b) {
            if (fpga_out[b] != cpu_out[b]) layer_mis++;
        }

        const char *opn = op_name_str(tc->op_mode);
        fprintf(fcsv,
                "%u,%u,%s,%s,%u,%u,%u,%u,%u,%llu,%llu,%llu,%llu,%.4f,%.4f,%u,%.4f,%.4f,%.4f,%.4f,%.2f,%.4f,%.4f,%.2f,%.2f,%llu\n",
                hdr.input_w, idx, lname, opn, tc->width, tc->height, tc->in_ch, tc->out_ch, tc->stride,
                (unsigned long long)macs, (unsigned long long)ops,
                (unsigned long long)logical_b, (unsigned long long)axi_b,
                ai_log, ai_axi, cyc_med, hw_ms, wall_ms, gops, peak_gops, eff_pct,
                cpu_1t_ms, cpu_4t_ms, sp_1t, sp_4t, (unsigned long long)layer_mis);

        fprintf(fjson,
                "        {\"layer\": %u, \"name\": \"%s\", \"op\": \"%s\", \"w\": %u, \"h\": %u, \"ci\": %u, \"co\": %u, \"stride\": %u, "
                "\"macs\": %llu, \"ops\": %llu, \"logical_bytes\": %llu, \"axi_burst_bytes\": %llu, "
                "\"ai_logical\": %.4f, \"ai_axi\": %.4f, \"fpga_cycles\": %u, \"fpga_hw_ms\": %.4f, \"fpga_wall_ms\": %.4f, "
                "\"fpga_gops\": %.4f, \"peak_gops\": %.4f, \"compute_eff_pct\": %.2f, "
                "\"cpu_1t_ms\": %.4f, \"cpu_4t_ms\": %.4f, \"speedup_1t\": %.2f, \"speedup_4t\": %.2f, \"mismatches\": %llu}%s\n",
                idx, lname, opn, tc->width, tc->height, tc->in_ch, tc->out_ch, tc->stride,
                (unsigned long long)macs, (unsigned long long)ops,
                (unsigned long long)logical_b, (unsigned long long)axi_b,
                ai_log, ai_axi, cyc_med, hw_ms, wall_ms, gops, peak_gops, eff_pct,
                cpu_1t_ms, cpu_4t_ms, sp_1t, sp_4t, (unsigned long long)layer_mis,
                (idx + 1u < hdr.cmd_count) ? "," : "");

        out_sum->total_macs += macs;
        out_sum->total_logical_bytes += logical_b;
        out_sum->total_axi_bytes += axi_b;
        out_sum->fpga_cycles_sum += cyc_med;
        out_sum->fpga_hw_ms += hw_ms;
        out_sum->fpga_wall_ms += wall_ms;
        out_sum->cpu_1t_ms += cpu_1t_ms;
        out_sum->cpu_4t_ms += cpu_4t_ms;
        out_sum->total_mismatches += layer_mis;
        out_sum->total_verified_bytes += out_bytes;
    }

    /* Restore deterministic input tensor in both CMA ping buffers before CmdList runs */
    int8_t *c0_ping = (int8_t *)(cores[0].cma_root + cores[0].arena_off_bytes + ping_off_bytes);
    int8_t *c1_ping = (int8_t *)(cores[1].cma_root + cores[1].arena_off_bytes + ping_off_bytes);
    memcpy(c0_ping, cmd_cpu_ref + ping_off_bytes, in0_bytes);
    memcpy(c1_ping, cmd_cpu_ref + ping_off_bytes, in0_bytes);

    /* 2. Autonomous 47-Layer Command-List on Core 0 (1x FPGA) */
    const uint32_t cmd_off0_w = cores[0].arena_base_words + hdr.cmd_table_offset_words;
    const uint32_t cmd_off1_w = cores[1].arena_base_words + hdr.cmd_table_offset_words;
    uint32_t cmd_cyc_arr[N_FPGA_RUNS];
    double cmd_wall_arr[N_FPGA_RUNS];
    uint32_t dummy_cyc = 0;

    if (run_dpu_cmdlist(&cores[0], cmd_off0_w, hdr.cmd_count, &dummy_cyc) != 0) {
        free(cpu_arena); free(cmd_cpu_ref); free(heads); free(tmpl_cmds); free(wgt_blob);
        return -1;
    }
    for (int r = 0; r < N_FPGA_RUNS; ++r) {
        memcpy(c0_ping, cmd_cpu_ref + ping_off_bytes, in0_bytes);
        double t0 = now_ms();
        if (run_dpu_cmdlist(&cores[0], cmd_off0_w, hdr.cmd_count, &cmd_cyc_arr[r]) != 0) {
            free(cpu_arena); free(cmd_cpu_ref); free(heads); free(tmpl_cmds); free(wgt_blob);
            return -1;
        }
        cmd_wall_arr[r] = now_ms() - t0;
    }
    qsort(cmd_cyc_arr, N_FPGA_RUNS, sizeof(uint32_t), cmp_u32);
    qsort(cmd_wall_arr, N_FPGA_RUNS, sizeof(double), cmp_double);

    /* 3. Concurrent Dual-Core 47-Layer Command-List (2x FPGA: Core 0 + Core 1) */
    double dual_wall_arr[N_FPGA_RUNS];
    for (int r = 0; r < N_FPGA_RUNS; ++r) {
        memcpy(c0_ping, cmd_cpu_ref + ping_off_bytes, in0_bytes);
        memcpy(c1_ping, cmd_cpu_ref + ping_off_bytes, in0_bytes);
        struct dual_cmd_arg a0 = {&cores[0], cmd_off0_w, hdr.cmd_count, 0u, 0};
        struct dual_cmd_arg a1 = {&cores[1], cmd_off1_w, hdr.cmd_count, 0u, 0};
        pthread_t th0, th1;
        double t0 = now_ms();
        pthread_create(&th0, NULL, dual_cmd_worker, &a0);
        pthread_create(&th1, NULL, dual_cmd_worker, &a1);
        pthread_join(th0, NULL);
        pthread_join(th1, NULL);
        dual_wall_arr[r] = now_ms() - t0;
        if (a0.rc != 0 || a1.rc != 0) {
            free(cpu_arena); free(cmd_cpu_ref); free(heads); free(tmpl_cmds); free(wgt_blob);
            return -1;
        }
    }
    qsort(dual_wall_arr, N_FPGA_RUNS, sizeof(double), cmp_double);

    /* Verify Command-List bit-exactness across all 6 SSD heads (loc + conf) on BOTH Core 0 and Core 1 */
    for (uint32_t idx = 0; idx < hdr.cmd_count; ++idx) {
        const kv260_od_cmd_t *tc = &tmpl_cmds[idx];
        run_cpu_layer(tc, cmd_cpu_ref + (tc->act_offset_words << 4),
                      (const int8_t *)(wgt_blob + (tc->wgt_offset_words << 4)),
                      (const int32_t *)(wgt_blob + (tc->bias_offset_words << 4)),
                      (const uint16_t *)(wgt_blob + (tc->qmult_offset_words << 4)),
                      cmd_cpu_ref + (tc->out_offset_words << 4), 4u);
    }
    uint64_t cmd_mis = 0;
    for (uint32_t hi = 0; hi < hdr.num_heads; ++hi) {
        const kvod_head_meta_t *hm = &heads[hi];
        const size_t npix = (size_t)hm->grid_w * hm->grid_h;
        const size_t loc_bytes = npix * hm->loc_ch_padded;
        const size_t conf_bytes = npix * hm->conf_ch_padded;
        const uint32_t loff = hm->loc_offset_words << 4;
        const uint32_t coff = hm->conf_offset_words << 4;

        const int8_t *ref_loc = cmd_cpu_ref + loff;
        const int8_t *c0_loc = (const int8_t *)(cores[0].cma_root + cores[0].arena_off_bytes + loff);
        const int8_t *c1_loc = (const int8_t *)(cores[1].cma_root + cores[1].arena_off_bytes + loff);
        for (size_t b = 0; b < loc_bytes; ++b) {
            if (c0_loc[b] != ref_loc[b] || c1_loc[b] != ref_loc[b]) cmd_mis++;
        }

        const int8_t *ref_conf = cmd_cpu_ref + coff;
        const int8_t *c0_conf = (const int8_t *)(cores[0].cma_root + cores[0].arena_off_bytes + coff);
        const int8_t *c1_conf = (const int8_t *)(cores[1].cma_root + cores[1].arena_off_bytes + coff);
        for (size_t b = 0; b < conf_bytes; ++b) {
            if (c0_conf[b] != ref_conf[b] || c1_conf[b] != ref_conf[b]) cmd_mis++;
        }
    }
    out_sum->total_mismatches += cmd_mis;

    out_sum->total_ops = 2.0 * (double)out_sum->total_macs;
    out_sum->fpga_gops_hw = (out_sum->total_ops * 1e-6) / out_sum->fpga_hw_ms;
    out_sum->fpga_gops_wall = (out_sum->total_ops * 1e-6) / out_sum->fpga_wall_ms;
    out_sum->cmd_1x_cycles = cmd_cyc_arr[N_FPGA_RUNS / 2];
    out_sum->cmd_1x_hw_ms = ((double)out_sum->cmd_1x_cycles / pl_clk_hz) * 1000.0;
    out_sum->cmd_1x_wall_ms = cmd_wall_arr[N_FPGA_RUNS / 2];
    out_sum->cmd_1x_gops = (out_sum->total_ops * 1e-6) / out_sum->cmd_1x_wall_ms;
    out_sum->cmd_1x_fps = 1000.0 / out_sum->cmd_1x_wall_ms;
    out_sum->cmd_2x_pair_wall_ms = dual_wall_arr[N_FPGA_RUNS / 2];
    out_sum->cmd_2x_per_frame_ms = out_sum->cmd_2x_pair_wall_ms / 2.0;
    out_sum->cmd_2x_gops = (2.0 * out_sum->total_ops * 1e-6) / out_sum->cmd_2x_pair_wall_ms;
    out_sum->cmd_2x_fps = 2000.0 / out_sum->cmd_2x_pair_wall_ms;
    out_sum->dual_core_scaling = out_sum->cmd_2x_fps / out_sum->cmd_1x_fps;
    out_sum->cpu_1t_gops = (out_sum->total_ops * 1e-6) / out_sum->cpu_1t_ms;
    out_sum->cpu_4t_gops = (out_sum->total_ops * 1e-6) / out_sum->cpu_4t_ms;

    fprintf(fjson,
            "      ],\n"
            "      \"totals\": {\n"
            "        \"resolution\": %u,\n"
            "        \"layer_count\": %u,\n"
            "        \"total_macs\": %llu,\n"
            "        \"total_ops\": %.0f,\n"
            "        \"total_logical_bytes\": %llu,\n"
            "        \"total_axi_burst_bytes\": %llu,\n"
            "        \"total_verified_output_bytes\": %llu,\n"
            "        \"total_bit_exact_mismatches\": %llu,\n"
            "        \"fpga_cycles_sum\": %llu,\n"
            "        \"fpga_hw_ms\": %.4f,\n"
            "        \"fpga_wall_ms\": %.4f,\n"
            "        \"fpga_gops_hw\": %.4f,\n"
            "        \"fpga_gops_wall\": %.4f,\n"
            "        \"cmd_1x_cycles\": %u,\n"
            "        \"cmd_1x_hw_ms\": %.4f,\n"
            "        \"cmd_1x_wall_ms\": %.4f,\n"
            "        \"cmd_1x_gops\": %.4f,\n"
            "        \"cmd_1x_fps\": %.2f,\n"
            "        \"cmd_2x_pair_wall_ms\": %.4f,\n"
            "        \"cmd_2x_per_frame_ms\": %.4f,\n"
            "        \"cmd_2x_gops\": %.4f,\n"
            "        \"cmd_2x_fps\": %.2f,\n"
            "        \"dual_core_scaling\": %.3f,\n"
            "        \"cpu_int8_1t_ms\": %.4f,\n"
            "        \"cpu_int8_4t_ms\": %.4f,\n"
            "        \"cpu_int8_1t_gops\": %.4f,\n"
            "        \"cpu_int8_4t_gops\": %.4f,\n"
            "        \"speedup_hw_vs_cpu_1t\": %.2f,\n"
            "        \"speedup_hw_vs_cpu_4t\": %.2f\n"
            "      }\n    }%s\n",
            hdr.input_w, hdr.cmd_count,
            (unsigned long long)out_sum->total_macs, out_sum->total_ops,
            (unsigned long long)out_sum->total_logical_bytes,
            (unsigned long long)out_sum->total_axi_bytes,
            (unsigned long long)out_sum->total_verified_bytes,
            (unsigned long long)out_sum->total_mismatches,
            (unsigned long long)out_sum->fpga_cycles_sum,
            out_sum->fpga_hw_ms, out_sum->fpga_wall_ms,
            out_sum->fpga_gops_hw, out_sum->fpga_gops_wall,
            out_sum->cmd_1x_cycles, out_sum->cmd_1x_hw_ms, out_sum->cmd_1x_wall_ms,
            out_sum->cmd_1x_gops, out_sum->cmd_1x_fps,
            out_sum->cmd_2x_pair_wall_ms, out_sum->cmd_2x_per_frame_ms,
            out_sum->cmd_2x_gops, out_sum->cmd_2x_fps, out_sum->dual_core_scaling,
            out_sum->cpu_1t_ms, out_sum->cpu_4t_ms,
            out_sum->cpu_1t_gops, out_sum->cpu_4t_gops,
            out_sum->cpu_1t_ms / out_sum->cmd_1x_hw_ms,
            out_sum->cpu_4t_ms / out_sum->cmd_1x_hw_ms,
            is_last_res ? "" : ",");

    printf("[profiler] %ux%u (%u layers): 1x CmdList=%.2f ms (%.2f FPS, %.2f GOPS) | "
           "2x Dual-Core=%.2f ms/frame (%.2f FPS, %.2f GOPS, %.2fx) | "
           "CPU 1T=%.1f ms / 4T=%.1f ms | mismatches=%llu\n",
           hdr.input_w, hdr.input_h, hdr.cmd_count,
           out_sum->cmd_1x_wall_ms, out_sum->cmd_1x_fps, out_sum->cmd_1x_gops,
           out_sum->cmd_2x_per_frame_ms, out_sum->cmd_2x_fps, out_sum->cmd_2x_gops,
           out_sum->dual_core_scaling,
           out_sum->cpu_1t_ms, out_sum->cpu_4t_ms,
           (unsigned long long)out_sum->total_mismatches);

    free(cpu_arena);
    free(cmd_cpu_ref);
    free(heads);
    free(tmpl_cmds);
    free(wgt_blob);
    return 0;
}

int main(int argc, char **argv) {
    const char *csv_path = "layer_profile_47.csv";
    const char *json_path = "layer_roofline_audit.json";
    const char *packs[8];
    int n_packs = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--out-csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (strstr(argv[i], ".csv") != NULL) {
            csv_path = argv[i];
        } else if (strstr(argv[i], ".json") != NULL) {
            json_path = argv[i];
        } else if (n_packs < 8) {
            packs[n_packs++] = argv[i];
        }
    }

    if (n_packs == 0) {
        fprintf(stderr,
                "Usage: %s <mobilenet_ssd_int8.bin> [pack2.bin ...] [--out-csv layer_profile_47.csv] [--out-json layer_roofline_audit.json]\n",
                argv[0]);
        return 2;
    }

    struct dpu_core cores[2];
    memset(cores, 0, sizeof(cores));
    cores[0].id = 0;
    cores[1].id = 1;

    if (find_uio_dev("kv260_od_dpu0", CORE0_PHYS_ADDR, cores[0].uio_path, sizeof(cores[0].uio_path)) != 0 ||
        find_uio_dev("kv260_od_dpu1", CORE1_PHYS_ADDR, cores[1].uio_path, sizeof(cores[1].uio_path)) != 0) {
        fprintf(stderr, "[profiler] ERROR: UIO devices 'kv260_od_dpu0' and 'kv260_od_dpu1' not found.\n");
        return 1;
    }

    cores[0].uio_fd = open(cores[0].uio_path, O_RDWR | O_SYNC);
    cores[1].uio_fd = open(cores[1].uio_path, O_RDWR | O_SYNC);
    int cma_fd = open("/dev/dpu_cma", O_RDWR);
    if (cores[0].uio_fd < 0 || cores[1].uio_fd < 0 || cma_fd < 0) {
        perror("[profiler] open uio/cma failed");
        return 1;
    }

    struct dpu_cma_alloc alloc = {CMA_TOTAL_BYTES, 0};
    if (ioctl(cma_fd, DPU_CMA_IOC_ALLOC, &alloc) < 0) {
        perror("[profiler] DPU_CMA_IOC_ALLOC");
        return 1;
    }

    uint8_t *cma = (uint8_t *)mmap(NULL, (size_t)alloc.size, PROT_READ | PROT_WRITE, MAP_SHARED, cma_fd, 0);
    cores[0].regs = (volatile uint8_t *)mmap(NULL, CORE_MMIO_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, cores[0].uio_fd, 0);
    cores[1].regs = (volatile uint8_t *)mmap(NULL, CORE_MMIO_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, cores[1].uio_fd, 0);
    if (cma == MAP_FAILED || cores[0].regs == MAP_FAILED || cores[1].regs == MAP_FAILED) {
        perror("[profiler] mmap failed");
        return 1;
    }

    cores[0].phys_cma_base = (uint32_t)alloc.phys_addr;
    cores[0].arena_off_bytes = ARENA0_OFF_BYTES;
    cores[0].arena_base_words = ARENA0_OFF_BYTES >> 4;
    cores[0].cma_root = cma;

    cores[1].phys_cma_base = (uint32_t)alloc.phys_addr;
    cores[1].arena_off_bytes = ARENA1_OFF_BYTES;
    cores[1].arena_base_words = ARENA1_OFF_BYTES >> 4;
    cores[1].cma_root = cma;

    const double pl_clk_hz = detect_pl_clk_hz();
    FILE *fcsv = fopen(csv_path, "w");
    FILE *fjson = fopen(json_path, "w");
    if (!fcsv || !fjson) {
        perror("[profiler] open output files");
        return 1;
    }

    fprintf(fcsv,
            "resolution,layer_idx,layer_name,op_name,w,h,ci,co,stride,macs,ops,"
            "logical_bytes,axi_burst_bytes,arith_intensity_logical,arith_intensity_axi,"
            "fpga_cycles_med,fpga_hw_ms,fpga_wall_ms,fpga_gops,peak_gops,compute_eff_pct,"
            "cpu_1t_ms,cpu_4t_ms,speedup_1t,speedup_4t,mismatches\n");

    fprintf(fjson,
            "{\n  \"pl_clk_hz\": %.1f,\n  \"uio_devices\": [\"%s\", \"%s\"],\n"
            "  \"cma_phys_addr\": \"0x%08x\",\n  \"resolutions\": [\n",
            pl_clk_hz, cores[0].uio_path, cores[1].uio_path, (uint32_t)alloc.phys_addr);

    uint64_t grand_mismatches = 0;
    struct res_summary last_sum;
    memset(&last_sum, 0, sizeof(last_sum));

    for (int p = 0; p < n_packs; ++p) {
        struct res_summary rsum;
        if (profile_model_pack(packs[p], cores, pl_clk_hz, fcsv, fjson, (p + 1 == n_packs), &rsum) != 0) {
            fclose(fcsv);
            fclose(fjson);
            return 1;
        }
        grand_mismatches += rsum.total_mismatches;
        last_sum = rsum;
    }

    fprintf(fjson,
            "  ],\n  \"totals\": {\n"
            "    \"resolution\": %u,\n"
            "    \"layer_count\": %u,\n"
            "    \"total_macs\": %llu,\n"
            "    \"total_ops\": %.0f,\n"
            "    \"total_verified_output_bytes\": %llu,\n"
            "    \"total_bit_exact_mismatches\": %llu,\n"
            "    \"cmd_1x_hw_ms\": %.4f,\n"
            "    \"cmd_1x_wall_ms\": %.4f,\n"
            "    \"cmd_1x_fps\": %.2f,\n"
            "    \"cmd_1x_gops\": %.4f,\n"
            "    \"cmd_2x_per_frame_ms\": %.4f,\n"
            "    \"cmd_2x_fps\": %.2f,\n"
            "    \"cmd_2x_gops\": %.4f,\n"
            "    \"dual_core_scaling\": %.3f,\n"
            "    \"cpu_int8_1t_ms\": %.4f,\n"
            "    \"cpu_int8_4t_ms\": %.4f\n"
            "  }\n}\n",
            last_sum.resolution, last_sum.layer_count,
            (unsigned long long)last_sum.total_macs, last_sum.total_ops,
            (unsigned long long)last_sum.total_verified_bytes,
            (unsigned long long)grand_mismatches,
            last_sum.cmd_1x_hw_ms, last_sum.cmd_1x_wall_ms, last_sum.cmd_1x_fps, last_sum.cmd_1x_gops,
            last_sum.cmd_2x_per_frame_ms, last_sum.cmd_2x_fps, last_sum.cmd_2x_gops,
            last_sum.dual_core_scaling,
            last_sum.cpu_1t_ms, last_sum.cpu_4t_ms);

    fclose(fcsv);
    fclose(fjson);

    munmap((void *)cores[0].regs, CORE_MMIO_SIZE);
    munmap((void *)cores[1].regs, CORE_MMIO_SIZE);
    munmap(cma, (size_t)alloc.size);
    close(cma_fd);
    close(cores[0].uio_fd);
    close(cores[1].uio_fd);
    return (grand_mismatches == 0ULL) ? 0 : 1;
}
