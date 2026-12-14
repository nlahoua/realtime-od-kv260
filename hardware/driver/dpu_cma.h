/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef DPU_CMA_H
#define DPU_CMA_H

#ifdef __KERNEL__
#include <linux/ioctl.h>
#include <linux/types.h>
typedef __u64 dpu_cma_u64;
#else
#include <stdint.h>
#include <sys/ioctl.h>
typedef uint64_t dpu_cma_u64;
#endif

struct dpu_cma_alloc {
    dpu_cma_u64 size;
    dpu_cma_u64 phys_addr;
};

#define DPU_CMA_IOC_MAGIC 'D'
#define DPU_CMA_IOC_ALLOC _IOWR(DPU_CMA_IOC_MAGIC, 1, struct dpu_cma_alloc)

#endif /* DPU_CMA_H */
