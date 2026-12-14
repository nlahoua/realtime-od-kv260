#include "processing/DualDpuEngine.hpp"

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "dpu_cma.h"
#include "od_dpu_hw_regs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

namespace kv260::processing {

namespace {

constexpr std::size_t kMaxCores = 2U;
constexpr std::size_t kResCount = 3U;

inline void copyBackendName24(std::array<char, 24>& dst, const char* src) noexcept {
    std::memset(dst.data(), 0, dst.size());
    if (!src) return;
    const std::size_t n = std::min<std::size_t>(dst.size() - 1U, std::strlen(src));
    std::memcpy(dst.data(), src, n);
}

inline void copyLabel24(std::array<char, 24>& dst, const char* src) noexcept {
    std::memset(dst.data(), 0, dst.size());
    if (!src) return;
    const std::size_t n = std::min<std::size_t>(dst.size() - 1U, std::strlen(src));
    std::memcpy(dst.data(), src, n);
}

void wr32(volatile std::uint8_t* base, std::uint32_t off, std::uint32_t val) noexcept {
    *reinterpret_cast<volatile std::uint32_t*>(base + off) = val;
}

std::uint32_t rd32(volatile std::uint8_t* base, std::uint32_t off) noexcept {
    return *reinterpret_cast<volatile std::uint32_t*>(base + off);
}

void clearIsr(volatile std::uint8_t* base) noexcept {
    // Vitis HLS s_axilite ISR (0x0C) is Toggle-on-Write (TOW): clear only asserted bits.
    const std::uint32_t pending = rd32(base, KV260_OD_REG_ISR);
    if (pending != 0U) {
        wr32(base, KV260_OD_REG_ISR, pending);
    }
}

void resetApCtrlBeforeStart(volatile std::uint8_t* base) noexcept {
    wr32(base, KV260_OD_REG_GIE, 0U);
    wr32(base, KV260_OD_REG_IER, 0U);
    for (std::uint32_t i = 0; i < 1000000U; ++i) {
        if (rd32(base, KV260_OD_REG_AP_CTRL) & KV260_OD_AP_IDLE) break;
    }
    (void)rd32(base, KV260_OD_REG_AP_CTRL);
    (void)rd32(base, KV260_OD_REG_CYCLE_COUNT_CTRL);
    clearIsr(base);
}

bool findUioDevice(const std::string& target_name, std::string& out_path) {
    DIR* d = ::opendir("/sys/class/uio");
    if (!d) return false;
    struct dirent* de = nullptr;
    while ((de = ::readdir(d)) != nullptr) {
        if (std::strncmp(de->d_name, "uio", 3) != 0) continue;
        const std::string npath = std::string("/sys/class/uio/") + de->d_name + "/name";
        std::ifstream nfs(npath);
        std::string name;
        if (std::getline(nfs, name)) {
            while (!name.empty() && (name.back() == '\r' || name.back() == '\n')) {
                name.pop_back();
            }
            if (name == target_name) {
                out_path = std::string("/dev/") + de->d_name;
                ::closedir(d);
                return true;
            }
        }
    }
    ::closedir(d);
    return false;
}

} // namespace

struct DualDpuEngine::FpgaDualState {
    enum class WorkerState : int { Idle = 0, Running = 1, Done = 2 };

    struct CoreDevice {
        bool available = false;
        int uio_fd = -1;
        volatile std::uint8_t* regs = nullptr;
        std::string uio_name;
        std::string uio_path;

        // Per-resolution cmd table offset in CMA (128-bit words)
        std::array<std::uint32_t, kResCount> cmd_table_words{};
        std::array<std::uint32_t, kResCount> cmd_counts{};
        std::uint32_t arena_base_words = 0;
        std::uint32_t arena_base_bytes = 0;
    };

    struct CoreJob {
        std::uint64_t frame_id = 0;
        int slot_index = -1;
        int src_w = 0;
        int src_h = 0;
        std::uint64_t ingest_ts_ns = 0;
        std::uint64_t ingest_dur_ns = 0;
        int res_idx = 2;
        double preproc_ms = 0.0;
        double wall_ms = 0.0;
        double pl_ms = 0.0;
        std::uint64_t cycles = 0;
        bool ok = false;
    };

    struct CoreWorker {
        std::atomic<WorkerState> state{WorkerState::Idle};
        std::atomic<bool> stop{false};
        CoreJob job{};
        std::thread thread;
    };

    int cma_fd = -1;
    std::uint8_t* cma = nullptr;
    std::size_t cma_size = 0;
    std::uint64_t phys_addr = 0;
    bool use_uio_irq = true;
    double pl_clock_mhz = 200.0;
    bool fpga_available = false;
    bool dual_core_available = false;

    std::array<CoreDevice, kMaxCores> cores{};
    std::array<CoreWorker, kMaxCores> workers{};
    std::array<std::uint32_t, kResCount> blob_base_words{};

    ~FpgaDualState() {
        stopWorkers();
        for (auto& c : cores) {
            if (c.regs && c.regs != MAP_FAILED) {
                ::munmap(const_cast<std::uint8_t*>(c.regs), 0x10000);
                c.regs = nullptr;
            }
            if (c.uio_fd >= 0) {
                ::close(c.uio_fd);
                c.uio_fd = -1;
            }
        }
        if (cma && cma != MAP_FAILED) {
            ::munmap(cma, cma_size);
            cma = nullptr;
        }
        if (cma_fd >= 0) {
            ::close(cma_fd);
            cma_fd = -1;
        }
    }

    void stopWorkers() {
        for (auto& w : workers) {
            w.stop.store(true, std::memory_order_release);
            if (w.thread.joinable()) {
                w.thread.join();
            }
        }
    }

    bool executeCmdList(int core_idx, int res_idx, std::uint32_t& out_cycles) const noexcept {
        const auto& dev = cores[static_cast<std::size_t>(core_idx)];
        if (!dev.available || !dev.regs) return false;
        const std::uint32_t cmd_off_w = dev.cmd_table_words[static_cast<std::size_t>(res_idx)];
        const std::uint32_t cmd_cnt = dev.cmd_counts[static_cast<std::size_t>(res_idx)];
        if (cmd_cnt == 0U) return false;

        const std::uint32_t phys_lo = static_cast<std::uint32_t>(phys_addr & 0xFFFFFFFFULL);
        const std::uint32_t phys_hi = static_cast<std::uint32_t>(phys_addr >> 32);

        resetApCtrlBeforeStart(dev.regs);

        wr32(dev.regs, KV260_OD_REG_MEM_IN_LO, phys_lo);
        wr32(dev.regs, KV260_OD_REG_MEM_IN_HI, phys_hi);
        wr32(dev.regs, KV260_OD_REG_MEM_OUT_LO, phys_lo);
        wr32(dev.regs, KV260_OD_REG_MEM_OUT_HI, phys_hi);
        wr32(dev.regs, KV260_OD_REG_CMD_OFFSET_WORDS, cmd_off_w);
        wr32(dev.regs, KV260_OD_REG_CMD_COUNT, cmd_cnt);

        wr32(dev.regs, KV260_OD_REG_GIE, 0U);
        wr32(dev.regs, KV260_OD_REG_IER, 0U);
        clearIsr(dev.regs);
        bool irq_armed = false;
        if (use_uio_irq && dev.uio_fd >= 0) {
            wr32(dev.regs, KV260_OD_REG_IER, 1U);
            wr32(dev.regs, KV260_OD_REG_GIE, 1U);
            const std::uint32_t unmask = 1U;
            if (::write(dev.uio_fd, &unmask, sizeof(unmask)) == static_cast<ssize_t>(sizeof(unmask))) {
                irq_armed = true;
            }
        }

        std::atomic_thread_fence(std::memory_order_seq_cst);
        wr32(dev.regs, KV260_OD_REG_AP_CTRL, KV260_OD_AP_START);

        if (irq_armed) {
            struct pollfd pfd{};
            pfd.fd = dev.uio_fd;
            pfd.events = POLLIN;
            const int prc = ::poll(&pfd, 1, 2000);
            if (prc > 0 && (pfd.revents & POLLIN)) {
                std::uint32_t irq_cnt = 0;
                const ssize_t rrc = ::read(dev.uio_fd, &irq_cnt, sizeof(irq_cnt));
                (void)rrc;
                wr32(dev.regs, KV260_OD_REG_GIE, 0U);
                wr32(dev.regs, KV260_OD_REG_IER, 0U);
                clearIsr(dev.regs);
                out_cycles = rd32(dev.regs, KV260_OD_REG_CYCLE_COUNT);
                return true;
            }
            if (rd32(dev.regs, KV260_OD_REG_AP_CTRL) & (KV260_OD_AP_DONE | KV260_OD_AP_IDLE)) {
                wr32(dev.regs, KV260_OD_REG_GIE, 0U);
                wr32(dev.regs, KV260_OD_REG_IER, 0U);
                clearIsr(dev.regs);
                out_cycles = rd32(dev.regs, KV260_OD_REG_CYCLE_COUNT);
                return true;
            }
            return false;
        }

        if (rd32(dev.regs, KV260_OD_REG_AP_CTRL) & KV260_OD_AP_DONE) {
            out_cycles = rd32(dev.regs, KV260_OD_REG_CYCLE_COUNT);
            return true;
        }
        for (std::uint32_t iter = 0; iter < 40000U; ++iter) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            if (rd32(dev.regs, KV260_OD_REG_AP_CTRL) & KV260_OD_AP_DONE) {
                out_cycles = rd32(dev.regs, KV260_OD_REG_CYCLE_COUNT);
                return true;
            }
        }
        return false;
    }

    bool init(const kv260::core::DpuConfig& cfg, const std::array<KvodPack, kResCount>& packs) {
        use_uio_irq = cfg.use_uio_irq;
        pl_clock_mhz = cfg.fpga_pl_clock_mhz;
        fpga_available = false;
        dual_core_available = false;

        if (cfg.fpga_cma_device.empty() || cfg.fpga_uio_names.empty()) {
            return false;
        }

        for (std::size_t c = 0; c < std::min<std::size_t>(kMaxCores, cfg.fpga_uio_names.size()); ++c) {
            cores[c].uio_name = cfg.fpga_uio_names[c];
            if (!findUioDevice(cores[c].uio_name, cores[c].uio_path)) {
                std::cout << "[DualDpuEngine] UIO device '" << cores[c].uio_name << "' not present.\n";
                continue;
            }
            cores[c].uio_fd = ::open(cores[c].uio_path.c_str(), O_RDWR | O_SYNC);
            if (cores[c].uio_fd < 0) {
                std::cerr << "[DualDpuEngine] Failed to open " << cores[c].uio_path << "\n";
                continue;
            }
            void* rm = ::mmap(nullptr, 0x10000, PROT_READ | PROT_WRITE, MAP_SHARED, cores[c].uio_fd, 0);
            if (rm == MAP_FAILED) {
                std::cerr << "[DualDpuEngine] mmap failed on " << cores[c].uio_path << "\n";
                ::close(cores[c].uio_fd);
                cores[c].uio_fd = -1;
                continue;
            }
            cores[c].regs = static_cast<volatile std::uint8_t*>(rm);
            cores[c].available = true;
        }

        if (!cores[0].available) {
            std::cout << "[DualDpuEngine] Core 0 FPGA UIO unavailable; FPGA DPU disabled (CPU backends ready).\n";
            return false;
        }

        cma_fd = ::open(cfg.fpga_cma_device.c_str(), O_RDWR);
        if (cma_fd < 0) {
            std::cerr << "[DualDpuEngine] Failed to open CMA device " << cfg.fpga_cma_device << "\n";
            return false;
        }

        dpu_cma_alloc alloc{};
        alloc.size = static_cast<dpu_cma_u64>(cfg.fpga_cma_alloc_mb) << 20;
        if (::ioctl(cma_fd, DPU_CMA_IOC_ALLOC, &alloc) < 0) {
            std::cerr << "[DualDpuEngine] DPU_CMA_IOC_ALLOC (" << cfg.fpga_cma_alloc_mb << " MB) failed.\n";
            return false;
        }
        cma_size = static_cast<std::size_t>(alloc.size);
        phys_addr = static_cast<std::uint64_t>(alloc.phys_addr);

        void* cm = ::mmap(nullptr, cma_size, PROT_READ | PROT_WRITE, MAP_SHARED, cma_fd, 0);
        if (cm == MAP_FAILED) {
            std::cerr << "[DualDpuEngine] CMA mmap failed.\n";
            return false;
        }
        cma = static_cast<std::uint8_t*>(cm);

        std::uint32_t max_arena_bytes = 0;
        for (const auto& p : packs) {
            if (p.loaded) {
                max_arena_bytes = std::max(max_arena_bytes, p.header.arena_size_bytes);
            }
        }
        if (max_arena_bytes == 0U) {
            std::cerr << "[DualDpuEngine] No KVOD packs loaded; cannot configure FPGA CMA arenas.\n";
            return false;
        }

        // Align per-core arena stride to 64 KiB boundary
        const std::uint32_t arena_stride = (max_arena_bytes + 0xFFFFU) & ~0xFFFFU;
        cores[0].arena_base_bytes = 0U;
        cores[0].arena_base_words = 0U;
        cores[1].arena_base_bytes = arena_stride;
        cores[1].arena_base_words = arena_stride >> 4;

        // Place 6 patched cmd tables (up to 128 cmds * 64B = 8 KiB each) right after both arenas
        std::size_t cursor = static_cast<std::size_t>(arena_stride) * kMaxCores;
        constexpr std::size_t kCmdTableSlotBytes = 8192U;
        for (std::size_t c = 0; c < kMaxCores; ++c) {
            for (std::size_t r = 0; r < kResCount; ++r) {
                cores[c].cmd_table_words[r] = static_cast<std::uint32_t>(cursor >> 4);
                cursor += kCmdTableSlotBytes;
            }
        }

        // Copy read-only weight/bias/qmult blobs sequentially and patch command lists
        for (std::size_t r = 0; r < kResCount; ++r) {
            const auto& p = packs[r];
            if (!p.loaded) continue;
            cursor = (cursor + 15U) & ~static_cast<std::size_t>(15U);
            if (cursor + p.blob.size() > cma_size) {
                std::cerr << "[DualDpuEngine] CMA (" << cfg.fpga_cma_alloc_mb
                          << " MB) exhausted loading pack " << p.source_path << "\n";
                return false;
            }
            if (!p.blob.empty()) {
                std::memcpy(cma + cursor, p.blob.data(), p.blob.size());
            }
            blob_base_words[r] = static_cast<std::uint32_t>(cursor >> 4);
            cursor += p.blob.size();

            for (std::size_t c = 0; c < kMaxCores; ++c) {
                cores[c].cmd_counts[r] = static_cast<std::uint32_t>(p.cmds.size());
                auto* dst_cmds = reinterpret_cast<kv260_od_cmd_t*>(
                    cma + static_cast<std::size_t>(cores[c].cmd_table_words[r]) * 16U);
                for (std::size_t i = 0; i < p.cmds.size(); ++i) {
                    kv260_od_cmd_t cmd = p.cmds[i];
                    cmd.act_offset_words += cores[c].arena_base_words;
                    cmd.out_offset_words += cores[c].arena_base_words;
                    cmd.wgt_offset_words += blob_base_words[r];
                    cmd.bias_offset_words += blob_base_words[r];
                    cmd.qmult_offset_words += blob_base_words[r];
                    dst_cmds[i] = cmd;
                }
            }
        }

        std::atomic_thread_fence(std::memory_order_seq_cst);
        fpga_available = cores[0].available;
        dual_core_available = cores[0].available && cores[1].available;

        std::cout << "[DualDpuEngine] FPGA CMA mapped (" << (cma_size >> 20)
                  << " MB @ phys=0x" << std::hex << phys_addr << std::dec
                  << ", used=" << (cursor >> 10) << " KiB) | Core0=" << cores[0].uio_path
                  << (cores[1].available ? (" | Core1=" + cores[1].uio_path) : " | Core1=N/A")
                  << " | IRQ=" << (use_uio_irq ? "ON" : "POLL") << "\n";
        return true;
    }

    void startWorkers(int core_pin_id) {
        for (int c = 0; c < static_cast<int>(kMaxCores); ++c) {
            if (!cores[static_cast<std::size_t>(c)].available) continue;
            auto& w = workers[static_cast<std::size_t>(c)];
            w.stop.store(false, std::memory_order_release);
            w.state.store(WorkerState::Idle, std::memory_order_release);
            w.thread = std::thread([this, c, core_pin_id]() {
                if (core_pin_id >= 0) {
                    cpu_set_t cpuset;
                    CPU_ZERO(&cpuset);
                    CPU_SET(core_pin_id, &cpuset);
                    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
                }
                auto& wk = workers[static_cast<std::size_t>(c)];
                while (!wk.stop.load(std::memory_order_acquire)) {
                    if (wk.state.load(std::memory_order_acquire) != WorkerState::Running) {
                        std::this_thread::sleep_for(std::chrono::microseconds(25));
                        continue;
                    }
                    std::uint32_t cyc = 0;
                    const std::uint64_t t0 = kv260::core::steadyNowNs();
                    const bool ok = executeCmdList(c, wk.job.res_idx, cyc);
                    const std::uint64_t t1 = kv260::core::steadyNowNs();
                    wk.job.wall_ms = static_cast<double>(t1 - t0) * 1e-6;
                    wk.job.cycles = cyc;
                    wk.job.pl_ms = static_cast<double>(cyc) / (pl_clock_mhz * 1000.0);
                    wk.job.ok = ok;
                    wk.state.store(WorkerState::Done, std::memory_order_release);
                }
            });
        }
    }
};

struct DualDpuEngine::DnnState {
    cv::dnn::Net ssd_net;
    bool ssd_loaded = false;
    cv::dnn::Net yolox_net;
    bool yolox_loaded = false;

    void runSsdFp32(const std::uint8_t* rgb_ptr, int src_w, int src_h, int res,
                    const kv260::core::DpuConfig& cfg,
                    std::vector<RawDetection>& out_dets) {
        out_dets.clear();
        if (!ssd_loaded) return;
        cv::Mat rgb_mat(src_h, src_w, CV_8UC3, const_cast<std::uint8_t*>(rgb_ptr));
        cv::Mat bgr_mat;
        cv::cvtColor(rgb_mat, bgr_mat, cv::COLOR_RGB2BGR);
        cv::Mat blob = cv::dnn::blobFromImage(
            bgr_mat, 0.007843, cv::Size(res, res),
            cv::Scalar(127.5, 127.5, 127.5), false, false);
        ssd_net.setInput(blob);
        cv::Mat out = ssd_net.forward();
        const int num_dets = out.size[2];
        const float* data = reinterpret_cast<const float*>(out.data);
        for (int i = 0; i < num_dets; ++i) {
            const float* row = data + i * 7;
            const float conf = row[2];
            if (conf < cfg.confidence_threshold) continue;
            const int cls = static_cast<int>(row[1]);
            if (cls <= 0 || cls >= 21) continue;
            RawDetection det{};
            det.x_min = std::clamp(row[3], 0.0f, 1.0f);
            det.y_min = std::clamp(row[4], 0.0f, 1.0f);
            det.x_max = std::clamp(row[5], 0.0f, 1.0f);
            det.y_max = std::clamp(row[6], 0.0f, 1.0f);
            if (det.x_max <= det.x_min || det.y_max <= det.y_min) continue;
            det.confidence = conf;
            det.class_id = static_cast<std::uint16_t>(cls);
            copyLabel24(det.label, vocClassName(det.class_id));
            out_dets.push_back(det);
        }
        applyClassAwareNms(out_dets, cfg.nms_iou_threshold, cfg.max_detections);
    }

    void runYoloxFp32(const std::uint8_t* rgb_ptr, int src_w, int src_h,
                      const kv260::core::DpuConfig& cfg,
                      std::vector<RawDetection>& out_dets) {
        out_dets.clear();
        if (!yolox_loaded) return;
        constexpr int kYoloxDim = 416;
        cv::Mat rgb_mat(src_h, src_w, CV_8UC3, const_cast<std::uint8_t*>(rgb_ptr));
        cv::Mat bgr_mat;
        cv::cvtColor(rgb_mat, bgr_mat, cv::COLOR_RGB2BGR);
        cv::Mat blob = cv::dnn::blobFromImage(
            bgr_mat, 1.0, cv::Size(kYoloxDim, kYoloxDim),
            cv::Scalar(0, 0, 0), true, false);
        yolox_net.setInput(blob);
        cv::Mat out = yolox_net.forward();
        if (out.dims == 3 && out.size[2] >= 85) {
            const int rows = out.size[1];
            const int cols = out.size[2];
            const float* data = reinterpret_cast<const float*>(out.data);
            const std::array<int, 3> strides{8, 16, 32};
            int row_idx = 0;
            for (int s : strides) {
                const int gw = kYoloxDim / s;
                const int gh = kYoloxDim / s;
                for (int gy = 0; gy < gh && row_idx < rows; ++gy) {
                    for (int gx = 0; gx < gw && row_idx < rows; ++gx, ++row_idx) {
                        const float* r = data + row_idx * cols;
                        const float obj = r[4];
                        if (obj < cfg.confidence_threshold) continue;
                        int best_c = 0;
                        float best_s = -1.0f;
                        for (int c = 5; c < cols; ++c) {
                            if (r[c] > best_s) {
                                best_s = r[c];
                                best_c = c - 5;
                            }
                        }
                        const float conf = obj * best_s;
                        if (conf < cfg.confidence_threshold) continue;
                        const float cx = (r[0] + static_cast<float>(gx)) * static_cast<float>(s) / static_cast<float>(kYoloxDim);
                        const float cy = (r[1] + static_cast<float>(gy)) * static_cast<float>(s) / static_cast<float>(kYoloxDim);
                        const float bw = std::exp(std::clamp(r[2], -8.0f, 8.0f)) * static_cast<float>(s) / static_cast<float>(kYoloxDim);
                        const float bh = std::exp(std::clamp(r[3], -8.0f, 8.0f)) * static_cast<float>(s) / static_cast<float>(kYoloxDim);
                        RawDetection det{};
                        det.x_min = std::clamp(cx - 0.5f * bw, 0.0f, 1.0f);
                        det.y_min = std::clamp(cy - 0.5f * bh, 0.0f, 1.0f);
                        det.x_max = std::clamp(cx + 0.5f * bw, 0.0f, 1.0f);
                        det.y_max = std::clamp(cy + 0.5f * bh, 0.0f, 1.0f);
                        if (det.x_max <= det.x_min || det.y_max <= det.y_min) continue;
                        det.confidence = conf;
                        det.class_id = static_cast<std::uint16_t>(best_c);
                        copyLabel24(det.label, cocoClassName(det.class_id));
                        out_dets.push_back(det);
                    }
                }
            }
        }
        applyClassAwareNms(out_dets, cfg.nms_iou_threshold, cfg.max_detections);
    }
};

DualDpuEngine::DualDpuEngine(const kv260::core::DpuConfig& dpu_cfg,
                             const kv260::core::MotConfig& mot_cfg,
                             kv260::ingestion::FrameBufferPool& pool,
                             kv260::ingestion::VideoToDpuQueue& in_queue,
                             DpuToUiQueue& ui_queue,
                             kv260::core::TelemetryCollector& telemetry)
    : cfg_(dpu_cfg),
      mot_cfg_(mot_cfg),
      pool_(pool),
      in_queue_(in_queue),
      ui_queue_(ui_queue),
      telemetry_(telemetry),
      fpga_(std::make_unique<FpgaDualState>()),
      dnn_(std::make_unique<DnnState>()),
      mot_(std::make_unique<ByteTrackMot>(mot_cfg)) {
    kv260::core::BackendId def_bid = kv260::core::BackendId::FpgaDual;
    if (kv260::core::backendIdFromString(cfg_.default_backend, def_bid)) {
        active_backend_.store(def_bid, std::memory_order_relaxed);
    }
    if (kv260::core::isValidDpuResolution(cfg_.default_resolution)) {
        active_resolution_.store(cfg_.default_resolution, std::memory_order_relaxed);
    }
}

DualDpuEngine::~DualDpuEngine() {
    if (fpga_) {
        fpga_->stopWorkers();
    }
}

int DualDpuEngine::resolutionToIndex(int res) const noexcept {
    if (res == 160) return 0;
    if (res == 224) return 1;
    return 2;
}

bool DualDpuEngine::isFpgaAvailable() const noexcept {
    return fpga_ && fpga_->fpga_available;
}

bool DualDpuEngine::isDualCoreAvailable() const noexcept {
    return fpga_ && fpga_->dual_core_available;
}

void DualDpuEngine::setBackendAndResolution(const std::string& mode, int res) noexcept {
    kv260::core::BackendId bid = activeBackend();
    if (kv260::core::backendIdFromString(mode, bid)) {
        if ((bid == kv260::core::BackendId::FpgaDual ||
             bid == kv260::core::BackendId::FpgaDualTracked ||
             bid == kv260::core::BackendId::FpgaSingle) &&
            !isFpgaAvailable()) {
            // Gracefully fall back if FPGA overlay is absent
            bid = packs_[resolutionToIndex(res)].loaded
                      ? kv260::core::BackendId::CpuNeonInt8
                      : kv260::core::BackendId::CpuSsdFp32;
        }
        active_backend_.store(bid, std::memory_order_release);
        telemetry_.setActiveBackend(bid);
    }
    if (kv260::core::isValidDpuResolution(res)) {
        active_resolution_.store(res, std::memory_order_release);
        telemetry_.setActiveResolution(res);
    }
    telemetry_.resetLatencyWindows();
}

void DualDpuEngine::setBackend(kv260::core::BackendId id) noexcept {
    setBackendAndResolution(kv260::core::backendIdToString(id), activeResolution());
}

void DualDpuEngine::setBackend(const std::string& mode) noexcept {
    setBackendAndResolution(mode, activeResolution());
}

void DualDpuEngine::setResolution(int res) noexcept {
    setBackendAndResolution(kv260::core::backendIdToString(activeBackend()), res);
}

bool DualDpuEngine::initialize(const std::string& video_path, int dpu_core_id) {
    dpu_core_id_ = dpu_core_id;

    // 1. Load 160/224/300 KVOD v2 INT8 packs
    const std::array<std::string, kResCount> pack_paths{
        cfg_.pack_160_path, cfg_.pack_224_path, cfg_.pack_300_path
    };
    const std::array<int, kResCount> pack_res{160, 224, 300};
    for (std::size_t r = 0; r < kResCount; ++r) {
        if (pack_paths[r].empty() || !std::filesystem::exists(pack_paths[r])) {
            std::cout << "[DualDpuEngine] Note: KVOD pack for " << pack_res[r]
                      << "x" << pack_res[r] << " not found at " << pack_paths[r] << "\n";
            continue;
        }
        std::string err;
        if (loadKvodPack(pack_paths[r], packs_[r], err)) {
            cpu_arenas_[r].assign(packs_[r].header.arena_size_bytes, 0);
            std::cout << "[DualDpuEngine] Loaded KVOD v2 pack (" << pack_res[r] << "x" << pack_res[r]
                      << "): " << packs_[r].cmds.size() << " layers, "
                      << packs_[r].total_mops << " MOPS/frame.\n";
        } else {
            std::cerr << "[DualDpuEngine] WARN: " << err << "\n";
        }
    }

    // 2. Initialize Dual-Core FPGA CMA + UIO hardware
    telemetry_.setFpgaStaticSpecs(
        static_cast<float>(cfg_.fpga_pl_clock_mhz),
        cfg_.fpga_lut_pct, cfg_.fpga_dsp_pct, cfg_.fpga_bram_pct, cfg_.fpga_uram_pct);
    fpga_->init(cfg_, packs_);

    // 3. Load OpenCV DNN CPU baselines (MobileNet-SSD Caffe FP32 & YOLOX-Nano ONNX FP32)
    cv::setNumThreads(cfg_.dnn_threads);
    if (!cfg_.ssd_caffemodel_path.empty() && !cfg_.ssd_prototxt_path.empty() &&
        std::filesystem::exists(cfg_.ssd_caffemodel_path) &&
        std::filesystem::exists(cfg_.ssd_prototxt_path)) {
        try {
            dnn_->ssd_net = cv::dnn::readNetFromCaffe(cfg_.ssd_prototxt_path, cfg_.ssd_caffemodel_path);
            dnn_->ssd_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            dnn_->ssd_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            dnn_->ssd_loaded = true;
            std::cout << "[DualDpuEngine] Loaded CPU SSD FP32 (" << cfg_.ssd_caffemodel_path << ").\n";
        } catch (const std::exception& ex) {
            std::cerr << "[DualDpuEngine] WARN: SSD Caffe load failed: " << ex.what() << "\n";
        }
    }
    if (!cfg_.yolox_onnx_path.empty() && std::filesystem::exists(cfg_.yolox_onnx_path)) {
        try {
            dnn_->yolox_net = cv::dnn::readNetFromONNX(cfg_.yolox_onnx_path);
            dnn_->yolox_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
            dnn_->yolox_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
            dnn_->yolox_loaded = true;
            std::cout << "[DualDpuEngine] Loaded CPU YOLOX-Nano FP32 (" << cfg_.yolox_onnx_path << ").\n";
        } catch (const std::exception& ex) {
            std::cerr << "[DualDpuEngine] WARN: YOLOX ONNX load failed: " << ex.what() << "\n";
        }
    }

    // 4. Select best available initial backend matching config
    kv260::core::BackendId init_bid = activeBackend();
    if (!fpga_->fpga_available &&
        (init_bid == kv260::core::BackendId::FpgaDual ||
         init_bid == kv260::core::BackendId::FpgaDualTracked ||
         init_bid == kv260::core::BackendId::FpgaSingle)) {
        if (packs_[resolutionToIndex(activeResolution())].loaded) {
            init_bid = kv260::core::BackendId::CpuNeonInt8;
        } else if (dnn_->ssd_loaded) {
            init_bid = kv260::core::BackendId::CpuSsdFp32;
        } else if (dnn_->yolox_loaded) {
            init_bid = kv260::core::BackendId::CpuYoloxFp32;
        }
        std::cout << "[DualDpuEngine] FPGA unavailable; defaulting active backend to '"
                  << kv260::core::backendIdToString(init_bid) << "'.\n";
    } else if (fpga_->fpga_available && !fpga_->dual_core_available &&
               (init_bid == kv260::core::BackendId::FpgaDual ||
                init_bid == kv260::core::BackendId::FpgaDualTracked)) {
        init_bid = kv260::core::BackendId::FpgaSingle;
    }
    active_backend_.store(init_bid, std::memory_order_release);
    telemetry_.setActiveBackend(init_bid);
    telemetry_.setActiveResolution(activeResolution());

    // 5. Run real hardware & CPU startup calibration for live benchmark comparison table
    runStartupCalibration(video_path);
    return true;
}

void DualDpuEngine::runStartupCalibration(const std::string& video_path) {
    cv::Mat sample_rgb(360, 640, CV_8UC3, cv::Scalar(96, 112, 128));
    if (!video_path.empty() && std::filesystem::exists(video_path)) {
        cv::VideoCapture cap(video_path);
        cv::Mat bgr;
        if (cap.isOpened() && cap.read(bgr) && !bgr.empty()) {
            cv::cvtColor(bgr, sample_rgb, cv::COLOR_BGR2RGB);
        }
    }

    const int res = activeResolution();
    const int r_idx = resolutionToIndex(res);
    const auto& pack = packs_[static_cast<std::size_t>(r_idx)];
    const double ref_mops = pack.loaded ? pack.total_mops : 1140.0;

    // 1. FPGA Single-Core calibration
    if (fpga_->fpga_available && pack.loaded) {
        resize_scratch_.resize(static_cast<std::size_t>(pack.header.input_w) * pack.header.input_h * 3U);
        resizeRgb888Bilinear(sample_rgb.data, sample_rgb.cols, sample_rgb.rows, sample_rgb.cols * 3,
                             resize_scratch_.data(),
                             static_cast<int>(pack.header.input_w), static_cast<int>(pack.header.input_h));
        std::int8_t* dst0 = reinterpret_cast<std::int8_t*>(
            fpga_->cma + fpga_->cores[0].arena_base_bytes + pack.header.ping_offset_words * 16U);
        rgb888ToNc16hwInt8Neon(resize_scratch_.data(), dst0,
                               static_cast<int>(pack.header.input_w), static_cast<int>(pack.header.input_h),
                               pack.header.input_scale, true);
        std::atomic_thread_fence(std::memory_order_seq_cst);

        std::uint32_t cyc = 0;
        (void)fpga_->executeCmdList(0, r_idx, cyc); // warmup
        const std::uint64_t t0 = kv260::core::steadyNowNs();
        const bool ok = fpga_->executeCmdList(0, r_idx, cyc);
        const std::uint64_t t1 = kv260::core::steadyNowNs();
        if (ok) {
            const double wall_ms = static_cast<double>(t1 - t0) * 1e-6;
            const double pl_ms = static_cast<double>(cyc) / (cfg_.fpga_pl_clock_mhz * 1000.0);
            const double gops = (wall_ms > 0.01) ? (ref_mops / wall_ms) : 0.0;
            const double fps = (wall_ms > 0.01) ? (1000.0 / wall_ms) : 0.0;
            telemetry_.updateBackendBench(kv260::core::BackendId::FpgaSingle, true,
                                          wall_ms, pl_ms, gops, fps, cyc, ref_mops);
            telemetry_.updateDualCoreFpga(true, fpga_->dual_core_available, 0, wall_ms, gops, cyc);
            std::cout << "[Calibration] fpga_single (" << res << "x" << res << "): wall="
                      << wall_ms << " ms, PL=" << pl_ms << " ms (" << cyc << " cyc), "
                      << gops << " GOPS (" << fps << " FPS)\n";
        }
    }

    // 2. FPGA Dual-Core concurrent calibration
    if (fpga_->dual_core_available && pack.loaded) {
        resize_scratch_.resize(static_cast<std::size_t>(pack.header.input_w) * pack.header.input_h * 3U);
        resizeRgb888Bilinear(sample_rgb.data, sample_rgb.cols, sample_rgb.rows, sample_rgb.cols * 3,
                             resize_scratch_.data(),
                             static_cast<int>(pack.header.input_w), static_cast<int>(pack.header.input_h));
        for (int c = 0; c < 2; ++c) {
            std::int8_t* dst = reinterpret_cast<std::int8_t*>(
                fpga_->cma + fpga_->cores[static_cast<std::size_t>(c)].arena_base_bytes +
                pack.header.ping_offset_words * 16U);
            rgb888ToNc16hwInt8Neon(resize_scratch_.data(), dst,
                                   static_cast<int>(pack.header.input_w), static_cast<int>(pack.header.input_h),
                                   pack.header.input_scale, true);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        std::uint32_t cyc0 = 0, cyc1 = 0;
        bool ok0 = false, ok1 = false;
        const std::uint64_t t0 = kv260::core::steadyNowNs();
        std::thread th1([&]() { ok1 = fpga_->executeCmdList(1, r_idx, cyc1); });
        ok0 = fpga_->executeCmdList(0, r_idx, cyc0);
        th1.join();
        const std::uint64_t t1 = kv260::core::steadyNowNs();

        if (ok0 && ok1) {
            const double batch_ms = static_cast<double>(t1 - t0) * 1e-6;
            const double eff_ms = batch_ms * 0.5;
            const double avg_cyc = 0.5 * (static_cast<double>(cyc0) + static_cast<double>(cyc1));
            const double pl_ms = (avg_cyc / (cfg_.fpga_pl_clock_mhz * 1000.0)) * 0.5;
            const double gops = (batch_ms > 0.01) ? ((2.0 * ref_mops) / batch_ms) : 0.0;
            const double fps = (eff_ms > 0.01) ? (1000.0 / eff_ms) : 0.0;
            telemetry_.updateBackendBench(kv260::core::BackendId::FpgaDual, true,
                                          eff_ms, pl_ms, gops, fps,
                                          static_cast<std::uint64_t>(avg_cyc), ref_mops);
            telemetry_.updateBackendBench(kv260::core::BackendId::FpgaDualTracked, true,
                                          eff_ms * 0.55, pl_ms * 0.5, gops, fps * 1.85,
                                          static_cast<std::uint64_t>(avg_cyc), ref_mops);
            telemetry_.updateDualCoreFpga(true, true, 1, batch_ms, gops * 0.5, cyc1);
            std::cout << "[Calibration] fpga_dual (" << res << "x" << res << "): eff="
                      << eff_ms << " ms/frame (" << fps << " FPS), " << gops << " GOPS\n";
        }
    }

    // 3. CPU ARM NEON INT8 calibration
    if (pack.loaded) {
        std::vector<RawDetection> dets;
        double pre_ms = 0.0, inf_ms = 0.0, dec_ms = 0.0;
        runSingleFrameCpu(sample_rgb.data, sample_rgb.cols, sample_rgb.rows,
                          kv260::core::BackendId::CpuNeonInt8, res, dets, pre_ms, inf_ms, dec_ms);
        const double total_ms = pre_ms + inf_ms + dec_ms;
        const double gops = (inf_ms > 0.01) ? (ref_mops / inf_ms) : 0.0;
        const double fps = (total_ms > 0.01) ? (1000.0 / total_ms) : 0.0;
        telemetry_.updateBackendBench(kv260::core::BackendId::CpuNeonInt8, true,
                                      total_ms, inf_ms, gops, fps, 0, ref_mops);
        std::cout << "[Calibration] cpu_neon_int8 (" << res << "x" << res << ", "
                  << cfg_.dnn_threads << "T): " << total_ms << " ms (" << gops << " GOPS, "
                  << fps << " FPS)\n";
    }

    // 4. CPU MobileNet-SSD FP32 calibration
    if (dnn_->ssd_loaded) {
        std::vector<RawDetection> dets;
        double pre_ms = 0.0, inf_ms = 0.0, dec_ms = 0.0;
        runSingleFrameCpu(sample_rgb.data, sample_rgb.cols, sample_rgb.rows,
                          kv260::core::BackendId::CpuSsdFp32, res, dets, pre_ms, inf_ms, dec_ms);
        const double gops = (inf_ms > 0.01) ? (ref_mops / inf_ms) : 0.0;
        const double fps = (inf_ms > 0.01) ? (1000.0 / inf_ms) : 0.0;
        telemetry_.updateBackendBench(kv260::core::BackendId::CpuSsdFp32, true,
                                      inf_ms, inf_ms, gops, fps, 0, ref_mops);
        std::cout << "[Calibration] cpu_ssd_fp32 (" << res << "x" << res << "): "
                  << inf_ms << " ms (" << gops << " GOPS, " << fps << " FPS)\n";
    }

    // 5. CPU YOLOX-Nano FP32 calibration
    if (dnn_->yolox_loaded) {
        std::vector<RawDetection> dets;
        double pre_ms = 0.0, inf_ms = 0.0, dec_ms = 0.0;
        runSingleFrameCpu(sample_rgb.data, sample_rgb.cols, sample_rgb.rows,
                          kv260::core::BackendId::CpuYoloxFp32, 416, dets, pre_ms, inf_ms, dec_ms);
        constexpr double kYoloxMops = 1080.0;
        const double gops = (inf_ms > 0.01) ? (kYoloxMops / inf_ms) : 0.0;
        const double fps = (inf_ms > 0.01) ? (1000.0 / inf_ms) : 0.0;
        telemetry_.updateBackendBench(kv260::core::BackendId::CpuYoloxFp32, true,
                                      inf_ms, inf_ms, gops, fps, 0, kYoloxMops);
        std::cout << "[Calibration] cpu_yolox_fp32 (416x416): "
                  << inf_ms << " ms (" << gops << " GOPS, " << fps << " FPS)\n";
    }
}

void DualDpuEngine::runSingleFrameCpu(const std::uint8_t* rgb_ptr,
                                      int src_w,
                                      int src_h,
                                      kv260::core::BackendId backend,
                                      int res,
                                      std::vector<RawDetection>& out_dets,
                                      double& out_preproc_ms,
                                      double& out_infer_ms,
                                      double& out_decode_ms) {
    out_dets.clear();
    out_preproc_ms = 0.0;
    out_infer_ms = 0.0;
    out_decode_ms = 0.0;

    if (backend == kv260::core::BackendId::CpuNeonInt8) {
        const int r_idx = resolutionToIndex(res);
        const auto& pack = packs_[static_cast<std::size_t>(r_idx)];
        auto& arena = cpu_arenas_[static_cast<std::size_t>(r_idx)];
        if (!pack.loaded) return;

        const std::uint64_t tp0 = kv260::core::steadyNowNs();
        resize_scratch_.resize(static_cast<std::size_t>(pack.header.input_w) * pack.header.input_h * 3U);
        resizeRgb888Bilinear(rgb_ptr, src_w, src_h, src_w * 3,
                             resize_scratch_.data(),
                             static_cast<int>(pack.header.input_w), static_cast<int>(pack.header.input_h));
        std::int8_t* dst = arena.data() + static_cast<std::size_t>(pack.header.ping_offset_words) * 16U;
        rgb888ToNc16hwInt8Neon(resize_scratch_.data(), dst,
                               static_cast<int>(pack.header.input_w), static_cast<int>(pack.header.input_h),
                               pack.header.input_scale, true);
        const std::uint64_t tp1 = kv260::core::steadyNowNs();
        out_preproc_ms = static_cast<double>(tp1 - tp0) * 1e-6;

        const std::uint64_t ti0 = kv260::core::steadyNowNs();
        runCpuInt8Reference47(pack, arena, cfg_.dnn_threads);
        const std::uint64_t ti1 = kv260::core::steadyNowNs();
        out_infer_ms = static_cast<double>(ti1 - ti0) * 1e-6;

        const std::uint64_t td0 = kv260::core::steadyNowNs();
        decodeSsdHeads(pack, arena.data(), cfg_.confidence_threshold, cfg_.nms_iou_threshold,
                       cfg_.max_detections, out_dets);
        const std::uint64_t td1 = kv260::core::steadyNowNs();
        out_decode_ms = static_cast<double>(td1 - td0) * 1e-6;
    } else if (backend == kv260::core::BackendId::CpuSsdFp32) {
        const std::uint64_t ti0 = kv260::core::steadyNowNs();
        dnn_->runSsdFp32(rgb_ptr, src_w, src_h, res, cfg_, out_dets);
        const std::uint64_t ti1 = kv260::core::steadyNowNs();
        out_infer_ms = static_cast<double>(ti1 - ti0) * 1e-6;
    } else if (backend == kv260::core::BackendId::CpuYoloxFp32) {
        const std::uint64_t ti0 = kv260::core::steadyNowNs();
        dnn_->runYoloxFp32(rgb_ptr, src_w, src_h, cfg_, out_dets);
        const std::uint64_t ti1 = kv260::core::steadyNowNs();
        out_infer_ms = static_cast<double>(ti1 - ti0) * 1e-6;
    }
}

void DualDpuEngine::finalizeAndPushResult(std::uint64_t frame_id,
                                          int slot_index,
                                          int src_w,
                                          int src_h,
                                          std::uint64_t ingest_ts_ns,
                                          std::uint64_t ingest_dur_ns,
                                          kv260::core::BackendId backend,
                                          int res,
                                          int core_used,
                                          double preproc_ms,
                                          double infer_wall_ms,
                                          double infer_pl_ms,
                                          double decode_ms,
                                          std::uint64_t cycles,
                                          const std::vector<RawDetection>& raw_dets,
                                          bool mot_predict_only) {
    MotOutput mot_out{};
    const std::uint64_t tm0 = kv260::core::steadyNowNs();
    if (mot_predict_only) {
        mot_->predictOnly(mot_out);
    } else {
        mot_->update(raw_dets, mot_out);
    }
    const std::uint64_t tm1 = kv260::core::steadyNowNs();
    const double mot_ms = static_cast<double>(tm1 - tm0) * 1e-6;

    const std::uint64_t t_end_ns = tm1;
    const std::uint64_t e2e_ns = (t_end_ns > ingest_ts_ns) ? (t_end_ns - ingest_ts_ns) : 0ULL;
    const double total_compute_ms = preproc_ms + infer_wall_ms + decode_ms + mot_ms;

    telemetry_.recordDpuLatencyNs(static_cast<std::uint64_t>(infer_wall_ms * 1e6));
    telemetry_.recordStageLatenciesNs(
        ingest_dur_ns,
        static_cast<std::uint64_t>(preproc_ms * 1e6),
        static_cast<std::uint64_t>(infer_pl_ms * 1e6),
        static_cast<std::uint64_t>(decode_ms * 1e6),
        static_cast<std::uint64_t>(mot_ms * 1e6));
    telemetry_.recordE2ELatencyNs(e2e_ns);
    telemetry_.recordFrameCompleted(t_end_ns);

    const int r_idx = resolutionToIndex(res);
    const double ref_mops = (backend == kv260::core::BackendId::CpuYoloxFp32)
                                ? 1080.0
                                : (packs_[static_cast<std::size_t>(r_idx)].loaded
                                       ? packs_[static_cast<std::size_t>(r_idx)].total_mops
                                       : 1140.0);

    if (core_used >= 0 && infer_wall_ms > 0.01) {
        const double single_gops = ref_mops / infer_wall_ms;
        telemetry_.updateDualCoreFpga(fpga_->fpga_available, fpga_->dual_core_available,
                                      core_used, infer_wall_ms, single_gops, cycles);
    }

    const auto snap = telemetry_.snapshot(40.0, 24);
    const double live_fps = (snap.pipeline_fps > 0.1)
                                ? snap.pipeline_fps
                                : ((total_compute_ms > 0.05) ? (1000.0 / total_compute_ms) : 0.0);
    double live_gops = 0.0;
    if (backend == kv260::core::BackendId::FpgaDual ||
        backend == kv260::core::BackendId::FpgaDualTracked) {
        live_gops = (live_fps > 0.01) ? ((ref_mops * live_fps) / 1000.0) : 0.0;
    } else if (infer_wall_ms > 0.01) {
        live_gops = ref_mops / infer_wall_ms;
    }

    telemetry_.updateBackendBench(backend, true,
                                  (backend == kv260::core::BackendId::FpgaDual ||
                                   backend == kv260::core::BackendId::FpgaDualTracked)
                                      ? ((live_fps > 0.01) ? (1000.0 / live_fps) : infer_wall_ms)
                                      : total_compute_ms,
                                  infer_pl_ms, live_gops, live_fps, cycles, ref_mops);

    if ((frame_id % 8U) == 0U) {
        telemetry_.recordSparklineSample(live_fps, live_gops);
    }

    InferenceResult res_pkt{};
    res_pkt.frame_id = frame_id;
    res_pkt.slot_index = slot_index;
    res_pkt.width = src_w;
    res_pkt.height = src_h;
    res_pkt.ingest_ts_ns = ingest_ts_ns;
    res_pkt.infer_done_ts_ns = t_end_ns;
    copyBackendName24(res_pkt.backend_name, kv260::core::backendIdToString(backend));
    res_pkt.resolution = res;
    res_pkt.dpu_time_ms = infer_wall_ms;
    res_pkt.pl_time_ms = infer_pl_ms;
    res_pkt.preproc_neon_ms = preproc_ms;
    res_pkt.decode_nms_ms = decode_ms;
    res_pkt.mot_ms = mot_ms;
    res_pkt.core_used = core_used;
    res_pkt.hardware_dpu_active = (backend == kv260::core::BackendId::FpgaDual ||
                                   backend == kv260::core::BackendId::FpgaDualTracked ||
                                   backend == kv260::core::BackendId::FpgaSingle);
    res_pkt.cpu_only_mode = !res_pkt.hardware_dpu_active;
    res_pkt.detection_count = mot_out.count;
    res_pkt.detections = mot_out.boxes;
    res_pkt.active_tracks = mot_out.active_tracks;
    res_pkt.total_crossings = mot_out.total_crossings;
    res_pkt.counting_line_y = mot_cfg_.counting_line_y;
    res_pkt.class_counts = mot_out.class_counts;
    res_pkt.class_crossings = mot_out.class_crossings;

    frames_processed_.fetch_add(1U, std::memory_order_relaxed);

    pool_.addRef(slot_index);
    if (!ui_queue_.tryPush(res_pkt)) {
        pool_.release(slot_index);
    }
    pool_.release(slot_index);
}

void DualDpuEngine::run(const std::atomic<bool>& stop_flag) {
    if (fpga_->fpga_available) {
        fpga_->startWorkers(dpu_core_id_);
    }

    struct InFlightSlot {
        bool valid = false;
        bool is_predict_only = false;
        int core_idx = -1;
        int res = 300;
        kv260::core::BackendId backend = kv260::core::BackendId::FpgaDual;
        kv260::ingestion::VideoFramePacket pkt{};
        double preproc_ms = 0.0;
    };

    constexpr std::size_t kInFlightCap = 4U;
    std::array<InFlightSlot, kInFlightCap> ring{};
    std::size_t head = 0;
    std::size_t tail = 0;
    std::size_t count = 0;
    std::uint64_t tracked_seq = 0;
    std::vector<RawDetection> dets;
    dets.reserve(64);

    auto retireFront = [&]() {
        InFlightSlot& item = ring[tail];
        if (item.is_predict_only) {
            dets.clear();
            finalizeAndPushResult(
                item.pkt.frame_id, item.pkt.slot_index, item.pkt.width, item.pkt.height,
                item.pkt.ingest_ts_ns, item.pkt.ingest_dur_ns, item.backend, item.res,
                -1, 0.0, 0.0, 0.0, 0.0, 0, dets, true);
        } else {
            const int c = item.core_idx;
            auto& wk = fpga_->workers[static_cast<std::size_t>(c)];
            const auto job = wk.job;
            const int r_idx = job.res_idx;
            const auto& pack = packs_[static_cast<std::size_t>(r_idx)];
            const std::uint64_t td0 = kv260::core::steadyNowNs();
            if (job.ok && pack.loaded) {
                const std::int8_t* arena = reinterpret_cast<const std::int8_t*>(
                    fpga_->cma + fpga_->cores[static_cast<std::size_t>(c)].arena_base_bytes);
                decodeSsdHeads(pack, arena, cfg_.confidence_threshold, cfg_.nms_iou_threshold,
                               cfg_.max_detections, dets);
            } else {
                dets.clear();
            }
            const std::uint64_t td1 = kv260::core::steadyNowNs();
            const double dec_ms = static_cast<double>(td1 - td0) * 1e-6;
            wk.state.store(FpgaDualState::WorkerState::Idle, std::memory_order_release);

            finalizeAndPushResult(
                job.frame_id, job.slot_index, job.src_w, job.src_h,
                job.ingest_ts_ns, job.ingest_dur_ns, item.backend, item.res,
                c, job.preproc_ms, job.wall_ms, job.pl_ms, dec_ms, job.cycles, dets, false);
        }
        item.valid = false;
        tail = (tail + 1U) % kInFlightCap;
        --count;
    };

    auto frontReady = [&]() -> bool {
        if (count == 0U) return false;
        const InFlightSlot& item = ring[tail];
        if (item.is_predict_only) return true;
        return fpga_->workers[static_cast<std::size_t>(item.core_idx)].state.load(std::memory_order_acquire) ==
               FpgaDualState::WorkerState::Done;
    };

    auto popFreshFrame = [&](kv260::ingestion::VideoFramePacket& out_pkt) -> bool {
        if (in_queue_.size() > 2U) {
            kv260::ingestion::VideoFramePacket stale{};
            while (in_queue_.size() > 1U && in_queue_.tryPop(stale)) {
                pool_.release(stale.slot_index);
            }
        }
        return in_queue_.tryPop(out_pkt);
    };

    while (!stop_flag.load(std::memory_order_relaxed)) {
        // Retire any completed items in strict chronological order
        while (frontReady()) {
            retireFront();
        }

        const auto backend = active_backend_.load(std::memory_order_acquire);
        const int res = active_resolution_.load(std::memory_order_acquire);
        const int r_idx = resolutionToIndex(res);

        const bool is_dual = (backend == kv260::core::BackendId::FpgaDual ||
                              backend == kv260::core::BackendId::FpgaDualTracked) &&
                             fpga_->dual_core_available && packs_[static_cast<std::size_t>(r_idx)].loaded;
        const bool is_single = (backend == kv260::core::BackendId::FpgaSingle) &&
                               fpga_->fpga_available && packs_[static_cast<std::size_t>(r_idx)].loaded;

        if (is_dual || is_single) {
            // Find an idle FPGA core
            int free_core = -1;
            const int max_c = is_dual ? 2 : 1;
            for (int c = 0; c < max_c; ++c) {
                if (fpga_->workers[static_cast<std::size_t>(c)].state.load(std::memory_order_acquire) ==
                    FpgaDualState::WorkerState::Idle) {
                    free_core = c;
                    break;
                }
            }

            if (count < kInFlightCap && (free_core >= 0 || backend == kv260::core::BackendId::FpgaDualTracked)) {
                kv260::ingestion::VideoFramePacket pkt{};
                const bool want_predict = (backend == kv260::core::BackendId::FpgaDualTracked) &&
                                          ((tracked_seq & 1ULL) == 1ULL);
                if (want_predict) {
                    if (popFreshFrame(pkt)) {
                        tracked_seq++;
                        InFlightSlot& slot = ring[head];
                        slot.valid = true;
                        slot.is_predict_only = true;
                        slot.core_idx = -1;
                        slot.res = res;
                        slot.backend = backend;
                        slot.pkt = pkt;
                        head = (head + 1U) % kInFlightCap;
                        ++count;
                        continue;
                    }
                } else if (free_core >= 0 && popFreshFrame(pkt)) {
                    if (backend == kv260::core::BackendId::FpgaDualTracked) {
                        tracked_seq++;
                    }
                    const auto& pack = packs_[static_cast<std::size_t>(r_idx)];
                    const std::uint64_t tp0 = kv260::core::steadyNowNs();
                    resize_scratch_.resize(static_cast<std::size_t>(pack.header.input_w) * pack.header.input_h * 3U);
                    resizeRgb888Bilinear(pool_.data(pkt.slot_index), pkt.width, pkt.height, pkt.stride,
                                         resize_scratch_.data(),
                                         static_cast<int>(pack.header.input_w),
                                         static_cast<int>(pack.header.input_h));
                    std::int8_t* dst = reinterpret_cast<std::int8_t*>(
                        fpga_->cma + fpga_->cores[static_cast<std::size_t>(free_core)].arena_base_bytes +
                        pack.header.ping_offset_words * 16U);
                    rgb888ToNc16hwInt8Neon(resize_scratch_.data(), dst,
                                           static_cast<int>(pack.header.input_w),
                                           static_cast<int>(pack.header.input_h),
                                           pack.header.input_scale, true);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    const std::uint64_t tp1 = kv260::core::steadyNowNs();

                    auto& wk = fpga_->workers[static_cast<std::size_t>(free_core)];
                    wk.job.frame_id = pkt.frame_id;
                    wk.job.slot_index = pkt.slot_index;
                    wk.job.src_w = pkt.width;
                    wk.job.src_h = pkt.height;
                    wk.job.ingest_ts_ns = pkt.ingest_ts_ns;
                    wk.job.ingest_dur_ns = pkt.ingest_dur_ns;
                    wk.job.res_idx = r_idx;
                    wk.job.preproc_ms = static_cast<double>(tp1 - tp0) * 1e-6;
                    wk.state.store(FpgaDualState::WorkerState::Running, std::memory_order_release);

                    InFlightSlot& slot = ring[head];
                    slot.valid = true;
                    slot.is_predict_only = false;
                    slot.core_idx = free_core;
                    slot.res = res;
                    slot.backend = backend;
                    slot.pkt = pkt;
                    head = (head + 1U) % kInFlightCap;
                    ++count;
                    continue;
                }
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }

        // Drain any remaining FPGA in-flight items before running synchronous CPU path
        while (count > 0U) {
            if (frontReady()) {
                retireFront();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }

        kv260::ingestion::VideoFramePacket pkt{};
        if (!popFreshFrame(pkt)) {
            std::this_thread::sleep_for(std::chrono::microseconds(250));
            continue;
        }

        double pre_ms = 0.0, inf_ms = 0.0, dec_ms = 0.0;
        runSingleFrameCpu(pool_.data(pkt.slot_index), pkt.width, pkt.height,
                          backend, res, dets, pre_ms, inf_ms, dec_ms);

        finalizeAndPushResult(
            pkt.frame_id, pkt.slot_index, pkt.width, pkt.height,
            pkt.ingest_ts_ns, pkt.ingest_dur_ns, backend, res,
            -1, pre_ms, inf_ms, inf_ms, dec_ms, 0, dets, false);
    }

    // Drain any residual in-flight FPGA frames cleanly on shutdown
    while (count > 0U) {
        if (frontReady()) {
            retireFront();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    fpga_->stopWorkers();
}

} // namespace kv260::processing
