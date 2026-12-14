#include "core/TelemetryCollector.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace kv260::core {

namespace {

bool readSysfsLong(const std::string& path, long& out_val) {
    if (path.empty()) {
        return false;
    }
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    ifs >> out_val;
    return !ifs.fail();
}

} // namespace

double TelemetryCollector::LatencyRing::averageMs(std::size_t window) const noexcept {
    const std::uint64_t total = write_idx.load(std::memory_order_relaxed);
    const std::size_t count = std::min<std::size_t>(window, static_cast<std::size_t>(total));
    if (count == 0U) {
        return 0.0;
    }
    double sum_ns = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        sum_ns += static_cast<double>(samples_ns[i].load(std::memory_order_relaxed));
    }
    return (sum_ns / static_cast<double>(count)) * 1e-6;
}

double TelemetryCollector::LatencyRing::maxMs(std::size_t window) const noexcept {
    const std::uint64_t total = write_idx.load(std::memory_order_relaxed);
    const std::size_t count = std::min<std::size_t>(window, static_cast<std::size_t>(total));
    double max_ns = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const double v = static_cast<double>(samples_ns[i].load(std::memory_order_relaxed));
        if (v > max_ns) {
            max_ns = v;
        }
    }
    return max_ns * 1e-6;
}

TelemetryCollector::TelemetryCollector(const TelemetryConfig& cfg)
    : cfg_(cfg) {
    effective_window_ = std::min<std::size_t>(
        kWindowCapacity, std::max<std::size_t>(32U, static_cast<std::size_t>(cfg.latency_window_size)));
    resetLatencyWindows();
    for (auto& a : spark_fps_) {
        a.store(0.0f, std::memory_order_relaxed);
    }
    for (auto& a : spark_gops_) {
        a.store(0.0f, std::memory_order_relaxed);
    }
    for (auto& c : core_cpu_pct_) {
        c.store(0.0f, std::memory_order_relaxed);
    }
}

void TelemetryCollector::recordE2ELatencyNs(std::uint64_t latency_ns) noexcept {
    e2e_ring_.push(latency_ns, effective_window_);
}

void TelemetryCollector::recordDpuLatencyNs(std::uint64_t latency_ns) noexcept {
    dpu_ring_.push(latency_ns, effective_window_);
}

void TelemetryCollector::recordControlJitterNs(std::uint64_t jitter_ns) noexcept {
    jitter_ring_.push(jitter_ns, effective_window_);
}

void TelemetryCollector::recordStageLatenciesNs(std::uint64_t ingest_ns,
                                                std::uint64_t preproc_neon_ns,
                                                std::uint64_t infer_pl_ns,
                                                std::uint64_t decode_nms_ns,
                                                std::uint64_t mot_ns) noexcept {
    ingest_ring_.push(ingest_ns, effective_window_);
    preproc_ring_.push(preproc_neon_ns, effective_window_);
    infer_pl_ring_.push(infer_pl_ns, effective_window_);
    decode_nms_ring_.push(decode_nms_ns, effective_window_);
    mot_ring_.push(mot_ns, effective_window_);
}

void TelemetryCollector::recordFrameCompleted(std::uint64_t timestamp_ns) noexcept {
    const std::uint64_t idx = frame_count_.fetch_add(1U, std::memory_order_relaxed);
    frame_timestamps_ns_[idx % kFpsWindow].store(timestamp_ns, std::memory_order_release);
}

void TelemetryCollector::recordSparklineSample(double fps, double gops) noexcept {
    const std::uint64_t idx = spark_write_idx_.fetch_add(1U, std::memory_order_relaxed);
    const std::size_t slot = static_cast<std::size_t>(idx % kSparklineCapacity);
    spark_fps_[slot].store(static_cast<float>(fps), std::memory_order_relaxed);
    spark_gops_[slot].store(static_cast<float>(gops), std::memory_order_relaxed);
}

void TelemetryCollector::setActiveBackend(BackendId id) noexcept {
    const auto idx = static_cast<std::size_t>(id);
    if (idx < kBackendCount) {
        active_backend_idx_.store(idx, std::memory_order_release);
    }
}

void TelemetryCollector::setActiveResolution(int resolution) noexcept {
    if (isValidDpuResolution(resolution)) {
        active_resolution_.store(resolution, std::memory_order_release);
    }
}

BackendId TelemetryCollector::activeBackend() const noexcept {
    const std::size_t idx = active_backend_idx_.load(std::memory_order_acquire);
    return (idx < kBackendCount) ? static_cast<BackendId>(idx) : BackendId::FpgaDual;
}

int TelemetryCollector::activeResolution() const noexcept {
    return active_resolution_.load(std::memory_order_acquire);
}

void TelemetryCollector::updateBackendBench(BackendId id,
                                            bool available,
                                            double wall_ms,
                                            double pl_ms,
                                            double gops,
                                            double fps,
                                            std::uint64_t cycles,
                                            double total_mops) noexcept {
    const std::size_t idx = static_cast<std::size_t>(id);
    if (idx >= kBackendCount) {
        return;
    }
    auto& entry = bench_table_[idx];
    entry.available.store(available, std::memory_order_relaxed);
    entry.wall_ms.store(wall_ms, std::memory_order_relaxed);
    entry.pl_ms.store(pl_ms, std::memory_order_relaxed);
    entry.gops.store(gops, std::memory_order_relaxed);
    entry.fps.store(fps, std::memory_order_relaxed);
    entry.cycles.store(cycles, std::memory_order_relaxed);
    if (total_mops > 0.0) {
        entry.total_mops.store(total_mops, std::memory_order_relaxed);
    }
}

void TelemetryCollector::updateDualCoreFpga(bool fpga_available,
                                            bool dual_core_available,
                                            int core_idx,
                                            double core_ms,
                                            double core_gops,
                                            std::uint64_t core_cycles) noexcept {
    fpga_available_.store(fpga_available, std::memory_order_relaxed);
    dual_core_available_.store(dual_core_available, std::memory_order_relaxed);
    if (core_idx == 0) {
        core0_active_.store(true, std::memory_order_relaxed);
        core0_ms_.store(core_ms, std::memory_order_relaxed);
        core0_gops_.store(core_gops, std::memory_order_relaxed);
        core0_cycles_.store(core_cycles, std::memory_order_relaxed);
    } else if (core_idx == 1) {
        core1_active_.store(true, std::memory_order_relaxed);
        core1_ms_.store(core_ms, std::memory_order_relaxed);
        core1_gops_.store(core_gops, std::memory_order_relaxed);
        core1_cycles_.store(core_cycles, std::memory_order_relaxed);
    }
}

void TelemetryCollector::setFpgaStaticSpecs(float clock_mhz,
                                            float lut_pct,
                                            float dsp_pct,
                                            float bram_pct,
                                            float uram_pct) noexcept {
    fpga_clock_mhz_.store(clock_mhz, std::memory_order_relaxed);
    fpga_lut_pct_.store(lut_pct, std::memory_order_relaxed);
    fpga_dsp_pct_.store(dsp_pct, std::memory_order_relaxed);
    fpga_bram_pct_.store(bram_pct, std::memory_order_relaxed);
    fpga_uram_pct_.store(uram_pct, std::memory_order_relaxed);
}

void TelemetryCollector::resetLatencyWindows() noexcept {
    e2e_ring_.reset();
    dpu_ring_.reset();
    jitter_ring_.reset();
    ingest_ring_.reset();
    preproc_ring_.reset();
    infer_pl_ring_.reset();
    decode_nms_ring_.reset();
    mot_ring_.reset();
    frame_count_.store(0U, std::memory_order_release);
    for (auto& ts : frame_timestamps_ns_) {
        ts.store(0U, std::memory_order_release);
    }
}

void TelemetryCollector::discoverHwmon() {
    if (hwmon_scanned_) {
        return;
    }
    hwmon_scanned_ = true;

    std::error_code ec;
    if (std::filesystem::exists(cfg_.hwmon_root, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(cfg_.hwmon_root, ec)) {
            if (!entry.is_directory(ec)) {
                continue;
            }
            const std::filesystem::path name_file = entry.path() / "name";
            std::ifstream nfs(name_file);
            std::string hwname;
            if (!std::getline(nfs, hwname)) {
                continue;
            }
            long dummy = 0;
            if (hwname.rfind("ams", 0) == 0) {
                const std::string p2 = (entry.path() / "temp2_input").string();
                const std::string p1 = (entry.path() / "temp1_input").string();
                const std::string p3 = (entry.path() / "temp3_input").string();
                if (readSysfsLong(p2, dummy)) {
                    path_ps_temp_ = p2;
                } else if (readSysfsLong(p1, dummy)) {
                    path_ps_temp_ = p1;
                }
                if (readSysfsLong(p3, dummy)) {
                    path_pl_temp_ = p3;
                }
            } else if (hwname.rfind("ina260", 0) == 0) {
                const std::string pp = (entry.path() / "power1_input").string();
                if (readSysfsLong(pp, dummy)) {
                    path_power_ = pp;
                }
            }
        }
    }

    if (path_ps_temp_.empty() && !cfg_.thermal_fallback_path.empty()) {
        long dummy = 0;
        if (readSysfsLong(cfg_.thermal_fallback_path, dummy)) {
            path_ps_temp_ = cfg_.thermal_fallback_path;
        }
    }
}

void TelemetryCollector::pollSystemMetrics() {
    discoverHwmon();

    if (!cfg_.proc_stat_path.empty()) {
        std::ifstream pstat(cfg_.proc_stat_path);
        std::string line;
        while (std::getline(pstat, line)) {
            if (line.rfind("cpu", 0) != 0) {
                break;
            }
            std::istringstream iss(line);
            std::string label;
            iss >> label;
            int slot = -1;
            if (label == "cpu") {
                slot = 0;
            } else if (label == "cpu0") {
                slot = 1;
            } else if (label == "cpu1") {
                slot = 2;
            } else if (label == "cpu2") {
                slot = 3;
            } else if (label == "cpu3") {
                slot = 4;
            } else {
                continue;
            }

            std::uint64_t u = 0, n = 0, s = 0, id = 0, io = 0, irq = 0, sirq = 0, st = 0;
            iss >> u >> n >> s >> id >> io >> irq >> sirq >> st;
            const std::uint64_t idle = id + io;
            const std::uint64_t total = u + n + s + idle + irq + sirq + st;

            const std::size_t idx = static_cast<std::size_t>(slot);
            if (has_prev_cpu_[idx] && total > prev_total_jiffies_[idx]) {
                const std::uint64_t dt_total = total - prev_total_jiffies_[idx];
                const std::uint64_t dt_idle = idle - prev_idle_jiffies_[idx];
                float pct = 100.0f * static_cast<float>(dt_total - dt_idle) / static_cast<float>(dt_total);
                pct = std::clamp(pct, 0.0f, 100.0f);
                if (slot == 0) {
                    total_cpu_pct_.store(pct, std::memory_order_relaxed);
                } else {
                    core_cpu_pct_[static_cast<std::size_t>(slot - 1)].store(pct, std::memory_order_relaxed);
                }
            }
            prev_total_jiffies_[idx] = total;
            prev_idle_jiffies_[idx] = idle;
            has_prev_cpu_[idx] = true;
        }
    }

    if (!cfg_.proc_statm_path.empty()) {
        std::ifstream statm(cfg_.proc_statm_path);
        unsigned long total_pages = 0, rss_pages = 0;
        if (statm >> total_pages >> rss_pages) {
#ifdef _SC_PAGESIZE
            long page_sz = ::sysconf(_SC_PAGESIZE);
            if (page_sz <= 0) {
                page_sz = 4096;
            }
#else
            long page_sz = 4096;
#endif
            const float mb = static_cast<float>(
                static_cast<double>(rss_pages) * static_cast<double>(page_sz) / (1024.0 * 1024.0));
            rss_mb_.store(mb, std::memory_order_relaxed);
        }
    }

    long raw = 0;
    if (readSysfsLong(path_ps_temp_, raw) && raw > 0 && raw < 150000L) {
        ps_temp_c_.store(static_cast<float>(raw) * 0.001f, std::memory_order_relaxed);
        has_ps_temp_.store(true, std::memory_order_relaxed);
    }
    if (readSysfsLong(path_pl_temp_, raw) && raw > 0 && raw < 150000L) {
        pl_temp_c_.store(static_cast<float>(raw) * 0.001f, std::memory_order_relaxed);
        has_pl_temp_.store(true, std::memory_order_relaxed);
    }
    if (readSysfsLong(path_power_, raw) && raw > 0 && raw < 50000000L) {
        som_power_w_.store(static_cast<float>(raw) * 1e-6f, std::memory_order_relaxed);
        has_power_.store(true, std::memory_order_relaxed);
    }
}

SystemMetrics TelemetryCollector::latestSystemMetrics() const noexcept {
    SystemMetrics m{};
    for (std::size_t i = 0; i < 4; ++i) {
        m.core_cpu_pct[i] = core_cpu_pct_[i].load(std::memory_order_relaxed);
    }
    m.total_cpu_pct = total_cpu_pct_.load(std::memory_order_relaxed);
    m.rss_mb = rss_mb_.load(std::memory_order_relaxed);
    m.ps_temp_c = ps_temp_c_.load(std::memory_order_relaxed);
    m.pl_temp_c = pl_temp_c_.load(std::memory_order_relaxed);
    m.som_power_w = som_power_w_.load(std::memory_order_relaxed);
    m.has_ps_temp = has_ps_temp_.load(std::memory_order_relaxed);
    m.has_pl_temp = has_pl_temp_.load(std::memory_order_relaxed);
    m.has_power = has_power_.load(std::memory_order_relaxed);
    return m;
}

DualCoreFpgaMetrics TelemetryCollector::latestDualCoreFpga() const noexcept {
    DualCoreFpgaMetrics f{};
    f.available = fpga_available_.load(std::memory_order_relaxed);
    f.dual_core_available = dual_core_available_.load(std::memory_order_relaxed);
    f.core0_active = core0_active_.load(std::memory_order_relaxed);
    f.core0_ms = core0_ms_.load(std::memory_order_relaxed);
    f.core0_gops = core0_gops_.load(std::memory_order_relaxed);
    f.core0_cycles = core0_cycles_.load(std::memory_order_relaxed);
    f.core1_active = core1_active_.load(std::memory_order_relaxed);
    f.core1_ms = core1_ms_.load(std::memory_order_relaxed);
    f.core1_gops = core1_gops_.load(std::memory_order_relaxed);
    f.core1_cycles = core1_cycles_.load(std::memory_order_relaxed);
    f.clock_mhz = fpga_clock_mhz_.load(std::memory_order_relaxed);
    f.lut_pct = fpga_lut_pct_.load(std::memory_order_relaxed);
    f.dsp_pct = fpga_dsp_pct_.load(std::memory_order_relaxed);
    f.bram_pct = fpga_bram_pct_.load(std::memory_order_relaxed);
    f.uram_pct = fpga_uram_pct_.load(std::memory_order_relaxed);
    return f;
}

TelemetrySnapshot TelemetryCollector::snapshot(double histogram_max_ms, std::size_t num_bins) const {
    TelemetrySnapshot snap{};
    snap.active_backend_id = activeBackend();
    snap.active_backend = backendIdToString(snap.active_backend_id);
    snap.active_resolution = activeResolution();

    snap.histogram_max_ms = histogram_max_ms;
    snap.latency_histogram.assign(std::max<std::size_t>(1U, num_bins), 0U);
    snap.sys = latestSystemMetrics();
    snap.fpga = latestDualCoreFpga();

    for (std::size_t i = 0; i < kBackendCount; ++i) {
        const auto id = static_cast<BackendId>(i);
        const auto& src = bench_table_[i];
        auto& dst = snap.cmp[i];
        dst.backend_id = id;
        dst.id = backendIdToString(id);
        dst.label = backendDisplayLabel(id);
        dst.available = src.available.load(std::memory_order_relaxed);
        dst.active = (id == snap.active_backend_id);
        dst.wall_ms = src.wall_ms.load(std::memory_order_relaxed);
        dst.pl_ms = src.pl_ms.load(std::memory_order_relaxed);
        dst.gops = src.gops.load(std::memory_order_relaxed);
        dst.fps = src.fps.load(std::memory_order_relaxed);
        dst.cycles = src.cycles.load(std::memory_order_relaxed);
        dst.total_mops = src.total_mops.load(std::memory_order_relaxed);
    }
    snap.active_gops = snap.cmp[static_cast<std::size_t>(snap.active_backend_id)].gops;

    const std::uint64_t total_frames = frame_count_.load(std::memory_order_acquire);
    snap.total_frames = total_frames;

    if (total_frames >= 2U) {
        const std::size_t count = std::min<std::size_t>(kFpsWindow, static_cast<std::size_t>(total_frames));
        std::uint64_t oldest_ts = UINT64_MAX;
        std::uint64_t newest_ts = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::uint64_t ts = frame_timestamps_ns_[i].load(std::memory_order_acquire);
            if (ts > 0U) {
                oldest_ts = std::min(oldest_ts, ts);
                newest_ts = std::max(newest_ts, ts);
            }
        }
        if (newest_ts > oldest_ts && count > 1U) {
            const double span_sec = static_cast<double>(newest_ts - oldest_ts) * 1e-9;
            snap.pipeline_fps = static_cast<double>(count - 1U) / span_sec;
        }
    }

    if (snap.sys.has_power && snap.sys.som_power_w > 0.01f && snap.pipeline_fps > 0.01) {
        snap.sys.fps_per_watt = snap.pipeline_fps / static_cast<double>(snap.sys.som_power_w);
        snap.sys.mj_per_frame = (static_cast<double>(snap.sys.som_power_w) * 1000.0) / snap.pipeline_fps;
    }

    const std::uint64_t e2e_total = e2e_ring_.write_idx.load(std::memory_order_relaxed);
    snap.total_latency_samples = e2e_total;
    const std::size_t e2e_count = std::min<std::size_t>(effective_window_, static_cast<std::size_t>(e2e_total));
    if (e2e_count > 0U) {
        std::vector<double> vals;
        vals.reserve(e2e_count);
        double sum = 0.0;
        double max_val = 0.0;
        for (std::size_t i = 0; i < e2e_count; ++i) {
            const double ms = static_cast<double>(e2e_ring_.samples_ns[i].load(std::memory_order_relaxed)) * 1e-6;
            vals.push_back(ms);
            sum += ms;
            max_val = std::max(max_val, ms);
        }
        double effective_hist_max = histogram_max_ms;
        if (max_val > effective_hist_max) {
            effective_hist_max = std::ceil((max_val * 1.15) / 10.0) * 10.0;
        }
        snap.histogram_max_ms = effective_hist_max;
        const std::size_t nbins = snap.latency_histogram.size();
        for (double ms : vals) {
            const std::size_t bin = std::min<std::size_t>(
                nbins - 1U,
                static_cast<std::size_t>(std::max(0.0, (ms / effective_hist_max) * static_cast<double>(nbins))));
            snap.latency_histogram[bin]++;
        }
        std::sort(vals.begin(), vals.end());
        auto pctAt = [&](double q) -> double {
            const std::size_t idx = std::min<std::size_t>(
                vals.size() - 1U, static_cast<std::size_t>(q * static_cast<double>(vals.size() - 1U)));
            return vals[idx];
        };
        snap.e2e_mean_ms = sum / static_cast<double>(e2e_count);
        snap.e2e_p50_ms = pctAt(0.50);
        snap.e2e_p95_ms = pctAt(0.95);
        snap.e2e_p99_ms = pctAt(0.99);
        snap.e2e_max_ms = vals.back();
    }

    snap.dpu_avg_ms = dpu_ring_.averageMs(effective_window_);
    snap.max_jitter_ms = jitter_ring_.maxMs(effective_window_);
    snap.stages.ingest_ms = ingest_ring_.averageMs(effective_window_);
    snap.stages.preproc_neon_ms = preproc_ring_.averageMs(effective_window_);
    snap.stages.infer_pl_ms = infer_pl_ring_.averageMs(effective_window_);
    snap.stages.decode_nms_ms = decode_nms_ring_.averageMs(effective_window_);
    snap.stages.mot_ms = mot_ring_.averageMs(effective_window_);

    const std::uint64_t spark_total = spark_write_idx_.load(std::memory_order_relaxed);
    const std::size_t spark_count = std::min<std::size_t>(kSparklineCapacity, static_cast<std::size_t>(spark_total));
    if (spark_count > 0U) {
        snap.fps_history.resize(spark_count);
        snap.gops_history.resize(spark_count);
        const std::uint64_t start_idx = (spark_total > kSparklineCapacity) ? (spark_total - kSparklineCapacity) : 0ULL;
        for (std::size_t i = 0; i < spark_count; ++i) {
            const std::size_t slot = static_cast<std::size_t>((start_idx + i) % kSparklineCapacity);
            snap.fps_history[i] = spark_fps_[slot].load(std::memory_order_relaxed);
            snap.gops_history[i] = spark_gops_[slot].load(std::memory_order_relaxed);
        }
    }

    return snap;
}

} // namespace kv260::core
