// Modified: 2026-10-03 Asia/Shanghai - PID-filtered GPU telemetry with explicitly sampled peaks.
#include "gpu_metrics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <sys/resource.h>
#include <unistd.h>

namespace {
std::vector<std::string> Fields(const std::string& line) {
    std::vector<std::string> fields;
    std::istringstream input(line);
    std::string value;
    while (std::getline(input, value, ',')) {
        const auto first = value.find_first_not_of(" \t\r\n");
        const auto last = value.find_last_not_of(" \t\r\n");
        fields.push_back(first == std::string::npos ? "" : value.substr(first, last - first + 1));
    }
    return fields;
}

bool Query(const char* command, std::vector<std::string>& lines) {
    FILE* pipe = popen(command, "r");
    if (!pipe) return false;
    char buffer[1024];
    while (fgets(buffer, sizeof(buffer), pipe)) lines.emplace_back(buffer);
    return pclose(pipe) == 0;
}

bool Number(const std::string& text, double& value) {
    try {
        std::size_t end = 0;
        value = std::stod(text, &end);
        return end == text.size() && std::isfinite(value) && value >= 0.0;
    } catch (...) { return false; }
}
}

GpuResourceMonitor::GpuResourceMonitor(const std::vector<GpuDeviceInfo>& devices)
    : pid_(static_cast<int>(getpid())) {
    for (const auto& device : devices) {
        GpuUsageStats stats;
        stats.device = device;
        report_.devices.push_back(stats);
    }
    worker_ = std::thread([this]() {
        for (;;) {
            Sample();
            std::unique_lock<std::mutex> lock(mutex_);
            if (wake_.wait_for(lock, std::chrono::milliseconds(report_.intervalMs),
                               [this]() { return stopping_; })) break;
        }
    });
}

GpuResourceMonitor::~GpuResourceMonitor() { StopWorker(); }

void GpuResourceMonitor::StopWorker() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void GpuResourceMonitor::Sample() {
    try {
        std::vector<std::string> gpuLines, processLines;
        const bool gpuOk = Query(
            "nvidia-smi --query-gpu=index,uuid,utilization.gpu --format=csv,noheader,nounits 2>/dev/null",
            gpuLines);
        const bool processOk = Query(
            "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null",
            processLines);
        if (!gpuOk) ++report_.failedQueries;
        if (!processOk) ++report_.failedQueries;

        struct DeviceSample { int index = -1; double utilization = -1.0; };
        std::map<std::string, DeviceSample> gpuSamples;
        if (gpuOk) for (const auto& line : gpuLines) {
            auto f = Fields(line);
            if (f.size() != 3) continue;
            double index = 0.0, util = -1.0;
            if (!Number(f[0], index)) continue;
            Number(f[2], util);
            gpuSamples[f[1]] = {static_cast<int>(index), util};
        }

        std::map<std::string, double> memory;
        bool memoryAvailable = processOk;
        if (processOk) for (const auto& line : processLines) {
            auto f = Fields(line);
            if (f.size() != 3) continue;
            double pid = 0.0, mib = 0.0;
            if (!Number(f[0], pid) || static_cast<int>(pid) != pid_) continue;
            if (!Number(f[2], mib)) { memoryAvailable = false; continue; }
            memory[f[1]] = std::max(memory[f[1]], mib);
        }

        // Report any unexpected allocation by this PID on an unselected GPU.
        for (const auto& [uuid, mib] : memory) {
            auto found = std::find_if(report_.devices.begin(), report_.devices.end(),
                [&uuid](const auto& stats) { return stats.device.uuid == uuid; });
            if (found == report_.devices.end()) {
                GpuUsageStats stats;
                stats.device.uuid = uuid;
                if (gpuSamples.count(uuid)) stats.device.physicalIndex = gpuSamples.at(uuid).index;
                stats.selected = false;
                report_.devices.push_back(stats);
            }
        }

        double combined = 0.0;
        for (const auto& [uuid, mib] : memory) combined += mib;
        if (memoryAvailable) {
            ++report_.memorySamples;
            report_.peakCombinedProcessMiB = std::max(report_.peakCombinedProcessMiB, combined);
        }
        for (auto& stats : report_.devices) {
            if (memoryAvailable) {
                ++stats.memorySamples;
                stats.peakProcessMiB = std::max(stats.peakProcessMiB, memory[stats.device.uuid]);
            }
            auto it = gpuSamples.find(stats.device.uuid);
            if (it != gpuSamples.end() && it->second.utilization >= 0.0) {
                ++stats.utilizationSamples;
                stats.utilizationSum += it->second.utilization;
                stats.peakUtilization = std::max(stats.peakUtilization, it->second.utilization);
            }
        }
    } catch (...) {
        // Telemetry failure must not terminate a valid encrypted computation.
        ++report_.failedQueries;
    }
}

GpuResourceReport GpuResourceMonitor::Stop() {
    StopWorker();
    if (!finalized_) {
        Sample();
        struct rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            report_.processPeakRssMiB = usage.ru_maxrss / 1024.0;
            report_.processCpuSeconds = usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6 +
                                        usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6;
        }
        finalized_ = true;
    }
    return report_;
}

void PrintGpuResourceReport(std::ostream& out, const GpuResourceReport& report) {
    const auto flags = out.flags();
    const auto precision = out.precision();
    out << std::fixed << std::setprecision(2);
    out << "--- Resource Usage (this process) ---\n"
        << "  GPU sampling: " << report.intervalMs << " ms polling delay; sampled peaks may miss short spikes\n"
        << "  Sampling scope: CKKS setup through final FHE evaluation\n";
    for (const auto& stats : report.devices) {
        out << "  Physical GPU " << stats.device.physicalIndex
            << " (CUDA " << stats.device.cudaIndex << ", "
            << (stats.selected ? "selected" : "UNEXPECTED allocation") << ")\n"
            << "    UUID: " << stats.device.uuid << '\n'
            << "    Process VRAM sampled peak: ";
        if (stats.memorySamples) out << stats.peakProcessMiB << " MiB";
        else out << "unavailable";
        out << "\n    Device GPU utilization mean / peak: ";
        if (stats.utilizationSamples)
            out << stats.utilizationSum / stats.utilizationSamples << "% / " << stats.peakUtilization << "%";
        else out << "unavailable";
        out << " (device-wide; includes other processes)\n";
    }
    out << "  Combined process VRAM sampled peak: ";
    if (report.memorySamples) out << report.peakCombinedProcessMiB << " MiB";
    else out << "unavailable";
    out << "\n  Valid memory samples: " << report.memorySamples
        << " | Failed telemetry queries: " << report.failedQueries << '\n';
    if (report.processPeakRssMiB >= 0.0)
        out << "  Process host RAM peak (RSS): " << report.processPeakRssMiB << " MiB\n";
    if (report.processCpuSeconds >= 0.0)
        out << "  Process CPU time (all threads): " << report.processCpuSeconds << " seconds\n";
    out.flags(flags);
    out.precision(precision);
}

bool WriteGpuResourceReport(const std::string& path, const std::string& dataset,
                            const GpuResourceReport& report, double totalSeconds,
                            double trainingSeconds, double evaluationSeconds) {
    std::ofstream out(path);
    if (!out) return false;
    out << "dataset,physical_gpu,cuda_gpu,uuid,selected,process_vram_sampled_peak_mib,"
           "device_util_mean_pct,device_util_peak_pct,memory_samples,util_samples,"
           "combined_vram_sampled_peak_mib,host_rss_peak_mib,cpu_seconds,total_seconds,"
           "training_seconds,fhe_evaluation_seconds,poll_delay_ms,failed_queries\n";
    out << std::setprecision(12);
    for (const auto& s : report.devices) {
        out << dataset << ',' << s.device.physicalIndex << ',' << s.device.cudaIndex << ','
            << s.device.uuid << ',' << s.selected << ',';
        if (s.memorySamples) out << s.peakProcessMiB;
        out << ',';
        if (s.utilizationSamples) out << s.utilizationSum / s.utilizationSamples;
        out << ',';
        if (s.utilizationSamples) out << s.peakUtilization;
        out << ',' << s.memorySamples << ',' << s.utilizationSamples << ',';
        if (report.memorySamples) out << report.peakCombinedProcessMiB;
        out << ',' << report.processPeakRssMiB << ',' << report.processCpuSeconds << ','
            << totalSeconds << ',' << trainingSeconds << ',' << evaluationSeconds << ','
            << report.intervalMs << ',' << report.failedQueries << '\n';
    }
    out.flush();
    return out.good();
}
