// Modified: 2026-10-03 Asia/Shanghai - sample this process's GPU memory and device utilization.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>
#include <vector>

struct GpuDeviceInfo {
    int cudaIndex = -1;
    int physicalIndex = -1;
    std::string uuid;
};

struct GpuUsageStats {
    GpuDeviceInfo device;
    bool selected = true;
    double peakProcessMiB = 0.0;
    std::size_t memorySamples = 0;
    double utilizationSum = 0.0;
    double peakUtilization = 0.0;
    std::size_t utilizationSamples = 0;
};

struct GpuResourceReport {
    std::vector<GpuUsageStats> devices;
    double peakCombinedProcessMiB = 0.0;
    std::size_t memorySamples = 0;
    std::size_t failedQueries = 0;
    double processPeakRssMiB = -1.0;
    double processCpuSeconds = -1.0;
    int intervalMs = 1000;
};

class GpuResourceMonitor {
public:
    explicit GpuResourceMonitor(const std::vector<GpuDeviceInfo>& devices);
    ~GpuResourceMonitor();
    GpuResourceMonitor(const GpuResourceMonitor&) = delete;
    GpuResourceMonitor& operator=(const GpuResourceMonitor&) = delete;
    GpuResourceReport Stop();

private:
    void Sample();
    void StopWorker();
    int pid_;
    GpuResourceReport report_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stopping_ = false;
    bool finalized_ = false;
    std::thread worker_;
};

void PrintGpuResourceReport(std::ostream& out, const GpuResourceReport& report);
bool WriteGpuResourceReport(const std::string& path, const std::string& dataset,
                            const GpuResourceReport& report, double totalSeconds,
                            double trainingSeconds, double evaluationSeconds);
