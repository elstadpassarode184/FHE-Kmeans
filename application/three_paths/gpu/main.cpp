// Modified: 2026-10-14 Asia/Shanghai - global sample-block accumulation before normalization.
#include "kmeans.h"
#include "gpu_metrics.h"
#include "joint_normalization_fides.h"
#include "sample_blocks.h"
#include <fideslib.hpp>
#include <openfhe.h>
#include <cuda.h>
#include "math/chebyshev.h"
#include "scheme/ckksrns/ckksrns-utils.h"
#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <algorithm>
#include <functional>
#include <exception>
#include <chrono>
#include <stdexcept>
#include <string>
#include <sstream>
#include <cstdint>
#include <limits>
#include <utility>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <streambuf>
#include <ctime>
#include <cctype>
#include <unistd.h>
#include <sched.h>
#include <sys/resource.h>
#include <omp.h>

using namespace std;
using namespace fideslib;

/*
 * main.cpp
 * ------------------------------------------------------------
 * 本文件是 CKKS 加密 Soft K-Means 实验系统的主流程文件。
 * 主要功能包括：
 * 1. 选择数据集并读取、标准化数据；
 * 2. 配置 OpenFHE/CKKS 参数并生成密钥；
 * 3. 按特征维度进行 SIMD 打包加密；
 * 4. 在密文域中计算距离平方、Gaussian 软权重和加权质心；
 * 5. 对质心向量执行打包自举，统计时间和自举次数；
 * 6. 解密评价结果，输出 SSE、ACC 和运行时间。
 */

namespace fs = std::filesystem;

struct CliOptions {
    string dataset;
    string init = "uniform";
    uint64_t seed = 0;
    string runId;
    string normalization = "legacy";
    string centroidLayout = "packed";
    size_t groupSize = 0;
    string layoutProfile;
    uint32_t calibrateLayout = 0;
    size_t batchSlots = 0;
    string dataPath;
    size_t customFeatures = 0, customClusters = 0;
};

CliOptions ParseCli(int argc, char** argv) {
    CliOptions options;
    for (int i = 1; i < argc; i++) {
        const string option = argv[i];
        if (i + 1 >= argc) throw invalid_argument("Missing value for " + option);
        const string value = argv[++i];
        if (option == "--dataset") options.dataset = value;
        else if (option == "--init") options.init = value;
        else if (option == "--run-id") options.runId = value;
        else if (option == "--normalization") options.normalization = value;
        else if (option == "--centroid-layout") options.centroidLayout = value;
        else if (option == "--data-path") options.dataPath = value;
        else if (option == "--batch-slots" || option == "--feature-dim" || option == "--clusters") {
            size_t used=0;
            if(value.empty() || value[0]=='-') throw invalid_argument("Invalid " + option);
            size_t count=stoull(value,&used);
            if(used!=value.size() || !count) throw invalid_argument("Invalid " + option);
            if(option=="--batch-slots") options.batchSlots=count;
            else if(option=="--feature-dim") options.customFeatures=count;
            else options.customClusters=count;
        }
        else if (option == "--layout-profile") options.layoutProfile = value;
        else if (option == "--calibrate-layout") {
            if (value != "2" && value != "3") throw invalid_argument("Use calibrate_layouts.py; --calibrate-layout 2 selects one public circuit, 3 probes primitives.");
            options.calibrateLayout = static_cast<uint32_t>(stoul(value));
        }
        else if (option == "--group-size") {
            size_t used=0;
            if(value.empty() || value[0]=='-') throw invalid_argument("Invalid --group-size.");
            options.groupSize=stoull(value,&used);
            if(used!=value.size() || !options.groupSize) throw invalid_argument("Invalid --group-size.");
        }
        else if (option == "--seed") {
            if (value.empty() || value[0] == '-') throw invalid_argument("Invalid --seed.");
            size_t used = 0;
            options.seed = stoull(value, &used);
            if (used != value.size()) throw invalid_argument("Invalid --seed.");
        } else throw invalid_argument("Unknown option: " + option);
    }
    if (argc > 1 && options.dataset.empty())
        throw invalid_argument("--dataset is required for non-interactive runs.");
    if (options.init != "uniform" && options.init != "first_k" &&
        options.init != "random" && options.init != "kmeans++")
        throw invalid_argument("--init must be uniform, first_k, random, or kmeans++.");
    ckks_cluster::ValidateNormalizationMode(options.normalization);
    if (options.centroidLayout != "packed" && options.centroidLayout != "per_cluster")
        throw invalid_argument("--centroid-layout must be packed or per_cluster.");
    if (options.centroidLayout == "per_cluster" &&
        (options.normalization != "legacy" || options.batchSlots || options.calibrateLayout ||
         !options.layoutProfile.empty()))
        throw invalid_argument("Per-cluster state requires single-block legacy normalization.");
    if(options.calibrateLayout==2&&(options.layoutProfile.empty()||options.normalization=="auto"))
        throw invalid_argument("Selected public calibration needs primitive --layout-profile and explicit normalization.");
    if(options.normalization=="auto" && options.layoutProfile.empty())
        throw invalid_argument("auto requires a compatible --layout-profile; no uncalibrated selection.");
    if(options.normalization=="grouped" && !options.groupSize)
        throw invalid_argument("grouped requires --group-size.");
    if(options.normalization!="grouped" && options.groupSize)
        throw invalid_argument("--group-size applies only to grouped.");
    if(options.batchSlots && (options.batchSlots!=256 && options.batchSlots!=1024))
        throw invalid_argument("--batch-slots must be 256 or 1024 for this GPU backend.");
    if(options.batchSlots && (options.normalization!="joint" || options.calibrateLayout || !options.layoutProfile.empty()))
        throw invalid_argument("Sample blocks require explicit --normalization joint; single-block cost profiles do not apply.");
    if(options.dataset=="custom") {
        if(options.dataPath.empty() || !options.customFeatures || !options.customClusters ||
           options.customFeatures>1024 || options.customClusters>20)
            throw invalid_argument("custom requires --data-path, --feature-dim (1..1024) and --clusters (1..20; accuracy DP limit).");
    } else if(!options.dataPath.empty() || options.customFeatures || options.customClusters)
        throw invalid_argument("Custom data options require --dataset custom.");
    return options;
}

string SafeRunId(const string& requested, const string& dataset) {
    string id = requested;
    if (id.empty()) {
        time_t now = time(nullptr);
        tm utc{};
        gmtime_r(&now, &utc);
        ostringstream out;
        out << dataset << '_' << put_time(&utc, "%Y%m%dT%H%M%SZ") << '_' << getpid();
        id = out.str();
    }
    if (id.empty() || id.size() > 100 ||
        !all_of(id.begin(), id.end(), [](unsigned char c) {
            return isalnum(c) || c == '_' || c == '-';
        })) throw invalid_argument("--run-id must contain only letters, digits, _ or -.");
    return id;
}

class TeeBuf : public streambuf {
    streambuf* console_;
    streambuf* file_;
public:
    TeeBuf(streambuf* console, streambuf* file) : console_(console), file_(file) {}
protected:
    int overflow(int ch) override {
        if (ch == traits_type::eof()) return traits_type::not_eof(ch);
        if (console_->sputc(static_cast<char>(ch)) == traits_type::eof() ||
            file_->sputc(static_cast<char>(ch)) == traits_type::eof()) return traits_type::eof();
        return ch;
    }
    streamsize xsputn(const char* data, streamsize size) override {
        const auto a = console_->sputn(data, size);
        const auto b = file_->sputn(data, size);
        return min(a, b);
    }
    int sync() override {
        return console_->pubsync() == 0 && file_->pubsync() == 0 ? 0 : -1;
    }
};

class ScopedRunLog {
    ofstream file_;
    streambuf* oldOut_;
    streambuf* oldErr_;
    TeeBuf out_;
    TeeBuf err_;
public:
    explicit ScopedRunLog(const fs::path& path)
        : file_(path), oldOut_(cout.rdbuf()), oldErr_(cerr.rdbuf()),
          out_(oldOut_, file_.rdbuf()), err_(oldErr_, file_.rdbuf()) {
        if (!file_) throw runtime_error("Cannot create run log: " + path.string());
        cout.rdbuf(&out_);
        cerr.rdbuf(&err_);
    }
    ~ScopedRunLog() {
        cout.flush(); cerr.flush();
        cout.rdbuf(oldOut_); cerr.rdbuf(oldErr_);
        file_.flush();
    }
    bool good() const { return file_.good(); }
};

string Sha256File(const fs::path& path) {
    const string name = path.string();
    if (name.empty() || !all_of(name.begin(), name.end(), [](unsigned char c) {
        return isalnum(c) || c == '_' || c == '-' || c == '.' || c == '/';
    })) throw invalid_argument("Unsupported hash path: " + name);
    const string command = "sha256sum '" + name + "' 2>/dev/null";
    FILE* pipe = popen(command.c_str(), "r");
    if (!pipe) throw runtime_error("Cannot execute sha256sum.");
    char output[256] = {};
    const bool read = fgets(output, sizeof(output), pipe) != nullptr;
    const int status = pclose(pipe);
    if (!read || status != 0) throw runtime_error("Cannot hash: " + name);
    const string hash(output, 64);
    if (!all_of(hash.begin(), hash.end(), [](unsigned char c) { return isxdigit(c); }))
        throw runtime_error("Invalid SHA-256 output.");
    return hash;
}

// -------------------- Dataset Selection --------------------
// 数据集选择模块：根据用户输入设置数据路径、特征维度、簇数和初始化方式。
/*
 * 选择实验数据集并返回 DatasetConfig。
 * cfg 中记录数据路径、是否有表头、标签位置、特征维度 M、簇数 K、是否标准化等信息。
 */
DatasetConfig choose_dataset_config(const string& selectedDataset = "") {
    DatasetConfig cfg;

    cout << "========== Dataset Selection ==========" << endl;
    if (selectedDataset.empty()) {
        cout << "1. Iris" << endl;
        cout << "2. Wine" << endl;
        cout << "3. Breast Cancer Diagnostic" << endl;
        cout << "5. TwoDiamonds (FCPS)" << endl;
        cout << "Please choose dataset id: ";
    } else {
        cout << "Dataset: " << selectedDataset << endl;
    }

    int choice = 1;
    if (selectedDataset.empty()) {
        if (!(cin >> choice)) throw invalid_argument("Dataset selection failed.");
    } else if (selectedDataset == "iris") choice = 1;
    else if (selectedDataset == "wine") choice = 2;
    else if (selectedDataset == "breast_cancer") choice = 3;
    else if (selectedDataset == "twodiamonds") choice = 5;
    else throw invalid_argument("Unknown dataset: " + selectedDataset);

    if (choice == 1) {
        cfg.name = "iris";
        cfg.dataPath = string(PROJECT_DATA_DIR) + "/iris_label.csv";
        cfg.hasHeader = false;
        cfg.labelInLastColumn = true;
        cfg.delimiter = ',';
        cfg.featureDim = 4;
        cfg.numClusters = 3;
        cfg.doStandardize = true;
        cfg.initMode = "uniform";
    }
    else if (choice == 2) {
        cfg.name = "wine";
        cfg.dataPath = string(PROJECT_DATA_DIR) + "/wine_label.csv";
        cfg.hasHeader = false;
        cfg.labelInLastColumn = true;
        cfg.delimiter = ',';
        cfg.featureDim = 13;
        cfg.numClusters = 3;
        cfg.doStandardize = true;
        // 聚类训练不得读取真实标签；标签只在最终评价阶段使用。
        cfg.initMode = "uniform";
    }
    else if (choice == 3) {
        cfg.name = "breast_cancer";
        cfg.dataPath = string(PROJECT_DATA_DIR) + "/breast_cancer_label.csv";
        cfg.hasHeader = false;
        cfg.labelInLastColumn = true;
        cfg.delimiter = ',';
        cfg.featureDim = 30;
        cfg.numClusters = 2;
        cfg.doStandardize = true;
        cfg.initMode = "uniform";
    }
    else if (choice == 5) {
        cfg.name = "twodiamonds";
        cfg.dataPath = string(PROJECT_DATA_DIR) + "/twodiamonds_label.csv";
        cfg.hasHeader = false;
        cfg.labelInLastColumn = true;
        cfg.delimiter = ',';
        cfg.featureDim = 2;
        cfg.numClusters = 2;
        // The adapter already divides by the author FCPS bounding-box diagonal.
        // Keep this input identical to the COPPk-means reproduction; no z-score.
        cfg.doStandardize = false;
        cfg.initMode = "uniform";
    }
    else {
        cerr << "Invalid choice. Use Iris as default." << endl;

        cfg.name = "iris";
        cfg.dataPath = string(PROJECT_DATA_DIR) + "/iris_label.csv";
        cfg.hasHeader = false;
        cfg.labelInLastColumn = true;
        cfg.delimiter = ',';
        cfg.featureDim = 4;
        cfg.numClusters = 3;
        cfg.doStandardize = true;
        cfg.initMode = "uniform";
    }

    return cfg;
}

// -------------------- Utility --------------------
// 工具函数：用于槽数扩展、旋转密钥索引生成、掩码生成和近似区间估计。
/*
 * 返回不小于 n 的最小 2 的幂。
 * 旋转求和通常按 1,2,4,... 的步长执行，因此需要把有效样本数扩展到 2 的幂。
 */
uint32_t NextPowerOfTwo(uint32_t n) {
    uint32_t p = 1;

    while (p < n) {
        p <<= 1;
    }

    return p;
}

/*
 * 向旋转索引数组中加入不重复且非 0 的旋转步长。
 * OpenFHE 需要提前为所有会用到的 EvalAtIndex 旋转步长生成旋转密钥。
 */
void AddUniqueIndex(vector<int32_t>& indices, int32_t value) {
    if (value == 0) {
        return;
    }

    for (size_t i = 0; i < indices.size(); i++) {
        if (indices[i] == value) {
            return;
        }
    }

    indices.push_back(value);
}

/*
 * 生成本程序所需的旋转密钥索引。
 * 正向旋转 1,2,4,... 用于 ManualRotateSum() 槽内求和；
 * 负向旋转 -1,-2,... 用于把不同特征的质心坐标移动到质心向量的指定槽位。
 */
vector<int32_t> GetRotationIndicesForEncryptedCentroids(
    uint32_t sumSlots,
    int centroidCoordinateCount
) {
    vector<int32_t> indices;

    const uint32_t largestShift =
        max(sumSlots, static_cast<uint32_t>(centroidCoordinateCount));
    for (uint32_t step = 1; step < largestShift; step <<= 1) {
        // 任意坐标位移由这些二的幂位移复合，避免保存每个 j 的独立密钥。
        AddUniqueIndex(indices, static_cast<int32_t>(step));
        AddUniqueIndex(indices, -static_cast<int32_t>(step));
    }

    return indices;
}

void EvalRotateByPowersOfTwoInPlace(
    CryptoContext<DCRTPoly> cc,
    Ciphertext<DCRTPoly>& ciphertext,
    int32_t shift
) {
    const int32_t direction = shift < 0 ? -1 : 1;
    uint32_t remaining = static_cast<uint32_t>(std::abs(shift));
    for (uint32_t bit = 1; remaining != 0; bit <<= 1, remaining >>= 1) {
        if ((remaining & 1u) != 0) {
            cc->EvalRotateInPlace(ciphertext, direction * static_cast<int32_t>(bit));
        }
    }
}

void EvictReusableFeatureFromGPU(
    CryptoContext<DCRTPoly> cc,
    const Ciphertext<DCRTPoly>& feature
) {
    if (feature && feature->loaded && feature->gpu != 0) {
        cc->Synchronize();
        cc->EvictDeviceCiphertext(feature->gpu);
        feature->gpu = 0;
        feature->loaded = false;
    }
}

/*
 * 生成有效槽掩码。
 * 前 N 个槽为 1，后续填充槽为 0，用于避免空槽参与权重和、加权特征和等统计。
 */
Plaintext MakeValidSlotMask(CryptoContext<DCRTPoly> cc,
                            size_t validCount,
                            uint32_t numSlots) {
    if (validCount > numSlots) {
        throw runtime_error("MakeValidSlotMask(): validCount > numSlots.");
    }

    vector<double> mask(numSlots, 0.0);

    for (size_t i = 0; i < validCount; i++) {
        mask[i] = 1.0;
    }

    Plaintext pt =
        cc->MakeCKKSPackedPlaintext(mask, 1, 0, nullptr, numSlots);

    pt->SetLength(numSlots);

    return pt;
}

/*
 * 生成只保留第 0 个槽的掩码。
 * 旋转求和后，槽 0 存放求和结果；该掩码用于提取单个质心坐标并进行质心向量打包。
 */
Plaintext MakeSlot0Mask(CryptoContext<DCRTPoly> cc,
                        uint32_t numSlots) {
    vector<double> mask(numSlots, 0.0);
    mask[0] = 1.0;

    Plaintext pt =
        cc->MakeCKKSPackedPlaintext(mask, 1, 0, nullptr, numSlots);

    pt->SetLength(numSlots);

    return pt;
}

/* 生成只保留指定槽的公开掩码，用于从加密质心向量提取单个坐标。 */
Plaintext MakeSingleSlotMask(CryptoContext<DCRTPoly> cc,
                             uint32_t slotIndex,
                             uint32_t numSlots) {
    if (slotIndex >= numSlots) {
        throw out_of_range("MakeSingleSlotMask(): slotIndex >= numSlots.");
    }

    vector<double> mask(numSlots, 0.0);
    mask[slotIndex] = 1.0;

    Plaintext pt =
        cc->MakeCKKSPackedPlaintext(mask, 1, 0, nullptr, numSlots);

    pt->SetLength(numSlots);
    return pt;
}

/*
 * 将标准化后的输入裁剪到公开区间 [-bound, bound]。
 * 公开裁剪使距离、指数函数和倒数函数的近似区间只依赖公开参数，
 * 不再通过扫描明文数据或明文质心来选择多项式区间。
 */
void ClipFeaturesToPublicBound(vector<vector<double>>& data,
                               int featureDim,
                               double bound) {
    if (!(bound > 0.0)) {
        throw invalid_argument("ClipFeaturesToPublicBound(): bound must be positive.");
    }

    for (auto& row : data) {
        if (row.size() < static_cast<size_t>(featureDim)) {
            throw runtime_error("ClipFeaturesToPublicBound(): row is too short.");
        }

        for (int j = 0; j < featureDim; j++) {
            row[j] = max(-bound, min(bound, row[j]));
        }
    }
}

struct PublicApproximationBounds {
    double distanceUpper;
    double gamma;
    double expLower;
    double expUpper;
    double sumWLower;
    double sumWUpper;
    double invLower;
    double invUpper;
};

/*
 * 客户端在加密前计算样本集合的直径平方。
 * 任一样本到样本凸包内质心的距离平方不超过该直径平方，因此它可以
 * 作为后续加权质心迭代的紧致上界。服务端只获得这个单一标量。
 */
double ComputeClientDiameterSquared(const vector<vector<double>>& data,
                                    int featureDim) {
    if (data.empty() || featureDim <= 0) {
        throw invalid_argument("ComputeClientDiameterSquared(): invalid data.");
    }

    double diameterSquared = 0.0;

    for (size_t i = 0; i < data.size(); i++) {
        for (size_t j = i + 1; j < data.size(); j++) {
            diameterSquared =
                max(diameterSquared,
                    dist_squared(data[i], data[j], featureDim));
        }
    }

    return max(diameterSquared, 1e-6);
}

/*
 * 使用客户端提供的数据直径标量建立 Chebyshev 近似区间。
 * 相比 4*B^2*M 的最坏情况上界，该区间更紧，可避免 gamma 过小导致质心坍缩。
 */
PublicApproximationBounds BuildPublicApproximationBounds(
    size_t sampleCount,
    double clientDiameterSquared,
    double targetExpInput
) {
    if (sampleCount == 0 || !(clientDiameterSquared > 0.0) ||
        !(targetExpInput > 0.0)) {
        throw invalid_argument("BuildPublicApproximationBounds(): invalid parameter.");
    }

    PublicApproximationBounds bounds{};
    bounds.distanceUpper = clientDiameterSquared;

    // 预留 5% CKKS 近似裕量，避免边界附近的数值误差落到区间外。
    bounds.expLower = 0.0;
    bounds.expUpper = 1.05 * bounds.distanceUpper;
    bounds.gamma = targetExpInput / bounds.expUpper;

    const double n = static_cast<double>(sampleCount);

    // 明文精确更新的每轮质心都是样本的正权加权平均，仍在样本凸包中。
    // 因此每个样本到任一质心的平方距离至多为样本直径平方 D^2，
    // sumW >= N * exp(-gamma * D^2)。系数 0.5 给 CKKS 近似留裕量。
    // 这是五轮数值实验使用的保守界，不声称对任意密文误差构成严格证明。
    bounds.sumWLower = 0.5 * n * exp(-bounds.gamma * bounds.distanceUpper);
    bounds.sumWUpper = 1.25 * n;
    bounds.invLower = bounds.sumWLower;
    bounds.invUpper = bounds.sumWUpper;

    return bounds;
}

/*
 * 用 OpenFHE 自身的明文 Chebyshev 实现检查倒数近似，并选最小的可用阶数。
 * 同时检查线性和对数网格，避免宽区间的低值端被均匀采样遗漏。
 */
uint32_t ChooseInverseDegree(double lower,
                             double upper,
                             double maxAllowedRelativeError,
                             double& measuredMaxRelativeError) {
    if (!(lower > 0.0) || !(upper > lower) ||
        !(maxAllowedRelativeError > 0.0)) {
        throw invalid_argument("ChooseInverseDegree(): invalid interval or tolerance.");
    }

    constexpr size_t gridSteps = 2048;
    vector<double> probe;
    probe.reserve(2 * (gridSteps + 1));

    for (size_t i = 0; i <= gridSteps; i++) {
        double t = static_cast<double>(i) / static_cast<double>(gridSteps);
        probe.push_back(lower + (upper - lower) * t);
        probe.push_back(lower * pow(upper / lower, t));
    }

    const vector<uint32_t> candidateDegrees =
        {17, 31, 63, 95, 127, 159, 191, 255, 319, 383, 511};
    function<double(double)> inverse = [](double x) { return 1.0 / x; };

    for (uint32_t degree : candidateDegrees) {
        vector<double> approximations =
            lbcrypto::EvalChebyshevFunctionPtxt(inverse, probe, lower, upper, degree);

        double maxRelativeError = 0.0;
        for (size_t i = 0; i < probe.size(); i++) {
            if (!isfinite(approximations[i])) {
                throw runtime_error("Inverse Chebyshev approximation is not finite.");
            }
            maxRelativeError =
                max(maxRelativeError, abs(approximations[i] * probe[i] - 1.0));
        }

        if (maxRelativeError <= maxAllowedRelativeError) {
            measuredMaxRelativeError = maxRelativeError;
            return degree;
        }
    }

    throw runtime_error(
        "No inverse Chebyshev degree passes the plaintext error check; "
        "stop before encrypted training."
    );
}

void RequireInitialCentroidsFromSamples(const vector<vector<double>>& data,
                                        const vector<vector<double>>& centroids) {
    for (const auto& centroid : centroids) {
        if (find(data.begin(), data.end(), centroid) == data.end()) {
            throw runtime_error(
                "The inverse interval requires each initial centroid to be a sample."
            );
        }
    }
}

// -------------------- Plaintext Bounded Gaussian Soft K-Means --------------------
// 明文基线：与密文流程使用同一套阻尼 Gaussian 权重和加权质心更新公式。
// 该基线用于和 CKKS 近似结果对比：固定客户端标定 gamma；不做跨簇 softmax 归一化。
/*
 * 明文阻尼 Gaussian Soft K-Means 基线。
 * 使用客户端根据数据直径标定的 gamma 计算 w_ik = exp(-gamma * d_ik^2)，
 * 先计算 m_k = sum_i(w_ik*x_i) / sum_i(w_ik)，
 * 再以 mu_k(new) = (1-alpha)*mu_k(old) + alpha*m_k 更新质心。
 * 该函数的作用是为密文结果提供可比较的明文参考。
 */
struct PlainRoundBounds {
    int iteration = 0;
    double minDistance = numeric_limits<double>::infinity();
    double maxDistance = 0.0;
    vector<double> sumWeights;
};

void plaintext_gaussian_soft_kmeans_bounded(
    const vector<vector<double>>& data,
    vector<vector<double>>& centroids,
    vector<int>& labels,
    int featureDim,
    int numClusters,
    int iterMax,
    double gamma,
    double relaxation,
    const PublicApproximationBounds& bounds,
    vector<PlainRoundBounds>& roundBounds
) {
    size_t N = data.size();

    if (N == 0) {
        cerr << "plaintext_gaussian_soft_kmeans_bounded(): empty data." << endl;
        return;
    }

    if (iterMax <= 0) {
        cerr << "plaintext_gaussian_soft_kmeans_bounded(): iterMax <= 0, reset to 1." << endl;
        iterMax = 1;
    }

    if (!(relaxation > 0.0 && relaxation <= 1.0)) {
        throw invalid_argument("Plaintext relaxation must be in (0, 1].");
    }

    labels.assign(N, 0);
    vector<vector<double>> newCentroids = centroids;
    const double eps = 1e-12;

    for (int iter = 0; iter < iterMax; iter++) {
        PlainRoundBounds observed;
        observed.iteration = iter;
        observed.sumWeights.assign(numClusters, 0.0);
        vector<vector<double>> weights(
            N,
            vector<double>(numClusters, 0.0)
        );

        for (size_t i = 0; i < N; i++) {
            for (int k = 0; k < numClusters; k++) {
                double d2 = dist_squared(data[i], centroids[k], featureDim);
                if (!isfinite(d2)) throw runtime_error("Non-finite plaintext distance.");
                observed.minDistance = min(observed.minDistance, d2);
                observed.maxDistance = max(observed.maxDistance, d2);
                weights[i][k] = exp(-gamma * d2);
            }
        }

        for (int k = 0; k < numClusters; k++) {
            double sumW = 0.0;

            for (size_t i = 0; i < N; i++) {
                sumW += weights[i][k];
            }

            observed.sumWeights[k] = sumW;
            if (sumW < eps) {
                newCentroids[k] = centroids[k];
                continue;
            }

            for (int j = 0; j < featureDim; j++) {
                double sumWx = 0.0;

                for (size_t i = 0; i < N; i++) {
                    sumWx += weights[i][k] * data[i][j];
                }

                const double weightedMean = sumWx / sumW;
                newCentroids[k][j] =
                    (1.0 - relaxation) * centroids[k][j] +
                    relaxation * weightedMean;
            }
        }

        if (observed.minDistance < -1e-8 ||
            observed.maxDistance > bounds.expUpper * (1.0 + 1e-8))
            throw runtime_error("Plaintext distance leaves Chebyshev interval.");
        for (double sumW : observed.sumWeights) {
            if (!isfinite(sumW) || sumW < bounds.invLower * (1.0 - 1e-8) ||
                sumW > bounds.invUpper * (1.0 + 1e-8))
                throw runtime_error("Plaintext weight sum leaves inverse interval.");
        }
        roundBounds.push_back(observed);
        centroids = newCentroids;
    }

    for (size_t i = 0; i < N; i++) {
        double minDist = numeric_limits<double>::infinity();
        int best = 0;

        for (int k = 0; k < numClusters; k++) {
            double d2 = dist_squared(data[i], centroids[k], featureDim);

            if (d2 < minDist) {
                minDist = d2;
                best = k;
            }
        }

        labels[i] = best;
    }
}

// -------------------- Packed Feature Encryption --------------------
// 特征打包加密模块：每个特征维度对应一个 CKKS 密文。
/*
 * 按特征维度进行 SIMD 打包加密。
 * 对于第 j 个特征，构造槽向量 [x_1j, x_2j, ..., x_Nj, 0, ...]，
 * 然后加密为 ct(x_j)。如果有 M 个特征，最终得到 M 个特征密文。
 */
vector<Ciphertext<DCRTPoly>> EncryptFeaturesPacked(
    CryptoContext<DCRTPoly> cc,
    const PublicKey<DCRTPoly>& pk,
    const vector<vector<double>>& data,
    uint32_t numSlots,
    int featureDim,
    size_t offset = 0,
    size_t count = 0
) {
    if(offset>=data.size() || count>data.size()-offset)
        throw invalid_argument("Invalid encryption block range.");
    size_t N = count ? count : data.size()-offset;

    if (N == 0) {
        throw runtime_error("EncryptFeaturesPacked(): empty data.");
    }

    if (N > numSlots) {
        throw runtime_error("EncryptFeaturesPacked(): N > numSlots.");
    }

    vector<Ciphertext<DCRTPoly>> encFeatures(featureDim);//按特征维度打包

    for (int j = 0; j < featureDim; j++) {
        // slots 的前 N 个位置存放所有样本的第 j 维特征，后续槽补 0。
        vector<double> slots(numSlots, 0.0);

        for (size_t i = 0; i < N; i++) {
            slots[i] = data[offset+i][j];
        }

        Plaintext pt =
            cc->MakeCKKSPackedPlaintext(slots, 1, 0, nullptr, numSlots);

        pt->SetLength(numSlots);

        encFeatures[j] = cc->Encrypt(pk, pt);
    }

    return encFeatures;
}

// -------------------- Encrypted Centroid State --------------------
/*
 * 将全部 K 个簇的坐标打包成一个密文：
 * [mu_00, ..., mu_0(M-1), mu_10, ..., mu_(K-1)(M-1), 0, ...]。
 * 这样每轮只需对一个质心状态密文执行一次 Bootstrap。
 */
Ciphertext<DCRTPoly> EncryptCentroidsPacked(
    CryptoContext<DCRTPoly> cc,
    const PublicKey<DCRTPoly>& pk,
    const vector<vector<double>>& centroids,
    uint32_t numSlots,
    int featureDim,
    int numClusters
) {
    if (centroids.size() < static_cast<size_t>(numClusters)) {
        throw runtime_error("EncryptCentroidsPacked(): centroid count mismatch.");
    }

    const size_t coordinateCount =
        static_cast<size_t>(featureDim) * static_cast<size_t>(numClusters);

    if (coordinateCount > numSlots) {
        throw runtime_error("EncryptCentroidsPacked(): coordinates exceed numSlots.");
    }

    vector<double> slots(numSlots, 0.0);

    for (int k = 0; k < numClusters; k++) {
        if (centroids[k].size() < static_cast<size_t>(featureDim)) {
            throw runtime_error("EncryptCentroidsPacked(): centroid dimension mismatch.");
        }

        copy_n(
            centroids[k].begin(),
            featureDim,
            slots.begin() + static_cast<size_t>(k) * featureDim
        );
    }

    Plaintext pt =
        cc->MakeCKKSPackedPlaintext(slots, 1, 0, nullptr, numSlots);
    pt->SetLength(numSlots);

    return cc->Encrypt(pk, pt);
}

/*
 * 提取加密质心的第 j 个坐标到槽 0，再复制到前 replicateSlots 个槽。
 * 复制结果可直接与按特征打包的所有样本执行 SIMD 减法。
 */
Ciphertext<DCRTPoly> BroadcastEncryptedCentroidCoordinate(
    CryptoContext<DCRTPoly> cc,
    const Ciphertext<DCRTPoly>& encryptedCentroid,
    Plaintext& coordinateMask,
    int packedCoordinateIndex,
    uint32_t replicateSlots
) {
    auto isolated = cc->EvalMult(encryptedCentroid, coordinateMask);

    if (packedCoordinateIndex > 0) {
        EvalRotateByPowersOfTwoInPlace(cc, isolated, packedCoordinateIndex);
    }

    auto broadcast = isolated;

    for (uint32_t step = 1; step < replicateSlots; step <<= 1) {
        auto rotated =
            cc->EvalRotate(broadcast, -static_cast<int32_t>(step));
        cc->EvalAddInPlace(broadcast, rotated);
    }

    return broadcast;
}

// -------------------- Packed Distance Squared --------------------
/*
 * 对加密样本和加密质心计算距离平方。输出的第 i 个有效槽保存
 * 样本 i 到该质心的距离平方，计算过程中不暴露质心坐标。
 */
Ciphertext<DCRTPoly> ComputePackedDistSquared(
    CryptoContext<DCRTPoly> cc,
    const vector<Ciphertext<DCRTPoly>>& encFeatures,
    const Ciphertext<DCRTPoly>& encryptedCentroid,
    vector<Plaintext>& centroidCoordinateMasks,
    int coordinateOffset,
    uint32_t replicateSlots,
    int featureDim
) {
    if (encFeatures.size() < static_cast<size_t>(featureDim)) {
        throw runtime_error("ComputePackedDistSquared(): encFeatures size < featureDim.");
    }

    if (coordinateOffset < 0 ||
        centroidCoordinateMasks.size() <
            static_cast<size_t>(coordinateOffset + featureDim)) {
        throw runtime_error("ComputePackedDistSquared(): coordinate mask count mismatch.");
    }

    Ciphertext<DCRTPoly> dist2;

    for (int j = 0; j < featureDim; j++) {
        int packedCoordinateIndex = coordinateOffset + j;

        auto encryptedCoordinate =
            BroadcastEncryptedCentroidCoordinate(
                cc,
                encryptedCentroid,
                centroidCoordinateMasks[packedCoordinateIndex],
                packedCoordinateIndex,
                replicateSlots
            );

        auto diff = cc->EvalSub(encFeatures[j], encryptedCoordinate);
        cc->EvalSquareInPlace(diff);
        EvictReusableFeatureFromGPU(cc, encFeatures[j]);

        if (j == 0) {
            dist2 = diff;
        } else {
            cc->EvalAddInPlace(dist2, diff);
        }
    }

    return dist2;
}

// -------------------- Packed Weight Computation --------------------
// 密文权重计算模块：用 Chebyshev 多项式近似 Gaussian 函数。
Ciphertext<DCRTPoly> EvalChebyshevFunctionGPU(
    CryptoContext<DCRTPoly> cc,
    const function<double(double)>& func,
    const Ciphertext<DCRTPoly>& cipher,
    double lower,
    double upper,
    uint32_t degree
) {
    auto mutableFunc = func;
    auto coefficients =
        cc->GetChebyshevCoefficients(mutableFunc, lower, upper, degree);
    return cc->EvalChebyshevSeries(cipher, coefficients, lower, upper);
}

/*
 * 计算每个簇的密文 Gaussian 权重。
 * 先调用 ComputePackedDistSquared() 得到 ct(D_k)，
 * 再通过 EvalChebyshevFunction 近似 exp(-gamma*x)，得到 ct(w_k)。
 * 当前实现没有做跨簇 softmax 归一化，而是在质心更新时对每个簇内部做 sumW 归一化。
 */
vector<Ciphertext<DCRTPoly>> EncryptCentroidsPerCluster(
    CryptoContext<DCRTPoly> cc, const PublicKey<DCRTPoly>& pk,
    const vector<vector<double>>& centroids, uint32_t numSlots,
    int featureDim, int numClusters) {
    vector<Ciphertext<DCRTPoly>> result;
    result.reserve(numClusters);
    for (int k = 0; k < numClusters; ++k) {
        vector<double> slots(numSlots, 0.0);
        copy_n(centroids.at(k).begin(), featureDim, slots.begin());
        Plaintext pt = cc->MakeCKKSPackedPlaintext(slots, 1, 0, nullptr, numSlots);
        pt->SetLength(numSlots);
        result.push_back(cc->Encrypt(pk, pt));
    }
    return result;
}

vector<vector<double>> DecryptCentroidsPerCluster(
    CryptoContext<DCRTPoly> cc, const PrivateKey<DCRTPoly>& sk,
    const vector<Ciphertext<DCRTPoly>>& encryptedCentroids,
    int featureDim, int numClusters) {
    vector<vector<double>> result(numClusters, vector<double>(featureDim));
    for (int k = 0; k < numClusters; ++k) {
        Plaintext pt;
        auto cipherToDecrypt = encryptedCentroids.at(k);
        cc->Decrypt(sk, cipherToDecrypt, &pt);
        const auto& values = pt->GetCKKSPackedValue();
        if (values.size() < static_cast<size_t>(featureDim))
            throw runtime_error("Per-cluster centroid has too few decoded slots.");
        for (int j = 0; j < featureDim; ++j)
            result[k][j] = values[j].real();
    }
    return result;
}

vector<Ciphertext<DCRTPoly>> ComputePackedWeights(
    CryptoContext<DCRTPoly> cc,
    const vector<Ciphertext<DCRTPoly>>& encFeatures,
    const Ciphertext<DCRTPoly>& encryptedCentroids,
    const vector<Ciphertext<DCRTPoly>>* perClusterCentroids,
    vector<Plaintext>& centroidCoordinateMasks,
    uint32_t replicateSlots,
    const function<double(double)>& expFunc,
    double expLower,
    double expUpper,
    uint32_t expDegree,
    bool enablePackedWeightBootstrap,
    int& weightBootstrapCount,
    int featureDim,
    int numClusters
) {
    vector<Ciphertext<DCRTPoly>> encPackedWeights(numClusters);

    for (int k = 0; k < numClusters; k++) {
        auto packedDist2 =
            ComputePackedDistSquared(
                cc,
                encFeatures,
                perClusterCentroids ? perClusterCentroids->at(k) : encryptedCentroids,
                centroidCoordinateMasks,
                perClusterCentroids ? 0 : k * featureDim,
                replicateSlots,
                featureDim
            );

        // 用 Chebyshev 多项式近似 exp(-gamma*x)，输入是密文距离平方。
        auto tmpWeight =
            EvalChebyshevFunctionGPU(
                cc,
                expFunc,
                packedDist2,
                expLower,
                expUpper,
                expDegree
            );

        if (enablePackedWeightBootstrap) {
            encPackedWeights[k] = cc->EvalBootstrap(tmpWeight);
            weightBootstrapCount++;
        }
        else {
            encPackedWeights[k] = tmpWeight;
        }
    }

    return encPackedWeights;
}

// -------------------- Manual Rotation Sum --------------------
// 旋转求和模块：利用 CKKS 槽旋转把多个槽中的值累加到槽 0。
/*
 * 手动旋转求和。
 * 对输入密文依次按 1,2,4,... 个槽旋转并相加，
 * 最终槽 0 中保存前 sumSlots 个槽的累加结果。
 * 该函数用于计算 sum_i w_ik 和 sum_i w_ik*x_ij。
 */
Ciphertext<DCRTPoly> ManualRotateSum(
    CryptoContext<DCRTPoly> cc,
    const Ciphertext<DCRTPoly>& input,
    uint32_t sumSlots
) {
    Ciphertext<DCRTPoly> result = input->Clone();

    for (uint32_t step = 1; step < sumSlots; step <<= 1) {
        // 将当前结果旋转 step 个槽，然后与原结果相加，形成树形累加效果。
        auto rotated =
            cc->EvalRotate(result, static_cast<int32_t>(step));

        cc->EvalAddInPlace(result, rotated);
    }

    return result;
}

// -------------------- Pack all centroid coordinates --------------------
/* 将 K*M 个槽 0 坐标合并到一个质心状态密文中。 */
Ciphertext<DCRTPoly> PackAllCentroidCoordinates(
    CryptoContext<DCRTPoly> cc,
    const vector<vector<Ciphertext<DCRTPoly>>>& centroidFeatureCiphers,
    Plaintext& slot0Mask,
    int featureDim,
    int numClusters
) {
    if (centroidFeatureCiphers.size() < static_cast<size_t>(numClusters)) {
        throw runtime_error("PackAllCentroidCoordinates(): cluster count mismatch.");
    }

    Ciphertext<DCRTPoly> packedCentroids;

    for (int k = 0; k < numClusters; k++) {
        if (centroidFeatureCiphers[k].size() <
            static_cast<size_t>(featureDim)) {
            throw runtime_error("PackAllCentroidCoordinates(): dimension mismatch.");
        }

        for (int j = 0; j < featureDim; j++) {
            int packedIndex = k * featureDim + j;

            auto placed =
                cc->EvalMult(centroidFeatureCiphers[k][j], slot0Mask);

            if (packedIndex > 0) {
                EvalRotateByPowersOfTwoInPlace(
                    cc, placed, -static_cast<int32_t>(packedIndex));
            }

            if (packedIndex == 0) {
                packedCentroids = placed;
            } else {
                cc->EvalAddInPlace(packedCentroids, placed);
            }
        }
    }

    return packedCentroids;
}

/* 客户端在全部密文迭代结束后一次性解密最终质心。 */
vector<vector<double>> DecryptCentroidsPacked(
    CryptoContext<DCRTPoly> cc,
    const PrivateKey<DCRTPoly>& sk,
    const Ciphertext<DCRTPoly>& encryptedCentroids,
    int featureDim,
    int numClusters
) {
    Plaintext pt;
    auto cipherToDecrypt = encryptedCentroids;
    cc->Decrypt(sk, cipherToDecrypt, &pt);

    const auto& values = pt->GetCKKSPackedValue();
    const size_t required =
        static_cast<size_t>(featureDim) * static_cast<size_t>(numClusters);

    if (values.size() < required) {
        throw runtime_error("DecryptCentroidsPacked(): not enough decoded slots.");
    }

    vector<vector<double>> centroids(
        numClusters,
        vector<double>(featureDim, 0.0)
    );

    for (int k = 0; k < numClusters; k++) {
        for (int j = 0; j < featureDim; j++) {
            centroids[k][j] =
                values[static_cast<size_t>(k) * featureDim + j].real();
        }
    }

    return centroids;
}

// -------------------- FHE Distance Based Evaluation --------------------
// 密文距离评价模块：用加密特征重新计算最终距离，解密后计算 SSE 和 ACC。
// 保存最终评价结果：预测标签、SSE 和 ACC。
struct FHEEvalResult {
    vector<int> labels;
    double sse;
    double acc;
};

/*
 * 解密一个打包密文，并取出前 validCount 个槽的实部。
 * CKKS 是近似数值方案，因此这里主要用于实验评价和结果检查。
 */
vector<double> DecryptPackedRealSlots(
    CryptoContext<DCRTPoly> cc,
    const PrivateKey<DCRTPoly>& sk,
    const Ciphertext<DCRTPoly>& cipher,
    size_t validCount
) {
    Plaintext pt;
    auto cipherToDecrypt = cipher;
    cc->Decrypt(sk, cipherToDecrypt, &pt);

    const auto& values = pt->GetCKKSPackedValue();

    if (values.size() < validCount) {
        throw runtime_error("DecryptPackedRealSlots(): not enough decoded slots.");
    }

    vector<double> result(validCount, 0.0);

    for (size_t i = 0; i < validCount; i++) {
        result[i] = values[i].real();
    }

    return result;
}

/*
 * 使用密文距离进行最终评价。
 * 该函数先对每个质心计算 ct(D_k)，然后解密距离槽，
 * 在明文中执行最近质心选择，得到预测标签和 SSE。
 */
FHEEvalResult EvaluateByFHEDistances(
    CryptoContext<DCRTPoly> cc,
    const PrivateKey<DCRTPoly>& sk,
    const vector<Ciphertext<DCRTPoly>>& encFeatures,
    const Ciphertext<DCRTPoly>& encryptedCentroids,
    const vector<Ciphertext<DCRTPoly>>* perClusterCentroids,
    vector<Plaintext>& centroidCoordinateMasks,
    const vector<int>& trueLabels,
    uint32_t replicateSlots,
    size_t N,
    int featureDim,
    int numClusters
) {
    vector<vector<double>> fheDist2(
        numClusters,
        vector<double>(N, 0.0)
    );

    for (int k = 0; k < numClusters; k++) {
        auto distCt =
            ComputePackedDistSquared(
                cc,
                encFeatures,
                perClusterCentroids ? perClusterCentroids->at(k) : encryptedCentroids,
                centroidCoordinateMasks,
                perClusterCentroids ? 0 : k * featureDim,
                replicateSlots,
                featureDim
            );

        vector<double> distSlots =
            DecryptPackedRealSlots(
                cc,
                sk,
                distCt,
                N
            );

        for (size_t i = 0; i < N; i++) {
            // CKKS is approximate. Tiny negative values may appear due to numerical error.
            fheDist2[k][i] = max(0.0, distSlots[i]);
        }
    }

    FHEEvalResult result;
    result.labels.assign(N, 0);
    result.sse = 0.0;
    result.acc = 0.0;

    for (size_t i = 0; i < N; i++) {
        double minDist = numeric_limits<double>::infinity();
        int best = 0;

        for (int k = 0; k < numClusters; k++) {
            double d = fheDist2[k][i];

            if (d < minDist) {
                minDist = d;
                best = k;
            }
        }

        result.labels[i] = best;
        result.sse += minDist;
    }

    if (trueLabels.size() == result.labels.size()) {
        result.acc =
            clustering_accuracy(
                result.labels,
                trueLabels,
                numClusters
            );
    }
    else {
        cerr << "Skip FHE-distance accuracy: true label size mismatch." << endl;
    }

    return result;
}

// -------------------- Packed Centroid Update with Vector Bootstrap --------------------
// 密文质心更新模块：计算加权平均质心，并对质心向量执行自举刷新。
/*
 * 密文加权质心更新。
 * 对每个簇 k：
 * 1. 用 validSlotMask 去除填充槽；
 * 2. 旋转求和得到 sumW = sum_i w_ik；
 * 3. 用 Chebyshev 多项式近似 1/sumW；
 * 4. 对每个特征 j 计算 sumWx = sum_i w_ik*x_ij；
 * 5. 计算 mu_kj = sumWx / sumW；
 * 6. 将全部 K*M 个质心坐标合并为一个密文；
 * 7. 与本轮旧质心做阻尼混合，并对打包质心执行一次 Bootstrap。
 */
Ciphertext<DCRTPoly> UpdateCentroidsPackedVectorBootstrap(
    CryptoContext<DCRTPoly> cc,
    const vector<Ciphertext<DCRTPoly>>& encFeatures,
    const vector<Ciphertext<DCRTPoly>>& encPackedWeights,
    const Ciphertext<DCRTPoly>& encryptedCurrentCentroids,
    Plaintext& validSlotMask,
    Plaintext& slot0Mask,
    size_t N,
    const function<double(double)>& invFunc,
    double invLower,
    double invUpper,
    uint32_t invDegree,
    double relaxation,
    bool enablePackedCentroidBootstrap,
    int& centroidBootstrapCount,
    int featureDim,
    int numClusters,
    ckks_cluster::NormalizationStats& normalizationStats
) {
    if (!(relaxation > 0.0 && relaxation <= 1.0)) {
        throw invalid_argument("Encrypted relaxation must be in (0, 1].");
    }

    Ciphertext<DCRTPoly> encryptedNewCentroids;

    uint32_t sumSlots = NextPowerOfTwo(static_cast<uint32_t>(N));

    for (int k = 0; k < numClusters; k++) {
        ++normalizationStats.plaintextMults;
        auto maskedWeight =
            cc->EvalMult(encPackedWeights[k], validSlotMask);

        auto sumW =
            ManualRotateSum(
                cc,
                maskedWeight,
                sumSlots
            );

        for (uint32_t step = 1; step < sumSlots; step <<= 1) {
            ++normalizationStats.rotations;
            ++normalizationStats.additions;
        }

        // 在密文权重和上近似 1/x，得到 ct(1/sumW)。
        ++normalizationStats.inverseEvaluations;
        auto invSumW =
            EvalChebyshevFunctionGPU(
                cc,
                invFunc,
                sumW,
                invLower,
                invUpper,
                invDegree
            );

        for (int j = 0; j < featureDim; j++) {
            // 逐槽相乘得到 w_ik * x_ij，仍然是一个打包密文。
            ++normalizationStats.weightedFeatureMults;
            auto weightedFeature =
                cc->EvalMult(maskedWeight, encFeatures[j]);

            auto sumWx =
                ManualRotateSum(
                    cc,
                    weightedFeature,
                    sumSlots
                );
            for (uint32_t step = 1; step < sumSlots; step <<= 1) {
                ++normalizationStats.rotations;
                ++normalizationStats.additions;
            }
            EvictReusableFeatureFromGPU(cc, encFeatures[j]);

            ++normalizationStats.normalizationMults;
            auto centroidFeature =
                cc->EvalMult(sumWx, invSumW);

            ++normalizationStats.plaintextMults;
            auto placed = cc->EvalMult(centroidFeature, slot0Mask);
            const int packedIndex = k * featureDim + j;
            if (packedIndex > 0) {
                for (uint32_t index = static_cast<uint32_t>(packedIndex); index; index >>= 1)
                    normalizationStats.rotations += index & 1u;
                EvalRotateByPowersOfTwoInPlace(
                    cc, placed, -static_cast<int32_t>(packedIndex));
            }
            if (packedIndex == 0) {
                encryptedNewCentroids = placed;
            } else {
                ++normalizationStats.additions;
                cc->EvalAddInPlace(encryptedNewCentroids, placed);
            }
        }
    }

    // 对整个打包质心状态一次性做阻尼混合，仍只需要一次向量自举。
    // 明文精确更新为 (1-alpha)*old + alpha*weightedMean，始终位于数据凸包。
    if (relaxation < 1.0) {
        normalizationStats.scalarMults += 2;
        ++normalizationStats.additions;
        auto oldPart =
            cc->EvalMult(encryptedCurrentCentroids, 1.0 - relaxation);
        auto newPart =
            cc->EvalMult(encryptedNewCentroids, relaxation);
        encryptedNewCentroids = cc->EvalAdd(oldPart, newPart);
    }

    if (enablePackedCentroidBootstrap) {
        encryptedNewCentroids = cc->EvalBootstrap(encryptedNewCentroids);
        centroidBootstrapCount++;
        ++normalizationStats.centroidBootstraps;
    }

    return encryptedNewCentroids;
}

vector<Ciphertext<DCRTPoly>> UpdateCentroidsPerCluster(
    CryptoContext<DCRTPoly> cc,
    const vector<Ciphertext<DCRTPoly>>& encFeatures,
    const vector<Ciphertext<DCRTPoly>>& encPackedWeights,
    const vector<Ciphertext<DCRTPoly>>& encryptedCurrentCentroids,
    Plaintext& validSlotMask,
    Plaintext& slot0Mask,
    size_t N,
    const function<double(double)>& invFunc,
    double invLower,
    double invUpper,
    uint32_t invDegree,
    double relaxation,
    bool enableCentroidBootstrap,
    int& centroidBootstrapCount,
    int featureDim,
    int numClusters,
    ckks_cluster::NormalizationStats& normalizationStats) {
    vector<Ciphertext<DCRTPoly>> result(numClusters);
    const uint32_t sumSlots = NextPowerOfTwo(static_cast<uint32_t>(N));
    uint32_t reductionStages = 0;
    for (uint32_t step = 1; step < sumSlots; step <<= 1) ++reductionStages;
    for (int k = 0; k < numClusters; ++k) {
        ++normalizationStats.plaintextMults;
        ++normalizationStats.inverseEvaluations;
        normalizationStats.rotations += reductionStages;
        normalizationStats.additions += reductionStages;
        auto maskedWeight = cc->EvalMult(encPackedWeights.at(k), validSlotMask);
        auto sumW = ManualRotateSum(cc, maskedWeight, sumSlots);
        auto invSumW = EvalChebyshevFunctionGPU(
            cc, invFunc, sumW, invLower, invUpper, invDegree);
        Ciphertext<DCRTPoly> newCentroid;
        for (int j = 0; j < featureDim; ++j) {
            ++normalizationStats.weightedFeatureMults;
            ++normalizationStats.normalizationMults;
            ++normalizationStats.plaintextMults;
            normalizationStats.rotations += reductionStages;
            normalizationStats.additions += reductionStages;
            auto weightedFeature = cc->EvalMult(maskedWeight, encFeatures.at(j));
            auto sumWx = ManualRotateSum(cc, weightedFeature, sumSlots);
            EvictReusableFeatureFromGPU(cc, encFeatures[j]);
            auto centroidFeature = cc->EvalMult(sumWx, invSumW);
            auto placed = cc->EvalMult(centroidFeature, slot0Mask);
            if (j > 0) {
                for (uint32_t index = static_cast<uint32_t>(j); index; index >>= 1)
                    normalizationStats.rotations += index & 1u;
                EvalRotateByPowersOfTwoInPlace(cc, placed, -j);
            }
            if (j == 0) newCentroid = placed;
            else {
                ++normalizationStats.additions;
                cc->EvalAddInPlace(newCentroid, placed);
            }
        }
        if (relaxation < 1.0) {
            normalizationStats.scalarMults += 2;
            ++normalizationStats.additions;
            auto oldPart = cc->EvalMult(encryptedCurrentCentroids.at(k),
                                        1.0 - relaxation);
            auto newPart = cc->EvalMult(newCentroid, relaxation);
            newCentroid = cc->EvalAdd(oldPart, newPart);
        }
        if (enableCentroidBootstrap) {
            newCentroid = cc->EvalBootstrap(newCentroid);
            ++centroidBootstrapCount;
            ++normalizationStats.centroidBootstraps;
        }
        result[k] = std::move(newCentroid);
    }
    return result;
}

/*
 * 打印质心坐标，主要用于观察每轮更新后的质心变化。
 */
void print_centroids(
    const vector<vector<double>>& centroids,
    const string& title,
    int featureDim,
    int numClusters
) {
    cout << title << endl;

    for (int k = 0; k < numClusters; k++) {
        cout << "  centroid " << k << ": ";

        for (int j = 0; j < featureDim; j++) {
            cout << centroids[k][j];

            if (j + 1 < featureDim) {
                cout << ", ";
            }
        }

        cout << endl;
    }
}

// Select a validated GPU layout before allocating CKKS keys and bootstrap data.
// Match nvidia-smi PCI bus IDs to CUDA logical IDs without resetting contexts.
vector<int> SelectGpuDevices(uint32_t numSlots, const string& dataset,
                             vector<GpuDeviceInfo>& selectedDetails) {
    const size_t requiredCount =
        numSlots <= 256 ? 1 : (numSlots <= 1024 ? 2 : 0);
    if (requiredCount == 0) {
        throw runtime_error("Automatic GPU selection is not validated above 1024 slots.");
    }

    // Values are sampled process peaks from the completed server runs. Require 2 GiB
    // additional free VRAM; this is a preflight estimate, not a reservation.
    const size_t observedSinglePeak = dataset == "wine" ? 20872 :
                                      19848;
    const size_t singleFreeRequired = max<size_t>(22000, observedSinglePeak + 2048);
    // Each 256-slot dataset also completed a two-GPU five-round validation.
    const size_t observedDualPeak = dataset == "wine" ? 14304 :
                                    13664;
    const size_t dualFreeRequired = numSlots <= 256 ? observedDualPeak + 2048 : 22000;
    constexpr bool validatedDualSmallFallback = true;
    cout << "GPU memory preflight: single card needs " << singleFreeRequired
         << " MiB; dual card needs " << dualFreeRequired << " MiB per card." << endl;
    int deviceCount = 0;
    if (cuInit(0) != CUDA_SUCCESS ||
        cuDeviceGetCount(&deviceCount) != CUDA_SUCCESS ||
        deviceCount < static_cast<int>(requiredCount)) {
        throw runtime_error("Not enough visible CUDA devices for this dataset.");
    }

    struct GpuCapacity {
        int id;
        size_t freeMiB;
        GpuDeviceInfo info;
    };
    auto pciKey = [](const string& pciBusId) -> uint64_t {
        unsigned int domain = 0, bus = 0, device = 0, function = 0;
        if (sscanf(pciBusId.c_str(), "%x:%x:%x.%x",
                   &domain, &bus, &device, &function) != 4) {
            throw runtime_error("Cannot parse GPU PCI bus ID: " + pciBusId);
        }
        return (static_cast<uint64_t>(domain) << 32) |
               (static_cast<uint64_t>(bus) << 16) |
               (static_cast<uint64_t>(device) << 8) | function;
    };

    struct PhysicalMemory {
        uint64_t key;
        size_t freeMiB;
        int index;
        string uuid;
    };
    vector<PhysicalMemory> physicalMemory;
    FILE* telemetry = popen(
        "nvidia-smi --query-gpu=index,pci.bus_id,memory.free,uuid --format=csv,noheader,nounits 2>/dev/null",
        "r");
    if (telemetry == nullptr) {
        throw runtime_error("Cannot start nvidia-smi for GPU memory selection.");
    }
    char line[256];
    while (fgets(line, sizeof(line), telemetry) != nullptr) {
        stringstream record(line);
        string index, bus, memory, uuid;
        if (!getline(record, index, ',') || !getline(record, bus, ',') ||
            !getline(record, memory, ',') || !getline(record, uuid)) {
            pclose(telemetry);
            throw runtime_error("Cannot parse nvidia-smi memory output.");
        }
        const auto first = uuid.find_first_not_of(" \t\r\n");
        const auto last = uuid.find_last_not_of(" \t\r\n");
        if (first == string::npos) {
            pclose(telemetry);
            throw runtime_error("Missing GPU UUID in nvidia-smi output.");
        }
        physicalMemory.push_back({pciKey(bus), stoull(memory), stoi(index),
                                  uuid.substr(first, last - first + 1)});
    }
    if (pclose(telemetry) != 0 || physicalMemory.empty()) {
        throw runtime_error("nvidia-smi could not report free GPU memory.");
    }

    vector<GpuCapacity> capacities;
    for (int id = 0; id < deviceCount; ++id) {
        CUdevice device;
        if (cuDeviceGet(&device, id) != CUDA_SUCCESS) {
            throw runtime_error("cuDeviceGet failed during GPU selection.");
        }
        char pciBusId[64] = {};
        if (cuDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), device) != CUDA_SUCCESS) {
            throw runtime_error("cuDeviceGetPCIBusId failed during GPU selection.");
        }
        uint64_t key = pciKey(pciBusId);
        auto it = find_if(physicalMemory.begin(), physicalMemory.end(),
                          [key](const auto& entry) { return entry.key == key; });
        if (it == physicalMemory.end()) {
            throw runtime_error("CUDA device is missing from nvidia-smi memory output.");
        }
        capacities.push_back({id, it->freeMiB, {id, it->index, it->uuid}});
    }

    auto parseIndex = [](const string& value, const string& variable) {
        size_t parsed = 0;
        int id = stoi(value, &parsed);
        if (parsed != value.size() || id < 0) {
            throw invalid_argument(variable + " must contain nonnegative GPU indices.");
        }
        return id;
    };

    vector<int> selected;
    const char* explicitIds = getenv("HE_GPU_IDS");
    if (explicitIds != nullptr) {
        string configured(explicitIds);
        if (configured.empty() || configured.back() == ',') {
            throw invalid_argument("HE_GPU_IDS must be a nonempty comma-separated list.");
        }
        stringstream input(configured);
        string token;
        while (getline(input, token, ',')) {
            int id = parseIndex(token, "HE_GPU_IDS");
            if (id >= deviceCount ||
                find(selected.begin(), selected.end(), id) != selected.end()) {
                throw invalid_argument("HE_GPU_IDS contains an invalid or duplicate GPU index.");
            }
            selected.push_back(id);
        }
        if (selected.size() != requiredCount &&
            !(numSlots <= 256 && selected.size() == 2)) {
            throw invalid_argument("HE_GPU_IDS must list one validated GPU, or two for a dual-GPU test.");
        }
        cout << "GPU selection mode: manual override" << endl;
    } else {
        stable_sort(capacities.begin(), capacities.end(),
                    [](const GpuCapacity& a, const GpuCapacity& b) {
                        return a.freeMiB > b.freeMiB;
                    });

        if (const char* preferred = getenv("HE_GPU_ID")) {
            int preferredId = parseIndex(preferred, "HE_GPU_ID");
            auto it = find_if(capacities.begin(), capacities.end(),
                              [preferredId](const GpuCapacity& gpu) {
                                  return gpu.id == preferredId;
                              });
            if (it == capacities.end())
                throw invalid_argument("HE_GPU_ID is not a visible CUDA device.");
            if (it->freeMiB >= (requiredCount == 1 ? singleFreeRequired : dualFreeRequired))
                rotate(capacities.begin(), it, it + 1);
        }
        if (requiredCount == 1) {
            for (const auto& gpu : capacities) {
                if (gpu.freeMiB >= singleFreeRequired) {
                    selected.push_back(gpu.id);
                    break;
                }
            }
            if (selected.empty() && validatedDualSmallFallback) {
                for (const auto& gpu : capacities)
                    if (gpu.freeMiB >= dualFreeRequired && selected.size() < 2)
                        selected.push_back(gpu.id);
                if (selected.size() != 2) selected.clear();
            }
        } else {
            for (const auto& gpu : capacities)
                if (gpu.freeMiB >= dualFreeRequired && selected.size() < 2)
                    selected.push_back(gpu.id);
        }
        if (selected.empty() || (requiredCount == 2 && selected.size() != 2))
            throw runtime_error("No validated GPU layout has enough free VRAM.");
        cout << "GPU selection mode: automatic (fewest validated cards)" << endl;
    }

    for (int id : selected) {
        const auto it = find_if(capacities.begin(), capacities.end(),
                                [id](const GpuCapacity& gpu) { return gpu.id == id; });
        const size_t threshold = selected.size() == 1 ? singleFreeRequired : dualFreeRequired;
        if (it->freeMiB < threshold)
            throw runtime_error("Selected GPU does not meet the preflight VRAM requirement.");
        selectedDetails.push_back(it->info);
        cout << "  Physical GPU " << it->info.physicalIndex << " (CUDA " << id
             << ") free before launch: " << it->freeMiB
             << " MiB" << endl;
    }
    cout << "Selected GPU count for " << numSlots << " slots: "
         << selected.size() << endl;
    return selected;
}

/*
 * 主函数：串联完整实验流程。
 * 执行顺序：数据集选择 -> 数据读取和标准化 -> CKKS 参数配置 -> 密钥生成 ->
 * 特征打包加密 -> 初始化质心 -> 明文基线 -> 密文 Soft K-Means 迭代 ->
 * 密文距离评价 -> 输出结果和清理 OpenFHE 静态资源。
 */
#include "layout_calibration_fides.h"

int main(int argc, char** argv) {
    unique_ptr<ScopedRunLog> runLog;
    try {
        // -------------------- Experiment Config --------------------
        const CliOptions options = ParseCli(argc, argv);
        const bool perClusterState = options.centroidLayout == "per_cluster";
        string normalization=options.normalization;
        size_t groupSize=options.groupSize;
        double predictedCentroidSeconds=0;
        DatasetConfig cfg;
        if(options.dataset=="custom") {
            cfg.name="custom";cfg.dataPath=fs::absolute(options.dataPath).string();
            cfg.featureDim=static_cast<int>(options.customFeatures);
            cfg.numClusters=static_cast<int>(options.customClusters);
            cfg.hasHeader=false;cfg.labelInLastColumn=true;cfg.delimiter=',';cfg.doStandardize=true;
        } else cfg=choose_dataset_config(options.dataset);
        cfg.initMode = options.init;
        const string runId = SafeRunId(options.runId,
            cfg.name + (normalization == "joint" ? "_joint" : ""));
        const fs::path experimentRoot = fs::path(PROJECT_DATA_DIR) / "experiments";
        fs::create_directories(experimentRoot);
        const fs::path runDir = experimentRoot / runId;
        if (!fs::create_directory(runDir))
            throw runtime_error("Run directory already exists: " + runDir.string());
        runLog = make_unique<ScopedRunLog>(runDir / "run.log");
        cout << "Run directory: " << runDir << endl;
        cout << "Initialization: " << cfg.initMode << " | Seed: " << options.seed << endl;
        cout << "Centroid layout: " << options.centroidLayout << endl;
        cout << "Centroid normalization: " << normalization << endl;
        if (normalization == "joint")
            cout << "Joint normalization is experimental; its GPU memory and numerical behavior require validation." << endl;
        // Exclude time spent waiting for an interactive dataset choice.
        auto programStart = chrono::high_resolution_clock::now();

        // 五轮阻尼 Gaussian 更新：避免原始全步长更新过快地合并质心。
        // alpha 是探索性设置；论文评价需在未参与调参的数据上重新验证。
        int iter_max = 5;
        const double relaxation = 0.3;

        // 低显存配置在每个簇的权重和打包质心更新后执行 bootstrap。
        bool enablePackedWeightBootstrap = true;
        bool enablePackedCentroidBootstrap = true;

        // 控制 gamma*d^2 的目标最大范围，使 exp(-gamma*d^2) 的近似输入更稳定。
        double targetExpInput = 8.0;

        // 公开裁剪后仍使用客户端公开的数据直径统计量标定近似区间。
        double publicClipBound = 4.0;

        // 指数函数沿用 17 阶；倒数函数按公开区间和误差阈值选阶。
        uint32_t expDegree = 17;

        if (iter_max > 1 && !enablePackedCentroidBootstrap) {
            throw invalid_argument(
                "Encrypted centroid state requires bootstrap for multiple iterations."
            );
        }

        // -------------------- Data Loading --------------------
        Dataset dataset = load_dataset_csv(cfg);

        vector<vector<double>> data = dataset.X;
        vector<int> trueLabels = dataset.y;

        int featureDim = dataset.featureDim;
        int numClusters = dataset.numClusters;

        if (data.empty()) {
            cerr << "Data is empty." << endl;
            return 1;
        }

        if (trueLabels.size() != data.size()) {
            cerr << "Label size mismatch. Accuracy will be invalid." << endl;
        }

        if (cfg.doStandardize) {
            // 标准化后再加密，避免不同特征尺度差异影响距离和函数近似。
            standardize(data, featureDim);
        }

        ClipFeaturesToPublicBound(data, featureDim, publicClipBound);

        size_t N = data.size();

        double clientDiameterSquared =
            ComputeClientDiameterSquared(data, featureDim);

        if (N > static_cast<size_t>(numeric_limits<uint32_t>::max())) {
            throw runtime_error("Sample count exceeds the supported packed-slot range.");
        }

        const bool batched = options.batchSlots != 0;
        uint32_t sumSlots = NextPowerOfTwo(static_cast<uint32_t>(batched ? min(N,options.batchSlots) : N));

        uint32_t requiredSlots =
            max(static_cast<uint32_t>(N),
                static_cast<uint32_t>(featureDim * numClusters));

        // 稀疏打包：只启用数据实际需要的二次幂槽数，而不是 ringDim/2 个槽。
        uint32_t numSlots = batched ? static_cast<uint32_t>(options.batchSlots) : NextPowerOfTwo(requiredSlots);
        if(static_cast<size_t>(featureDim)*numClusters>numSlots)
            throw invalid_argument("K*D exceeds physical slots.");
        const auto sampleBlocks=ckks_cluster::PlanSampleBlocks(N,numSlots);
        if(!batched && sampleBlocks.size()!=1)
            throw invalid_argument("Explicit --batch-slots is required for multi-block data.");

        PublicApproximationBounds approximationBounds =
            BuildPublicApproximationBounds(
                N,
                clientDiameterSquared,
                targetExpInput
            );

        double inverseApproxMaxRelativeError = 0.0;
        uint32_t invDegree =
            ChooseInverseDegree(
                approximationBounds.invLower,
                approximationBounds.invUpper,
                1e-3,
                inverseApproxMaxRelativeError
            );

        auto jointLayout = make_unique<ckks_cluster::JointLayout>(
            min(N,size_t(numSlots)), featureDim, numClusters, numSlots,
            approximationBounds.invLower, approximationBounds.invUpper);
        if(groupSize>static_cast<size_t>(numClusters))throw invalid_argument("--group-size exceeds K.");

        cout << "========== Experiment Config ==========" << endl;
        cout << "Dataset name: " << cfg.name << endl;
        cout << "Dataset path: " << cfg.dataPath << endl;
        cout << "Samples N: " << N << endl;
        cout << "Sample blocks: " << sampleBlocks.size() << " | tail samples: " << sampleBlocks.back().count << endl;
        cout << "Feature dimension: " << featureDim << endl;
        cout << "Clusters: " << numClusters << endl;
        cout << "Iterations: " << iter_max << endl;
        cout << "Centroid relaxation: " << relaxation << endl;
        cout << "Weight bootstrap: "
             << (enablePackedWeightBootstrap ? "ON" : "OFF") << endl;
        cout << "Centroid vector bootstrap: "
             << (enablePackedCentroidBootstrap ? "ON" : "OFF") << endl;
        cout << "targetExpInput: " << targetExpInput << endl;
        cout << "publicClipBound: " << publicClipBound << endl;
        cout << "public distance upper bound: "
             << approximationBounds.distanceUpper << endl;
        cout << "client-released diameter squared: "
             << clientDiameterSquared << endl;
        cout << "fixed public gamma: "
             << approximationBounds.gamma << endl;
        cout << "expDegree: " << expDegree << endl;
        cout << "invDegree: " << invDegree << endl;
        cout << "inverse polynomial max relative error (plaintext grid): "
             << inverseApproxMaxRelativeError << endl;

        // -------------------- CKKS Setup --------------------
        CCParams<CryptoContextCKKSRNS> ccParams;

        SecretKeyDist secretKeyDist = UNIFORM_TERNARY;
        ccParams.SetSecretKeyDist(secretKeyDist);
        // 由 OpenFHE 根据安全级别、模数链和乘法深度自动选择合规环维数。
        ccParams.SetSecurityLevel(HEStd_128_classic);
        ccParams.SetBatchSize(numSlots);
        vector<GpuDeviceInfo> selectedGpuDetails;
        vector<int> gpuDevices = SelectGpuDevices(numSlots, cfg.name, selectedGpuDetails);
        if (getenv("HE_STOP_AFTER_GPU_SELECTION") != nullptr) {
            cout << "GPU selection diagnostic completed." << endl;
            return 0;
        }
        ostringstream selectedGpuIds;
        for (size_t i = 0; i < gpuDevices.size(); ++i) {
            if (i != 0) selectedGpuIds << ',';
            selectedGpuIds << gpuDevices[i];
        }
        if (setenv("HE_SELECTED_GPU_IDS", selectedGpuIds.str().c_str(), 1) != 0) {
            throw runtime_error("Failed to restrict FIDESlib GPU initialization.");
        }
        const double availableGpuMiB=PublicFreeGpuMiB(selectedGpuDetails);
        GpuResourceMonitor resourceMonitor(selectedGpuDetails);
        ccParams.SetDevices(vector<int>(gpuDevices));
        ccParams.SetPlaintextAutoload(true);
        ccParams.SetCiphertextAutoload(false);

#if NATIVEINT == 128
        ScalingTechnique rescaleTech = FIXEDAUTO;
        uint32_t dcrtBits = 78;
        uint32_t firstMod = 89;
#else
        ScalingTechnique rescaleTech = FLEXIBLEAUTO;
        uint32_t dcrtBits = 59;
        uint32_t firstMod = 60;
#endif

        ccParams.SetScalingTechnique(rescaleTech);
        ccParams.SetScalingModSize(dcrtBits);
        ccParams.SetFirstModSize(firstMod);

        vector<uint32_t> levelBudget = {4, 4};

        uint32_t levelsAvailableAfterBootstrap = 16;

        uint32_t depth =
            levelsAvailableAfterBootstrap +
            lbcrypto::FHECKKSRNS::GetBootstrapDepth(
                levelBudget, lbcrypto::UNIFORM_TERNARY);

        cout << "Post-bootstrap levels: " << levelsAvailableAfterBootstrap << endl;
        cout << "CKKS multiplicative depth: " << depth << endl;
        ccParams.SetMultiplicativeDepth(depth);

        CryptoContext<DCRTPoly> cc = GenCryptoContext(ccParams);

        // 启用 CKKS 需要的 OpenFHE 功能模块。
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);

        uint32_t ringDim = cc->GetRingDimension();

        if (numSlots > ringDim / 2) {
            cerr << "Configured sparse slots exceed ringDim/2." << endl;
            return 1;
        }

        if (!batched && N > numSlots) {
            cerr << "N > numSlots. Use explicit --batch-slots for sample blocks." << endl;
            return 1;
        }

        if (featureDim > static_cast<int>(numSlots)) {
            cerr << "featureDim > numSlots. Invalid configuration." << endl;
            return 1;
        }

        if (sumSlots > numSlots) {
            cerr << "sumSlots > numSlots. Invalid configuration." << endl;
            return 1;
        }

        cout << "========== CKKS Config ==========" << endl;
        cout << "RingDim: " << ringDim << endl;
        if (gpuDevices.size() == 1) {
            cout << "FIDESlib CUDA device: " << gpuDevices.front() << endl;
        } else {
            cout << "FIDESlib CUDA devices:";
            for (int device : gpuDevices) {
                cout << " " << device;
            }
            cout << endl;
        }
        cout << "Active sparse slots: " << numSlots << endl;
        cout << "Maximum slots from ring: " << ringDim / 2 << endl;
        cout << "sumSlots for rotate-sum: " << sumSlots << endl;

        int cudaDriver=0;
        if(cuDriverGetVersion(&cudaDriver)!=CUDA_SUCCESS)throw runtime_error("Cannot read CUDA driver version.");
        ostringstream fingerprint;
        fingerprint << "ring" << ringDim << ";slots" << numSlots << ";depth" << depth
                    << ";scale" << dcrtBits << ";first" << firstMod << ";inv" << invDegree
                    << ";driver" << cudaDriver << ";alpha" << relaxation
                    << ";fides" << Sha256File(fs::path(HE_FIDES_PREFIX)/"lib/fideslib.a");
        fingerprint << setprecision(17) << ";modelpipeline-v5;N" << N << ";D" << featureDim << ";K" << numClusters
                    << ";lower" << jointLayout->inverseLower << ";upper" << jointLayout->inverseUpper
                    << ";expDegree" << expDegree << ";gamma" << approximationBounds.gamma
                    << ";expLower" << approximationBounds.expLower << ";expUpper" << approximationBounds.expUpper
                    << ";binary" << Sha256File("/proc/self/exe") << ";omp" << omp_get_max_threads();
        cpu_set_t affinity;CPU_ZERO(&affinity);
        if(sched_getaffinity(0,sizeof(affinity),&affinity)!=0)throw runtime_error("Cannot bind profile to CPU affinity.");
        fingerprint << ";affinity";
        for(int cpu=0;cpu<CPU_SETSIZE;++cpu)if(CPU_ISSET(cpu,&affinity))fingerprint << cpu << ':';
        for(const auto* variable:{"OMP_PROC_BIND","OMP_PLACES","OMP_DYNAMIC"}) {
            const char* value=getenv(variable);
            string setting=value?value:"unset";
            if(setting.find_first_of(",\n\r")!=string::npos)throw runtime_error("Unsupported OpenMP profile setting.");
            fingerprint << ';' << variable << '=' << setting;
        }
        for(const auto& device:selectedGpuDetails) fingerprint << ';' << device.uuid;
        if(!options.layoutProfile.empty()) {
            fs::copy_file(options.layoutProfile,runDir/"layout_profile_used.csv");
            auto profile=ckks_cluster::CostProfile::Read((runDir/"layout_profile_used.csv").string(),fingerprint.str());
            if(options.calibrateLayout==2&&profile.pipeline)
                throw runtime_error("Selected calibration requires the primitive-only prices file, not a merged profile.");
            if(!profile.pipeline&&options.calibrateLayout!=2)throw runtime_error("Recalibrate a pipeline-v5 profile; primitive-only auto is disabled.");
            auto candidates=ckks_cluster::PredictLayouts(*jointLayout,profile,relaxation,ringDim,gpuDevices.size(),availableGpuMiB);
            size_t selected=candidates.size();
            if(normalization=="auto")selected=ckks_cluster::ChooseLayout(candidates);
            else for(size_t i=0;i<candidates.size();++i)
                if(candidates[i].mode==normalization && (normalization!="grouped" || candidates[i].groupSize==groupSize))selected=i;
            if(selected==candidates.size()||!candidates[selected].feasible)
                throw runtime_error("Requested layout is not a feasible calibrated candidate.");
            normalization=candidates[selected].mode;groupSize=candidates[selected].groupSize;
            predictedCentroidSeconds=candidates[selected].seconds;
            ckks_cluster::WriteLayoutCandidates((runDir/"layout_candidates.csv").string(),candidates,selected);
        }else if(normalization=="grouped") {
            auto candidate=ckks_cluster::BuildLayoutCandidate(*jointLayout,normalization,groupSize,relaxation,ringDim,gpuDevices.size(),availableGpuMiB);
            if(!candidate.feasible)throw runtime_error("Grouped layout exceeds public VRAM budget.");
        }else groupSize=normalization=="joint"?numClusters:1;
        {
            ofstream decision(runDir/"layout_decision.csv");
            decision << "requested,selected,group_size,N,D,K,slots,ring_dim,depth,inv_degree,available_mib_per_gpu,predicted_centroid_seconds_per_round,selected_before_feature_encryption,profile_sha256\n";
            decision << setprecision(17) << options.normalization << ',' << normalization << ',' << groupSize
                     << ',' << N << ',' << featureDim << ',' << numClusters << ',' << numSlots << ',' << ringDim
                     << ',' << depth << ',' << invDegree << ',' << availableGpuMiB << ',' << predictedCentroidSeconds
                     << ",1," << (options.layoutProfile.empty()?"none":Sha256File(runDir/"layout_profile_used.csv")) << '\n';
            decision.flush();if(!decision)throw runtime_error("Failed writing public layout decision.");
        }
        cout << "Layout selected before encryption: " << normalization << " group_size=" << groupSize << endl;
        // 配置 CKKS bootstrap 参数。
        cc->EvalBootstrapSetup(levelBudget, {0, 0}, numSlots);

        auto keyPair = cc->KeyGen();

        if (!keyPair.publicKey || !keyPair.secretKey) {
            cerr << "Key generation failed." << endl;
            return 1;
        }

        // 生成乘法、旋转和自举所需的辅助密钥。
        cc->EvalMultKeyGen(keyPair.secretKey);

        vector<int32_t> rotationIndices =
            GetRotationIndicesForEncryptedCentroids(
                sumSlots,
                featureDim * numClusters
            );

        cc->EvalRotateKeyGen(keyPair.secretKey, rotationIndices);

        cc->EvalBootstrapKeyGen(keyPair.secretKey, numSlots);
        cc->LoadContext(keyPair.publicKey);

        cout << "Key generation completed." << endl;
        cout << "Rotation key count: "
             << rotationIndices.size() << endl;

        if (std::getenv("HE_STOP_AFTER_KEY_LOAD") != nullptr) {
            cout << "GPU key-load diagnostic completed." << endl;
            return 0;
        }

        Plaintext validSlotMask =
            MakeValidSlotMask(cc, sampleBlocks.front().count, numSlots);

        Plaintext slot0Mask =
            MakeSlot0Mask(cc, numSlots);

        int centroidCoordinateCount = featureDim * numClusters;
        vector<Plaintext> centroidCoordinateMasks(centroidCoordinateCount);

        for (int j = 0; j < centroidCoordinateCount; j++) {
            centroidCoordinateMasks[j] =
                MakeSingleSlotMask(
                    cc,
                    static_cast<uint32_t>(j),
                    numSlots
                );
        }

        if(options.calibrateLayout) {
            if(options.calibrateLayout==2)fs::copy_file(runDir/"layout_profile_used.csv",runDir/"layout_profile.csv");
            else CalibrateLayoutCosts(cc,keyPair.publicKey,*jointLayout,validSlotMask,slot0Mask,
                                 invDegree,relaxation,fingerprint.str(),runDir/"layout_profile.csv");
            if(options.calibrateLayout==2)CalibratePublicUpdatePipelines(cc,keyPair.publicKey,*jointLayout,validSlotMask,slot0Mask,
                                 invDegree,relaxation,fingerprint.str(),runDir/"layout_profile.csv",
                                 approximationBounds,expDegree,centroidCoordinateMasks,normalization,groupSize);
            auto report=resourceMonitor.Stop();
            WriteGpuResourceReport((runDir/"calibration_gpu_resources.csv").string(),cfg.name,report,0,0,0);
            cout << "Public synthetic calibration complete; no private feature encryption or training." << endl;
            return 0;
        }
        // -------------------- Packed Feature Encryption --------------------
        auto encryptStart = chrono::high_resolution_clock::now();

        vector<vector<Ciphertext<DCRTPoly>>> featureBlocks;
        vector<Plaintext> blockMasks;
        featureBlocks.reserve(sampleBlocks.size());blockMasks.reserve(sampleBlocks.size());
        for(const auto& block:sampleBlocks) {
            featureBlocks.push_back(EncryptFeaturesPacked(cc,keyPair.publicKey,data,numSlots,featureDim,block.offset,block.count));
            if(block.count==sampleBlocks.front().count) blockMasks.push_back(validSlotMask);
            else blockMasks.push_back(MakeValidSlotMask(cc,block.count,numSlots));
        }
        const auto& encFeatures=featureBlocks.front();
        {
            ofstream out(runDir/"sample_blocks.csv");
            if(!out)throw runtime_error("Cannot create sample_blocks.csv.");
            out<<"block,offset,samples,physical_slots,sum_slots,total_samples\n";
            for(size_t b=0;b<sampleBlocks.size();++b)out<<b<<','<<sampleBlocks[b].offset<<','<<sampleBlocks[b].count<<','<<numSlots
                <<','<<NextPowerOfTwo(sampleBlocks[b].count)<<','<<N<<'\n';
            out.flush();if(!out)throw runtime_error("Failed writing sample_blocks.csv.");
        }

        auto encryptEnd = chrono::high_resolution_clock::now();

        double encryptSeconds =
            chrono::duration<double>(encryptEnd - encryptStart).count();

        cout << "Feature packing encryption completed." << endl;
        cout << "Number of feature ciphertexts: "
             << featureBlocks.size()*encFeatures.size() << endl;
        cout << "Encryption time: "
             << encryptSeconds << " seconds" << endl;

        // -------------------- Centroid Initialization --------------------
        vector<vector<double>> centroids(
            numClusters,
            vector<double>(featureDim, 0.0)
        );

        const vector<size_t> initialIndices = init_centroids_experiment(
            data, centroids, numClusters, cfg.initMode, options.seed
        );

        RequireInitialCentroidsFromSamples(data, centroids);

        // 客户端加密初始质心；服务端迭代阶段只接触该密文状态。
        Ciphertext<DCRTPoly> encryptedCentroids;
        vector<Ciphertext<DCRTPoly>> perClusterCentroids;
        if (perClusterState) {
            perClusterCentroids = EncryptCentroidsPerCluster(
                cc, keyPair.publicKey, centroids, numSlots, featureDim, numClusters);
        } else {
            encryptedCentroids = EncryptCentroidsPacked(
                cc, keyPair.publicKey, centroids, numSlots, featureDim, numClusters);
        }

        // -------------------- Plaintext Baseline --------------------
        cout << endl;
        cout << "========== Plaintext Baseline ==========" << endl;

        vector<vector<double>> ptCentroids = centroids;
        vector<int> ptLabels;
        vector<PlainRoundBounds> plainBounds;

        auto ptStart = chrono::high_resolution_clock::now();

        plaintext_gaussian_soft_kmeans_bounded(
            data,
            ptCentroids,
            ptLabels,
            featureDim,
            numClusters,
            iter_max,
            approximationBounds.gamma,
            relaxation,
            approximationBounds,
            plainBounds
        );

        auto ptEnd = chrono::high_resolution_clock::now();
        double ptSeconds =
            chrono::duration<double>(ptEnd - ptStart).count();

        double ptAcc = 0.0;

        if (trueLabels.size() == ptLabels.size()) {
            ptAcc =
                clustering_accuracy(
                    ptLabels,
                    trueLabels,
                    numClusters
                );
        }

        double ptSSE =
            compute_inertia(
                data,
                ptCentroids,
                ptLabels,
                featureDim
            );

        {
            ofstream out(runDir / "plaintext_bounds.csv");
            if (!out) throw runtime_error("Cannot create plaintext_bounds.csv.");
            out << "iteration,cluster,min_distance_sq,max_distance_sq,sum_weight,exp_upper,inv_lower,inv_upper\n";
            out << setprecision(17);
            for (const auto& row : plainBounds) {
                for (size_t k = 0; k < row.sumWeights.size(); ++k)
                    out << row.iteration << ',' << k << ',' << row.minDistance << ','
                        << row.maxDistance << ',' << row.sumWeights[k] << ','
                        << approximationBounds.expUpper << ',' << approximationBounds.invLower
                        << ',' << approximationBounds.invUpper << '\n';
            }
            out.flush();
            if (!out) throw runtime_error("Failed writing plaintext_bounds.csv.");
        }

        cout << "Plaintext baseline completed." << endl;
        {
            ofstream out(runDir/"plaintext_assignments.csv");
            if(!out)throw runtime_error("Cannot create plaintext_assignments.csv.");
            out<<"SampleID,ClusterID\n";
            for(size_t i=0;i<ptLabels.size();++i)out<<i<<','<<ptLabels[i]<<'\n';
            out.flush();if(!out)throw runtime_error("Failed writing plaintext assignments.");
        }
        cout << "  Time:       " << ptSeconds << " seconds" << endl;
        cout << "  SSE:        " << ptSSE << endl;
        cout << "  Accuracy:   " << ptAcc * 100.0 << "%" << endl;

        // -------------------- Main Packed Soft K-Means --------------------
        int weightBootstrapCount = 0;
        int centroidBootstrapCount = 0;

        double totalWeightTime = 0.0;
        double totalCentroidTime = 0.0;

        function<double(double)> invFunc = [](double x) -> double {
            return 1.0 / x;
        };

        const double gamma = approximationBounds.gamma;
        const double expLower = approximationBounds.expLower;
        const double expUpper = approximationBounds.expUpper;
        const double invLower = approximationBounds.invLower;
        const double invUpper = approximationBounds.invUpper;

        function<double(double)> expFunc =
            [gamma](double x) -> double {
                return exp(-gamma * x);
            };

        cout << "public exp interval: ["
             << expLower << ", " << expUpper << "]" << endl;
        cout << "public sumW interval: ["
             << approximationBounds.sumWLower << ", "
             << approximationBounds.sumWUpper << "]" << endl;
        cout << "public inverse interval: ["
             << invLower << ", " << invUpper << "]" << endl;

        ckks_cluster::NormalizationStats normalizationStats;
        ofstream normalizationTrace(runDir / "normalization_levels.csv");
        unique_ptr<ckks_cluster::JointFidesBackend> jointBackend;
        vector<ckks_cluster::JointFidesBackend> groupedBackends;
        if (!normalizationTrace) throw runtime_error("Cannot create normalization_levels.csv.");
        normalizationTrace << "iteration,normalization,stage,level,noise_scale_degree\n";
        if (normalization == "joint" || normalization == "grouped") {
            jointBackend = make_unique<ckks_cluster::JointFidesBackend>(
                cc, validSlotMask, slot0Mask, *jointLayout, invFunc, invDegree,
                lbcrypto::GetDepthByDegree(invDegree),
                [cc](const Ciphertext<DCRTPoly>& feature) {
                    EvictReusableFeatureFromGPU(cc, feature);
                }, normalizationTrace, normalization);
            if(normalization=="grouped") {
                groupedBackends.reserve((numClusters+groupSize-1)/groupSize);
                for(size_t first=0;first<static_cast<size_t>(numClusters);first+=groupSize) {
                    ckks_cluster::JointLayout local(N,featureDim,std::min(groupSize,size_t(numClusters)-first),
                                                   numSlots,invLower,invUpper);
                    groupedBackends.emplace_back(cc,validSlotMask,slot0Mask,local,invFunc,invDegree,
                        lbcrypto::GetDepthByDegree(invDegree),
                        [cc](const Ciphertext<DCRTPoly>& feature){EvictReusableFeatureFromGPU(cc,feature);},
                        normalizationTrace,"grouped","g"+to_string(first/groupSize)+"_");
                }
            }
        }
        cc->Synchronize();
        auto kmeansStart = chrono::high_resolution_clock::now();

        for (int iter = 0; iter < iter_max; iter++) {
            cout << endl;
            cout << "========== " << (perClusterState ? "Per-cluster" : "Packed")
                 << " Iteration " << iter << " ==========" << endl;

            auto iterStart = chrono::high_resolution_clock::now();

            Ciphertext<DCRTPoly> newEncryptedCentroids;
            double weightTime=0,centroidTime=0;
            if(batched) {
                jointBackend->setIteration(iter);
                normalizationTrace<<iter<<",joint,input,"<<encryptedCentroids->GetLevel()<<','<<encryptedCentroids->GetNoiseScaleDeg()<<'\n';
                ckks_cluster::BlockSums<ckks_cluster::JointFidesBackend> sums;
                for(size_t b=0;b<sampleBlocks.size();++b) {
                    const auto& block=sampleBlocks[b];
                    ckks_cluster::JointLayout local(block.count,featureDim,numClusters,numSlots,invLower,invUpper);
                    jointBackend->setSampleMask(blockMasks[b]);
                    auto begin=chrono::high_resolution_clock::now();
                    auto weights=ComputePackedWeights(cc,featureBlocks[b],encryptedCentroids,nullptr,centroidCoordinateMasks,
                        static_cast<uint32_t>(local.sumSlots),expFunc,expLower,expUpper,expDegree,
                        enablePackedWeightBootstrap,weightBootstrapCount,featureDim,numClusters);
                    cc->Synchronize();
                    auto split=chrono::high_resolution_clock::now();
                    weightTime+=chrono::duration<double>(split-begin).count();
                    ckks_cluster::AccumulateSampleBlock(*jointBackend,featureBlocks[b],weights,local,sums,normalizationStats);
                    jointBackend->observe(("b"+to_string(b)+"_numerator").c_str(),sums.numerator);
                    jointBackend->observe(("b"+to_string(b)+"_denominator").c_str(),sums.denominator);
                    cc->Synchronize();
                    centroidTime+=chrono::duration<double>(chrono::high_resolution_clock::now()-split).count();
                    // weights and intermediates die here; only raw global sums and CPU feature blocks persist.
                    cout<<"  Block "<<b+1<<'/'<<sampleBlocks.size()<<" accumulated ("<<block.count<<" samples)."<<endl;
                }
                auto finish=chrono::high_resolution_clock::now();
                newEncryptedCentroids=ckks_cluster::FinishSampleBlocks(*jointBackend,sums,N,*jointLayout,encryptedCentroids,
                    relaxation,enablePackedCentroidBootstrap,normalizationStats);
                cc->Synchronize();
                centroidTime+=chrono::duration<double>(chrono::high_resolution_clock::now()-finish).count();
                totalWeightTime+=weightTime;totalCentroidTime+=centroidTime;
                centroidBootstrapCount=static_cast<int>(normalizationStats.centroidBootstraps);
            } else {
            // ---- Weight Computation ----
            auto weightStart = chrono::high_resolution_clock::now();

            vector<Ciphertext<DCRTPoly>> encPackedWeights =
                ComputePackedWeights(
                    cc,
                    encFeatures,
                    encryptedCentroids,
                    perClusterState ? &perClusterCentroids : nullptr,
                    centroidCoordinateMasks,
                    sumSlots,
                    expFunc,
                    expLower,
                    expUpper,
                    expDegree,
                    enablePackedWeightBootstrap,
                    weightBootstrapCount,
                    featureDim,
                    numClusters
                );

            cc->Synchronize();
            auto weightEnd = chrono::high_resolution_clock::now();
            weightTime =
                chrono::duration<double>(weightEnd - weightStart).count();
            totalWeightTime += weightTime;

            // ---- Centroid Update ----
            auto centroidStart = chrono::high_resolution_clock::now();

            const auto& traceInput = perClusterState ? perClusterCentroids.front() : encryptedCentroids;
            normalizationTrace << iter << ',' << normalization << ",input,"
                << traceInput->GetLevel() << ',' << traceInput->GetNoiseScaleDeg() << '\n';
            if (perClusterState) {
                perClusterCentroids = UpdateCentroidsPerCluster(
                    cc, encFeatures, encPackedWeights, perClusterCentroids, validSlotMask, slot0Mask, N,
                    invFunc, invLower, invUpper, invDegree, relaxation, enablePackedCentroidBootstrap,
                    centroidBootstrapCount, featureDim, numClusters, normalizationStats);
                const auto& traceOutput = perClusterCentroids.front();
                normalizationTrace << iter << ",legacy,output," << traceOutput->GetLevel() << ','
                    << traceOutput->GetNoiseScaleDeg() << '\n';
            } else if (normalization == "grouped") {
                jointBackend->setIteration(iter);
                for(auto& backend:groupedBackends)backend.setIteration(iter);
                newEncryptedCentroids=ckks_cluster::GroupedCentroidUpdate(
                    *jointBackend,groupedBackends,encFeatures,encPackedWeights,encryptedCentroids,
                    *jointLayout,groupSize,relaxation,enablePackedCentroidBootstrap,normalizationStats);
                centroidBootstrapCount=static_cast<int>(normalizationStats.centroidBootstraps);
            } else if (normalization == "joint") {
                jointBackend->setIteration(iter);
                newEncryptedCentroids = ckks_cluster::UpdateCentroidsJoint(
                    *jointBackend, encFeatures, encPackedWeights, encryptedCentroids,
                    *jointLayout, relaxation, enablePackedCentroidBootstrap,
                    normalizationStats);
                centroidBootstrapCount = static_cast<int>(normalizationStats.centroidBootstraps);
            } else {
                newEncryptedCentroids = UpdateCentroidsPackedVectorBootstrap(
                    cc,
                    encFeatures,
                    encPackedWeights,
                    encryptedCentroids,
                    validSlotMask,
                    slot0Mask,
                    N,
                    invFunc,
                    invLower,
                    invUpper,
                    invDegree,
                    relaxation,
                    enablePackedCentroidBootstrap,
                    centroidBootstrapCount,
                    featureDim,
                    numClusters,
                    normalizationStats
                );
                normalizationTrace << iter << ",legacy,output,"
                    << newEncryptedCentroids->GetLevel() << ','
                    << newEncryptedCentroids->GetNoiseScaleDeg() << '\n';
            }
            if (!normalizationTrace) throw runtime_error("Failed writing normalization_levels.csv.");

            cc->Synchronize();
            auto centroidEnd = chrono::high_resolution_clock::now();
            centroidTime =
                chrono::duration<double>(centroidEnd - centroidStart).count();
            totalCentroidTime += centroidTime;

            }
            auto iterEnd = chrono::high_resolution_clock::now();
            double iterTime =
                chrono::duration<double>(iterEnd - iterStart).count();

            if (!perClusterState) encryptedCentroids = std::move(newEncryptedCentroids);

            cout << "  [Timing] Weight: " << weightTime
                 << "s | Centroid: " << centroidTime
                 << "s | Iter total: " << iterTime << "s" << endl;
        }

        auto kmeansEnd = chrono::high_resolution_clock::now();

        double kmeansSeconds =
            chrono::duration<double>(kmeansEnd - kmeansStart).count();
        normalizationTrace.flush();
        if (!normalizationTrace) throw runtime_error("Failed flushing normalization_levels.csv.");

        // 客户端边界：训练期间不解密，全部固定轮次结束后才恢复最终质心。
        centroids = perClusterState
            ? DecryptCentroidsPerCluster(
                cc, keyPair.secretKey, perClusterCentroids, featureDim, numClusters)
            : DecryptCentroidsPacked(
                cc, keyPair.secretKey, encryptedCentroids, featureDim, numClusters);

        double centroidMaxAbs = 0.0;
        double centroidSquareError = 0.0;
        size_t centroidCoordinates = 0;
        for (int k = 0; k < numClusters; ++k) {
            for (int j = 0; j < featureDim; ++j) {
                const double difference = centroids[k][j] - ptCentroids[k][j];
                if (!isfinite(difference)) throw runtime_error("Non-finite centroid error.");
                centroidMaxAbs = max(centroidMaxAbs, abs(difference));
                centroidSquareError += difference * difference;
                ++centroidCoordinates;
            }
        }
        const double centroidRMSE = sqrt(centroidSquareError / centroidCoordinates);
        {
            ofstream out(runDir / "centroids.csv");
            if (!out) throw runtime_error("Cannot create centroids.csv.");
            out << "cluster,feature,plaintext,fhe\n" << setprecision(17);
            for (int k = 0; k < numClusters; ++k)
                for (int j = 0; j < featureDim; ++j)
                    out << k << ',' << j << ',' << ptCentroids[k][j] << ','
                        << centroids[k][j] << '\n';
            out.flush();
            if (!out) throw runtime_error("Failed writing centroids.csv.");
        }
        cout << "Centroid max absolute error: " << centroidMaxAbs << endl;
        cout << "Centroid RMSE: " << centroidRMSE << endl;

        print_centroids(
            centroids,
            "Final decrypted centroids:",
            featureDim,
            numClusters
        );

        // -------------------- FHE Distance Based Evaluation --------------------
        // 训练结束后，用加密特征重新计算距离并解密评价 SSE/ACC。
        auto fheEvalStart = chrono::high_resolution_clock::now();

        FHEEvalResult fheEval{{},0,0};
        for(size_t b=0;b<sampleBlocks.size();++b) {
            const auto& block=sampleBlocks[b];
            vector<int> localLabels(trueLabels.begin()+block.offset,trueLabels.begin()+block.offset+block.count);
            auto local=EvaluateByFHEDistances(cc,keyPair.secretKey,featureBlocks[b],encryptedCentroids,
                perClusterState ? &perClusterCentroids : nullptr,
                centroidCoordinateMasks,localLabels,NextPowerOfTwo(block.count),block.count,featureDim,numClusters);
            fheEval.labels.insert(fheEval.labels.end(),local.labels.begin(),local.labels.end());
            fheEval.sse+=local.sse;
        }
        fheEval.acc=clustering_accuracy(fheEval.labels,trueLabels,numClusters);

        cc->Synchronize();
        auto fheEvalEnd = chrono::high_resolution_clock::now();

        double fheEvalSeconds =
            chrono::duration<double>(fheEvalEnd - fheEvalStart).count();

        vector<int> labels = fheEval.labels;
        double acc = fheEval.acc;
        double finalSSE = fheEval.sse;
        if (!isfinite(acc) || !isfinite(finalSSE) || !isfinite(ptSSE) ||
            !isfinite(ptAcc) || !isfinite(centroidMaxAbs) || !isfinite(centroidRMSE))
            throw runtime_error("Non-finite experiment metric.");

        const string outputPath = (runDir / "clusters.csv").string();

        write_csv(
            outputPath,
            centroids,
            labels,
            featureDim
        );

        const GpuResourceReport resourceReport = resourceMonitor.Stop();
        auto programEnd = chrono::high_resolution_clock::now();

        double totalSeconds =
            chrono::duration<double>(programEnd - programStart).count();

        cout << endl;
        cout << "========== Final Results ==========" << endl;
        cout << "Dataset: " << cfg.name << endl;
        cout << "--- Encrypted (FHE distance evaluation) ---" << endl;
        cout << "  FHE-distance SSE:    " << finalSSE << endl;
        cout << "  FHE-distance Acc:    " << acc * 100.0 << "%" << endl;
        cout << "  FHE eval. time:      " << fheEvalSeconds << " seconds" << endl;
        cout << "  Weight bootstrap:    " << weightBootstrapCount << endl;
        cout << "  Centroid bootstrap:  " << centroidBootstrapCount << endl;
        cout << "  Normalization mode:  " << normalization << endl;
        cout << "  Inverse evaluations: " << normalizationStats.inverseEvaluations << endl;
        cout << "  Normalization mults: " << normalizationStats.normalizationMults << endl;
        cout << "  Weight comp. time:   " << totalWeightTime << " seconds" << endl;
        cout << "  Centroid upd. time:  " << totalCentroidTime << " seconds" << endl;
        cout << "  KMeans total time:   " << kmeansSeconds << " seconds ("
             << kmeansSeconds / 60.0 << " min)" << endl;
        cout << "--- Plaintext Baseline ---" << endl;
        cout << "  SSE:                 " << ptSSE << endl;
        cout << "  Accuracy:            " << ptAcc * 100.0 << "%" << endl;
        cout << "  Time:                " << ptSeconds << " seconds" << endl;
        cout << "--- Summary ---" << endl;
        cout << "  SSE ratio (fhe/pt):  " << finalSSE / max(ptSSE, 1e-12) << endl;
        cout << "  Acc diff (fhe-pt):   " << (acc - ptAcc) * 100.0 << " pp" << endl;
        cout << "  Encrypted/plaintext training time ratio (slowdown): "
             << kmeansSeconds / max(ptSeconds, 1e-12) << "x" << endl;
        cout << "  Total Runtime:       " << totalSeconds << " seconds ("
             << totalSeconds / 60.0 << " min | "
             << totalSeconds / 3600.0 << " hours)" << endl;
        PrintGpuResourceReport(cout, resourceReport);
        const string performancePath = (runDir / "gpu_resources.csv").string();
        if (WriteGpuResourceReport(performancePath, cfg.name, resourceReport,
                                   totalSeconds, kmeansSeconds, fheEvalSeconds)) {
            cout << "Performance results written to " << performancePath << endl;
        } else {
            throw runtime_error("Could not write performance results to " + performancePath);
        }

        {
            ofstream out(runDir / "run_metrics.csv");
            rusage usage{};
            if(getrusage(RUSAGE_SELF,&usage)!=0)throw runtime_error("Cannot read host peak RSS.");
            if (!out) throw runtime_error("Cannot create run_metrics.csv.");
            out << "dataset,init_mode,seed,initial_indices,samples,features,clusters,iterations,"
                   "relaxation,gamma,exp_degree,inv_degree,slots,ring_dim,cuda_devices,"
                   "plaintext_sse,fhe_sse,plaintext_acc_pct,fhe_acc_pct,centroid_max_abs,"
                   "centroid_rmse,training_seconds,total_seconds,fhe_eval_seconds,"
                   "weight_bootstraps,centroid_bootstraps,process_vram_peak_sampled_mib,"
                   "memory_samples,failed_gpu_queries,normalization,inverse_evaluations,"
                   "normalization_mults,weighted_feature_mults,normalization_plaintext_mults,"
                   "normalization_rotations,normalization_additions,padding_additions,"
                   "normalization_scalar_mults,normalization_requested,group_size,centroid_update_seconds,"
                   "predicted_centroid_seconds_per_round,layout_selected_before_encryption,sample_blocks,batch_slots,tail_samples,host_peak_rss_mib,centroid_layout,centroid_state_ciphertexts\n";
            ostringstream indices, devices;
            for (size_t i = 0; i < initialIndices.size(); ++i) {
                if (i) indices << ';';
                indices << initialIndices[i];
            }
            for (size_t i = 0; i < gpuDevices.size(); ++i) {
                if (i) devices << ';';
                devices << gpuDevices[i];
            }
            out << setprecision(17) << cfg.name << ',' << cfg.initMode << ','
                << options.seed << ',' << indices.str() << ',' << N << ','
                << featureDim << ',' << numClusters << ',' << iter_max << ','
                << relaxation << ',' << approximationBounds.gamma << ','
                << expDegree << ',' << invDegree << ',' << numSlots << ',' << ringDim
                << ',' << devices.str() << ',' << ptSSE << ',' << finalSSE << ','
                << ptAcc * 100.0 << ',' << acc * 100.0 << ',' << centroidMaxAbs
                << ',' << centroidRMSE << ',' << kmeansSeconds << ',' << totalSeconds
                << ',' << fheEvalSeconds << ',' << weightBootstrapCount << ','
                << centroidBootstrapCount << ',' << resourceReport.peakCombinedProcessMiB
                << ',' << resourceReport.memorySamples << ',' << resourceReport.failedQueries
                << ',' << normalization << ',' << normalizationStats.inverseEvaluations
                << ',' << normalizationStats.normalizationMults << ',' << normalizationStats.weightedFeatureMults
                << ',' << normalizationStats.plaintextMults << ',' << normalizationStats.rotations
                << ',' << normalizationStats.additions << ',' << normalizationStats.paddingAdditions
                << ',' << normalizationStats.scalarMults << ',' << options.normalization << ',' << groupSize
                << ',' << totalCentroidTime << ',' << predictedCentroidSeconds << ",1," << sampleBlocks.size() << ',' << options.batchSlots << ',' << sampleBlocks.back().count << ',' << usage.ru_maxrss/1024.0
                << ',' << options.centroidLayout << ',' << (perClusterState ? numClusters : 1) << '\n';
            out.flush();
            if (!out) throw runtime_error("Failed writing run_metrics.csv.");
        }
        {
            ofstream out(runDir / "hashes.csv");
            if (!out) throw runtime_error("Cannot create hashes.csv.");
            out << "file,sha256\n";
            for (const char* name : {"main.cpp", "kmeans.cpp", "kmeans.h",
                                     "joint_normalization.h", "joint_normalization_fides.h", "sample_blocks.h",
                                     "layout_cost.h", "layout_calibration_fides.h", "compare_layouts.py", "calibrate_layouts.py",
                                     "gpu_metrics.cpp", "gpu_metrics.h", "CMakeLists.txt",
                                     "run_matrix.py", "compare_normalization.py",
                                     "validate_auto.sh", "validate_dual_small.sh"}) {
                out << name << ',' << Sha256File(fs::path(HE_SOURCE_DIR) / name) << '\n';
            }
            if(!options.layoutProfile.empty()) out << "layout_profile_used.csv," << Sha256File(runDir/"layout_profile_used.csv") << '\n';
            out << cfg.name << "_data," << Sha256File(cfg.dataPath) << '\n';
            out << "heaan_kmeans_gpu," << Sha256File(fs::path(HE_SOURCE_DIR) /
                                                      "build/heaan_kmeans_gpu") << '\n';
            out.flush();
            if (!out) throw runtime_error("Failed writing hashes.csv.");
        }
        cout << "Run metrics written to " << (runDir / "run_metrics.csv") << endl;
        cout.flush(); cerr.flush();
        if (!runLog->good()) throw runtime_error("Failed writing run.log.");

        // -------------------- Cleanup --------------------
        return 0;
    }
    catch (const lbcrypto::OpenFHEException& e) {
        cerr << "OpenFHEException: "
             << e.what() << endl;
        return 1;
    }
    catch (const exception& e) {
        cerr << "std::exception: "
             << e.what() << endl;
        return 1;
    }
    catch (...) {
        cerr << "Unknown exception occurred." << endl;
        return 1;
    }
}
