// Modified: 2026-10-03 Asia/Shanghai - add seeded initialization and truthful output columns.
#include "kmeans.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <map>
#include <cctype>
#include <random>
#include <numeric>
#include <cstdint>

using namespace std;

/*
 * Kmeans.cpp
 * ------------------------------------------------------------
 * 本文件是聚类实验的基础工具模块，主要负责：
 * 1. 读取 CSV 数据集并解析特征和标签；
 * 2. 对特征进行标准化处理；
 * 3. 提供欧氏距离平方、质心初始化、明文 Soft K-Means；
 * 4. 计算 SSE 和 ACC，并输出聚类结果。
 */

// -------------------- Internal Helpers --------------------
// 内部辅助函数：用于字符串清洗、CSV 行切分，以及 ACC 标签匹配中的状态计数。
// 去除字符串首尾空白字符，避免 CSV 中存在空格或换行符导致解析错误。
static string trim(const string& s) {
    size_t start = 0;
    while (start < s.size() &&
           std::isspace(static_cast<unsigned char>(s[start]))) {
        start++;
    }

    size_t end = s.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        end--;
    }

    return s.substr(start, end - start);
}

// 按指定分隔符切分一行 CSV，并自动去除每个字段首尾空白。
static vector<string> split_line(const string& line, char delimiter) {
    vector<string> tokens;
    string token;
    stringstream ss(line);

    while (getline(ss, token, delimiter)) {
        token = trim(token);

        if (!token.empty()) {
            tokens.push_back(token);
        }
    }

    return tokens;
}

// 统计二进制整数中 1 的个数，用于 clustering_accuracy() 的位掩码动态规划。
static int count_bits(int x) {
    int c = 0;

    while (x) {
        c += (x & 1);
        x >>= 1;
    }

    return c;
}

// -------------------- Data Loading --------------------
// 数据读取模块：把 CSV 文件转换为 Dataset，其中 X 存放特征，y 存放真实标签。
/*
 * 根据 DatasetConfig 读取指定数据集。
 * cfg 中定义了数据路径、特征维度、簇数、是否存在表头、标签是否在最后一列等信息。
 *
 * 读取结果：
 * - ds.X：样本特征矩阵，大小为 N x M；
 * - ds.y：真实标签，仅用于最后计算 ACC，不参与主要聚类计算；
 * - ds.featureDim：特征维度 M；
 * - ds.numClusters：簇数 K。
 */
Dataset load_dataset_csv(const DatasetConfig& cfg) {
    Dataset ds;

    ds.name = cfg.name;
    ds.featureDim = cfg.featureDim;
    ds.numClusters = cfg.numClusters;

    if (cfg.featureDim <= 0) {
        throw runtime_error("load_dataset_csv(): featureDim must be positive.");
    }

    if (cfg.numClusters <= 0) {
        throw runtime_error("load_dataset_csv(): numClusters must be positive.");
    }

    ifstream fin(cfg.dataPath);

    if (!fin.is_open()) {
        throw runtime_error("Cannot open dataset file: " + cfg.dataPath);
    }

    string line;
    size_t lineNo = 0;

    if (cfg.hasHeader) {
        getline(fin, line);
        lineNo++;
    }

    // 标签可能是字符串形式，因此使用 map 将原始标签映射为 0,1,2,... 的整数标签。
    map<string, int> labelMap;

    while (getline(fin, line)) {
        lineNo++;

        if (line.empty()) {
            continue;
        }

        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        // 将当前行按分隔符切分为字段。
        vector<string> tokens = split_line(line, cfg.delimiter);

        if (cfg.labelInLastColumn) {
            if (tokens.size() < static_cast<size_t>(cfg.featureDim + 1)) {
                cerr << "Skip line " << lineNo
                     << ": expected at least "
                     << cfg.featureDim + 1
                     << " columns, got "
                     << tokens.size() << endl;
                continue;
            }
        }
        else {
            if (tokens.size() < static_cast<size_t>(cfg.featureDim)) {
                cerr << "Skip line " << lineNo
                     << ": expected at least "
                     << cfg.featureDim
                     << " feature columns, got "
                     << tokens.size() << endl;
                continue;
            }
        }

        vector<double> row(cfg.featureDim, 0.0);

        bool validRow = true;

        for (int j = 0; j < cfg.featureDim; j++) {
            try {
                row[j] = stod(tokens[j]);
            }
            catch (...) {
                cerr << "Skip line " << lineNo
                     << ": invalid numeric feature at column "
                     << j << ": " << tokens[j] << endl;
                validRow = false;
                break;
            }
        }

        if (!validRow) {
            continue;
        }

        ds.X.push_back(row);

        if (cfg.labelInLastColumn) {
            // 标签位于最后一列。这里的标签只保存用于后续评价，不参与距离或质心更新。
            string rawLabel = tokens[cfg.featureDim];

            if (labelMap.find(rawLabel) == labelMap.end()) {
                int mapped = static_cast<int>(labelMap.size());
                labelMap[rawLabel] = mapped;
            }

            ds.y.push_back(labelMap[rawLabel]);
        }
    }

    cout << "Loaded dataset: " << cfg.name << endl;
    cout << "Loaded " << ds.X.size()
         << " samples from " << cfg.dataPath << endl;
    cout << "Feature dimension: " << ds.featureDim << endl;
    cout << "Number of clusters/classes: " << ds.numClusters << endl;

    if (cfg.labelInLastColumn) {
        cout << "Loaded labels: " << ds.y.size() << endl;
        cout << "Detected label types: " << labelMap.size() << endl;
    }

    if (ds.X.empty()) {
        throw runtime_error("load_dataset_csv(): loaded empty dataset.");
    }

    return ds;
}


/*
 * 简单 CSV 读取函数：只读取数值型字段。
 * 当前主流程主要使用 load_dataset_csv()，该函数可作为辅助或旧版本接口。
 */
vector<vector<double>> load_csv(const string& filename) {
    vector<vector<double>> data;
    ifstream fin(filename);

    if (!fin.is_open()) {
        cerr << "Cannot open file: " << filename << endl;
        return data;
    }

    string line;
    size_t lineNo = 0;

    while (getline(fin, line)) {
        lineNo++;

        if (line.empty()) {
            continue;
        }

        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        vector<string> tokens = split_line(line, ',');
        vector<double> row;

        for (const string& token : tokens) {
            try {
                row.push_back(stod(token));
            }
            catch (...) {
                cerr << "Skip non-numeric value at line "
                     << lineNo << ": " << token << endl;
            }
        }

        if (!row.empty()) {
            data.push_back(row);
        }
    }

    cout << "Loaded " << data.size()
         << " samples from " << filename << endl;

    return data;
}

// -------------------- Preprocessing --------------------
// 预处理模块：主要执行 z-score 标准化，控制特征尺度和密文计算数值范围。
/*
 * 对每个特征维度执行 z-score 标准化：x = (x - mean) / stddev。
 * 标准化的作用：
 * 1. 避免不同特征量纲不同导致欧氏距离被大尺度特征主导；
 * 2. 控制 CKKS 中距离平方和函数近似的输入范围，提高数值稳定性。
 */
void standardize(vector<vector<double>>& data,
                 int featureDim) {
    size_t n = data.size();

    if (n == 0) {
        cerr << "standardize(): empty data." << endl;
        return;
    }

    if (featureDim <= 0) {
        cerr << "standardize(): invalid featureDim." << endl;
        return;
    }

    const double eps = 1e-12;

    for (int j = 0; j < featureDim; ++j) {
        double mean = 0.0;

        for (size_t i = 0; i < n; ++i) {
            if (data[i].size() <= static_cast<size_t>(j)) {
                throw runtime_error("standardize(): row has insufficient feature dimension.");
            }

            mean += data[i][j];
        }

        mean /= static_cast<double>(n);

        // 计算当前特征维度的方差和标准差。

        double var = 0.0;

        for (size_t i = 0; i < n; ++i) {
            double d = data[i][j] - mean;
            var += d * d;
        }

        var /= static_cast<double>(n);

        double stddev = sqrt(var);

        if (stddev < eps) {
            cerr << "Warning: feature " << j
                 << " has near-zero stddev. Set this feature to 0."
                 << endl;

            for (size_t i = 0; i < n; ++i) {
                data[i][j] = 0.0;
            }

            continue;
        }

        for (size_t i = 0; i < n; ++i) {
            // z-score 标准化，使该维特征均值约为 0、标准差约为 1。
            data[i][j] = (data[i][j] - mean) / stddev;
        }
    }
}

// -------------------- Distance --------------------
// 距离模块：K-Means 使用欧氏距离平方作为样本到质心的距离度量。
/*
 * 计算两个向量在前 featureDim 个维度上的欧氏距离平方：
 * d^2(x, y) = sum_j (x_j - y_j)^2。
 * 密文版本在 main.cpp 的 ComputePackedDistSquared() 中实现。
 */
double dist_squared(const vector<double>& x,
                    const vector<double>& y,
                    int featureDim) {
    if (featureDim <= 0) {
        throw runtime_error("dist_squared(): invalid featureDim.");
    }

    if (x.size() < static_cast<size_t>(featureDim) ||
        y.size() < static_cast<size_t>(featureDim)) {
        throw runtime_error("dist_squared(): vector dimension smaller than featureDim.");
    }

    double sum = 0.0;

    for (int j = 0; j < featureDim; ++j) {
        double d = x[j] - y[j];
        sum += d * d;
    }

    return sum;
}

// -------------------- Centroid Initialization --------------------
// 质心初始化模块：根据 cfg.initMode 选择不同初始质心策略。
/*
 * 均匀初始化：按照数据下标的均匀间隔选取 K 个样本作为初始质心。
 * 该方法不依赖真实标签，更接近无监督聚类设置。
 */
void init_centroids_uniform(const vector<vector<double>>& data,
                            vector<vector<double>>& centroids,
                            int numClusters) {
    size_t n = data.size();

    if (n == 0) {
        cerr << "init_centroids_uniform(): empty data." << endl;
        return;
    }

    if (numClusters <= 0) {
        cerr << "init_centroids_uniform(): invalid numClusters." << endl;
        return;
    }

    int featureDim = static_cast<int>(data[0].size());

    centroids.assign(numClusters, vector<double>(featureDim, 0.0));

    for (int k = 0; k < numClusters; k++) {
        size_t idx = 0;

        if (n >= static_cast<size_t>(numClusters)) {
            idx = static_cast<size_t>(
                (static_cast<double>(k) * static_cast<double>(n)) /
                static_cast<double>(numClusters)
            );

            if (idx >= n) {
                idx = n - 1;
            }
        }
        else {
            idx = static_cast<size_t>(k) % n;
        }

        centroids[k] = data[idx];

        cout << "Initial centroid " << k
             << " uses sample index " << idx << endl;
    }
}

/*
 * first_k 初始化：直接取前 K 个样本作为初始质心。
 * 该方法简单但容易受数据排列顺序影响。
 */
void init_centroids_first_k(const vector<vector<double>>& data,
                            vector<vector<double>>& centroids,
                            int numClusters) {
    size_t n = data.size();

    if (n == 0) {
        cerr << "init_centroids_first_k(): empty data." << endl;
        return;
    }

    if (numClusters <= 0) {
        cerr << "init_centroids_first_k(): invalid numClusters." << endl;
        return;
    }

    int featureDim = static_cast<int>(data[0].size());

    centroids.assign(numClusters, vector<double>(featureDim, 0.0));

    for (int k = 0; k < numClusters; k++) {
        size_t idx = static_cast<size_t>(k) % n;

        centroids[k] = data[idx];

        cout << "Initial centroid " << k
             << " uses sample index " << idx << endl;
    }
}

/*
 * 质心初始化调度函数：根据数据集配置中的 initMode 调用具体初始化方式。
 */
void init_centroids(const vector<vector<double>>& data,
                    vector<vector<double>>& centroids,
                    const DatasetConfig& cfg) {
    if (cfg.initMode == "uniform") {
        init_centroids_uniform(data, centroids, cfg.numClusters);
    }
    else if (cfg.initMode == "first_k") {
        init_centroids_first_k(data, centroids, cfg.numClusters);
    }
    else if (cfg.initMode == "by_label_first") {
        cerr << "initMode=by_label_first is disabled because it leaks ground-truth labels. "
             << "Use uniform initialization instead." << endl;
        init_centroids_uniform(data, centroids, cfg.numClusters);
    }
    else {
        cerr << "Unknown initMode: " << cfg.initMode
             << ". Use uniform initialization." << endl;

        init_centroids_uniform(data, centroids, cfg.numClusters);
    }
}

vector<size_t> init_centroids_experiment(const vector<vector<double>>& data,
                                         vector<vector<double>>& centroids,
                                         int numClusters, const string& mode,
                                         uint64_t seed) {
    const size_t n = data.size();
    if (numClusters <= 0 || n < static_cast<size_t>(numClusters) || data[0].empty()) {
        throw invalid_argument("Need at least K nonempty samples for initialization.");
    }
    for (const auto& row : data) {
        if (row.size() != data[0].size()) throw invalid_argument("Feature dimensions differ.");
    }
    vector<size_t> indices;
    indices.reserve(numClusters);
    mt19937_64 rng(seed);
    if (mode == "uniform") {
        for (int k = 0; k < numClusters; ++k)
            indices.push_back(static_cast<size_t>(k) * n / static_cast<size_t>(numClusters));
    } else if (mode == "first_k") {
        for (int k = 0; k < numClusters; ++k) indices.push_back(static_cast<size_t>(k));
    } else if (mode == "random") {
        vector<size_t> pool(n);
        iota(pool.begin(), pool.end(), 0);
        shuffle(pool.begin(), pool.end(), rng);
        indices.assign(pool.begin(), pool.begin() + numClusters);
    } else if (mode == "kmeans++") {
        uniform_int_distribution<size_t> first(0, n - 1);
        indices.push_back(first(rng));
        vector<bool> used(n, false);
        used[indices.back()] = true;
        vector<double> nearest(n, numeric_limits<double>::infinity());
        while (indices.size() < static_cast<size_t>(numClusters)) {
            const auto& last = data[indices.back()];
            double total = 0.0;
            for (size_t i = 0; i < n; ++i) {
                nearest[i] = min(nearest[i], dist_squared(data[i], last, static_cast<int>(last.size())));
                if (used[i]) nearest[i] = 0.0;
                if (!isfinite(nearest[i]) || nearest[i] < 0.0)
                    throw runtime_error("Invalid K-means++ distance.");
                total += nearest[i];
            }
            size_t choice = n;
            if (total > 0.0 && isfinite(total)) {
                uniform_real_distribution<double> draw(0.0, total);
                const double target = draw(rng);
                double cumulative = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    if (used[i]) continue;
                    cumulative += nearest[i];
                    if (target < cumulative) { choice = i; break; }
                }
                if (choice == n) {
                    for (size_t i = n; i-- > 0;) if (!used[i] && nearest[i] > 0.0) { choice = i; break; }
                }
            }
            if (choice == n) {
                vector<size_t> unused;
                for (size_t i = 0; i < n; ++i) if (!used[i]) unused.push_back(i);
                uniform_int_distribution<size_t> pick(0, unused.size() - 1);
                choice = unused[pick(rng)];
            }
            used[choice] = true;
            indices.push_back(choice);
        }
    } else {
        throw invalid_argument("Unknown initialization mode: " + mode);
    }
    centroids.clear();
    for (size_t k = 0; k < indices.size(); ++k) {
        centroids.push_back(data[indices[k]]);
        cout << "Initial centroid " << k << " uses sample index " << indices[k] << endl;
    }
    return indices;
}

// -------------------- Plain Soft K-Means Utilities --------------------
// 明文 Soft K-Means 工具：用于普通软分配或与密文算法进行基线对比。
/*
 * 计算归一化软权重：w_k = exp(-BETA * sqrt(d_k^2)) / sum_r exp(-BETA * sqrt(d_r^2))。
 * 注意：该函数对应的是普通归一化 soft assignment，
 * 与 main.cpp 中密文流程使用的 Gaussian 权重 exp(-gamma*d^2) 不是同一个版本。
 */
vector<double> compute_soft_weights(const vector<double>& dists_sq,
                                    int numClusters) {
    vector<double> w(numClusters, 0.0);
    double sum = 0.0;

    const double eps = 1e-12;

    if (numClusters <= 0) {
        throw runtime_error("compute_soft_weights(): invalid numClusters.");
    }

    if (dists_sq.size() < static_cast<size_t>(numClusters)) {
        throw runtime_error("compute_soft_weights(): dists_sq size < numClusters.");
    }

    for (int k = 0; k < numClusters; k++) {
        double dist = sqrt(max(0.0, dists_sq[k]));
        w[k] = exp(-BETA * dist);
        sum += w[k];
    }

    if (sum < eps) {
        cerr << "Warning: soft weight sum is too small. Use uniform weights."
             << endl;

        for (int k = 0; k < numClusters; k++) {
            w[k] = 1.0 / static_cast<double>(numClusters);
        }

        return w;
    }

    for (int k = 0; k < numClusters; k++) {
        w[k] /= sum;
    }

    return w;
}

// 原始明文 soft k-means：w = exp(-BETA * sqrt(distance_squared)) / sum。
// 该函数保留为明文软聚类工具，不是当前 main.cpp 中最主要的密文对照基线。
void soft_kmeans(const vector<vector<double>>& data,
                 vector<vector<double>>& centroids,
                 vector<int>& labels,
                 int featureDim,
                 int numClusters,
                 int iterMax) {
    size_t N = data.size();

    if (N == 0) {
        cerr << "soft_kmeans(): empty data." << endl;
        return;
    }

    if (iterMax <= 0) {
        cerr << "soft_kmeans(): iterMax <= 0, reset to 1." << endl;
        iterMax = 1;
    }

    labels.assign(N, 0);

    vector<vector<double>> newCentroids = centroids;
    vector<vector<double>> weights(N, vector<double>(numClusters, 0.0));

    const double eps = 1e-12;

    for (int iter = 0; iter < iterMax; ++iter) {
        cout << "Plain soft-kmeans iteration " << iter << endl;

        for (size_t i = 0; i < N; i++) {
            vector<double> dists(numClusters, 0.0);

            for (int k = 0; k < numClusters; k++) {
                dists[k] = dist_squared(data[i], centroids[k], featureDim);
            }

            weights[i] = compute_soft_weights(dists, numClusters);
        }

        for (int k = 0; k < numClusters; k++) {
            double sumW = 0.0;

            for (size_t i = 0; i < N; i++) {
                sumW += weights[i][k];
            }

            if (sumW < eps) {
                cerr << "Warning: cluster " << k
                     << " has near-zero weight. Keep old centroid."
                     << endl;

                newCentroids[k] = centroids[k];
                continue;
            }

            for (int j = 0; j < featureDim; j++) {
                double sumX = 0.0;

                for (size_t i = 0; i < N; i++) {
                    sumX += weights[i][k] * data[i][j];
                }

                newCentroids[k][j] = sumX / sumW;
            }
        }

        centroids = newCentroids;
    }

    for (size_t i = 0; i < N; i++) {
        vector<double> dists(numClusters, 0.0);

        for (int k = 0; k < numClusters; k++) {
            dists[k] = dist_squared(data[i], centroids[k], featureDim);
        }

        weights[i] = compute_soft_weights(dists, numClusters);
    }

    for (size_t i = 0; i < N; i++) {
        double bestWeight = weights[i][0];
        int best = 0;

        for (int k = 1; k < numClusters; k++) {
            if (weights[i][k] > bestWeight) {
                bestWeight = weights[i][k];
                best = k;
            }
        }

        labels[i] = best;
    }
}

// 明文 Gaussian soft k-means：w = exp(-gamma * distance_squared)。
// 该形式更接近 main.cpp 中的密文权重计算，但这里 gamma 是固定传入的。
void soft_kmeans_gaussian_plain(const vector<vector<double>>& data,
                                vector<vector<double>>& centroids,
                                vector<int>& labels,
                                int featureDim,
                                int numClusters,
                                int iterMax,
                                double gamma) {
    size_t N = data.size();

    if (N == 0) {
        cerr << "soft_kmeans_gaussian_plain(): empty data." << endl;
        return;
    }

    if (iterMax <= 0) {
        cerr << "soft_kmeans_gaussian_plain(): iterMax <= 0, reset to 1."
             << endl;
        iterMax = 1;
    }

    labels.assign(N, 0);

    vector<vector<double>> newCentroids = centroids;
    vector<vector<double>> weights(N, vector<double>(numClusters, 0.0));

    const double eps = 1e-12;

    for (int iter = 0; iter < iterMax; iter++) {
        cout << "Plain Gaussian soft-kmeans iteration "
             << iter << endl;

        for (size_t i = 0; i < N; i++) {
            for (int k = 0; k < numClusters; k++) {
                double d2 = dist_squared(data[i], centroids[k], featureDim);
                weights[i][k] = exp(-gamma * d2);
            }
        }

        for (int k = 0; k < numClusters; k++) {
            double sumW = 0.0;

            for (size_t i = 0; i < N; i++) {
                sumW += weights[i][k];
            }

            if (sumW < eps) {
                cerr << "Warning: Gaussian baseline cluster " << k
                     << " has near-zero total weight. Keep old centroid."
                     << endl;

                newCentroids[k] = centroids[k];
                continue;
            }

            for (int j = 0; j < featureDim; j++) {
                double sumWx = 0.0;

                for (size_t i = 0; i < N; i++) {
                    sumWx += weights[i][k] * data[i][j];
                }

                newCentroids[k][j] = sumWx / sumW;
            }
        }

        centroids = newCentroids;
    }

    for (size_t i = 0; i < N; i++) {
        for (int k = 0; k < numClusters; k++) {
            double d2 = dist_squared(data[i], centroids[k], featureDim);
            weights[i][k] = exp(-gamma * d2);
        }
    }

    for (size_t i = 0; i < N; i++) {
        double bestWeight = weights[i][0];
        int best = 0;

        for (int k = 1; k < numClusters; k++) {
            if (weights[i][k] > bestWeight) {
                bestWeight = weights[i][k];
                best = k;
            }
        }

        labels[i] = best;
    }
}

// -------------------- Metrics --------------------
// 评价指标模块：计算 SSE 和经过最佳标签匹配后的 ACC。
/*
 * 计算 SSE / inertia：所有样本到其所属簇质心的距离平方和。
 * SSE 越小，说明样本整体距离对应质心越近。
 */
double compute_inertia(const vector<vector<double>>& data,
                       const vector<vector<double>>& centroids,
                       const vector<int>& labels,
                       int featureDim) {
    if (data.size() != labels.size()) {
        cerr << "compute_inertia(): data/label size mismatch." << endl;
        return 0.0;
    }

    double sse = 0.0;

    for (size_t i = 0; i < data.size(); i++) {
        int c = labels[i];

        if (c < 0 || c >= static_cast<int>(centroids.size())) {
            continue;
        }

        for (int j = 0; j < featureDim; j++) {
            double d = data[i][j] - centroids[c][j];
            sse += d * d;
        }
    }

    return sse;
}

/*
 * 计算聚类准确率 ACC。
 * 聚类输出的簇编号没有固定语义，因此不能直接比较 predLabels[i] 与 trueLabels[i]。
 * 本函数先构造混淆矩阵，再用位掩码动态规划寻找预测簇到真实类别的最佳一一映射，
 * 最终返回最大匹配准确率。
 */
double clustering_accuracy(const vector<int>& predLabels,
                           const vector<int>& trueLabels,
                           int numClusters) {
    if (predLabels.size() != trueLabels.size() || predLabels.empty()) {
        cerr << "Invalid labels for accuracy computation." << endl;
        return 0.0;
    }

    if (numClusters <= 0) {
        cerr << "clustering_accuracy(): invalid numClusters." << endl;
        return 0.0;
    }

    if (numClusters > 20) {
        cerr << "clustering_accuracy(): numClusters > 20 is not supported by bitmask DP."
             << endl;
        return 0.0;
    }

    // confusion[p][t] 表示预测为簇 p、真实类别为 t 的样本数量。
    vector<vector<int>> confusion(
        numClusters,
        vector<int>(numClusters, 0)
    );

    for (size_t i = 0; i < predLabels.size(); i++) {
        int p = predLabels[i];
        int t = trueLabels[i];

        if (p >= 0 && p < numClusters &&
            t >= 0 && t < numClusters) {
            confusion[p][t]++;
        }
    }

    int totalMasks = 1 << numClusters;
    const int NEG_INF = -1000000000;

    // dp[mask] 表示已经为若干预测簇分配真实标签后，当前状态下最多匹配的样本数。
    vector<int> dp(totalMasks, NEG_INF);
    dp[0] = 0;

    for (int mask = 0; mask < totalMasks; mask++) {
        int clusterIdx = count_bits(mask);

        if (clusterIdx >= numClusters) {
            continue;
        }

        if (dp[mask] <= NEG_INF / 2) {
            continue;
        }

        for (int label = 0; label < numClusters; label++) {
            if ((mask & (1 << label)) == 0) {
                int nextMask = mask | (1 << label);

                dp[nextMask] = max(
                    dp[nextMask],
                    dp[mask] + confusion[clusterIdx][label]
                );
            }
        }
    }

    int bestCorrect = dp[totalMasks - 1];

    return static_cast<double>(bestCorrect) /
           static_cast<double>(predLabels.size());
}

// -------------------- Output --------------------
// 输出模块：把每个样本的聚类编号及对应质心坐标写入 CSV 文件。
/*
 * 输出实验结果。
 * 当前文件中写出的 Feature 列是该样本所属簇的质心坐标，
 * 而不是原始样本特征；如果需要论文绘图统计，可另行输出 SSE、ACC、时间等汇总指标。
 */
void write_csv(const string& filename,
               const vector<vector<double>>& centroids,
               const vector<int>& labels,
               int featureDim) {
    ofstream fout(filename);

    if (!fout.is_open()) {
        throw runtime_error("Cannot write file: " + filename);
    }

    fout << "SampleID,ClusterID";

    for (int j = 0; j < featureDim; j++) {
        fout << ",CentroidFeature" << (j + 1);
    }

    fout << endl;

    for (size_t i = 0; i < labels.size(); i++) {
        int c = labels[i];

        fout << i << "," << c;

        if (c < 0 || c >= static_cast<int>(centroids.size())) {
            cerr << "Invalid cluster id " << c
                 << " for sample " << i << endl;

            for (int j = 0; j < featureDim; j++) {
                fout << ",0";
            }

            fout << endl;
            continue;
        }

        for (int j = 0; j < featureDim; j++) {
            fout << "," << centroids[c][j];
        }

        fout << endl;
    }

    fout.flush();
    if (!fout.good()) throw runtime_error("Failed writing file: " + filename);
    cout << "Results written to " << filename << endl;
}
