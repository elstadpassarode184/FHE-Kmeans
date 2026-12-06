// Modified: 2026-10-03 Asia/Shanghai - add reproducible unsupervised centroid initialization.
#pragma once

#include <vector>
#include <string>
#include <cstdint>
#include <cstddef>

using namespace std;

// -------------------- Global Algorithm Constants --------------------
const double BETA = 2.0;
const double CONV_THRESH = 1e-3;

// -------------------- Dataset Config --------------------
struct DatasetConfig {
    string name;
    string dataPath;

    bool hasHeader = false;
    bool labelInLastColumn = true;

    char delimiter = ',';

    int featureDim = 0;
    int numClusters = 0;

    bool doStandardize = true;

    // 训练只允许无监督初始化；by_label_first 会在调度层自动降级为 uniform。
    string initMode = "uniform"; // uniform, first_k, random, kmeans++
};

// -------------------- Dataset Container --------------------
struct Dataset {
    vector<vector<double>> X;
    vector<int> y;

    int featureDim = 0;
    int numClusters = 0;

    string name;
};

// -------------------- Data Loading --------------------
Dataset load_dataset_csv(const DatasetConfig& cfg);

vector<vector<double>> load_csv(const string& filename);

// -------------------- Preprocessing --------------------
void standardize(vector<vector<double>>& data,
                 int featureDim);

// -------------------- Distance --------------------
double dist_squared(const vector<double>& x,
                    const vector<double>& y,
                    int featureDim);

// -------------------- Centroid Initialization --------------------
void init_centroids_uniform(const vector<vector<double>>& data,
                            vector<vector<double>>& centroids,
                            int numClusters);

void init_centroids_first_k(const vector<vector<double>>& data,
                            vector<vector<double>>& centroids,
                            int numClusters);

void init_centroids(const vector<vector<double>>& data,
                    vector<vector<double>>& centroids,
                    const DatasetConfig& cfg);

vector<size_t> init_centroids_experiment(const vector<vector<double>>& data,
                                         vector<vector<double>>& centroids,
                                         int numClusters, const string& mode,
                                         uint64_t seed);

// -------------------- Plain Soft K-Means Utilities --------------------
vector<double> compute_soft_weights(const vector<double>& dists_sq,
                                    int numClusters);

// 原始 soft k-means：w = exp(-BETA * sqrt(dist_squared))
void soft_kmeans(const vector<vector<double>>& data,
                 vector<vector<double>>& centroids,
                 vector<int>& labels,
                 int featureDim,
                 int numClusters,
                 int iterMax);

// Gaussian soft k-means：w = exp(-gamma * dist_squared)
void soft_kmeans_gaussian_plain(const vector<vector<double>>& data,
                                vector<vector<double>>& centroids,
                                vector<int>& labels,
                                int featureDim,
                                int numClusters,
                                int iterMax,
                                double gamma);

// -------------------- Metrics --------------------
double compute_inertia(const vector<vector<double>>& data,
                       const vector<vector<double>>& centroids,
                       const vector<int>& labels,
                       int featureDim);

double clustering_accuracy(const vector<int>& predLabels,
                           const vector<int>& trueLabels,
                           int numClusters);

// -------------------- Output --------------------
void write_csv(const string& filename,
               const vector<vector<double>>& centroids,
               const vector<int>& labels,
               int featureDim);

void hard_kmeans_plain(
    const std::vector<std::vector<double>>& data,
    std::vector<std::vector<double>>& centroids,
    std::vector<int>& labels,
    int featureDim,
    int numClusters,
    int iterMax
);
