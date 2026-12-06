// Modified: 2026-10-11 Asia/Shanghai - shared joint-normalization circuit and public layout checks.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ckks_cluster {

inline void ValidateNormalizationMode(const std::string& mode) {
    if (mode != "legacy" && mode != "joint")
        throw std::invalid_argument("--normalization must be legacy or joint.");
}

struct JointLayout {
    size_t samples, dimensions, clusters, slots, coordinates, sumSlots;
    double inverseLower, inverseUpper, paddingValue;

    JointLayout(size_t n, size_t d, size_t k, size_t s, double lower, double upper)
        : samples(n), dimensions(d), clusters(k), slots(s), coordinates(0),
          sumSlots(1), inverseLower(lower), inverseUpper(upper), paddingValue(0) {
        if (!n || !d || !k || !s || (s & (s - 1)) ||
            s > static_cast<size_t>(std::numeric_limits<int32_t>::max()) || n > s ||
            d > s / k)
            throw std::invalid_argument("Joint normalization requires positive N,D,K, power-of-two slots, N<=slots and K*D<=slots.");
        if (!std::isfinite(lower) || !std::isfinite(upper) || !(lower > 0) || !(upper > lower))
            throw std::invalid_argument("Joint normalization requires a finite positive common inverse interval.");
        coordinates = d * k;
        while (sumSlots < n) sumSlots *= 2;
        // Avoid overflow in (lower+upper)/2.
        paddingValue = lower + (upper - lower) * 0.5;
    }

    std::vector<double> Padding() const {
        std::vector<double> values(slots, paddingValue);
        for (size_t i = 0; i < coordinates; ++i) values[i] = 0;
        return values;
    }
};

struct NormalizationStats {
    uint64_t inverseEvaluations = 0;
    uint64_t normalizationMults = 0;
    uint64_t weightedFeatureMults = 0;
    uint64_t plaintextMults = 0;
    uint64_t rotations = 0;
    uint64_t additions = 0;
    uint64_t paddingAdditions = 0;
    uint64_t scalarMults = 0;
    uint64_t centroidBootstraps = 0;
};

inline void RequireJointInverseBudget(size_t depth, size_t level, size_t scaleDegree,
                                      uint32_t inverseDepth, double relaxation) {
    const size_t reserve = static_cast<size_t>(inverseDepth) + 4 + (relaxation < 1 ? 1 : 0);
    if (!std::isfinite(relaxation) || !(relaxation > 0 && relaxation <= 1) ||
        !scaleDegree || scaleDegree > 2 || level >= depth || depth - level < reserve)
        throw std::runtime_error("Joint normalization has insufficient public level budget or unsupported scale degree; no automatic fallback.");
}

// The exact same sequence is instantiated with FIDESlib and with a slot-vector
// backend in portable tests. No access to decrypted values is required here.
template <class Backend>
typename Backend::Cipher JointCentroidUpdate(
    Backend& ops, const std::vector<typename Backend::Cipher>& features,
    const std::vector<typename Backend::Cipher>& weights,
    const typename Backend::Cipher& oldCentroids, const JointLayout& layout,
    double relaxation, bool bootstrap, NormalizationStats& stats) {
    using Cipher = typename Backend::Cipher;
    if (features.size() != layout.dimensions || weights.size() != layout.clusters ||
        !std::isfinite(relaxation) || !(relaxation > 0 && relaxation <= 1))
        throw std::invalid_argument("Joint normalization input shape or relaxation is invalid.");

    auto add = [&](const Cipher& a, const Cipher& b) {
        ++stats.additions;
        return ops.add(a, b);
    };
    auto rotate = [&](const Cipher& input, int32_t shift) {
        ++stats.rotations;
        return ops.rotate(input, shift);
    };
    auto sum = [&](const Cipher& input) {
        auto result = input;
        for (size_t step = 1; step < layout.sumSlots; step *= 2)
            result = add(result, rotate(result, static_cast<int32_t>(step)));
        return result;
    };
    auto place = [&](const Cipher& scalar, size_t index) {
        auto result = scalar;
        // Only power-of-two rotation keys already used by the legacy path.
        for (size_t bit = 1; index; bit *= 2, index >>= 1)
            if (index & 1) result = rotate(result, -static_cast<int32_t>(bit));
        return result;
    };

    Cipher numerator{}, denominator{};
    for (size_t k = 0; k < layout.clusters; ++k) {
        ++stats.plaintextMults;
        auto maskedWeight = ops.maskSamples(weights[k]);
        auto sumWeight = sum(maskedWeight);
        ++stats.plaintextMults;
        auto denominatorScalar = ops.isolateSlotZero(sumWeight);
        for (size_t j = 0; j < layout.dimensions; ++j) {
            const size_t index = k * layout.dimensions + j;
            auto placedDenominator = place(denominatorScalar, index);
            denominator = index == 0 ? placedDenominator : add(denominator, placedDenominator);

            ++stats.weightedFeatureMults;
            auto weightedFeature = ops.multiply(maskedWeight, features[j]);
            auto sumWeightedFeature = sum(weightedFeature);
            ops.releaseFeature(features[j]);
            ++stats.plaintextMults;
            auto placedNumerator = place(ops.isolateSlotZero(sumWeightedFeature), index);
            numerator = index == 0 ? placedNumerator : add(numerator, placedNumerator);
        }
    }
    if (layout.coordinates < layout.slots) {
        denominator = ops.addPadding(denominator);
        ++stats.paddingAdditions;
    }
    ops.observe("numerator", numerator);
    ops.observe("denominator", denominator);
    // Check public metadata before the high-degree polynomial, without trying
    // to test private denominators in plaintext or silently changing the mode.
    ops.requireInverseBudget(denominator, relaxation);
    ++stats.inverseEvaluations;
    auto inverse = ops.inverse(denominator);
    ops.observe("inverse", inverse);
    ++stats.normalizationMults;
    auto centroids = ops.multiply(numerator, inverse);
    // Explicitly suppress unused coordinates, including numerical mask residue.
    ++stats.plaintextMults;
    centroids = ops.maskCoordinates(centroids);
    ops.observe("normalized", centroids);
    if (relaxation < 1) {
        stats.scalarMults += 2;
        centroids = add(ops.scale(oldCentroids, 1 - relaxation),
                        ops.scale(centroids, relaxation));
    }
    ops.observe("before_bootstrap", centroids);
    if (bootstrap) {
        centroids = ops.bootstrap(centroids);
        ++stats.centroidBootstraps;
    }
    ops.observe("output", centroids);
    return centroids;
}

}  // namespace ckks_cluster
