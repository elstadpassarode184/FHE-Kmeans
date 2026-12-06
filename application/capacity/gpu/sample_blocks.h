// Modified: 2026-10-14 Asia/Shanghai - accumulate all sample blocks before division.
#pragma once
#include "joint_normalization.h"

namespace ckks_cluster {
struct SampleBlock { size_t offset, count; };
inline std::vector<SampleBlock> PlanSampleBlocks(size_t n, size_t slots) {
    if (!n || !slots || (slots & (slots - 1)))
        throw std::invalid_argument("Sample blocks require positive N and power-of-two slots.");
    std::vector<SampleBlock> blocks;
    for (size_t offset = 0; offset < n;) {
        size_t count = std::min(slots, n - offset);
        blocks.push_back({offset, count});
        offset += count;
    }
    return blocks;
}

template<class Backend> struct BlockSums {
    typename Backend::Cipher numerator{}, denominator{};
    size_t samples = 0, blocks = 0;
};

// Only raw sums leave this function. Padding, inverse, normalization, damping
// and bootstrap must happen after ALL blocks have contributed. The caller sets
// a mask with exactly local.samples valid slots for each block (including tail).
template<class Backend>
void AccumulateSampleBlock(Backend& ops,
    const std::vector<typename Backend::Cipher>& features,
    const std::vector<typename Backend::Cipher>& weights,
    const JointLayout& local, BlockSums<Backend>& state, NormalizationStats& stats) {
    using Cipher = typename Backend::Cipher;
    if (features.size() != local.dimensions || weights.size() != local.clusters)
        throw std::invalid_argument("Invalid sample block shape.");
    auto add = [&](const Cipher& a, const Cipher& b) { ++stats.additions; return ops.add(a,b); };
    auto rotate = [&](const Cipher& a, int32_t s) { ++stats.rotations; return ops.rotate(a,s); };
    auto sum = [&](const Cipher& a) {
        auto value = a;
        for(size_t s=1; s<local.sumSlots; s*=2) value=add(value,rotate(value,static_cast<int32_t>(s)));
        return value;
    };
    auto place = [&](const Cipher& a, size_t index) {
        auto value=a;
        for(size_t bit=1; index; bit*=2,index>>=1)
            if(index&1) value=rotate(value,-static_cast<int32_t>(bit));
        return value;
    };
    Cipher numerator{}, denominator{};
    for(size_t k=0;k<local.clusters;++k) {
        ++stats.plaintextMults;
        auto w=ops.maskSamples(weights[k]);
        ++stats.plaintextMults;
        auto den=ops.isolateSlotZero(sum(w));
        for(size_t j=0;j<local.dimensions;++j) {
            size_t index=k*local.dimensions+j;
            auto placedDen=place(den,index);
            denominator=index?add(denominator,placedDen):placedDen;
            ++stats.weightedFeatureMults;
            auto weighted=ops.multiply(w,features[j]);
            auto summed=sum(weighted);
            ops.releaseFeature(features[j]);
            ++stats.plaintextMults;
            auto placedNum=place(ops.isolateSlotZero(summed),index);
            numerator=index?add(numerator,placedNum):placedNum;
        }
    }
    state.numerator=state.blocks?add(state.numerator,numerator):numerator;
    state.denominator=state.blocks?add(state.denominator,denominator):denominator;
    state.samples+=local.samples;
    ++state.blocks;
}

template<class Backend>
typename Backend::Cipher FinishSampleBlocks(Backend& ops, const BlockSums<Backend>& state,
    size_t totalSamples, const JointLayout& coordinates,
    const typename Backend::Cipher& old, double alpha, bool bootstrap,
    NormalizationStats& stats) {
    if(!state.blocks || state.samples!=totalSamples)
        throw std::invalid_argument("Incomplete sample-block accumulation.");
    auto denominator=state.denominator;
    if(coordinates.coordinates<coordinates.slots) {
        denominator=ops.addPadding(denominator);
        ++stats.paddingAdditions;
    }
    ops.observe("numerator",state.numerator);
    ops.observe("denominator",denominator);
    ops.requireInverseBudget(denominator,alpha);
    ++stats.inverseEvaluations;
    auto inverse=ops.inverse(denominator);
    ops.observe("inverse",inverse);
    ++stats.normalizationMults;
    auto normalized=ops.multiply(state.numerator,inverse);
    ++stats.plaintextMults;
    normalized=ops.maskCoordinates(normalized);
    ops.observe("normalized",normalized);
    return FinishCentroidUpdate(ops,normalized,old,alpha,bootstrap,stats);
}
} // namespace ckks_cluster
