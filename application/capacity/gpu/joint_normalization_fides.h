// Modified: 2026-10-14 Asia/Shanghai - per-block sample mask, shared inverse interval.
#pragma once

#include "joint_normalization.h"
#include <fideslib.hpp>
#include <functional>
#include <ostream>
#include <utility>

namespace ckks_cluster {

class JointFidesBackend {
public:
    using Cipher = fideslib::Ciphertext<fideslib::DCRTPoly>;
    using Context = fideslib::CryptoContext<fideslib::DCRTPoly>;

    JointFidesBackend(Context cc, fideslib::Plaintext sampleMask,
                      fideslib::Plaintext slotZeroMask, const JointLayout& layout,
                      std::function<double(double)> inverseFunction,
                      uint32_t inverseDegree, uint32_t inverseDepth,
                      std::function<void(const Cipher&)> release,
                      std::ostream& trace, std::string mode = "joint", std::string prefix = "")
        : cc_(std::move(cc)), sampleMask_(std::move(sampleMask)),
          slotZeroMask_(std::move(slotZeroMask)), layout_(layout),
          inverseFunction_(std::move(inverseFunction)), inverseDegree_(inverseDegree),
          inverseDepth_(inverseDepth),
          release_(std::move(release)), trace_(trace), mode_(std::move(mode)), prefix_(std::move(prefix)) {
        coordinateMask_ = cc_->MakeCKKSPackedPlaintext(CoordinateMask(), 1, 0, nullptr,
                                                      static_cast<uint32_t>(layout_.slots));
        coordinateMask_->SetLength(layout_.slots);
    }

    void setIteration(int iteration) { iteration_ = iteration; }
    void setSampleMask(fideslib::Plaintext mask) { sampleMask_ = std::move(mask); }
    Cipher maskSamples(const Cipher& ct) { return cc_->EvalMult(ct, sampleMask_); }
    Cipher isolateSlotZero(const Cipher& ct) { return cc_->EvalMult(ct, slotZeroMask_); }
    Cipher maskCoordinates(const Cipher& ct) { return cc_->EvalMult(ct, coordinateMask_); }
    Cipher multiply(const Cipher& a, const Cipher& b) { return cc_->EvalMult(a, b); }
    // Non-mutating operators are essential: the denominator scalar is reused
    // for D different coordinates, so pointer aliases must remain unchanged.
    Cipher rotate(const Cipher& ct, int32_t shift) { return cc_->EvalRotate(ct, shift); }
    Cipher add(const Cipher& a, const Cipher& b) { return cc_->EvalAdd(a, b); }
    Cipher scale(const Cipher& ct, double factor) { return cc_->EvalMult(ct, factor); }
    Cipher bootstrap(const Cipher& ct) { return cc_->EvalBootstrap(ct); }
    void releaseFeature(const Cipher& ct) { release_(ct); }

    Cipher addPadding(const Cipher& ct) {
        // Encode at the actual denominator level and noise scale degree.
        // Never change ciphertext levels with SetLevel or reconstruct scale.
        auto padding = cc_->MakeCKKSPackedPlaintext(
            layout_.Padding(), ct->GetNoiseScaleDeg(),
            static_cast<uint32_t>(ct->GetLevel()), nullptr,
            static_cast<uint32_t>(layout_.slots));
        padding->SetLength(layout_.slots);
        return cc_->EvalAdd(ct, padding);
    }

    void requireInverseBudget(const Cipher& ct, double relaxation) {
        const size_t level = ct->GetLevel();
        const size_t scaleDegree = ct->GetNoiseScaleDeg();
        // Conservative public guard: polynomial depth, one input rescale,
        // normalization multiplication, final mask, damping and bootstrap entry.
        // Backend-reported runtime stage levels are retained for later validation.
        RequireJointInverseBudget(cc_->multiplicative_depth, level, scaleDegree,
                                  inverseDepth_, relaxation);
    }

    Cipher inverse(const Cipher& ct) {
        auto coefficients = cc_->GetChebyshevCoefficients(
            inverseFunction_, layout_.inverseLower, layout_.inverseUpper, inverseDegree_);
        return cc_->EvalChebyshevSeries(ct, coefficients, layout_.inverseLower,
                                       layout_.inverseUpper);
    }

    void observe(const char* stage, const Cipher& ct) {
        trace_ << iteration_ << ',' << mode_ << ',' << prefix_ << stage << ',' << ct->GetLevel() << ','
               << ct->GetNoiseScaleDeg() << '\n';
        if (!trace_) throw std::runtime_error("Failed writing normalization level trace.");
    }

private:
    std::vector<double> CoordinateMask() const {
        std::vector<double> mask(layout_.slots, 0);
        for (size_t i = 0; i < layout_.coordinates; ++i) mask[i] = 1;
        return mask;
    }
    Context cc_;
    fideslib::Plaintext sampleMask_, slotZeroMask_, coordinateMask_;
    JointLayout layout_;
    std::function<double(double)> inverseFunction_;
    uint32_t inverseDegree_, inverseDepth_;
    std::function<void(const Cipher&)> release_;
    std::ostream& trace_;
    std::string mode_, prefix_;
    int iteration_ = 0;
};

inline JointFidesBackend::Cipher UpdateCentroidsJoint(
    JointFidesBackend& backend,
    const std::vector<JointFidesBackend::Cipher>& features,
    const std::vector<JointFidesBackend::Cipher>& weights,
    const JointFidesBackend::Cipher& oldCentroids, const JointLayout& layout,
    double relaxation, bool bootstrap, NormalizationStats& stats) {
    return JointCentroidUpdate(backend, features, weights, oldCentroids, layout,
                               relaxation, bootstrap, stats);
}

}  // namespace ckks_cluster
