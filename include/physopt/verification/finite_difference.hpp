#pragma once

#include "physopt/verification/report.hpp"

namespace physopt::verification {

using ForwardFunction = std::function<Vector(const Vector&)>;
using ScalarFunction = std::function<double(const Vector&)>;

struct DifferenceSample {
    StepEvidence evidence;
    std::optional<Vector> reference;
    std::optional<Vector> forward_slope,
        backward_slope;           // central stencil, reused for projected reliability
    Vector unresolved_resolution; // slope resolution of stalled output components, empty when all resolved
    bool separated_slopes = false;
};

struct DifferenceScan {
    Decision decision;
    Vector direction;
    std::vector<DifferenceSample> samples;
    Counts calls;
};

// Forward-only directional reference, using the options' bounds/domain and budgets.
// Bind a fixed ParameterView in the function. This low-level routine assumes a
// repeatable function; higher-level verifiers run the repeatability diagnostic.
DifferenceScan finite_difference(const ForwardFunction& forward, Index output_size, const Vector& x,
                                 const Vector& direction, const VerificationOptions& options = {});
DifferenceScan scalar_difference(const ScalarFunction& forward, const Vector& x, const Vector& direction,
                                 const VerificationOptions& options = {});

} // namespace physopt::verification
