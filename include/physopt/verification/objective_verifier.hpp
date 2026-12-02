#pragma once
#include "physopt/core/objective.hpp"
#include "physopt/verification/report.hpp"

namespace physopt::verification {

// gradient_reference, when supplied, is a full independent gradient at x.
VerificationReport verify_objective(const Objective& objective, const Vector& x, ParameterView p,
                                    const VerificationOptions& options = {});

} // namespace physopt::verification
