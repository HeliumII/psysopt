#pragma once
#include "physopt/core/constraint.hpp"
#include "physopt/verification/report.hpp"

namespace physopt::verification {

VerificationReport verify_constraint(const Constraint& constraint, const Vector& x, ParameterView p,
                                     const VerificationOptions& options = {});

} // namespace physopt::verification
