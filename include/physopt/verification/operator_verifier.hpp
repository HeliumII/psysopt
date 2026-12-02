#pragma once

#include "physopt/core/operator.hpp"
#include "physopt/verification/report.hpp"

namespace physopt::verification {

// Verifies the public Operator with the supplied immutable parameter snapshot.
VerificationReport verify_operator(const Operator& op, const Vector& x, ParameterView p,
                                   const VerificationOptions& options = {});

} // namespace physopt::verification
