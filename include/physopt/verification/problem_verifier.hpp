#pragma once

#include "physopt/core/problem.hpp"
#include "physopt/verification/report.hpp"

namespace physopt::verification {

// Pins one snapshot across all objective, constraint and perturbation evaluations.
// A nonzero measured violation describes this point and does not invalidate a derivative.
VerificationReport verify_problem(const Problem& problem, const Vector& x,
                                  const VerificationOptions& options = {});

} // namespace physopt::verification
