#include "physopt/verification/report.hpp"
#include "physopt/core/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace physopt::verification {
namespace {
bool nonnegative(double value) {
    return std::isfinite(value) && value >= 0;
}
void validate_tol(Tolerance t) {
    if (!nonnegative(t.absolute) || !nonnegative(t.relative)) {
        throw std::invalid_argument("tolerances must be finite and nonnegative");
    }
}
} // namespace

void Settings::validate() const {
    if (disabled.count(Check::Forward) || disabled.count(Check::Setup)) {
        throw std::invalid_argument("setup and the base forward evaluation are mandatory");
    }
    for (auto t : {analytic, difference, one_sided, repeatability, stability, slope_gap})
        validate_tol(t);
    if (!nonnegative(scale_floor) || scale_floor == 0 || !nonnegative(perturbation_rtol) ||
        perturbation_rtol >= 1 || !nonnegative(feasibility_atol) ||
        (component_atol && !nonnegative(*component_atol))) {
        throw std::invalid_argument("invalid scale floor, component or perturbation tolerance");
    }
    if (steps.empty() || stable_steps < 2 || repeats < 2) {
        throw std::invalid_argument("need a step sequence, two stable samples and two repeats");
    }
    double previous = std::numeric_limits<double>::infinity();
    for (double h : steps) {
        if (!std::isfinite(h) || h <= 0 || h >= previous) {
            throw std::invalid_argument("steps must be finite, positive and strictly decreasing");
        }
        previous = h;
    }
}

const char* name(Status s) {
    static constexpr const char* labels[] = {"PASS",    "FAIL",           "INCONCLUSIVE",
                                             "SKIPPED", "NOT_APPLICABLE", "ERROR"};
    return labels[static_cast<unsigned>(s)];
}
const char* name(Reason r) {
    static constexpr const char* labels[] = {"NONE",
                                             "UNSUPPORTED_CAPABILITY",
                                             "INVALID_CONFIGURATION",
                                             "INVALID_DIMENSION",
                                             "NON_FINITE",
                                             "NO_FEASIBLE_PERTURBATION",
                                             "PRECISION_LIMITED",
                                             "EVALUATION_EXCEPTION",
                                             "POSSIBLE_NONSMOOTH",
                                             "POSSIBLE_NOISE_OR_STATEFUL_MODEL",
                                             "NO_STABLE_FD_REGION",
                                             "BUDGET_EXHAUSTED",
                                             "MISMATCH",
                                             "NEAR_ZERO",
                                             "DISABLED",
                                             "EMPTY_CONSTRAINTS",
                                             "COVERAGE_LIMIT",
                                             "REPEATABILITY_UNKNOWN",
                                             "OUTSIDE_DOMAIN",
                                             "NO_REFERENCE"};
    return labels[static_cast<unsigned>(r)];
}
const char* name(Check c) {
    static constexpr const char* labels[] = {"setup",
                                             "forward",
                                             "repeatability",
                                             "forward_oracle",
                                             "jvp",
                                             "vjp",
                                             "adjoint",
                                             "linearity",
                                             "gradient",
                                             "gradient_oracle",
                                             "variable_bounds",
                                             "constraint_bounds"};
    return labels[static_cast<unsigned>(c)];
}

Comparison compare(const Vector& a, const Vector& b, Tolerance t, double floor,
                   std::optional<double> component_atol, bool full_cosine) {
    validate_tol(t);
    if (a.size() != b.size() || !nonnegative(floor) || floor == 0 ||
        (component_atol && !nonnegative(*component_atol))) {
        throw std::invalid_argument("invalid dimensions or comparison scale");
    }
    if (!a.allFinite() || !b.allFinite())
        throw NonFiniteResult("non-finite comparison");
    const Vector diff = a - b;
    const double an = a.stableNorm(), bn = b.stableNorm(), error = diff.stableNorm();
    if (!std::isfinite(an) || !std::isfinite(bn) || !std::isfinite(error)) {
        throw NonFiniteResult("comparison norm exceeds double range");
    }
    const double scale = std::max(an, bn);
    const double maximum = a.size() ? diff.cwiseAbs().maxCoeff() : 0;
    bool matches = error <= t.absolute || (scale > 0 && (error - t.absolute) / scale <= t.relative);
    if (component_atol && maximum > *component_atol)
        matches = false;
    Comparison c{error, error / std::max(scale, floor), maximum, an, bn, matches, scale <= floor, {}, {},
                 {}};
    if (a.size() == 1) {
        c.actual_scalar = a[0];
        c.reference_scalar = b[0];
    }
    if (full_cosine && std::min(an, bn) > floor) {
        c.cosine = std::clamp((a / an).dot(b / bn), -1.0, 1.0);
    }
    return c;
}

VectorSummary summarize(const Vector& v, std::size_t limit) {
    VectorSummary s{v.size(), 14695981039346656037ull, {}, {}};
    for (Index i = 0; i < v.size(); ++i) {
        std::uint64_t bits;
        std::memcpy(&bits, &v[i], sizeof(bits));
        for (int byte = 0; byte < 8; ++byte) {
            s.fingerprint = (s.fingerprint ^ (bits & 255)) * 1099511628211ull;
            bits >>= 8;
        }
    }
    const double n = v.stableNorm();
    if (std::isfinite(n))
        s.norm = n;
    if (v.size() > 0 && static_cast<std::size_t>(v.size()) <= std::min<std::size_t>(limit, 64)) {
        s.values.assign(v.data(), v.data() + v.size());
    }
    return s;
}

Status VerificationReport::summary() const {
    bool failed = false, incomplete = false, seen = false;
    std::set<Check> present;
    for (const auto& c : checks) {
        present.insert(c.kind);
        if (c.decision.status == Status::Error)
            return Status::Error;
        failed |= c.decision.status == Status::Fail;
        if (c.required || settings.required.count(c.kind)) {
            seen = true;
            incomplete |= c.decision.status != Status::Pass;
        }
    }
    for (Check c : settings.required)
        incomplete |= !present.count(c);
    if (failed)
        return Status::Fail;
    return seen && !incomplete ? Status::Pass : Status::Inconclusive;
}
} // namespace physopt::verification
