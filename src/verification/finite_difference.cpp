#include "verification/runtime.hpp"

#include <algorithm>
#include <limits>

namespace physopt::verification::internal {

Vector actual_direction(const Vector& raw, Index size, bool normalize) {
    vector_contract(raw, size);
    const double n = raw.stableNorm();
    finite(n);
    if (n == 0)
        stop(Status::Error, Reason::InvalidConfiguration, "zero direction or weight");
    return normalize ? Vector(raw / n) : raw;
}

double safe_dot(const Vector& a, const Vector& b) {
    if (a.size() != b.size())
        throw DimensionError("dot product dimensions differ");
    // Componentwise fused products preserve tiny components paired with large weights.
    double value = 0;
    for (Index i = 0; i < a.size(); ++i) {
        value = std::fma(a[i], b[i], value);
        finite(value);
    }
    return value;
}

namespace {

struct Perturbation {
    Vector point;
    Decision state;
    std::optional<double> norm;
};

Perturbation perturb(const Vector& x, const Vector& v, double h, const Bounds* bounds,
                     const VerificationOptions& o) {
    const Vector delta = h * v;
    Vector point = x + delta;
    if (!point.allFinite() || !delta.allFinite()) {
        return {{}, {Status::Inconclusive, Reason::PrecisionLimited, "perturbed input is not finite"}, {}};
    }
    if (!admissible(point, bounds, o)) {
        return {
            {}, {Status::Skipped, Reason::NoFeasiblePerturbation, "outside input box or model domain"}, {}};
    }
    const Vector realized = point - x;
    const double norm = realized.stableNorm();
    for (Index i = 0; i < v.size(); ++i) {
        if (v[i] != 0 &&
            (delta[i] == 0 || std::abs(realized[i] / delta[i] - 1) > o.settings.perturbation_rtol)) {
            return {{},
                    {Status::Inconclusive, Reason::PrecisionLimited,
                     "lost or distorted input component " + std::to_string(i)},
                    std::isfinite(norm) ? std::optional<double>(norm) : std::nullopt};
        }
    }
    finite(norm);
    return {std::move(point), {Status::Pass}, norm};
}

Vector slope(const Vector& a, const Vector& b, double h) {
    Vector d(a.size());
    for (Index i = 0; i < d.size(); ++i) {
        const double diff = a[i] - b[i];
        d[i] = std::isfinite(diff) ? diff / h : a[i] / h - b[i] / h;
    }
    vector_contract(d, a.size());
    return d;
}

void sample_at(DifferenceSample& sample, Session& s, const std::string& scope, const ForwardFunction& f,
               const Vector& x, const Vector& v, const Vector& base, const Bounds* bounds) {
    auto& e = sample.evidence;
    if (!std::isfinite(e.h) || e.h <= 0)
        stop(Status::Inconclusive, Reason::PrecisionLimited, "unrepresentable step");
    const auto plus = perturb(x, v, e.h, bounds, s.options);
    const auto minus = perturb(x, v, -e.h, bounds, s.options);
    e.plus_norm = plus.norm;
    e.minus_norm = minus.norm;
    const bool p = plus.state.status == Status::Pass, m = minus.state.status == Status::Pass;
    if (plus.state.reason == Reason::PrecisionLimited)
        throw Issue{plus.state};
    if (minus.state.reason == Reason::PrecisionLimited)
        throw Issue{minus.state};
    if ((!p && !m) || (!(p && m) && !s.options.settings.allow_one_sided)) {
        stop(Status::Skipped, Reason::NoFeasiblePerturbation, "no permitted stencil at this step");
    }
    if (p && m) {
        for (Index i = 0; i < x.size(); ++i) {
            if (v[i] != 0 && std::abs((plus.point[i] - x[i]) / (x[i] - minus.point[i]) - 1) >
                                 s.options.settings.perturbation_rtol)
                stop(Status::Inconclusive, Reason::PrecisionLimited, "asymmetric realized perturbations");
        }
    }
    e.method = p && m ? "central" : (p ? "forward" : "backward");
    auto evaluate = [&](const Vector& point) {
        return s.call(scope, Call::Forward, base.size(), [&] { return f(point); });
    };
    Vector positive, negative;
    if (p)
        positive = evaluate(plus.point);
    if (m)
        negative = evaluate(minus.point);
    if (p && m) {
        sample.forward_slope = slope(positive, base, e.h);
        sample.backward_slope = slope(base, negative, e.h);
        const auto& dp = *sample.forward_slope;
        const auto& dm = *sample.backward_slope;
        const auto gap = compare(dp, dm, s.options.settings.slope_gap, s.options.settings.scale_floor);
        e.slope_gap = gap.absolute;
        sample.separated_slopes = !gap.matches;
        if (e.h <= std::numeric_limits<double>::max() / 2)
            sample.reference = slope(positive, negative, 2 * e.h);
        else
            sample.reference = 0.5 * dp + 0.5 * dm;
    } else {
        sample.reference = p ? slope(positive, base, e.h) : slope(base, negative, e.h);
    }
    vector_contract(*sample.reference, base.size());
    const Vector& high = p ? positive : base;
    const Vector& low = m ? negative : base;
    for (Index i = 0; i < base.size(); ++i) {
        const double magnitude = std::max(std::abs(high[i]), std::abs(low[i]));
        const double ulp =
            std::max(std::numeric_limits<double>::denorm_min(), magnitude - std::nextafter(magnitude, 0.0));
        if (std::abs(high[i] - low[i]) <= 2 * ulp) {
            if (sample.unresolved_resolution.size() == 0)
                sample.unresolved_resolution = Vector::Zero(base.size());
            sample.unresolved_resolution[i] = (p && m ? 0.5 : 1.0) * (ulp / e.h);
        }
    }
}

void assess_resolution(DifferenceSample& sample, const Settings& settings) {
    if (!sample.reference || sample.unresolved_resolution.size() == 0)
        return;
    const auto tol = sample.evidence.method == "central" ? settings.difference : settings.one_sided;
    for (Index i = 0; i < sample.reference->size(); ++i) {
        const double uncertainty = sample.unresolved_resolution[i];
        const double threshold = tol.absolute + tol.relative * std::abs((*sample.reference)[i]);
        if (!std::isfinite(uncertainty) || uncertainty > threshold ||
            (settings.component_atol && uncertainty > *settings.component_atol)) {
            sample.evidence.decision = {Status::Inconclusive, Reason::PrecisionLimited,
                                        "stalled output exceeds slope resolution tolerance"};
            return;
        }
    }
}

// Select a contiguous window using only the forward samples and their stencils.
Decision select_region(std::vector<DifferenceSample>& a, const Settings& s) {
    std::size_t run = 0, best = 0, end = 0, valid = 0;
    bool budget = false, precision = false;
    std::optional<std::size_t> last_central;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto& e = a[i].evidence;
        if (e.decision.status == Status::Error)
            return e.decision;
        budget |= e.decision.reason == Reason::BudgetExhausted;
        precision |= e.decision.reason == Reason::PrecisionLimited;
        if (!a[i].reference || e.decision.status != Status::Pass) {
            run = 0;
            continue;
        }
        ++valid;
        if (e.method == "central")
            last_central = i;
        bool adjacent =
            run && e.method == a[i - 1].evidence.method &&
            compare(*a[i].reference, *a[i - 1].reference, s.stability, s.scale_floor, s.component_atol)
                .matches;
        run = adjacent ? run + 1 : 1;
        if (run > best) {
            best = run;
            end = i + 1;
        }
    }
    if (budget)
        return {valid ? Status::Inconclusive : Status::Skipped, Reason::BudgetExhausted};
    if (!valid && !precision)
        return {Status::Skipped, Reason::NoFeasiblePerturbation};
    if (last_central && *last_central > 0) {
        const auto& b = a[*last_central];
        const auto& prev = a[*last_central - 1];
        if (prev.evidence.decision.status == Status::Pass && prev.evidence.method == "central" &&
            prev.separated_slopes && b.separated_slopes &&
            *b.evidence.slope_gap >=
                std::sqrt(b.evidence.h / prev.evidence.h) * (*prev.evidence.slope_gap)) {
            return {Status::Inconclusive, Reason::PossibleNonsmooth,
                    "persistent forward/backward slope gap"};
        }
    }
    if (best < s.stable_steps)
        return {Status::Inconclusive, precision ? Reason::PrecisionLimited : Reason::NoStableRegion};
    for (std::size_t i = end - best; i < end; ++i)
        a[i].evidence.stable_region = true;
    return {Status::Pass};
}

DifferenceScan project_scan(const DifferenceScan& original, const Vector& w, const Settings& settings) {
    DifferenceScan projected;
    for (const auto& input : original.samples) {
        DifferenceSample output;
        output.evidence = input.evidence;
        output.evidence.stable_region = false;
        output.evidence.slope_gap.reset();
        if (input.reference) {
            output.reference = scalar(safe_dot(w, *input.reference));
            output.evidence.decision = {Status::Pass};
            if (input.unresolved_resolution.size()) {
                double uncertainty = 0;
                for (Index i = 0; i < w.size(); ++i) {
                    if (w[i] != 0)
                        uncertainty = std::fma(std::abs(w[i]), input.unresolved_resolution[i], uncertainty);
                }
                output.unresolved_resolution = scalar(uncertainty);
                assess_resolution(output, settings);
            }
        }
        if (input.forward_slope && input.backward_slope) {
            const auto gap = compare(scalar(safe_dot(w, *input.forward_slope)),
                                     scalar(safe_dot(w, *input.backward_slope)), settings.slope_gap,
                                     settings.scale_floor);
            output.evidence.slope_gap = gap.absolute;
            output.separated_slopes = !gap.matches;
        }
        projected.samples.push_back(std::move(output));
    }
    projected.decision = select_region(projected.samples, settings);
    return projected;
}
} // namespace

DifferenceScan scan_direction(Session& s, const std::string& scope, const ForwardFunction& f,
                              const Vector& x, const Vector& v, const Vector& base, const Bounds* bounds) {
    DifferenceScan scan;
    scan.direction = v;
    const auto& settings = s.options.settings;
    const double scale = std::max(1.0, x.stableNorm());
    const double vn = v.stableNorm();
    for (double step : settings.steps) {
        DifferenceSample sample;
        sample.evidence.h = settings.absolute_steps ? step : step * scale / vn;
        sample.evidence.decision = guarded([&] { sample_at(sample, s, scope, f, x, v, base, bounds); });
        if (sample.evidence.decision.status != Status::Pass)
            sample.reference.reset();
        else
            assess_resolution(sample, settings);
        scan.samples.push_back(std::move(sample));
    }
    scan.decision = select_region(scan.samples, settings);
    return scan;
}

Decision compare_scan(const DifferenceScan& scan, const Vector& analytic, const Vector* weight,
                      const Settings& settings, std::vector<StepEvidence>& evidence) {
    // Project the forward evidence before selecting the trustworthy scalar window.
    // A large unrelated output component can otherwise hide a kink in w^T F.
    DifferenceScan projected;
    if (weight)
        projected = project_scan(scan, *weight, settings);
    const auto& reference = weight ? projected : scan;
    std::size_t run = 0, longest = 0, matching = 0;
    bool informative = false;
    for (const auto& sample : reference.samples) {
        auto e = sample.evidence;
        if (sample.reference) {
            const Vector& ref = *sample.reference;
            const auto tol = e.method == "central" ? settings.difference : settings.one_sided;
            e.comparison = compare(analytic, ref, tol, settings.scale_floor, settings.component_atol);
            if (e.decision.status == Status::Pass)
                e.decision = e.comparison->matches ? Decision{Status::Pass}
                                                   : Decision{Status::Fail, Reason::Mismatch};
            if (e.stable_region) {
                informative |= !e.comparison->near_zero;
                matching += e.comparison->matches;
                run = e.comparison->matches ? run + 1 : 0;
                longest = std::max(longest, run);
            }
        }
        evidence.push_back(std::move(e));
    }
    if (reference.decision.status != Status::Pass)
        return reference.decision;
    if (!informative)
        return {Status::Inconclusive, Reason::NearZero};
    if (longest >= settings.stable_steps)
        return {Status::Pass};
    if (matching == 0)
        return {Status::Fail, Reason::Mismatch, "mismatch throughout stable forward window"};
    return {Status::Inconclusive, Reason::NoStableRegion, "insufficient adjacent matching samples"};
}

} // namespace physopt::verification::internal

namespace physopt::verification {

DifferenceScan finite_difference(const ForwardFunction& f, Index m, const Vector& x, const Vector& raw,
                                 const VerificationOptions& o) {
    internal::Session s(o);
    DifferenceScan result;
    const Decision preflight = internal::guarded([&] {
        s.validate();
        if (!f || m <= 0 || x.size() == 0)
            internal::stop(Status::Error, Reason::InvalidConfiguration, "invalid function or size");
        internal::vector_contract(x, x.size());
        const auto v = internal::actual_direction(raw, x.size(), o.settings.normalize_user_directions);
        const auto* bounds = o.bounds ? &*o.bounds : nullptr;
        if (bounds && bounds->size() != x.size())
            throw DimensionError("input bounds size");
        if (!internal::admissible(x, bounds, o))
            internal::stop(Status::Skipped, Reason::OutsideDomain, "base point excluded");
        const auto base = s.call("fd", Call::Forward, m, [&] { return f(x); });
        result = internal::scan_direction(s, "fd", f, x, v, base, bounds);
    });
    if (preflight.status != Status::Pass)
        result.decision = preflight;
    result.calls = s.report.calls;
    return result;
}

DifferenceScan scalar_difference(const ScalarFunction& f, const Vector& x, const Vector& v,
                                 const VerificationOptions& o) {
    return finite_difference([&](const Vector& point) { return internal::scalar(f(point)); }, 1, x, v, o);
}

} // namespace physopt::verification
