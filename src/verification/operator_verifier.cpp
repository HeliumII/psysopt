#include "physopt/verification/operator_verifier.hpp"
#include "verification/model.hpp"

#include <algorithm>

namespace physopt::verification::internal {

CheckResult& record(Session& s, const std::string& component, Check kind, bool required, Decision decision,
                    std::string direction, std::string weight) {
    required |= s.options.settings.required.count(kind) != 0;
    s.report.checks.push_back(
        {component, kind, std::move(direction), std::move(weight), required, std::move(decision)});
    return s.report.checks.back();
}

namespace {
bool enabled(Session& s, const Model& m, Check kind, bool available, Reason missing) {
    if (s.options.settings.disabled.count(kind)) {
        record(s, m.component, kind, false, {Status::Skipped, Reason::Disabled});
        return false;
    }
    if (!available) {
        record(s, m.component, kind, false, {Status::Skipped, missing});
        return false;
    }
    return true;
}

Decision repeat(Session& s, const Model& m, const Vector& x, const Vector& base) {
    if (!enabled(s, m, Check::Repeatability, true, Reason::None))
        return {Status::Inconclusive, Reason::RepeatabilityUnknown};
    auto& row = record(s, m.component, Check::Repeatability, true, {});
    double absolute = 0, relative = 0;
    bool matches = true;
    row.decision = guarded([&] {
        for (std::size_t i = 1; i < s.options.settings.repeats; ++i) {
            auto y = s.call(m.component + ".repeatability", Call::Forward, m.output,
                            [&] { return m.forward(x); });
            auto c = compare(y, base, s.options.settings.repeatability, s.options.settings.scale_floor);
            if (!row.comparison || c.absolute > absolute)
                row.comparison = c;
            absolute = std::max(absolute, c.absolute);
            relative = std::max(relative, c.relative);
            matches &= c.matches;
        }
        if (!matches)
            stop(Status::Inconclusive, Reason::PossibleNoise,
                 "different values at the same point and snapshot");
    });
    if (row.comparison) {
        s.report.metrics[m.component + ".repeat_max_abs"] = absolute;
        s.report.metrics[m.component + ".repeat_max_rel"] = relative;
    }
    return row.decision;
}

void oracle(Session& s, const Model& m, Check kind, const Vector& actual, const Vector* reference) {
    if (!enabled(s, m, kind, reference != nullptr, Reason::NoReference))
        return;
    auto& row = record(s, m.component, kind, true, {});
    row.decision = guarded([&] {
        vector_contract(*reference, actual.size());
        row.comparison =
            compare(actual, *reference, s.options.settings.analytic, s.options.settings.scale_floor,
                    s.options.settings.component_atol, kind == Check::GradientOracle);
        if (!row.comparison->matches)
            stop(Status::Fail, Reason::Mismatch, "independent oracle differs");
    });
}

void linearity(Session& s, const Model& m, const Vector& x, const Bounds* bounds) {
    if (!enabled(s, m, Check::Linearity, m.linear, Reason::UnsupportedCapability))
        return;
    auto evaluate = [&](const Vector& point) {
        if (!admissible(point, bounds, s.options))
            stop(Status::Skipped, Reason::OutsideDomain, "linearity sample outside domain");
        return s.call(m.component + ".linearity", Call::Forward, m.output,
                      [&] { return m.forward(point); });
    };
    for (bool origin : {true, false}) {
        auto& row = record(s, m.component, Check::Linearity, true, {}, origin ? "origin" : "superposition");
        row.decision = guarded([&] {
            Vector expected = Vector::Zero(m.output), actual;
            if (origin)
                actual = evaluate(Vector::Zero(m.input));
            else {
                const Probe p{ProbeSource::Random, 0, 0, m.input, "linearity0"};
                const Probe q{ProbeSource::Random, 1, 0, m.input, "linearity1"};
                const auto u = make_probe(s, m.component, p, m.input, false, x, bounds);
                const auto v = make_probe(s, m.component, q, m.input, false, x, bounds);
                const auto fu = evaluate(u);
                const auto fv = evaluate(v);
                expected = 0.7 * fu - 1.25 * fv;
                actual = evaluate(0.7 * u - 1.25 * v);
            }
            row.comparison =
                compare(actual, expected, s.options.settings.analytic, s.options.settings.scale_floor);
            if (!row.comparison->matches)
                stop(Status::Fail, Reason::Mismatch, "sample violates linearity declaration");
        });
    }
}

void fd_row(Session& s, const Model& m, Check kind, const DifferenceScan& scan, const Vector& analytic,
            const Vector* w, const Decision& repeated, const std::string& direction,
            const std::string& weight = {}) {
    auto& row = record(s, m.component, kind, true, {}, direction, weight);
    Decision outcome;
    const Decision operation =
        guarded([&] { outcome = compare_scan(scan, analytic, w, s.options.settings, row.steps); });
    row.decision = operation.status == Status::Pass ? outcome : operation;
    if (repeated.status != Status::Pass && row.decision.status != Status::Error &&
        row.decision.status != Status::Skipped) {
        row.decision = {Status::Inconclusive, repeated.reason,
                        "forward repeatability insufficient for finite differences"};
    }
    if (row.decision.reason == Reason::PossibleNoise || row.decision.reason == Reason::PossibleNonsmooth ||
        row.decision.reason == Reason::RepeatabilityUnknown) {
        for (auto& sample : row.steps) {
            if (sample.comparison)
                sample.decision = {Status::Inconclusive, row.decision.reason};
        }
    }
}

void unavailable_product(Session& s, const Model& m, Check kind, const DifferenceScan& scan,
                         const Decision& failure, const std::string& direction,
                         const std::string& weight = {}) {
    auto& row = record(s, m.component, kind, true, failure, direction, weight);
    for (const auto& sample : scan.samples) {
        auto evidence = sample.evidence;
        if (kind == Check::Vjp) evidence.stable_region = false;
        if (evidence.decision.status == Status::Pass)
            evidence.decision = {Status::Skipped, failure.reason, "forward sample available; derivative comparison unavailable"};
        row.steps.push_back(std::move(evidence));
    }
}

void coverage(Session& s, const Model& m, const ProbePlan& plan, const std::string& role) {
    if (plan.omitted || plan.probes.empty()) {
        const auto detail = plan.omitted ? std::to_string(plan.omitted) + " probes exceed configured limit"
                                         : "no probes configured";
        record(s, m.component, Check::Setup, true,
               {Status::Skipped, Reason::CoverageLimit, role + ": " + detail});
    }
}

void gradients(Session& s, const Model& m, const Vector& x, const Vector& base, const Bounds* bounds,
               const Decision& repeated) {
    const bool fd = enabled(s, m, Check::Gradient, bool(m.gradient), Reason::UnsupportedCapability);
    const auto* ref = s.options.gradient_reference ? &*s.options.gradient_reference : nullptr;
    if (!m.gradient) {
        enabled(s, m, Check::GradientOracle, false, Reason::UnsupportedCapability);
        return;
    }
    const bool want_oracle = ref && !s.options.settings.disabled.count(Check::GradientOracle);
    if (!fd && !want_oracle) {
        enabled(s, m, Check::GradientOracle, ref != nullptr, Reason::NoReference);
        return;
    }
    Vector g;
    const auto state =
        guarded([&] { g = s.call(m.component + ".gradient", Call::Gradient, m.input, m.gradient); });
    if (state.status != Status::Pass) {
        if (fd)
            record(s, m.component, Check::Gradient, true, state);
        if (want_oracle)
            record(s, m.component, Check::GradientOracle, true, state);
        return;
    }
    s.report.vectors[m.component + "/gradient"] = summarize(g, s.options.settings.value_limit);
    oracle(s, m, Check::GradientOracle, g, ref);
    if (!fd)
        return;
    const auto vs = plan_probes(s.options, m.input, false, s.report.variables);
    coverage(s, m, vs, "input");
    for (const auto& pv : vs.probes) {
        Vector v;
        const auto direction =
            guarded([&] { v = make_probe(s, m.component, pv, m.input, false, x, bounds); });
        if (direction.status != Status::Pass) {
            record(s, m.component, Check::Gradient, true, direction, pv.label);
            continue;
        }
        const auto scan = scan_direction(s, m.component + ".fd", m.forward, x, v, base, bounds);
        fd_row(s, m, Check::Gradient, scan, scalar(safe_dot(g, v)), nullptr, repeated, pv.label);
    }
}

void products(Session& s, const Model& m, const Vector& x, const Vector& base, const Bounds* bounds,
              const Decision& repeated) {
    const bool jvp = enabled(s, m, Check::Jvp, bool(m.jvp), Reason::UnsupportedCapability);
    const bool vjp = enabled(s, m, Check::Vjp, bool(m.vjp), Reason::UnsupportedCapability);
    const bool adjoint = enabled(s, m, Check::Adjoint, m.jvp && m.vjp, Reason::UnsupportedCapability);
    if (!jvp && !vjp && !adjoint)
        return;
    const auto vs = plan_probes(s.options, m.input, false, s.report.variables);
    const auto ws = plan_probes(s.options, m.output, true, s.report.constraints);
    coverage(s, m, vs, "input");
    if (vjp || adjoint)
        coverage(s, m, ws, "output");
    for (const auto& pv : vs.probes) {
        Vector v, jv;
        auto point = guarded([&] { v = make_probe(s, m.component, pv, m.input, false, x, bounds); });
        if (point.status != Status::Pass) {
            for (auto kind : {Check::Jvp, Check::Vjp, Check::Adjoint}) {
                if ((kind == Check::Jvp && jvp) || (kind == Check::Vjp && vjp) ||
                    (kind == Check::Adjoint && adjoint))
                    record(s, m.component, kind, true, point, pv.label);
            }
            continue;
        }
        DifferenceScan scan;
        if (jvp || vjp)
            scan = scan_direction(s, m.component + ".fd", m.forward, x, v, base, bounds);
        Decision jstate;
        if (jvp || adjoint)
            jstate = guarded(
                [&] { jv = s.call(m.component + ".jvp", Call::Jvp, m.output, [&] { return m.jvp(v); }); });
        if (jvp) {
            if (jstate.status == Status::Pass)
                fd_row(s, m, Check::Jvp, scan, jv, nullptr, repeated, pv.label);
            else
                unavailable_product(s, m, Check::Jvp, scan, jstate, pv.label);
        }
        if (!vjp && !adjoint)
            continue;
        for (const auto& pw : ws.probes) {
            Vector w, jtw;
            const Decision wstate = guarded([&] {
                w = make_probe(s, m.component, pw, m.output, true, x, nullptr);
                jtw = s.call(m.component + ".vjp", Call::Vjp, m.input, [&] { return m.vjp(w); });
            });
            if (vjp) {
                if (wstate.status == Status::Pass)
                    fd_row(s, m, Check::Vjp, scan, scalar(safe_dot(v, jtw)), &w, repeated, pv.label,
                           pw.label);
                else
                    unavailable_product(s, m, Check::Vjp, scan, wstate, pv.label, pw.label);
            }
            if (adjoint) {
                auto& row = record(s, m.component, Check::Adjoint, true, {}, pv.label, pw.label);
                row.decision = jstate.status == Status::Pass ? wstate : jstate;
                if (row.decision.status == Status::Pass)
                    row.decision = guarded([&] {
                        row.comparison =
                            compare(scalar(safe_dot(jv, w)), scalar(safe_dot(v, jtw)),
                                    s.options.settings.analytic, s.options.settings.scale_floor);
                        if (!row.comparison->matches)
                            stop(Status::Fail, Reason::Mismatch, "adjoint inner products differ");
                        if (row.comparison->near_zero)
                            stop(Status::Inconclusive, Reason::NearZero, "near-zero inner products");
                    });
            }
        }
    }
}

} // namespace

std::optional<Vector> verify_model(Session& s, const Model& m, const Vector& x, const Bounds* bounds,
                                   const Vector* forward_reference) {
    s.report.metadata[m.component + ".dimensions"] =
        std::to_string(m.input) + " -> " + std::to_string(m.output);
    s.report.metadata[m.component + ".capabilities"] = std::string("forward") + (m.jvp ? " jvp" : "") +
                                                       (m.vjp ? " vjp" : "") + (m.linear ? " linear" : "") +
                                                       (m.gradient ? " gradient" : "");
    Vector base;
    const auto state = guarded([&] {
        s.validate();
        vector_contract(x, m.input);
        if (bounds && bounds->size() != m.input)
            throw DimensionError("input box dimension");
        s.report.vectors["x"] = summarize(x, s.options.settings.value_limit);
        if (!admissible(x, bounds, s.options))
            stop(Status::Skipped, Reason::OutsideDomain, "base point outside box or domain");
        base = s.call(m.component + ".forward", Call::Forward, m.output, [&] { return m.forward(x); });
    });
    record(s, m.component, Check::Forward, true, state);
    if (state.status != Status::Pass) {
        const auto skipped = Decision{Status::Skipped, state.reason, "base value unavailable"};
        record(s, m.component, Check::Repeatability, true, skipped);
        if (m.objective)
            record(s, m.component, Check::Gradient, bool(m.gradient), skipped);
        else {
            record(s, m.component, Check::Jvp, bool(m.jvp), skipped);
            record(s, m.component, Check::Vjp, bool(m.vjp), skipped);
            record(s, m.component, Check::Adjoint, m.jvp && m.vjp, skipped);
        }
        return {};
    }
    if (bounds && s.options.settings.respect_bounds) {
        const auto fixed = (bounds->lower().array() == bounds->upper().array()).count();
        const auto active =
            ((x.array() == bounds->lower().array()) || (x.array() == bounds->upper().array())).count();
        s.report.metadata[m.component + ".fixed_coordinates"] = std::to_string(fixed);
        s.report.metadata[m.component + ".active_bound_coordinates"] = std::to_string(active);
    }
    s.report.vectors[m.component + "/forward"] = summarize(base, s.options.settings.value_limit);
    const auto repeated = repeat(s, m, x, base);
    oracle(s, m, Check::ForwardOracle, base, forward_reference);
    const auto work = guarded([&] {
        if (m.objective)
            gradients(s, m, x, base, bounds, repeated);
        else {
            products(s, m, x, base, bounds, repeated);
            if (m.component == "operator")
                linearity(s, m, x, bounds);
        }
    });
    if (work.status != Status::Pass)
        record(s, m.component, Check::Setup, true, work);
    // A degenerate projection remains explicit even when others supply coverage.
    std::set<Check> covered;
    for (const auto& c : s.report.checks) {
        if (c.component == m.component && c.decision.status == Status::Pass)
            covered.insert(c.kind);
    }
    for (auto& c : s.report.checks) {
        if (c.component == m.component && c.decision.reason == Reason::NearZero && covered.count(c.kind) &&
            !s.options.settings.required.count(c.kind))
            c.required = false;
    }
    return base;
}

} // namespace physopt::verification::internal

namespace physopt::verification {

VerificationReport verify_operator(const Operator& op, const Vector& x, ParameterView p,
                                   const VerificationOptions& o) {
    internal::Session s(o);
    s.report.parameter_version = p.version();
    s.report.input_size = op.input_size();
    s.report.output_size = op.output_size();
    const auto caps = op.capabilities();
    internal::Model m{"operator", op.input_size(), op.output_size(),
                      [&](const Vector& t) { return op.forward(t, p); }};
    if (caps.jvp)
        m.jvp = [&](const Vector& v) { return op.jvp(x, p, v); };
    if (caps.vjp)
        m.vjp = [&](const Vector& w) { return op.vjp(x, p, w); };
    m.linear = caps.linear;
    internal::verify_model(s, m, x, o.bounds ? &*o.bounds : nullptr,
                           o.forward_reference ? &*o.forward_reference : nullptr);
    return s.finish();
}

} // namespace physopt::verification
