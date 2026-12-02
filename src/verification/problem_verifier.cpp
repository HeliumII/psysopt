#include "physopt/verification/problem_verifier.hpp"
#include "verification/model.hpp"

#include <algorithm>

namespace physopt::verification::internal {

void measure_bounds(Session& s, const std::string& component, Check check, const Vector& y,
                    const Bounds& bounds, const std::vector<Block>& blocks) {
    if (s.options.settings.disabled.count(check)) {
        record(s, component, check, false, {Status::Skipped, Reason::Disabled});
        return;
    }
    auto& row = record(s, component, check, true, {});
    row.decision = guarded([&] {
        vector_contract(y, bounds.size());
        ViolationSummary info;
        info.tolerance = s.options.settings.feasibility_atol;
        std::size_t block = 0;
        for (Index i = 0; i < y.size(); ++i) {
            while (block + 1 < blocks.size() && i >= blocks[block + 1].offset)
                ++block;
            double excess = 0;
            if (y[i] < bounds.lower()[i])
                excess = bounds.lower()[i] - y[i];
            if (y[i] > bounds.upper()[i])
                excess = y[i] - bounds.upper()[i];
            finite(excess);
            info.maximum = std::max(info.maximum, excess);
            info.l2 = std::hypot(info.l2, excess);
            if (excess > info.tolerance) {
                ++info.count;
                Violation v{blocks.at(block).name, i, y[i], excess};
                const auto pos = std::lower_bound(
                    info.worst.begin(), info.worst.end(), v,
                    [](const Violation& a, const Violation& b) { return a.excess > b.excess; });
                if (pos != info.worst.end() || info.worst.size() < 8)
                    info.worst.insert(pos, v);
                if (info.worst.size() > 8)
                    info.worst.pop_back();
            }
        }
        finite(info.l2);
        s.report.violations[component] = std::move(info);
        s.report.vectors[component + "/lower"] = summarize(bounds.lower(), s.options.settings.value_limit);
        s.report.vectors[component + "/upper"] = summarize(bounds.upper(), s.options.settings.value_limit);
    });
    if (row.decision.status == Status::Pass)
        row.decision.detail = "measured excess at the supplied point";
}

} // namespace physopt::verification::internal

namespace physopt::verification {

VerificationReport verify_problem(const Problem& problem, const Vector& x, const VerificationOptions& o) {
    internal::Session s(o);
    auto& r = s.report;
    r.input_size = problem.dimension();
    r.output_size = problem.constraint_size();
    const auto p = problem.parameters().snapshot();
    r.parameter_version = p.version();
    const auto status = internal::guarded([&] {
        s.validate();
        problem.validate();
        internal::vector_contract(x, problem.dimension());
        Index offset = 0;
        const auto& layout = problem.variables();
        for (std::size_t i = 0; i < layout.block_count(); ++i) {
            const auto& var = layout.variable_at(i);
            r.variables.push_back({var.name(), offset, var.dimension(), var.shape()});
            offset += var.dimension();
        }
        offset = 0;
        for (const auto& c : problem.constraint_blocks()) {
            r.constraints.push_back({"block" + std::to_string(r.constraints.size()),
                                     offset,
                                     c.output_size(),
                                     {c.output_size()}});
            offset += c.output_size();
        }
        auto box = problem.variable_bounds();
        internal::measure_bounds(s, "variables", Check::VariableBounds, x, box, r.variables);
        if (o.bounds) {
            if (o.bounds->size() != box.size())
                throw DimensionError("additional input box dimension");
            box = Bounds(box.lower().cwiseMax(o.bounds->lower()), box.upper().cwiseMin(o.bounds->upper()));
        }
        internal::Model obj{"objective", problem.dimension(), 1, [&](const Vector& t) {
                                return internal::scalar(problem.evaluate_objective(t, p));
                            }};
        obj.objective = true;
        if (problem.supports_gradient())
            obj.gradient = [&] { return problem.evaluate_gradient(x, p); };
        internal::verify_model(s, obj, x, &box, o.forward_reference ? &*o.forward_reference : nullptr);
        if (problem.constraint_size() == 0) {
            for (Check k :
                 {Check::Forward, Check::Jvp, Check::Vjp, Check::Adjoint, Check::ConstraintBounds})
                internal::record(s, "constraints", k, false,
                                 {Status::NotApplicable, Reason::EmptyConstraints});
            return;
        }
        internal::Model c{"constraints", problem.dimension(), problem.constraint_size(),
                          [&](const Vector& t) { return problem.evaluate_constraints(t, p); }};
        if (problem.supports_constraint_jvp())
            c.jvp = [&](const Vector& v) { return problem.evaluate_constraint_jvp(x, v, p); };
        if (problem.supports_constraint_vjp())
            c.vjp = [&](const Vector& w) { return problem.evaluate_constraint_vjp(x, w, p); };
        const auto value = internal::verify_model(
            s, c, x, &box, o.constraint_reference ? &*o.constraint_reference : nullptr);
        if (value)
            internal::measure_bounds(s, c.component, Check::ConstraintBounds, *value,
                                     problem.constraint_bounds(), r.constraints);
        else
            internal::record(s, c.component, Check::ConstraintBounds, true,
                             {Status::Skipped, Reason::NoReference, "constraint values unavailable"});
    });
    if (status.status != Status::Pass)
        internal::record(s, "problem", Check::Setup, true, status);
    return s.finish();
}
} // namespace physopt::verification
