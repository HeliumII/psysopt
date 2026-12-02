#include "physopt/verification/constraint_verifier.hpp"
#include "physopt/verification/objective_verifier.hpp"
#include "verification/model.hpp"

namespace physopt::verification {

VerificationReport verify_objective(const Objective& obj, const Vector& x, ParameterView p,
                                    const VerificationOptions& o) {
    internal::Session s(o);
    s.report.parameter_version = p.version();
    s.report.input_size = obj.input_size();
    s.report.output_size = 1;
    internal::Model m{"objective", obj.input_size(), 1,
                      [&](const Vector& t) { return internal::scalar(obj.evaluate(t, p)); }};
    m.objective = true;
    if (obj.supports_gradient())
        m.gradient = [&] { return obj.gradient(x, p); };
    internal::verify_model(s, m, x, o.bounds ? &*o.bounds : nullptr,
                           o.forward_reference ? &*o.forward_reference : nullptr);
    return s.finish();
}

VerificationReport verify_constraint(const Constraint& c, const Vector& x, ParameterView p,
                                     const VerificationOptions& o) {
    internal::Session s(o);
    s.report.parameter_version = p.version();
    s.report.input_size = c.input_size();
    s.report.output_size = c.output_size();
    internal::Model m{"constraints", c.input_size(), c.output_size(),
                      [&](const Vector& t) { return c.evaluate(t, p); }};
    if (c.capabilities().jvp)
        m.jvp = [&](const Vector& v) { return c.jvp(x, p, v); };
    if (c.capabilities().vjp)
        m.vjp = [&](const Vector& w) { return c.vjp(x, p, w); };
    s.report.constraints.push_back({"block0", 0, c.output_size(), {c.output_size()}});
    const auto value = internal::verify_model(s, m, x, o.bounds ? &*o.bounds : nullptr,
                                              o.forward_reference ? &*o.forward_reference : nullptr);
    if (value)
        internal::measure_bounds(s, m.component, Check::ConstraintBounds, *value, c.bounds(),
                                 s.report.constraints);
    return s.finish();
}
} // namespace physopt::verification
