#include "physopt/core/problem.hpp"
#include "core/validation.hpp"

#include <algorithm>
#include <utility>

namespace physopt {
namespace {

template<class Evaluate>
Vector stack_values(const std::vector<Constraint>& blocks, Index size, Evaluate evaluate) {
    Vector values(size);
    Index offset = 0;
    for (const auto& block : blocks) {
        values.segment(offset, block.output_size()) = evaluate(block);
        offset += block.output_size();
    }
    return values;
}

}  // namespace

Problem::Problem(VariableLayout variables, std::shared_ptr<const Objective> objective,
                 std::vector<Constraint> constraints, std::shared_ptr<Parameters> parameters)
    : variables_(std::move(variables)), objective_(std::move(objective)),
      constraints_(std::move(constraints)), parameters_(std::move(parameters)) {
    validate();
    for (const auto& block : constraints_) {
        constraint_size_ = checked_size_sum(constraint_size_, block.output_size());
    }
}

void Problem::validate() const {
    if (dimension() == 0 || !objective_ || !parameters_) {
        throw std::invalid_argument("problem requires variables, an objective and parameter storage");
    }
    detail::require_size(objective_->input_size(), dimension(), "objective input");
    for (const auto& block : constraints_) {
        detail::require_size(block.input_size(), dimension(), "constraint input");
    }
}

Bounds Problem::constraint_bounds() const {
    Vector lower(constraint_size_), upper(constraint_size_);
    Index offset = 0;
    for (const auto& block : constraints_) {
        lower.segment(offset, block.output_size()) = block.bounds().lower();
        upper.segment(offset, block.output_size()) = block.bounds().upper();
        offset += block.output_size();
    }
    return {std::move(lower), std::move(upper)};
}

bool Problem::supports_constraint_jvp() const noexcept {
    return std::all_of(constraints_.begin(), constraints_.end(),
        [](const Constraint& block) { return block.capabilities().jvp; });
}

bool Problem::supports_constraint_vjp() const noexcept {
    return std::all_of(constraints_.begin(), constraints_.end(),
        [](const Constraint& block) { return block.capabilities().vjp; });
}

double Problem::evaluate_objective(const Vector& x) const {
    return evaluate_objective(x, parameters_->snapshot());
}
double Problem::evaluate_objective(const Vector& x, const ParameterView& p) const {
    return objective_->evaluate(x, p);
}

Vector Problem::evaluate_gradient(const Vector& x) const {
    return evaluate_gradient(x, parameters_->snapshot());
}
Vector Problem::evaluate_gradient(const Vector& x, const ParameterView& p) const {
    return objective_->gradient(x, p);
}

ValueGradient Problem::value_and_grad(const Vector& x) const {
    return value_and_grad(x, parameters_->snapshot());
}
ValueGradient Problem::value_and_grad(const Vector& x, const ParameterView& p) const {
    return objective_->value_and_grad(x, p);
}

Vector Problem::evaluate_constraints(const Vector& x) const {
    return evaluate_constraints(x, parameters_->snapshot());
}
Vector Problem::evaluate_constraints(const Vector& x, const ParameterView& p) const {
    detail::require_input(x, dimension(), "constraint input");
    return stack_values(constraints_, constraint_size_,
        [&](const Constraint& block) { return block.evaluate(x, p); });
}

Vector Problem::evaluate_constraint_jvp(const Vector& x, const Vector& v) const {
    return evaluate_constraint_jvp(x, v, parameters_->snapshot());
}
Vector Problem::evaluate_constraint_jvp(const Vector& x, const Vector& v, const ParameterView& p) const {
    detail::require_input(x, dimension(), "constraint input");
    detail::require_input(v, dimension(), "constraint direction");
    if (!supports_constraint_jvp()) {
        throw UnsupportedCapability("a constraint block has no JVP");
    }
    return stack_values(constraints_, constraint_size_,
        [&](const Constraint& block) { return block.jvp(x, p, v); });
}

Vector Problem::evaluate_constraint_vjp(const Vector& x, const Vector& w) const {
    return evaluate_constraint_vjp(x, w, parameters_->snapshot());
}
Vector Problem::evaluate_constraint_vjp(const Vector& x, const Vector& w, const ParameterView& p) const {
    detail::require_input(x, dimension(), "constraint input");
    detail::require_input(w, constraint_size_, "constraint weights");
    if (!supports_constraint_vjp()) {
        throw UnsupportedCapability("a constraint block has no VJP");
    }
    Vector result = Vector::Zero(dimension());
    Index offset = 0;
    for (const auto& block : constraints_) {
        result += block.vjp(x, p, w.segment(offset, block.output_size()));
        offset += block.output_size();
    }
    return detail::checked_result(std::move(result), dimension(), "summed constraint VJP");
}

}  // namespace physopt
