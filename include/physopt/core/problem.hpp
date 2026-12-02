#pragma once

#include "physopt/core/constraint.hpp"
#include "physopt/core/objective.hpp"
#include "physopt/core/variable.hpp"

#include <memory>
#include <vector>

namespace physopt {

// The assembled structure is fixed. Each evaluate_* call shares one parameter
// snapshot across all nested callbacks. Inputs may be outside bounds; evaluating
// an infeasible point returns its mathematical values without clipping.
class Problem {
public:
    Problem(VariableLayout variables, std::shared_ptr<const Objective> objective,
            std::vector<Constraint> constraints = {},
            std::shared_ptr<Parameters> parameters = std::make_shared<Parameters>());

    // Structural checks only. Never evaluates user models or tests feasibility.
    void validate() const;
    Index dimension() const noexcept { return variables_.dimension(); }
    Index constraint_size() const noexcept { return constraint_size_; }
    const VariableLayout& variables() const noexcept { return variables_; }
    Parameters& parameters() noexcept { return *parameters_; }
    const Parameters& parameters() const noexcept { return *parameters_; }
    Vector initial() const { return variables_.initial(); }
    Bounds variable_bounds() const { return variables_.bounds(); }
    Bounds constraint_bounds() const;
    const std::vector<Constraint>& constraint_blocks() const noexcept { return constraints_; }

    bool has_variable_bounds() const { return variables_.has_finite_bound(); }
    bool supports_gradient() const noexcept { return objective_->supports_gradient(); }
    bool supports_joint_evaluation() const noexcept { return objective_->supports_joint_evaluation(); }
    bool supports_constraint_jvp() const noexcept;
    bool supports_constraint_vjp() const noexcept;

    double evaluate_objective(const Vector& x) const;
    Vector evaluate_gradient(const Vector& x) const;
    ValueGradient value_and_grad(const Vector& x) const;
    // Values and JVP are stacked in registration order. With no constraints both
    // are empty; VJP takes empty weights and returns n zeros.
    Vector evaluate_constraints(const Vector& x) const;
    Vector evaluate_constraint_jvp(const Vector& x, const Vector& v) const;
    Vector evaluate_constraint_vjp(const Vector& x, const Vector& w) const;

    // Explicit snapshot overloads use the same evaluation path across a sequence of calls.
    double evaluate_objective(const Vector& x, const ParameterView& snapshot) const;
    Vector evaluate_gradient(const Vector& x, const ParameterView& snapshot) const;
    ValueGradient value_and_grad(const Vector& x, const ParameterView& snapshot) const;
    Vector evaluate_constraints(const Vector& x, const ParameterView& snapshot) const;
    Vector evaluate_constraint_jvp(const Vector& x, const Vector& v, const ParameterView& snapshot) const;
    Vector evaluate_constraint_vjp(const Vector& x, const Vector& w, const ParameterView& snapshot) const;

private:
    VariableLayout variables_;
    std::shared_ptr<const Objective> objective_;
    std::vector<Constraint> constraints_;
    std::shared_ptr<Parameters> parameters_;
    Index constraint_size_ = 0;
};

}  // namespace physopt
