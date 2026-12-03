#pragma once
#include "physopt/solvers/solve.hpp"

namespace physopt::solvers {

// Rows are equalities first, then inequalities. Within each group, constraint
// outputs precede variable bounds, with the lower side before the upper side.
struct ConstraintSide {
    Index source;
    double sign, bound;
    bool equality;
};
struct KktResidual {
    double stationarity, primal, dual, complementarity;
    double maximum() const;
};
struct QpStep {
    bool solved = false;
    std::string message;
    Vector step, multipliers;
};
QpStep solve_convex_qp(const Eigen::MatrixXd& hessian, const Vector& gradient,
                      const Eigen::MatrixXd& jacobian, const Vector& residual,
                      Index equalities, const Vector& initial_multipliers, double tolerance);

struct SqpResult : Result {
    std::vector<ConstraintSide> layout;
    std::optional<KktResidual> kkt;
    std::optional<Vector> multipliers;
    std::optional<double> initial_violation;
    std::uint64_t parameter_version = 0;
    std::size_t damped_updates = 0, skipped_updates = 0;
    std::vector<double> step_lengths;
};
struct SqpWarmStart {
    const Problem* owner;
    std::uint64_t parameter_version;
    Vector x, multipliers;
};
SqpResult solve_sqp(const Problem& problem, const SolveOptions& options = {},
                    const SqpWarmStart* warm = nullptr);
} // namespace physopt::solvers
