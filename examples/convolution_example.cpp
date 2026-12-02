#include "convolution_problem.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

int main() {
    const auto problem = physopt::example::make_convolution_problem();
    const physopt::Vector x = problem.initial();
    const physopt::Vector gradient = problem.evaluate_gradient(x);
    const physopt::Vector v = Eigen::Vector4d(0.5, -0.25, 0.125, -0.25);
    physopt::Vector w(5);
    w << 0.25, -1, 0.75, -0.5, 1;

    const double h = 1e-6;
    const double slope = gradient.dot(v);
    const double fd = (problem.evaluate_objective(x + h * v)
                       - problem.evaluate_objective(x - h * v)) / (2 * h);
    const physopt::Vector jv = problem.evaluate_constraint_jvp(x, v);
    const physopt::Vector jtw = problem.evaluate_constraint_vjp(x, w);
    const physopt::Vector fd_constraint = (problem.evaluate_constraints(x + h * v)
                                          - problem.evaluate_constraints(x - h * v)) / (2 * h);
    const double objective_error = std::abs(slope - fd);
    const double constraint_error = (jv - fd_constraint).lpNorm<Eigen::Infinity>();
    const double lhs = jv.dot(w), rhs = v.dot(jtw);
    const double adjoint_error = std::abs(lhs - rhs);
    const bool verified = objective_error <= 1e-8 && constraint_error <= 1e-8
        && adjoint_error <= 1e-12 + 1e-10 * std::max(std::abs(lhs), std::abs(rhs));

    std::cout << std::setprecision(12)
              << "x0 = " << x.transpose() << '\n'
              << "f(x0) = " << problem.evaluate_objective(x) << '\n'
              << "gradient = " << gradient.transpose() << '\n'
              << "c(x0) = " << problem.evaluate_constraints(x).transpose() << '\n'
              << "constraint JVP = " << jv.transpose() << '\n'
              << "constraint VJP = " << jtw.transpose() << '\n'
              << "objective directional derivative = " << slope << ", central difference = " << fd << '\n'
              << "objective directional error = " << objective_error << '\n'
              << "constraint directional error (max abs) = " << constraint_error << '\n'
              << "constraint adjoint error = " << adjoint_error << '\n'
              << "derivative verification = " << (verified ? "PASS" : "FAIL") << '\n';
    return verified ? EXIT_SUCCESS : EXIT_FAILURE;
}
