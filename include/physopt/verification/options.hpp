#pragma once

#include "physopt/core/bounds.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>

namespace physopt::verification {

enum class Check {
    Setup,
    Forward,
    Repeatability,
    ForwardOracle,
    Jvp,
    Vjp,
    Adjoint,
    Linearity,
    Gradient,
    GradientOracle,
    VariableBounds,
    ConstraintBounds
};
enum class Call { Forward, Gradient, Jvp, Vjp };
using CallLimits = std::array<std::size_t, 4>; // in Call order

struct Tolerance {
    double absolute;
    double relative;
};

struct Settings {
    Tolerance analytic{1e-12, 1e-10}, difference{1e-8, 1e-6}, one_sided{1e-7, 1e-5};
    Tolerance repeatability{1e-12, 1e-10}, stability{1e-8, 1e-5}, slope_gap{1e-7, 1e-4};
    double scale_floor = 1e-12;
    double perturbation_rtol = 0.02;
    double feasibility_atol = 1e-10;
    std::optional<double> component_atol;
    std::vector<double> steps{1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8};
    bool absolute_steps = false;
    bool normalize_user_directions = false;
    bool respect_bounds = true;
    bool allow_one_sided = false;
    std::size_t stable_steps = 2;
    std::size_t repeats = 3;
    std::uint64_t seed = 42;
    std::size_t random_directions = 3, random_weights = 2;
    std::vector<Index> input_axes, output_axes; // explicit coordinate probes
    bool block_probes = true;
    std::size_t max_directions = 16, max_weights = 8;
    CallLimits global_budget{4096, 64, 256, 512}, check_budget{1024, 64, 128, 256};
    std::size_t value_limit = 0; // opt in to saving all values of small vectors
    std::set<Check> disabled, required;
    void validate() const;
};

struct VerificationOptions {
    Settings settings;
    std::string model_id = "model", sample_id;
    std::vector<Vector> directions, weights;
    std::optional<Bounds> bounds;                                // known input box for a standalone model
    std::function<bool(const Vector&)> domain;                   // side-effect-free model domain
    std::optional<Vector> forward_reference, gradient_reference; // for a Problem, forward_reference is f(x)
    std::optional<Vector> constraint_reference;                  // independent stacked c(x) for a Problem
};

} // namespace physopt::verification
