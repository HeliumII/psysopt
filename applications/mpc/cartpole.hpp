#pragma once

#include "physopt/core/operator.hpp"
#include <memory>

namespace physopt::apps {

using State = Eigen::Vector4d;
using StepJacobian = Eigen::Matrix<double,4,5>;

class CartPole {
public:
    CartPole(double cart_mass, double pole_mass, double length, double gravity);
    State step(const State& x, double force, double dt) const;
    StepJacobian step_jacobian(const State& x, double force, double dt) const;
    std::shared_ptr<Operator> rollout(const State& initial, Index horizon, double dt) const;
private:
    double cart_mass_, pole_mass_, length_, gravity_;
};
} // namespace physopt::apps
