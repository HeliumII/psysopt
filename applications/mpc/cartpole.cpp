#include "cartpole.hpp"
#include <unsupported/Eigen/AutoDiff>
#include <cmath>
#include <stdexcept>

namespace physopt::apps {
namespace {
template<class T> using StateOf = Eigen::Matrix<T,4,1>;

struct Equations {
    double mc, mp, length, gravity;

    // Point mass at (position + length*sin(angle), length*cos(angle)).
    // State order is cart position, upright angle, cart speed, angular speed.
    template<class T>
    StateOf<T> flow(const StateOf<T>& x, const T& force) const {
        using std::sin;
        using std::cos;
        const T s = sin(x[1]), c = cos(x[1]);
        const T acceleration = (force + mp*s*(length*x[3]*x[3] - gravity*c)) / (mc+mp*s*s);
        StateOf<T> derivative;
        derivative << x[2], x[3], acceleration, (gravity*s - c*acceleration)/length;
        return derivative;
    }
    template<class T>
    StateOf<T> rk4(const StateOf<T>& x, const T& force, double dt) const {
        const auto k1 = flow<T>(x,force);
        const auto k2 = flow<T>(x + (dt/2)*k1,force);
        const auto k3 = flow<T>(x + (dt/2)*k2,force);
        const auto k4 = flow<T>(x + dt*k3,force);
        return x + (dt/6)*(k1 + 2.0*k2 + 2.0*k3 + k4);
    }
};

void check_step(const State& x, double force, double dt) {
    if (!x.allFinite() || !std::isfinite(force) || !std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument("finite state/force and positive finite time step required");
}

class Rollout final : public Operator {
public:
    Rollout(CartPole model, const State& initial, Index horizon, double dt)
        : Operator(horizon,shape_size({horizon,4})), model_(model), initial_(initial), dt_(dt) {
        check_step(initial,0.,dt);
    }
    OperatorCapabilities capabilities() const noexcept override { return {true,true,false}; }
private:
    Vector do_forward(const Vector& u, const ParameterView&) const override {
        State state = initial_;
        Vector path(output_size());
        for (Index k=0; k<u.size(); ++k) {
            state = model_.step(state,u[k],dt_);
            path.segment<4>(4*k) = state;
        }
        return path;
    }
    Vector do_jvp(const Vector& u, const ParameterView&, const Vector& du) const override {
        State state = initial_, tangent = State::Zero();
        Vector path(output_size());
        for (Index k=0; k<u.size(); ++k) {
            const StepJacobian j = model_.step_jacobian(state,u[k],dt_);
            tangent = (j.leftCols<4>()*tangent + j.col(4)*du[k]).eval();
            state = model_.step(state,u[k],dt_);
            path.segment<4>(4*k) = tangent;
        }
        return path;
    }
    Vector do_vjp(const Vector& u, const ParameterView&, const Vector& weight) const override {
        std::vector<StepJacobian> local;
        local.reserve(u.size());
        State state = initial_;
        for (Index k=0; k<u.size(); ++k) {
            local.push_back(model_.step_jacobian(state,u[k],dt_));
            state = model_.step(state,u[k],dt_);
        }
        Vector gradient(u.size());
        State adjoint = State::Zero();
        for (Index k=u.size(); k-- > 0;) {
            adjoint += weight.segment<4>(4*k);  // weight attached to x[k+1]
            gradient[k] = local[k].col(4).dot(adjoint);
            adjoint = (local[k].leftCols<4>().transpose()*adjoint).eval();
        }
        return gradient;
    }
    CartPole model_;
    State initial_;
    double dt_;
};
} // namespace

CartPole::CartPole(double mc, double mp, double length, double gravity)
    : cart_mass_(mc), pole_mass_(mp), length_(length), gravity_(gravity) {
    for (double p : {mc,mp,length,gravity}) {
        if (!std::isfinite(p) || p <= 0) throw std::invalid_argument("physical parameters must be positive and finite");
    }
}
State CartPole::step(const State& x, double force, double dt) const {
    check_step(x,force,dt);
    return Equations{cart_mass_,pole_mass_,length_,gravity_}.rk4(x,force,dt);
}
StepJacobian CartPole::step_jacobian(const State& x, double force, double dt) const {
    check_step(x,force,dt);
    using Derivative = Eigen::Matrix<double,5,1>;
    using Dual = Eigen::AutoDiffScalar<Derivative>;
    StateOf<Dual> state;
    for (int i=0; i<4; ++i) state[i] = Dual(x[i],Derivative::Unit(i));
    const Dual control(force,Derivative::Unit(4));
    const auto next = Equations{cart_mass_,pole_mass_,length_,gravity_}.rk4(state,control,dt);
    StepJacobian jacobian;
    for (int i=0; i<4; ++i) jacobian.row(i) = next[i].derivatives().transpose();
    return jacobian;
}
std::shared_ptr<Operator> CartPole::rollout(const State& initial, Index horizon, double dt) const {
    return std::make_shared<Rollout>(*this,initial,horizon,dt);
}
} // namespace physopt::apps
