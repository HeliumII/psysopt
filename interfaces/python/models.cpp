#include "binding.hpp"
#include "physopt/core/problem.hpp"
#include "physopt/objectives/basic_objectives.hpp"
#include "physopt/operators/callback_operator.hpp"

namespace physopt::python {
namespace {
// The Python facade strongly owns callbacks in a GC-visible graph. A native
// holder only keeps a weak reference, so closures can point back to their Problem.
using Owner = std::shared_ptr<py::weakref>;

template<class F>
auto with_callback(const Owner& ref, const char* name, F work) {
    py::gil_scoped_acquire acquire;
    try {
        py::object owner = (*ref)();
        if (owner.is_none()) throw std::runtime_error("Python callback owner expired");
        return work(owner.attr(name));
    } catch (const py::error_already_set& error) {
        // Render and release the Python exception while holding the GIL.
        throw std::runtime_error(std::string("Python ") + name + " callback: " + error.what());
    }
}

py::object snapshot(const ParameterView& p) { return py::cast(ParameterView(p)); }

class PythonObjective final : public Objective {
public:
    PythonObjective(Index n, Owner owner, bool gradient, bool joint)
        : Objective(n), owner_(std::move(owner)), gradient_(gradient), joint_(joint) {}
    bool supports_gradient() const noexcept override { return gradient_; }
    bool supports_joint_evaluation() const noexcept override { return joint_; }
private:
    double do_evaluate(const Vector& x, const ParameterView& p) const override {
        return with_callback(owner_, "fun", [&](py::object f) {
            return f(array_copy(x, true), snapshot(p)).cast<double>();
        });
    }
    Vector do_gradient(const Vector& x, const ParameterView& p) const override {
        return with_callback(owner_, "jac", [&](py::object f) {
            return vector_input(f(array_copy(x, true), snapshot(p)));
        });
    }
    ValueGradient do_value_and_grad(const Vector& x, const ParameterView& p) const override {
        return with_callback(owner_, "value_and_grad", [&](py::object f) -> ValueGradient {
            py::object result = f(array_copy(x, true), snapshot(p));
            if (!py::isinstance<py::tuple>(result) || py::len(result) != 2)
                throw py::value_error("value_and_grad must return a (value, gradient) tuple");
            auto pair = py::reinterpret_borrow<py::tuple>(result);
            return {pair[0].cast<double>(), vector_input(pair[1])};
        });
    }
    Owner owner_;
    bool gradient_, joint_;
};

std::shared_ptr<Operator> callback_operator(Index n, Index m, py::object owner, bool jvp, bool vjp, bool linear) {
    auto ref = std::make_shared<py::weakref>(owner);
    auto forward = [ref](const Vector& x, const ParameterView& p) {
        return with_callback(ref, "forward", [&](py::object f) {
            return vector_input(f(array_copy(x, true), snapshot(p)));
        });
    };
    auto product = [ref](const char* name) -> CallbackOperator::Product {
        return [ref, name](const Vector& x, const ParameterView& p, const Vector& direction) {
            return with_callback(ref, name, [&](py::object f) {
                return vector_input(f(array_copy(x, true), snapshot(p), array_copy(direction, true)));
            });
        };
    };
    return std::make_shared<CallbackOperator>(n, m, forward,
        jvp ? product("jvp") : CallbackOperator::Product{},
        vjp ? product("vjp") : CallbackOperator::Product{}, linear);
}

Bounds box(py::handle bounds) {
    auto pair = py::cast<py::tuple>(bounds);
    if (pair.size() != 2) throw py::value_error("bounds must contain lower and upper arrays");
    return Bounds(vector_input(pair[0]), vector_input(pair[1]));
}
} // namespace

void bind_models(py::module_& m) {
    py::class_<ParameterView>(m, "ParameterView")
        .def_property_readonly("version", &ParameterView::version)
        .def("__getitem__", [](const ParameterView& p, const std::string& name) {
            return array_copy(p.at(name), true);
        });
    py::class_<Operator,std::shared_ptr<Operator>>(m, "Operator")
        .def_property_readonly("input_size", &Operator::input_size)
        .def_property_readonly("output_size", &Operator::output_size)
        .def_property_readonly("has_jvp", [](const Operator& o) { return o.capabilities().jvp; })
        .def_property_readonly("has_vjp", [](const Operator& o) { return o.capabilities().vjp; })
        .def("forward", [](const Operator& o, py::handle x) { return array_copy(o.forward(vector_input(x),{})); })
        .def("jvp", [](const Operator& o, py::handle x, py::handle v) {
            return array_copy(o.jvp(vector_input(x), {}, vector_input(v)));
        })
        .def("vjp", [](const Operator& o, py::handle x, py::handle w) {
            return array_copy(o.vjp(vector_input(x), {}, vector_input(w)));
        });
    m.def("callback_operator", &callback_operator);
    py::class_<Objective,std::shared_ptr<Objective>>(m, "Objective")
        .def_property_readonly("input_size", &Objective::input_size);
    m.def("callback_objective", [](Index n, py::object owner, bool jac, bool joint) -> std::shared_ptr<Objective> {
        return std::make_shared<PythonObjective>(n, std::make_shared<py::weakref>(owner), jac, joint);
    });
    m.def("squared_l2_loss", [](std::shared_ptr<Operator> op, py::handle y) -> std::shared_ptr<Objective> {
        return std::make_shared<SquaredL2Loss>(std::move(op),vector_input(y));
    });
    py::class_<Variable>(m, "Variable")
        .def(py::init([](std::string name, const Shape& shape, py::handle init, py::handle bounds) {
            return Variable(std::move(name),shape,vector_input(init),
                bounds.is_none() ? std::optional<Bounds>{} : box(bounds));
        })).def_property_readonly("dimension", &Variable::dimension);
    py::class_<Constraint>(m, "Constraint").def(py::init([](std::shared_ptr<Operator> op, py::handle bounds) {
        return Constraint(std::move(op),box(bounds));
    }));
    py::class_<Problem>(m, "Problem")
        .def(py::init([](const std::vector<Variable>& vars, std::shared_ptr<Objective> obj,
                        std::vector<Constraint> constraints) {
            VariableLayout layout;
            for (const auto& var : vars) layout.add(var);
            return Problem(std::move(layout),std::move(obj),std::move(constraints));
        }))
        .def_property_readonly("dimension", &Problem::dimension)
        .def("snapshot", [](const Problem& p) { return p.parameters().snapshot(); })
        .def_property_readonly("initial", [](const Problem& p) { return array_copy(p.initial()); })
        .def_property_readonly("has_gradient", &Problem::supports_gradient)
        .def_property_readonly("has_constraint_jvp", &Problem::supports_constraint_jvp)
        .def_property_readonly("bounds", [](const Problem& p) {
            auto x=p.variable_bounds(), c=p.constraint_bounds();
            return py::make_tuple(array_copy(x.lower()),array_copy(x.upper()),array_copy(c.lower()),array_copy(c.upper()));
        })
        .def("frozen_value", [](const Problem& p, py::handle x, const ParameterView& s) {return p.evaluate_objective(vector_input(x),s);})
        .def("frozen_gradient", [](const Problem& p, py::handle x, const ParameterView& s) {return array_copy(p.evaluate_gradient(vector_input(x),s));})
        .def("frozen_constraints", [](const Problem& p, py::handle x, const ParameterView& s) {return array_copy(p.evaluate_constraints(vector_input(x),s));})
        .def("frozen_jvp", [](const Problem& p, py::handle x, const ParameterView& s, py::handle v) {return array_copy(p.evaluate_constraint_jvp(vector_input(x),vector_input(v),s));})
        .def("set_parameter", [](Problem& p, const std::string& name, py::handle v) {
            p.parameters().set(name,vector_input(v));
        })
        .def("value", [](const Problem& p, py::handle x) { return p.evaluate_objective(vector_input(x)); })
        .def("gradient", [](const Problem& p, py::handle x) { return array_copy(p.evaluate_gradient(vector_input(x))); })
        .def("value_and_grad", [](const Problem& p, py::handle x) {
            auto both = p.value_and_grad(vector_input(x));
            return py::make_tuple(both.value, array_copy(both.gradient));
        })
        .def("constraints", [](const Problem& p, py::handle x) { return array_copy(p.evaluate_constraints(vector_input(x))); });
}
} // namespace physopt::python
