#include "binding.hpp"
#include "physopt/solvers/solve.hpp"
#include "physopt/verification/operator_verifier.hpp"
#include "physopt/verification/problem_verifier.hpp"
#include "physopt/verification/report_writer.hpp"
#include <sstream>

namespace physopt::python {
namespace {
solvers::Backend backend(const std::string& method) {
    if (method == "gd") return solvers::Backend::GradientDescent;
    if (method == "lbfgs") return solvers::Backend::LBFGS;
    if (method == "lbfgsb") return solvers::Backend::LBFGSB;
    throw py::value_error("method must be gd, lbfgs, or lbfgsb");
}

void bind_solver(py::module_& m) {
    using R = solvers::SolveResult;
    py::class_<R>(m, "Result")
        .def_property_readonly("status", [](const R& r) { return solvers::name(r.status); })
        .def_property_readonly("success", [](const R& r) { return r.status == TerminationStatus::Success; })
        .def_readonly("message", &R::message)
        .def_property_readonly("x", [](const R& r) -> py::object {
            if (r.solution) return array_copy(*r.solution);
            return py::none();
        })
        .def_readonly("fun", &R::objective_value)
        .def_readonly("iterations", &R::iterations)
        .def_readonly("evaluations", &R::evaluations)
        .def_readonly("objective_evaluations", &R::objective_evaluations)
        .def_readonly("gradient_evaluations", &R::gradient_evaluations)
        .def_readonly("joint_requests", &R::joint_requests)
        .def_readonly("final_evaluations", &R::final_evaluations)
        .def_readonly("projected_gradient_norm", &R::projected_gradient_norm)
        .def_readonly("constraint_violation", &R::constraint_violation)
        .def_readonly("parameter_version", &R::parameter_version)
        .def_readonly("backend_code", &R::backend_code)
        .def_readonly("backend_message", &R::backend_message);
    m.def("solve", [](const Problem& problem, const std::string& method, std::size_t max_iter,
                      std::size_t max_evaluations, double gradient_tol, bool preflight, py::object cancelled) {
        solvers::SolveOptions o;
        o.backend = backend(method);
        o.max_iterations = max_iter;
        o.max_evaluations = max_evaluations;
        o.gradient_tol = gradient_tol;
        o.preflight = preflight;
        if (!cancelled.is_none()) {
            if (!PyCallable_Check(cancelled.ptr())) throw py::type_error("cancelled must be callable");
            o.cancelled = [&cancelled] {
                py::gil_scoped_acquire acquire;
                try {
                    return cancelled().cast<bool>();
                } catch (const py::error_already_set& e) {
                    throw std::runtime_error(std::string("Python cancellation callback: ") + e.what());
                }
            };
        }
        py::gil_scoped_release release;
        return solvers::solve(problem,o);
    });
    m.def("available", [](const std::string& method){ return solvers::available(backend(method)); });
}

void bind_verifier(py::module_& m) {
    using namespace verification;
    using Report = VerificationReport;
    py::class_<Report>(m,"VerificationReport")
        .def_property_readonly("status", [](const Report& r) { return name(r.summary()); })
        .def_property_readonly("parameter_version", [](const Report& r) { return r.parameter_version; })
        .def_property_readonly("checks", [](const Report& r) {
            py::list rows;
            for (const auto& c : r.checks) {
                py::dict entry;
                entry["component"] = c.component;
                entry["check"] = name(c.kind);
                entry["status"] = name(c.decision.status);
                entry["reason"] = name(c.decision.reason);
                entry["detail"] = c.decision.detail;
                rows.append(entry);
            }
            return rows;
        })
        .def("markdown", [](const Report& r) { std::ostringstream os; write_markdown(r,os); return os.str(); })
        .def("csv", [](const Report& r) { std::ostringstream os; write_csv(r,os); return os.str(); });
    auto options = [](std::uint64_t seed, bool one_sided, const std::vector<std::string>& required) {
        VerificationOptions o;
        o.settings.seed = seed;
        o.settings.allow_one_sided = one_sided;
        for (const auto& label : required) {
            bool found = false;
            for (Check c : {Check::Forward, Check::Gradient, Check::Jvp, Check::Vjp, Check::Adjoint}) {
                if (label == name(c)) {
                    o.settings.required.insert(c);
                    found = true;
                    break;
                }
            }
            if (!found) throw py::value_error("unknown required derivative check: " + label);
        }
        return o;
    };
    m.def("verify_problem", [options](const Problem& problem, py::handle at, std::uint64_t seed,
                                      bool one_sided,const std::vector<std::string>& required) {
        const Vector x = vector_input(at);
        const auto o = options(seed, one_sided, required);
        py::gil_scoped_release release;
        return verify_problem(problem,x,o);
    });
    m.def("verify_operator", [options](const Operator& op,py::handle at,std::uint64_t seed,
                                       bool one_sided,const std::vector<std::string>& required) {
        const Vector x = vector_input(at);
        const auto o = options(seed, one_sided, required);
        py::gil_scoped_release release;
        return verify_operator(op,x,{},o);
    });
}
} // namespace
} // namespace physopt::python

PYBIND11_MODULE(_native, m) {
    using namespace physopt::python;
    bind_models(m);
    bind_graph(m);
    bind_solver(m);
    bind_constrained(m);
    bind_verifier(m);
}
