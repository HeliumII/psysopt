#include "binding.hpp"
#include "physopt/solvers/sqp.hpp"

namespace physopt::python {
void bind_constrained(py::module_& m) {
    m.def("sqp", [](const Problem& problem, std::size_t iterations, std::size_t budget, double tol,
                   bool preflight, py::object cancelled, py::object warm) {
        solvers::SolveOptions o;
        o.max_iterations=iterations; o.max_evaluations=budget; o.gradient_tol=tol; o.preflight=preflight;
        if (!cancelled.is_none()) o.cancelled=[&](){py::gil_scoped_acquire gil;return cancelled().cast<bool>();};
        std::optional<solvers::SqpWarmStart> start;
        if (!warm.is_none()) {
            auto w=warm.cast<py::tuple>();
            auto v=w[2].cast<py::array_t<double,py::array::c_style>>();
            if(v.ndim()!=1) throw py::value_error("Expected a flat vector of multipliers");
            start=solvers::SqpWarmStart{&problem,w[0].cast<std::uint64_t>(),vector_input(w[1]),
                Eigen::Map<const Vector>(v.data(),v.size())};
        }
        solvers::SqpResult r;
        { py::gil_scoped_release release; r=solvers::solve_sqp(problem,o,start?&*start:nullptr); }
        py::dict d, k; py::list layout;
        for(const auto& s:r.layout) layout.append(py::make_tuple(s.source,s.equality?"equal":s.sign<0?"lower":"upper"));
        d["layout"]=layout; d["status"]=solvers::name(r.status); d["message"]=r.message;
        if(r.solution) d["x"]=array_copy(*r.solution);
        d["fun"]=r.objective_value; d["initial_violation"]=r.initial_violation;
        if(r.multipliers) d["multipliers"]=array_copy(*r.multipliers);
        if(r.kkt) {
            k["stationarity"]=r.kkt->stationarity; k["primal"]=r.kkt->primal;
            k["dual"]=r.kkt->dual; k["complementarity"]=r.kkt->complementarity; d["kkt"]=k;
        }
        d["parameter_version"]=r.parameter_version; d["iterations"]=r.iterations; d["evaluations"]=r.evaluations;
        d["damped_updates"]=r.damped_updates; d["skipped_updates"]=r.skipped_updates; d["step_lengths"]=r.step_lengths;
        return d;
    });
}
} // namespace physopt::python
