#include "binding.hpp"
#include "physopt/graph/graph.hpp"
#include "physopt/graph/ops.hpp"

namespace physopt::python {
void bind_graph(py::module_& m) {
    using namespace graph;
    py::class_<NodeId>(m, "NodeId");
    py::class_<GraphBuilder>(m, "GraphBuilder")
        .def(py::init<Index>())
        .def("variable", &GraphBuilder::variable)
        .def("parameter", &GraphBuilder::parameter)
        .def("constant", [](GraphBuilder& b, py::handle value) { return b.constant(vector_input(value)); })
        .def("apply", [](GraphBuilder& b, std::shared_ptr<Operator> op, std::vector<NodeId> parents) {
            return b.apply(std::move(op),std::move(parents));
        })
        .def("objective", [](const GraphBuilder& b, NodeId out) -> std::shared_ptr<Objective> {
            return std::make_shared<GraphObjective>(b.compile({out}));
        })
        .def("operator", [](const GraphBuilder& b, std::vector<NodeId> outputs) -> std::shared_ptr<Operator> {
            return std::make_shared<GraphOperator>(b.compile(std::move(outputs)));
        });
    auto gm = m.def_submodule("ops");
    gm.def("add", &ops::add);
    gm.def("subtract", &ops::subtract);
    gm.def("multiply", &ops::multiply);
    gm.def("scale", &ops::scale);
    gm.def("square", &ops::square);
    gm.def("sum", &ops::sum);
    gm.def("squared_l2", &ops::squared_l2);
    gm.def("squared_hinge", &ops::squared_hinge);
    gm.def("smoothness", &ops::smoothness);
    gm.def("slice", &ops::slice);
    gm.def("gather", &ops::gather);
    gm.def("concat", &ops::concat);
}
} // namespace physopt::python
