#include "ct/projector.hpp"
#include "mpc/cartpole.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_app_kernels, m) {
    // Share the SDK's registered type across the two extension modules.
    py::module_::import("physopt._native");
    m.def("ct_projector", &physopt::apps::ct_projector, py::arg("shape_zyx"), py::arg("spacing_zyx"),
          py::arg("sources_xyz"), py::arg("detectors_xyz"));
    using physopt::apps::CartPole;
    py::class_<CartPole>(m, "CartPole")
        .def(py::init<double,double,double,double>(), py::arg("cart_mass"), py::arg("pole_mass"),
             py::arg("length"), py::arg("gravity"))
        .def("step", &CartPole::step)
        .def("step_jacobian", &CartPole::step_jacobian)
        .def("rollout", &CartPole::rollout);
}
