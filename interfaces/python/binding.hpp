#pragma once

#include "physopt/core/types.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <limits>

namespace physopt::python {
namespace py = pybind11;

// py::array_t's default caster can silently cast dtype and normalize strides.
inline Vector vector_input(py::handle obj) {
    if (!py::isinstance<py::array>(obj))
        throw py::type_error("expected a NumPy ndarray");
    auto a = py::reinterpret_borrow<py::array>(obj);
    if (!a.dtype().equal(py::dtype::of<double>()))
        throw py::type_error("expected native-endian float64");
    if (a.ndim() != 1 || !a.shape(0) || a.strides(0) != sizeof(double))
        throw py::value_error("expected a nonempty contiguous one-dimensional array with positive stride");
    const auto n = a.shape(0);
    if (n > std::numeric_limits<Index>::max() / static_cast<Index>(sizeof(double)))
        throw py::value_error("array too large");
    Vector v(n);
    // Also valid for an unaligned but contiguous numpy view.
    std::memcpy(v.data(), a.data(), static_cast<std::size_t>(n) * sizeof(double));
    return v;
}

inline py::array_t<double> array_copy(const Vector& value, bool readonly = false) {
    py::array_t<double> result(value.size());
    if (value.size())
        std::memcpy(result.mutable_data(), value.data(), sizeof(double) * static_cast<std::size_t>(value.size()));
    if (readonly) result.attr("setflags")(false);
    return result;
}

void bind_models(py::module_& m);
void bind_graph(py::module_& m);
void bind_constrained(py::module_& m);
} // namespace physopt::python
