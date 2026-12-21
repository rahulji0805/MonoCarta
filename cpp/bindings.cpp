#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>

#include "hamming_matcher.h"

namespace py = pybind11;

// c_style without forcecast: a wrong dtype is an error instead of a hidden conversion.
template <typename T>
using Array = py::array_t<T, py::array::c_style>;

template <typename T>
void require(const Array<T>& array, py::ssize_t rows, py::ssize_t columns, const char* name) {
    const bool ok = columns == 1 ? array.ndim() == 1 && array.shape(0) == rows
                                 : array.ndim() == 2 && array.shape(0) == rows &&
                                       array.shape(1) == columns;
    if (!ok) throw std::invalid_argument(std::string(name) + " has the wrong shape");
}

py::tuple match(HammingMatcher& self, const Array<uint8_t>& a, const Array<uint8_t>& b,
                const std::optional<Array<float>>& lines,
                const std::optional<Array<float>>& points,
                const std::optional<Array<float>>& max_distances,
                const std::optional<Array<bool>>& is_free_a,
                const std::optional<Array<bool>>& is_free_b) {
    if (a.ndim() != 2 || b.ndim() != 2) throw std::invalid_argument("descriptors must be 2D");
    const auto na = a.shape(0), nb = b.shape(0);
    require(a, na, 32, "a");
    require(b, nb, 32, "b");
    Gate gate;
    if (lines) {
        if (!points || !max_distances || !is_free_a || !is_free_b) {
            throw std::invalid_argument("the gate needs all five arrays");
        }
        require(*lines, na, 3, "lines");
        require(*points, nb, 2, "points");
        require(*max_distances, nb, 1, "max_distances");
        require(*is_free_a, na, 1, "is_free_a");
        require(*is_free_b, nb, 1, "is_free_b");
        gate = {lines->data(), points->data(), max_distances->data(),
                reinterpret_cast<const uint8_t*>(is_free_a->data()),
                reinterpret_cast<const uint8_t*>(is_free_b->data())};
    }
    Array<int32_t> best(na), best_of_b(nb);
    Array<float> best_distance(na), second_distance(na);
    self.match(a.data(), static_cast<int>(na), b.data(), static_cast<int>(nb), gate,
               best.mutable_data(), best_distance.mutable_data(), second_distance.mutable_data(),
               best_of_b.mutable_data());
    return py::make_tuple(best, best_distance, second_distance, best_of_b);
}

PYBIND11_MODULE(_cuda_matcher, module) {
    module.doc() = "CUDA brute-force matching of 256-bit descriptors";
    py::class_<HammingMatcher>(module, "HammingMatcher")
        .def(py::init<>())
        .def("match", &match, py::arg("a"), py::arg("b"), py::arg("lines") = py::none(),
             py::arg("points") = py::none(), py::arg("max_distances") = py::none(),
             py::arg("is_free_a") = py::none(), py::arg("is_free_b") = py::none())
        .def_property_readonly("last_kernel_ms", &HammingMatcher::last_kernel_ms);
}
