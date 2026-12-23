#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "mentions.hpp"

namespace py = pybind11;
using Release = py::call_guard<py::gil_scoped_release>;

PYBIND11_MODULE(aerorag_native, module) {
    module.attr("API_VERSION") = 1;
    py::class_<aero::MentionIndex>(module, "MentionIndex")
        .def(py::init<aero::Words, aero::Words, std::vector<aero::MentionIndex::Record>>())
        .def("search", &aero::MentionIndex::search, Release{});

    py::class_<aero::LexicalIndex>(module, "LexicalIndex")
        .def(py::init([](py::iterable documents) {
            return aero::LexicalIndex([&](auto add) {
                for (auto row : documents) add(row.cast<aero::Words>());
            });
        }))
        .def("get_scores", &aero::LexicalIndex::get_scores, Release{})
        .def("search", &aero::LexicalIndex::search, Release{})
        .def("overlap", &aero::LexicalIndex::overlap, Release{});
}
