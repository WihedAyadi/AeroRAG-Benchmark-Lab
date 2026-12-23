#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "builder.hpp"

namespace py = pybind11;
using Release = py::call_guard<py::gil_scoped_release>;

// Return the same node-link fields as NetworkX. The caller handles JSON encoding
// and atomic publication. No Python object is retained in the search index.
static py::tuple build_graph(py::tuple docs, py::iterable clauses, std::size_t max_refs) {
    using namespace pybind11::literals;
    aero::GraphBuilder builder(docs.cast<aero::Words>(), max_refs);
    for (auto item : clauses) {
        const auto clause = item.cast<std::pair<aero::Id, aero::GraphBuilder::Entities>>();
        builder.add(clause.first, clause.second);
    }
    py::list nodes, edges;
    auto sources = [&](const std::vector<aero::Id>& rows) {
        py::list ids;
        for (auto row : rows) ids.append(docs[row]);
        return ids;
    };
    auto index = std::move(builder).finish(
        [&](const auto& name, bool named, const auto& rows, double idf) {
            nodes.append(py::dict("named"_a=named, "mentions"_a=sources(rows),
                                  "idf"_a=idf, "id"_a=name));
        },
        [&](const auto& a, const auto& b, const auto& rows) {
            edges.append(py::dict("relation"_a="co_occurs", "sources"_a=sources(rows),
                                  "source"_a=a, "target"_a=b));
        });
    return py::make_tuple(std::move(index), nodes, edges);
}

PYBIND11_MODULE(aerorag_native, module) {
    module.attr("API_VERSION") = 2;
    module.def("build_graph", &build_graph);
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
