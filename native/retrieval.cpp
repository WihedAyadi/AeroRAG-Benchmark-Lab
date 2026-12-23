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
    // Millions of edge fields can repeat a small vocabulary. Reuse these
    // strings only while exporting this snapshot, without global interning.
    const py::str relation("relation"), co_occurs("co_occurs"), refs("sources");
    const py::str source("source"), target("target");
    std::unordered_map<std::string, py::str> labels;
    auto label = [&](const std::string& word) -> const py::str& {
        return labels.try_emplace(word, word).first->second;
    };
    auto sources = [&](const std::vector<aero::Id>& rows) {
        py::list ids;
        for (auto row : rows) ids.append(docs[row]);
        return ids;
    };
    auto index = std::move(builder).finish(
        [&](const auto& name, bool named, const auto& rows, double idf) {
            nodes.append(py::dict("named"_a=named, "mentions"_a=sources(rows),
                                  "idf"_a=idf, "id"_a=label(name)));
        },
        [&](const auto& a, const auto& b, const auto& rows) {
            py::dict fields;
            fields[relation] = co_occurs;
            fields[refs] = sources(rows);
            fields[source] = label(a);
            fields[target] = label(b);
            edges.append(fields);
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
