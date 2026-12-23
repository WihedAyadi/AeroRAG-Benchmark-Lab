// Standalone sanitizer target. Exercise the same immutable data from four threads.
#include "builder.hpp"

#include <cassert>
#include <future>
#include <iostream>

int main() {
    using namespace aero;
    Words docs;
    for (int i = 0; i < 2000; ++i) docs.push_back("d" + std::to_string(i));
    GraphBuilder builder(docs, 1000000);
    std::vector<Words> tokens;
    for (Id i = 0; i < docs.size(); ++i) {
        GraphBuilder::Entities row{{"rotor", false}, {"pump", false}};
        Words items;
        for (int j = 0; j < 13; ++j) {
            auto code = "AB-" + std::to_string((i * 3 + j) % 1000);
            row.emplace_back(code, true);
            items.push_back(code);
        }
        items.push_back("rotor");
        tokens.push_back(std::move(items));
        builder.add(i, row);
        builder.add(i, row);  // Duplicate mentions in the same passage.
    }
    std::size_t nodes = 0, edges = 0;
    const auto graph = std::move(builder).finish(
        [&](auto&&...) { ++nodes; }, [&](auto&&...) { ++edges; });
    assert(nodes == 1002 && edges == 14000);
    const LexicalIndex lex([&](auto add) {
        for (const auto& doc : tokens) add(doc);
    });
    const Words terms{"rotor", "AB-3", "missing", "rotor", "AB-200"};
    const auto paths = graph.search(terms, 100), ranks = lex.search(terms, 100);
    assert(paths.size() == 100 && ranks.size() == 100);
    std::vector<std::future<void>> jobs;
    for (int thread = 0; thread < 4; ++thread) {
        jobs.emplace_back(std::async(std::launch::async, [&] {
            for (int i = 0; i < 100; ++i) {
                assert(graph.search(terms, 100) == paths);
                assert(lex.search(terms, 100) == ranks);
                auto overlap = lex.overlap({0, 1, 2}, {{"rotor", 1}, {"AB-1", 3}},
                                           {{"AB-0", "AB-1"}}, {});
                assert(overlap[0].first == 4 && overlap[0].second == 1);
                assert(overlap[1].first == 1 && graph.search({}, 100).empty());
            }
        }));
    }
    for (auto& job : jobs) job.get();
    std::cout << "Verified 400 concurrent search and overlap comparisons\n";
}
