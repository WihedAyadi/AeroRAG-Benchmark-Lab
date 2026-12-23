#pragma once

#include "retrieval.hpp"

#include <unordered_set>

namespace aero {
class MentionIndex {
    using Link = std::pair<Id, Id>;  // Neighbor and the first supporting passage.
    struct Node {
        double idf;
        bool named;
        std::vector<Id> direct;
        std::vector<Link> links;
    };

    Words documents_, names_;
    std::unordered_map<std::string, Id> ids_;
    std::vector<Node> nodes_;

    // Each seed credits a destination at most once. Visit direct mentions first
    // and keep the first bridge on ties, exactly like the reference traversal.
    template <typename Visit>
    void walk(const std::vector<Id>& seeds, Visit visit) const {
        std::vector<Id> last(documents_.size(), missing);
        for (const Id seed : seeds) {
            const auto& node = nodes_[seed];
            for (const Id row : node.direct) {
                last[row] = seed;
                visit(row, seed, missing, missing);
            }
            for (const auto& [target, via] : node.links) {
                const auto& mentions = nodes_[target].direct;
                for (std::size_t i = 0; i < std::min<std::size_t>(32, mentions.size()); ++i) {
                    const Id row = mentions[i];
                    if (last[row] == seed) continue;
                    last[row] = seed;
                    visit(row, seed, target, via);
                }
            }
        }
    }

public:
    using Record = std::tuple<double, bool, std::vector<Id>, std::vector<Link>>;

    MentionIndex(Words documents, Words names, std::vector<Record> records)
        : documents_(std::move(documents)), names_(std::move(names)) {
        checked_id(documents_.size());
        checked_id(names_.size());
        if (records.size() != names_.size())
            throw std::invalid_argument("Expected one record per graph node");
        nodes_.reserve(names_.size());
        for (Id i = 0; i < names_.size(); ++i) {
            if (!ids_.emplace(names_[i], i).second)
                throw std::invalid_argument("Duplicate graph node");
            auto& [idf, named, direct, links] = records[i];
            if (!std::isfinite(idf) || idf <= 0)
                throw std::invalid_argument("Invalid graph weight");
            for (Id row : direct) {
                if (row >= documents_.size()) throw std::out_of_range("Invalid graph mention");
            }
            for (const auto& [target, via] : links) {
                if (target >= names_.size() || via >= documents_.size())
                    throw std::out_of_range("Invalid graph link");
            }
            nodes_.push_back({idf, named, std::move(direct), std::move(links)});
        }
        // NetworkX iteration order breaks equal-IDF ties. Select once per snapshot.
        for (auto& node : nodes_) {
            auto& links = node.links;
            std::stable_sort(links.begin(), links.end(), [&](const Link& a, const Link& b) {
                return nodes_[a.first].idf > nodes_[b.first].idf;
            });
            if (links.size() > 12) {
                links.resize(12);
                links.shrink_to_fit();
            }
        }
    }

    Hits search(const Words& terms, std::ptrdiff_t limit) const {
        if (limit <= 0) return {};
        std::vector<Id> seeds;
        std::unordered_set<Id> seen;
        for (const auto& word : terms) {
            const auto it = ids_.find(word);
            if (it != ids_.end() && seen.insert(it->second).second) seeds.push_back(it->second);
        }
        if (seeds.empty()) return {};
        std::vector<double> scores(documents_.size());
        std::vector<Id> rows;
        walk(seeds, [&](Id row, Id seed, Id target, Id) {
            if (scores[row] == 0) rows.push_back(row);
            const auto& node = nodes_[seed];
            const double weight = node.idf * (node.named ? 2 : 1);
            scores[row] += target == missing ? weight : weight * 0.25;
        });
        top_k(rows, scores, limit);

        // A second integer walk avoids allocating explanation strings for
        // thousands of candidates that will never be returned.
        std::vector<Id> ranks(documents_.size(), missing);
        Hits hits;
        hits.reserve(rows.size());
        for (const Id row : rows) {
            ranks[row] = checked_id(hits.size());
            hits.emplace_back(row, scores[row], Words{});
        }
        walk(seeds, [&](Id row, Id seed, Id target, Id via) {
            if (ranks[row] == missing) return;
            auto& paths = std::get<2>(hits[ranks[row]]);
            if (paths.size() >= 6) return;
            if (target == missing)
                paths.push_back(names_[seed] + " → mentioned in " + documents_[row]);
            else
                paths.push_back(names_[seed] + " ↔ " + names_[target] + " (co-occurs in " +
                                documents_[via] + ") → " + documents_[row]);
        });
        return hits;
    }
};
}  // namespace aero
