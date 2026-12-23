#pragma once

#include "mentions.hpp"

namespace aero {
// Collect the full undirected provenance graph before projecting its query index.
// Insertion order matters for both the saved edge list and tied search results.
class GraphBuilder {
    using Adjacent = std::pair<Id, Id>;  // Neighbor and undirected edge ID.
    struct Node {
        bool named = false;
        std::vector<Id> direct;
        std::vector<Adjacent> neighbors;
    };
    Words documents_, names_;
    std::unordered_map<std::string, Id> ids_;
    std::vector<Node> nodes_;
    std::unordered_map<std::uint64_t, Id> edge_ids_;
    std::vector<std::vector<Id>> sources_;
    std::size_t remaining_;

    void mention(std::vector<Id>& refs, Id row) {
        if (!refs.empty() && refs.back() == row) return;
        if (!remaining_) throw std::invalid_argument("Corpus exceeds limit on graph references");
        --remaining_;
        refs.push_back(row);
    }

    void connect(Id a, Id b, Id row) {
        auto key = (std::uint64_t{std::min(a, b)} << 32) | std::max(a, b);
        auto [it, fresh] = edge_ids_.try_emplace(key, checked_id(sources_.size()));
        const Id edge = it->second;
        if (fresh) {
            nodes_[a].neighbors.emplace_back(b, edge);
            nodes_[b].neighbors.emplace_back(a, edge);
            sources_.emplace_back();
        }
        mention(sources_[edge], row);
    }

public:
    using Entities = std::vector<std::pair<std::string, bool>>;

    GraphBuilder(Words documents, std::size_t max_refs)
        : documents_(std::move(documents)), remaining_(max_refs) {
        checked_id(documents_.size());
    }

    // Each clause arrives with casefolded, unique entities in reading order.
    void add(Id row, const Entities& entities) {
        if (row >= documents_.size()) throw std::out_of_range("Invalid graph clause");
        std::vector<Id> group;
        group.reserve(std::min<std::size_t>(24, entities.size()));
        for (const auto& [name, named] : entities) {
            auto [it, fresh] = ids_.try_emplace(name, checked_id(names_.size()));
            if (fresh) {
                names_.push_back(name);
                nodes_.emplace_back();
            }
            const Id id = it->second;
            nodes_[id].named |= named;
            mention(nodes_[id].direct, row);
            if (group.size() < 24) group.push_back(id);
        }
        // Only a named occurrence in this clause can create an edge.
        for (std::size_t i = 0; i < group.size(); ++i)
            for (std::size_t j = i + 1; j < group.size(); ++j)
                if (entities[i].second || entities[j].second)
                    connect(group[i], group[j], row);
    }

    template <typename SaveNode, typename SaveEdge>
    MentionIndex finish(SaveNode save_node, SaveEdge save_edge) && {
        std::vector<MentionIndex::Record> records;
        records.reserve(nodes_.size());
        for (Id i = 0; i < nodes_.size(); ++i) {
            auto& node = nodes_[i];
            double idf = std::log((1.0 + documents_.size()) / node.direct.size());
            save_node(names_[i], node.named, node.direct, idf);
            std::vector<std::pair<Id, Id>> links;
            for (const auto& [target, edge] : node.neighbors) {
                const auto& refs = sources_[edge];
                // NetworkX exports undirected edges once, from the earlier node.
                if (i < target) save_edge(names_[i], names_[target], refs);
                if (nodes_[target].named) links.emplace_back(target, refs.front());
            }
            records.emplace_back(idf, node.named, std::move(node.direct), std::move(links));
        }
        return MentionIndex(std::move(documents_), std::move(names_), std::move(records));
    }
};
}  // namespace aero
