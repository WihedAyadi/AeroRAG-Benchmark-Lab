#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aero {
using Id = std::uint32_t;
using Words = std::vector<std::string>;
using Hits = std::vector<std::tuple<Id, double, Words>>;
constexpr Id missing = std::numeric_limits<Id>::max();

inline Id checked_id(std::size_t value) {
    if (value >= missing) throw std::length_error("Index exceeds 32-bit ID capacity");
    return static_cast<Id>(value);
}

// A deterministic total order also makes ties at the partial-sort boundary stable.
inline void top_k(std::vector<Id>& rows, const std::vector<double>& scores, std::size_t k) {
    k = std::min(k, rows.size());
    const auto better = [&](Id a, Id b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    };
    std::partial_sort(rows.begin(), rows.begin() + k, rows.end(), better);
    rows.resize(k);
}

template <typename T>
void sort_unique(std::vector<T>& values) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
}

// Python supplies already-normalized tokens. Only integer IDs enter the inner loops.
class LexicalIndex {
    struct Posting {
        Id row;
        double value;  // Term frequency while building, then the BM25 contribution.
    };
    struct Passage {
        std::vector<Id> terms;
        std::vector<std::uint64_t> pairs;
    };
    std::unordered_map<std::string, Id> vocabulary_;
    std::vector<std::vector<Posting>> postings_;
    std::vector<Passage> passages_;

    static std::uint64_t pair_id(Id a, Id b) {
        return (std::uint64_t{a} << 32) | b;
    }

    Id lookup(const std::string& word) const {
        auto it = vocabulary_.find(word);
        return it == vocabulary_.end() ? missing : it->second;
    }

    Id record(Id row, const std::string& word) {
        auto [it, inserted] = vocabulary_.try_emplace(word, checked_id(vocabulary_.size()));
        if (inserted) postings_.emplace_back();
        auto& list = postings_[it->second];
        if (list.empty() || list.back().row != row) list.push_back({row, 0});
        list.back().value += 1;
        return it->second;
    }

    std::vector<double> score(const Words& terms, std::vector<Id>* touched) const {
        std::vector<double> scores(passages_.size());
        // Keep repeated terms in query order, including non-consecutive repeats.
        for (const auto& word : terms) {
            const Id t = lookup(word);
            if (t == missing) continue;
            for (const auto& hit : postings_[t]) {
                auto& value = scores[hit.row];
                if (touched && value == 0) touched->push_back(hit.row);
                value += hit.value;
            }
        }
        return scores;
    }

public:
    // The callback streams token lists, so construction never copies the entire
    // corpus into an intermediate vector of strings.
    template <typename ForEach>
    explicit LexicalIndex(ForEach for_each) {
        std::vector<double> lengths;
        std::size_t total = 0;
        for_each([&](const Words& words) {
            const Id row = checked_id(passages_.size());
            auto& doc = passages_.emplace_back();
            const auto length = std::max<std::size_t>(1, words.size());
            lengths.push_back(static_cast<double>(length));
            total += length;
            // Step 21 counts an empty passage as one placeholder for BM25 only.
            if (words.empty()) record(row, "");
            doc.terms.reserve(words.size());
            doc.pairs.reserve(words.size());
            for (const auto& word : words) {
                const Id token = record(row, word);
                if (!doc.terms.empty()) doc.pairs.push_back(pair_id(doc.terms.back(), token));
                doc.terms.push_back(token);
            }
            sort_unique(doc.terms);
            sort_unique(doc.pairs);
        });
        if (lengths.empty()) return;
        // rank_bm25.BM25Plus defaults with delta=0, preserving operation order.
        constexpr double k1 = 1.5, b = 0.75;
        const double avg = static_cast<double>(total) / lengths.size();
        for (double& length : lengths) length = k1 * (1 - b + b * length / avg);
        for (auto& list : postings_) {
            const double idf = std::log((lengths.size() + 1.0) / list.size());
            for (auto& hit : list) {
                const double tf = hit.value;
                hit.value = idf * ((tf * (k1 + 1)) / (lengths[hit.row] + tf));
            }
        }
    }

    std::vector<double> get_scores(const Words& terms) const {
        return score(terms, nullptr);
    }

    Hits search(const Words& terms, std::ptrdiff_t limit) const {
        if (limit <= 0 || terms.empty()) return {};
        std::vector<Id> rows;
        const auto scores = score(terms, &rows);
        top_k(rows, scores, limit);
        Hits hits;
        hits.reserve(rows.size());
        for (const Id row : rows) hits.emplace_back(row, scores[row], Words{});
        return hits;
    }

    // Return counts only. Reference parsing, bonuses and final sorting are
    // shared with the Python path. Reference aliases never count as bigrams.
    std::vector<std::pair<std::size_t, std::size_t>> overlap(
        const std::vector<Id>& rows,
        const std::vector<std::pair<std::string, Id>>& weights,
        const std::vector<std::pair<std::string, std::string>>& pairs,
        const std::vector<Words>& aliases) const {
        if (!aliases.empty() && rows.size() != aliases.size())
            throw std::invalid_argument("Expected one alias list per candidate");
        std::vector<Id> terms;
        std::vector<std::uint64_t> adjacent;
        for (const auto& item : weights) terms.push_back(lookup(item.first));
        for (const auto& [a, b] : pairs) {
            const Id left = lookup(a), right = lookup(b);
            if (left != missing && right != missing) adjacent.push_back(pair_id(left, right));
        }
        std::vector<std::pair<std::size_t, std::size_t>> counts;
        counts.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& doc = passages_.at(rows[i]);
            std::size_t coverage = 0, adjacency = 0;
            for (std::size_t j = 0; j < terms.size(); ++j) {
                const auto& [word, weight] = weights[j];
                if (std::binary_search(doc.terms.begin(), doc.terms.end(), terms[j]) ||
                    (!aliases.empty() &&
                     std::find(aliases[i].begin(), aliases[i].end(), word) != aliases[i].end()))
                    coverage += weight;
            }
            for (auto key : adjacent)
                adjacency += std::binary_search(doc.pairs.begin(), doc.pairs.end(), key);
            counts.emplace_back(coverage, adjacency);
        }
        return counts;
    }
};
}  // namespace aero
