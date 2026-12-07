/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace Dynarmic::Decoder {

/**
 * An ordered list of matchers plus an index of which of them can match, by a few opcode bits.
 * Find() returns the same matcher as a linear search of the list would.
 *
 * @tparam key_of Gathers key bits from an opcode. It may only move bits around, as it is
 *                applied to the matchers' masks and expected values too.
 */
template<typename MatcherT, std::size_t key_count, std::size_t (*key_of)(typename MatcherT::opcode_type)>
class IndexedTable {
public:
    using opcode_type = typename MatcherT::opcode_type;

    explicit IndexedTable(std::vector<MatcherT> matchers)
            : list{std::move(matchers)} {
        first.reserve(key_count + 1);
        for (std::size_t key = 0; key < key_count; ++key) {
            first.push_back(static_cast<std::uint32_t>(candidates.size()));
            for (std::size_t i = 0; i < list.size(); ++i) {
                if ((key & key_of(list[i].GetMask())) == key_of(list[i].GetExpected())) {
                    candidates.push_back({list[i].GetMask(), list[i].GetExpected(), static_cast<std::uint32_t>(i)});
                }
            }
        }
        first.push_back(static_cast<std::uint32_t>(candidates.size()));
    }

    std::optional<std::reference_wrapper<const MatcherT>> Find(opcode_type instruction) const {
        const std::size_t key = key_of(instruction);
        for (std::size_t i = first[key]; i < first[key + 1]; ++i) {
            if ((instruction & candidates[i].mask) == candidates[i].expected) {
                return list[candidates[i].index];
            }
        }
        return std::nullopt;
    }

private:
    struct Candidate {
        opcode_type mask;
        opcode_type expected;
        std::uint32_t index;
    };

    std::vector<MatcherT> list;
    std::vector<Candidate> candidates;  // grouped by key, in list order
    std::vector<std::uint32_t> first;   // key -> its first candidate
};

}  // namespace Dynarmic::Decoder
