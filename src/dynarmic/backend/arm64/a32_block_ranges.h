// SPDX-License-Identifier: 0BSD
#pragma once

#include <algorithm>
#include <map>
#include <vector>

#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

// Almost every translated A32 block fits in one 4 KiB guest page. Append
// once per block instead of splitting an interval tree of descriptor sets
// for every overlap. Keep exact inclusive byte ranges for partial writes.
// Include a block that straddles a boundary in its starting page. Only
// unusually long blocks need to be consulted on every invalidation.
class A32BlockRanges {
    struct Entry {
        u32 first;
        u32 last;
        IR::LocationDescriptor descriptor;
    };
    static constexpr unsigned page_bits = 12;
    std::map<u32, std::vector<Entry>> pages;
    std::vector<Entry> spanning;

public:
    void AddRange(u32 first, u32 last, IR::LocationDescriptor descriptor) {
        if (last < first) {
            return;  // Empty closed interval, as in the generic range index.
        }
        const u32 page = first >> page_bits;
        auto& bucket = (last >> page_bits) <= page + 1 ? pages[page] : spanning;
        bucket.push_back({first, last, descriptor});
    }

    void ClearCache() {
        pages.clear();
        spanning.clear();
    }

    tsl::robin_set<IR::LocationDescriptor> InvalidateRanges(const boost::icl::interval_set<u32>& ranges) {
        tsl::robin_set<IR::LocationDescriptor> result;
        for (const auto& range : ranges) {
            const u32 first = boost::icl::first(range);
            const u32 last = boost::icl::last(range);
            auto collect = [&](std::vector<Entry>& bucket) {
                std::erase_if(bucket, [&](const Entry& entry) {
                    if (entry.first > last || entry.last < first) {
                        return false;
                    }
                    result.insert(entry.descriptor);
                    return true;
                });
            };
            collect(spanning);
            const u32 page = first >> page_bits;
            for (auto it = pages.lower_bound(page == 0 ? 0 : page - 1); it != pages.end() && it->first <= (last >> page_bits);) {
                collect(it->second);
                if (it->second.empty()) {
                    it = pages.erase(it);
                } else {
                    ++it;
                }
            }
        }
        return result;
    }
};

}  // namespace Dynarmic::Backend::Arm64
