/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <optional>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/decoder/decoder_detail.h"
#include "dynarmic/frontend/decoder/matcher.h"

namespace Dynarmic::A32 {

template<typename Visitor>
using Thumb16Matcher = Decoder::Matcher<Visitor, u16>;

template<typename V>
std::optional<std::reference_wrapper<const Thumb16Matcher<V>>> DecodeThumb16(u16 instruction) {
    static constexpr std::array table = {
#define INST(fn, name, bitstring) DYNARMIC_DECODER_GET_MATCHER(Thumb16Matcher, fn, name, Decoder::detail::StringToArray<16>(bitstring)),
#include "./thumb16.inc"
#undef INST
    };
    struct Lut {
        struct Bucket {
            u16 start = 0;
            u16 count = 0;
        };
        std::array<Bucket, 1024> buckets{};
        std::vector<u16> entries;

        Lut() {
            entries.reserve(2048);
            for (u32 top = 0; top < 1024; ++top) {
                const u16 shifted = static_cast<u16>(top << 6);
                const u16 start = static_cast<u16>(entries.size());
                for (size_t i = 0; i < table.size(); ++i) {
                    const u16 top_mask = static_cast<u16>(table[i].GetMask() & 0xFFC0u);
                    if ((shifted & top_mask) == (table[i].GetExpected() & 0xFFC0u)) {
                        entries.push_back(static_cast<u16>(i));
                        // If no low bits constrain this entry, no later entry can ever win.
                        if ((table[i].GetMask() & 0x003Fu) == 0) {
                            break;
                        }
                    }
                }
                buckets[top] = {start, static_cast<u16>(entries.size() - start)};
            }
        }
    };
    static const Lut lut;
    const auto bucket = lut.buckets[instruction >> 6];
    for (u16 k = 0; k < bucket.count; ++k) {
        const auto& matcher = table[lut.entries[bucket.start + k]];
        if (matcher.Matches(instruction)) {
            return std::cref(matcher);
        }
    }
    return std::nullopt;
}

}  // namespace Dynarmic::A32
