/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <optional>
#include <vector>

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/decoder/decoder_detail.h"
#include "dynarmic/frontend/decoder/indexed_table.h"
#include "dynarmic/frontend/decoder/matcher.h"

namespace Dynarmic::A32 {

template<typename Visitor>
using Thumb32Matcher = Decoder::Matcher<Visitor, u32>;

namespace detail {
inline size_t ToFastLookupIndexThumb32(u32 instruction) {
    return ((instruction >> 15) & 0x001) | ((instruction >> 19) & 0x3FE);
}
}  // namespace detail

template<typename V>
std::optional<std::reference_wrapper<const Thumb32Matcher<V>>> DecodeThumb32(u32 instruction) {
    static const Decoder::IndexedTable<Thumb32Matcher<V>, 0x400, detail::ToFastLookupIndexThumb32> table{std::vector<Thumb32Matcher<V>>{

#define INST(fn, name, bitstring) DYNARMIC_DECODER_GET_MATCHER(Thumb32Matcher, fn, name, Decoder::detail::StringToArray<32>(bitstring)),
#include "./thumb32.inc"
#undef INST

    }};

    return table.Find(instruction);
}

}  // namespace Dynarmic::A32
