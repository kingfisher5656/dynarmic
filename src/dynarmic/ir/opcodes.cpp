/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/ir/opcodes.h"

#include <array>

#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/ir/type.h"

namespace Dynarmic::IR {

// Opcode information

namespace OpcodeInfo {

struct Meta {
    const char* name;
    Type type;
    u8 num_args;
    std::array<Type, 4> arg_types;

    template<typename... Args>
    constexpr Meta(const char* name, Type type, Args... args)
            : name(name), type(type), num_args(static_cast<u8>(sizeof...(Args))), arg_types{args...} {
        static_assert(sizeof...(Args) <= 4);
    }
};

constexpr Type Void = Type::Void;
constexpr Type A32Reg = Type::A32Reg;
constexpr Type A32ExtReg = Type::A32ExtReg;
constexpr Type A64Reg = Type::A64Reg;
constexpr Type A64Vec = Type::A64Vec;
constexpr Type Opaque = Type::Opaque;
constexpr Type U1 = Type::U1;
constexpr Type U8 = Type::U8;
constexpr Type U16 = Type::U16;
constexpr Type U32 = Type::U32;
constexpr Type U64 = Type::U64;
constexpr Type U128 = Type::U128;
constexpr Type CoprocInfo = Type::CoprocInfo;
constexpr Type NZCV = Type::NZCVFlags;
constexpr Type Cond = Type::Cond;
constexpr Type Table = Type::Table;
constexpr Type AccType = Type::AccType;

static constexpr std::array opcode_info{
#define OPCODE(name, type, ...) Meta{#name, type __VA_OPT__(, ) __VA_ARGS__},
#define A32OPC(name, type, ...) Meta{#name, type __VA_OPT__(, ) __VA_ARGS__},
#define A64OPC(name, type, ...) Meta{#name, type __VA_OPT__(, ) __VA_ARGS__},
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
};

}  // namespace OpcodeInfo

Type GetTypeOf(Opcode op) {
    DEBUG_ASSERT(static_cast<size_t>(op) < OpcodeInfo::opcode_info.size());
    return OpcodeInfo::opcode_info[static_cast<size_t>(op)].type;
}

size_t GetNumArgsOf(Opcode op) {
    DEBUG_ASSERT(static_cast<size_t>(op) < OpcodeInfo::opcode_info.size());
    return OpcodeInfo::opcode_info[static_cast<size_t>(op)].num_args;
}

Type GetArgTypeOf(Opcode op, size_t arg_index) {
    DEBUG_ASSERT(static_cast<size_t>(op) < OpcodeInfo::opcode_info.size());
    DEBUG_ASSERT(arg_index < OpcodeInfo::opcode_info[static_cast<size_t>(op)].num_args);
    return OpcodeInfo::opcode_info[static_cast<size_t>(op)].arg_types[arg_index];
}

std::string GetNameOf(Opcode op) {
    DEBUG_ASSERT(static_cast<size_t>(op) < OpcodeInfo::opcode_info.size());
    return OpcodeInfo::opcode_info[static_cast<size_t>(op)].name;
}

}  // namespace Dynarmic::IR
