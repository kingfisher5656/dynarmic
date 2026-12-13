/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <future>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/A32/translation_cache.h"
#if defined(__aarch64__)
#include <oaknut/configurable_code_block.hpp>
#endif

using namespace Dynarmic;

static A32::UserConfig GetUserConfig(ArmTestEnv* testenv) {
    A32::UserConfig user_config;
    user_config.optimizations &= ~OptimizationFlag::FastDispatch;
    user_config.callbacks = testenv;
    return user_config;
}

TEST_CASE("arm: Opt Failure: Const folding in MostSignificantWord", "[arm][A32]") {
    // This was a randomized test-case that was failing.
    // This was due to constant folding for MostSignificantWord
    // failing to take into account an associated GetCarryFromOp
    // pseudoinstruction.

    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe30ad071,  // movw, sp, #41073
        0xe75efd3d,  // smmulr lr, sp, sp
        0xa637af1e,  // shadd16ge r10, r7, lr
        0xf57ff01f,  // clrex
        0x86b98879,  // sxtahhi r8, r9, r9, ror #16
        0xeafffffe,  // b +#0
    };

    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 6;
    jit.Run();

    // If we don't trigger the GetCarryFromOp ASSERT, we're fine.
}

TEST_CASE("arm: Unintended modification in SetCFlag", "[arm][A32]") {
    // This was a randomized test-case that was failing.
    //
    // IR produced for location {12, !T, !E} was:
    // %0     = GetRegister r1
    // %1     = SubWithCarry %0, #0x3e80000, #1
    // %2     = GetCarryFromOp %1
    // %3     = GetOverflowFromOp %1
    // %4     = MostSignificantBit %1
    //          SetNFlag %4
    // %6     = IsZero %1
    //          SetZFlag %6
    //          SetCFlag %2
    //          SetVFlag %3
    // %10    = GetRegister r5
    // %11    = AddWithCarry %10, #0x8a00, %2
    //          SetRegister r4, %11
    //
    // The reference to %2 in instruction %11 was the issue, because instruction %8
    // told the register allocator it was a Use but then modified the value.
    // Changing the EmitSet*Flag instruction to declare their arguments as UseScratch
    // solved this bug.

    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe35f0cd9,  // cmp pc, #55552
        0xe11c0474,  // tst r12, r4, ror r4
        0xe1a006a7,  // mov r0, r7, lsr #13
        0xe35107fa,  // cmp r1, #0x3E80000
        0xe2a54c8a,  // adc r4, r5, #35328
        0xeafffffe,  // b +#0
    };

    jit.Regs() = {
        0x6973b6bb, 0x267ea626, 0x69debf49, 0x8f976895, 0x4ecd2d0d, 0xcf89b8c7, 0xb6713f85, 0x15e2aa5,
        0xcd14336a, 0xafca0f3e, 0xace2efd9, 0x68fb82cd, 0x775447c0, 0xc9e1f8cd, 0xebe0e626, 0x0};
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 6;
    jit.Run();

    REQUIRE(jit.Regs()[0] == 0x00000af1);
    REQUIRE(jit.Regs()[1] == 0x267ea626);
    REQUIRE(jit.Regs()[2] == 0x69debf49);
    REQUIRE(jit.Regs()[3] == 0x8f976895);
    REQUIRE(jit.Regs()[4] == 0xcf8a42c8);
    REQUIRE(jit.Regs()[5] == 0xcf89b8c7);
    REQUIRE(jit.Regs()[6] == 0xb6713f85);
    REQUIRE(jit.Regs()[7] == 0x015e2aa5);
    REQUIRE(jit.Regs()[8] == 0xcd14336a);
    REQUIRE(jit.Regs()[9] == 0xafca0f3e);
    REQUIRE(jit.Regs()[10] == 0xace2efd9);
    REQUIRE(jit.Regs()[11] == 0x68fb82cd);
    REQUIRE(jit.Regs()[12] == 0x775447c0);
    REQUIRE(jit.Regs()[13] == 0xc9e1f8cd);
    REQUIRE(jit.Regs()[14] == 0xebe0e626);
    REQUIRE(jit.Regs()[15] == 0x00000014);
    REQUIRE(jit.Cpsr() == 0x200001d0);
}

TEST_CASE("arm: shsax (Edge-case)", "[arm][A32]") {
    // This was a randomized test-case that was failing.
    //
    // The issue here was one of the words to be subtracted was 0x8000.
    // When the 2s complement was calculated by (~a + 1), it was 0x8000.

    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe63dbf59,  // shsax r11, sp, r9
        0xeafffffe,  // b +#0
    };

    jit.Regs() = {
        0x3a3b8b18, 0x96156555, 0xffef039f, 0xafb946f2, 0x2030a69a, 0xafe09b2a, 0x896823c8, 0xabde0ded,
        0x9825d6a6, 0x17498000, 0x999d2c95, 0x8b812a59, 0x209bdb58, 0x2f7fb1d4, 0x0f378107, 0x00000000};
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.Regs()[0] == 0x3a3b8b18);
    REQUIRE(jit.Regs()[1] == 0x96156555);
    REQUIRE(jit.Regs()[2] == 0xffef039f);
    REQUIRE(jit.Regs()[3] == 0xafb946f2);
    REQUIRE(jit.Regs()[4] == 0x2030a69a);
    REQUIRE(jit.Regs()[5] == 0xafe09b2a);
    REQUIRE(jit.Regs()[6] == 0x896823c8);
    REQUIRE(jit.Regs()[7] == 0xabde0ded);
    REQUIRE(jit.Regs()[8] == 0x9825d6a6);
    REQUIRE(jit.Regs()[9] == 0x17498000);
    REQUIRE(jit.Regs()[10] == 0x999d2c95);
    REQUIRE(jit.Regs()[11] == 0x57bfe48e);
    REQUIRE(jit.Regs()[12] == 0x209bdb58);
    REQUIRE(jit.Regs()[13] == 0x2f7fb1d4);
    REQUIRE(jit.Regs()[14] == 0x0f378107);
    REQUIRE(jit.Regs()[15] == 0x00000004);
    REQUIRE(jit.Cpsr() == 0x000001d0);
}

TEST_CASE("arm: uasx (Edge-case)", "[arm][A32]") {
    // UASX's Rm<31:16> == 0x0000.
    // An implementation that depends on addition overflow to detect
    // if diff >= 0 will fail this testcase.

    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe6549f35,  // uasx r9, r4, r5
        0xeafffffe,  // b +#0
    };

    jit.Regs()[4] = 0x8ed38f4c;
    jit.Regs()[5] = 0x0000261d;
    jit.Regs()[15] = 0x00000000;
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.Regs()[4] == 0x8ed38f4c);
    REQUIRE(jit.Regs()[5] == 0x0000261d);
    REQUIRE(jit.Regs()[9] == 0xb4f08f4c);
    REQUIRE(jit.Regs()[15] == 0x00000004);
    REQUIRE(jit.Cpsr() == 0x000301d0);
}

TEST_CASE("arm: smuad (Edge-case)", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xE700F211,  // smuad r0, r1, r2
        0xeafffffe,  // b +#0
    };

    jit.Regs() = {
        0,           // Rd
        0x80008000,  // Rn
        0x80008000,  // Rm
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    };
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.Regs()[0] == 0x80000000);
    REQUIRE(jit.Regs()[1] == 0x80008000);
    REQUIRE(jit.Regs()[2] == 0x80008000);
    REQUIRE(jit.Cpsr() == 0x080001d0);
}

TEST_CASE("arm: Test InvalidateCacheRange", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe3a00005,  // mov r0, #5
        0xe3a0100D,  // mov r1, #13
        0xe0812000,  // add r2, r1, r0
        0xeafffffe,  // b +#0 (infinite loop)
    };

    jit.Regs() = {};
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 4;
    jit.Run();

    REQUIRE(jit.Regs()[0] == 5);
    REQUIRE(jit.Regs()[1] == 13);
    REQUIRE(jit.Regs()[2] == 18);
    REQUIRE(jit.Regs()[15] == 0x0000000c);
    REQUIRE(jit.Cpsr() == 0x000001d0);

    // Change the code
    test_env.code_mem[1] = 0xe3a01007;  // mov r1, #7
    jit.InvalidateCacheRange(/*start_memory_location = */ 4, /* length_in_bytes = */ 4);

    // Reset position of PC
    jit.Regs()[15] = 0;

    test_env.ticks_left = 4;
    jit.Run();
    jit.Run();

    REQUIRE(jit.Regs()[0] == 5);
    REQUIRE(jit.Regs()[1] == 7);
    REQUIRE(jit.Regs()[2] == 12);
    REQUIRE(jit.Regs()[15] == 0x0000000c);
    REQUIRE(jit.Cpsr() == 0x000001d0);
}

TEST_CASE("arm: Step blx", "[arm]") {
    ArmTestEnv test_env;
    A32::UserConfig config = GetUserConfig(&test_env);
    config.optimizations |= OptimizationFlag::FastDispatch;
    Dynarmic::A32::Jit jit{config};
    test_env.code_mem = {
        0xe12fff30,  // blx r0
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xeafffffe,  // b +#0 (infinite loop)
    };

    jit.Regs()[0] = 8;
    jit.Regs()[15] = 0;       // PC = 0
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 10;
    jit.Step();

    REQUIRE(jit.Regs()[0] == 8);
    REQUIRE(jit.Regs()[14] == 4);
    REQUIRE(jit.Regs()[15] == 8);
    REQUIRE(jit.Cpsr() == 0x000001d0);
}

TEST_CASE("arm: Step bx", "[arm]") {
    ArmTestEnv test_env;
    A32::UserConfig config = GetUserConfig(&test_env);
    config.optimizations |= OptimizationFlag::FastDispatch;
    Dynarmic::A32::Jit jit{config};
    test_env.code_mem = {
        0xe12fff10,  // bx r0
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xeafffffe,  // b +#0 (infinite loop)
    };

    jit.Regs()[0] = 8;
    jit.Regs()[15] = 0;       // PC = 0
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 10;
    jit.Step();

    REQUIRE(jit.Regs()[0] == 8);
    REQUIRE(jit.Regs()[15] == 8);
    REQUIRE(jit.Cpsr() == 0x000001d0);
}

TEST_CASE("arm: Test stepping", "[arm]") {
    ArmTestEnv test_env;
    Dynarmic::A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xeafffffe,  // b +#0 (infinite loop)
    };

    jit.Regs()[0] = 8;
    jit.Regs()[15] = 0;       // PC = 0
    jit.SetCpsr(0x000001d0);  // User-mode

    for (size_t i = 0; i < 5; ++i) {
        test_env.ticks_left = 10;
        jit.Step();

        REQUIRE(jit.Regs()[15] == (i + 1) * 4);
        REQUIRE(jit.Cpsr() == 0x000001d0);
    }

    test_env.ticks_left = 20;
    jit.Run();

    REQUIRE(jit.Regs()[15] == 80);
    REQUIRE(jit.Cpsr() == 0x000001d0);
}

TEST_CASE("arm: Test stepping 2", "[arm]") {
    ArmTestEnv test_env;
    Dynarmic::A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe12fff10,  // bx r0
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xeafffffe,  // b +#0 (infinite loop)
    };

    jit.Regs()[0] = 4;
    jit.Regs()[15] = 0;       // PC = 0
    jit.SetCpsr(0x000001d0);  // User-mode

    for (size_t i = 0; i < 5; ++i) {
        test_env.ticks_left = 10;
        jit.Step();

        REQUIRE(jit.Regs()[15] == (i + 1) * 4);
        REQUIRE(jit.Cpsr() == 0x000001d0);
    }

    test_env.ticks_left = 20;
    jit.Run();

    REQUIRE(jit.Regs()[15] == 80);
    REQUIRE(jit.Cpsr() == 0x000001d0);
}

TEST_CASE("arm: Test stepping 3", "[arm]") {
    ArmTestEnv test_env;
    Dynarmic::A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe12fff10,  // bx r0
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop
        0xe320f000,  // nop

        0xeafffffe,  // b +#0 (infinite loop)
    };

    jit.Regs()[0] = 4;
    jit.Regs()[15] = 0;       // PC = 0
    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 10;
    jit.Step();

    REQUIRE(jit.Regs()[15] == 4);
    REQUIRE(jit.Cpsr() == 0x000001d0);

    test_env.ticks_left = 20;
    jit.Run();

    REQUIRE(jit.Regs()[15] == 20);
    REQUIRE(jit.Cpsr() == 0x000001d0);
}

TEST_CASE("arm: PackedAbsDiffSumS8", "[arm][A32]") {
    // This was a randomized test-case that was failing.
    // In circumstances there were cases when the upper 32 bits of an argument to psadbw were not zero.

    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0x87414354,  // smlsldhi r4, r1, r4, r3
        0xe7886412,  // usad8a r8, r2, r4, r6
        0xeafffffe,  // b +#0
    };

    jit.Regs() = {
        0xea85297c,
        0x417ad918,
        0x64f8b70b,
        0xcca0373e,
        0xbc722361,
        0xc528c69e,
        0xca926de8,
        0xd665d210,
        0xb5650555,
        0x4a24b25b,
        0xaed44144,
        0xe87230b2,
        0x98e391de,
        0x126efc0c,
        0xe591fd11,
        0x00000000,
    };
    jit.SetCpsr(0xb0000010);

    test_env.ticks_left = 3;
    jit.Run();

    REQUIRE(jit.Regs()[0] == 0xea85297c);
    REQUIRE(jit.Regs()[1] == 0x417ad918);
    REQUIRE(jit.Regs()[2] == 0x64f8b70b);
    REQUIRE(jit.Regs()[3] == 0xcca0373e);
    REQUIRE(jit.Regs()[4] == 0xb685ec9f);
    REQUIRE(jit.Regs()[5] == 0xc528c69e);
    REQUIRE(jit.Regs()[6] == 0xca926de8);
    REQUIRE(jit.Regs()[7] == 0xd665d210);
    REQUIRE(jit.Regs()[8] == 0xca926f76);
    REQUIRE(jit.Regs()[9] == 0x4a24b25b);
    REQUIRE(jit.Regs()[10] == 0xaed44144);
    REQUIRE(jit.Regs()[11] == 0xe87230b2);
    REQUIRE(jit.Regs()[12] == 0x98e391de);
    REQUIRE(jit.Regs()[13] == 0x126efc0c);
    REQUIRE(jit.Regs()[14] == 0xe591fd11);
    REQUIRE(jit.Regs()[15] == 0x00000008);
    REQUIRE(jit.Cpsr() == 0xb0000010);
}

TEST_CASE("arm: vclt.f32 with zero", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xf3b93628,  // vclt.f32 d3, d24, #0
        0xeafffffe,  // b +#0
    };

    jit.ExtRegs()[48] = 0x3a87d9f1;
    jit.ExtRegs()[49] = 0x80796dc0;

    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.ExtRegs()[6] == 0x00000000);
    REQUIRE(jit.ExtRegs()[7] == 0x00000000);
}

TEST_CASE("arm: vcvt.s16.f64", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xeebe8b45,  // vcvt.s16.f64 d8, d8, #6
        0xeafffffe,  // b +#0
    };

    jit.ExtRegs()[16] = 0x9a7110b0;
    jit.ExtRegs()[17] = 0xcd78f4e7;

    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.ExtRegs()[16] == 0xffff8000);
    REQUIRE(jit.ExtRegs()[17] == 0xffffffff);
}

TEST_CASE("arm: Memory access (fastmem)", "[arm][A32]") {
    constexpr size_t address_width = 12;
    constexpr size_t memory_size = 1ull << address_width;  // 4K
    constexpr size_t page_size = 4 * 1024;
    constexpr size_t buffer_size = 2 * page_size;
    char buffer[buffer_size];

    void* buffer_ptr = reinterpret_cast<void*>(buffer);
    size_t buffer_size_nconst = buffer_size;
    char* backing_memory = reinterpret_cast<char*>(std::align(page_size, memory_size, buffer_ptr, buffer_size_nconst));

    A32FastmemTestEnv env{backing_memory};
    Dynarmic::A32::UserConfig config{&env};
    config.fastmem_pointer = reinterpret_cast<uintptr_t>(backing_memory);
    config.recompile_on_fastmem_failure = false;
    config.processor_id = 0;

    Dynarmic::A32::Jit jit{config};
    memset(backing_memory, 0, memory_size);
    memcpy(backing_memory + 0x100, "Lorem ipsum dolor sit amet, consectetur adipiscing elit.", 57);

    env.MemoryWrite32(0, 0xE5904000);  // LDR R4, [R0]
    env.MemoryWrite32(4, 0xE5814000);  // STR R4, [R1]
    env.MemoryWrite32(8, 0xEAFFFFFE);  // B .
    jit.Regs()[0] = 0x100;
    jit.Regs()[1] = 0x1F0;
    jit.Regs()[15] = 0;       // PC = 0
    jit.SetCpsr(0x000001d0);  // User-mode
    env.ticks_left = 3;

    jit.Run();
    REQUIRE(strncmp(backing_memory + 0x100, backing_memory + 0x1F0, 4) == 0);
}

TEST_CASE("arm: vmsr, vcmp, vmrs", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xeee10a10,  // vmsr fpscr, r0
        0xeeb48a4a,  // vcmp.f32 s16, s20
        0xeef1fa10,  // vmrs apsr_nzcv, fpscr
        0xe12fff1e,  // bx lr
    };

    jit.ExtRegs()[16] = 0xFF7FFFFF;
    jit.ExtRegs()[20] = 0xFF7FFFFF;

    jit.Regs()[0] = 0x60000000;

    jit.SetFpscr(0x3ee22ac0);
    jit.SetCpsr(0x60000000);  // User-mode

    test_env.ticks_left = 4;
    jit.Run();
}

TEST_CASE("arm: sdiv maximally", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};
    test_env.code_mem = {
        0xe712f011,  // sdiv r2, r1, r0
        0xeafffffe,  // b +#0
    };

    jit.Regs()[1] = 0x80000000;
    jit.Regs()[0] = 0xffffffff;

    jit.SetCpsr(0x000001d0);  // User-mode

    test_env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.Regs()[2] == 0x80000000);
}

TEST_CASE("arm: tbl", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};

    test_env.code_mem.emplace_back(0xf3f408a0);  // vtbl.8  d16, {d20               }, d16
    test_env.code_mem.emplace_back(0xf3f419a1);  // vtbl.8  d17, {d20, d21          }, d17
    test_env.code_mem.emplace_back(0xf3f42aa2);  // vtbl.8  d18, {d20, d21, d22     }, d18
    test_env.code_mem.emplace_back(0xf3f43ba3);  // vtbl.8  d19, {d20, d21, d22, d23}, d19
    test_env.code_mem.emplace_back(0xeafffffe);  // b +#0

    // Indices
    jit.ExtRegs()[16 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[16 * 2 + 1] = 0x20'1F'10'0F;

    jit.ExtRegs()[17 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[17 * 2 + 1] = 0x20'1F'10'0F;

    jit.ExtRegs()[18 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[18 * 2 + 1] = 0x20'1F'10'0F;

    jit.ExtRegs()[19 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[19 * 2 + 1] = 0x20'1F'10'0F;

    // Table
    jit.ExtRegs()[20 * 2 + 0] = 0x03'02'01'00;
    jit.ExtRegs()[20 * 2 + 1] = 0x07'06'05'04;
    jit.ExtRegs()[21 * 2 + 0] = 0x0B'0A'09'08;
    jit.ExtRegs()[21 * 2 + 1] = 0x0F'0E'0D'0C;
    jit.ExtRegs()[22 * 2 + 0] = 0x13'12'11'10;
    jit.ExtRegs()[22 * 2 + 1] = 0x17'16'15'14;
    jit.ExtRegs()[23 * 2 + 0] = 0x1B'1A'19'18;
    jit.ExtRegs()[23 * 2 + 1] = 0x1F'1E'1D'1C;

    test_env.ticks_left = 5;
    jit.Run();

    REQUIRE(jit.ExtRegs()[16 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[16 * 2 + 1] == 0x00'00'00'00);

    REQUIRE(jit.ExtRegs()[17 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[17 * 2 + 1] == 0x00'00'00'0F);

    REQUIRE(jit.ExtRegs()[18 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[18 * 2 + 1] == 0x00'00'10'0F);

    REQUIRE(jit.ExtRegs()[19 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[19 * 2 + 1] == 0x00'1F'10'0F);
}

TEST_CASE("arm: tbx", "[arm][A32]") {
    ArmTestEnv test_env;
    A32::Jit jit{GetUserConfig(&test_env)};

    test_env.code_mem.emplace_back(0xf3f408e0);  // vtbx.8  d16, {d20               }, d16
    test_env.code_mem.emplace_back(0xf3f419e1);  // vtbx.8  d17, {d20, d21          }, d17
    test_env.code_mem.emplace_back(0xf3f42ae2);  // vtbx.8  d18, {d20, d21, d22     }, d18
    test_env.code_mem.emplace_back(0xf3f43be3);  // vtbx.8  d19, {d20, d21, d22, d23}, d19
    test_env.code_mem.emplace_back(0xeafffffe);  // b +#0

    // Indices
    jit.ExtRegs()[16 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[16 * 2 + 1] = 0x20'1F'10'0F;

    jit.ExtRegs()[17 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[17 * 2 + 1] = 0x20'1F'10'0F;

    jit.ExtRegs()[18 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[18 * 2 + 1] = 0x20'1F'10'0F;

    jit.ExtRegs()[19 * 2 + 0] = 0x05'02'01'00;
    jit.ExtRegs()[19 * 2 + 1] = 0x20'1F'10'0F;

    // Table
    jit.ExtRegs()[20 * 2 + 0] = 0x03'02'01'00;
    jit.ExtRegs()[20 * 2 + 1] = 0x07'06'05'04;

    jit.ExtRegs()[21 * 2 + 0] = 0x0B'0A'09'08;
    jit.ExtRegs()[21 * 2 + 1] = 0x0F'0E'0D'0C;

    jit.ExtRegs()[22 * 2 + 0] = 0x13'12'11'10;
    jit.ExtRegs()[22 * 2 + 1] = 0x17'16'15'14;

    jit.ExtRegs()[23 * 2 + 0] = 0x1B'1A'19'18;
    jit.ExtRegs()[23 * 2 + 1] = 0x1F'1E'1D'1C;

    test_env.ticks_left = 5;
    jit.Run();

    REQUIRE(jit.ExtRegs()[16 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[16 * 2 + 1] == 0x20'1F'10'0F);

    REQUIRE(jit.ExtRegs()[17 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[17 * 2 + 1] == 0x20'1F'10'0F);

    REQUIRE(jit.ExtRegs()[18 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[18 * 2 + 1] == 0x20'1F'10'0F);

    REQUIRE(jit.ExtRegs()[19 * 2 + 0] == 0x05'02'01'00);
    REQUIRE(jit.ExtRegs()[19 * 2 + 1] == 0x20'1F'10'0F);
}

TEST_CASE("arm: partial invalidation of overlapping blocks across a page boundary", "[arm][A32]") {
    ArmTestEnv env;
    A32::UserConfig config;
    config.callbacks = &env;
    A32::Jit jit{config};
    env.code_mem.resize(1026, ArmTestEnv::infinite_loop);
    env.code_mem[1023] = 0xe3a01001;  // mov r1, #1
    env.code_mem[1024] = 0xe3a0002a;  // mov r0, #42
    auto run = [&](u32 pc) {
        jit.SetCpsr(0x1d0);
        jit.Regs()[0] = 0;
        jit.Regs()[15] = pc;
        env.ticks_left = 3;
        jit.Run();
        return jit.Regs()[0];
    };
    for (unsigned pass = 0; pass < 3; ++pass) {
        env.code_mem[1024] = 0xe3a0002a;
        jit.ClearCache();
        REQUIRE(run(4092) == 42);
        REQUIRE(run(4096) == 42);
        env.code_mem[1024] = 0xe3a00045;  // mov r0, #69
        jit.InvalidateCacheRange(4096, 1);
        REQUIRE(run(4096) == 69);
        REQUIRE(run(4092) == 69);
        env.code_mem[1024] = 0xe3a00011;
        jit.InvalidateCacheRange(4099, 1);
        REQUIRE(run(4092) == 17);
        REQUIRE(run(4096) == 17);
    }
}

TEST_CASE("arm: relink multiple branches after replacing their common target", "[arm][A32]") {
    ArmTestEnv env;
    A32::UserConfig config;
    config.callbacks = &env;
    A32::Jit jit{config};
    env.code_mem = {
        0xea000000,  // b 8
        0xeaffffff,  // b 8
        0xe3a0002a,  // mov r0, #42
        0xeafffffe,  // b .
    };
    auto run = [&](u32 pc) {
        jit.SetCpsr(0x1d0);
        jit.Regs()[0] = 0;
        jit.Regs()[15] = pc;
        env.ticks_left = 3;
        jit.Run();
        return jit.Regs()[0];
    };
    REQUIRE(run(0) == 42);
    REQUIRE(run(4) == 42);
    for (u32 value : {69u, 17u, 90u}) {
        env.code_mem[2] = 0xe3a00000 | value;
        jit.InvalidateCacheRange(8, 4);
        REQUIRE(run(4) == value);
        REQUIRE(run(0) == value);
    }
}

#if defined(__aarch64__)

namespace {
using Bank = A32::TranslationCache;
bool CopyBank(void* ctx, std::byte* out, size_t bytes) {
    std::memcpy(out, ctx, bytes);
    return true;
}
}  // namespace

namespace {
struct ChainEnv final : ArmTestEnv {
    explicit ChainEnv(size_t count = 32, size_t padding = 0) {
        code_mem.resize(padding);
        for (size_t i = 0; i < count; ++i) {
            code_mem.push_back(0xe2800001);  // ADD r0, #1
            code_mem.push_back(0xeaffffff);  // B next
        }
    }
    bool MemoryReadCodeForReplay(u32 base, u32* output, size_t count) override {
        ++reads;
        if (base >= read_limit || base / 4 + count > code_mem.size())
            return false;
        std::memcpy(output, &code_mem[base / 4], count * sizeof(u32));
        return true;
    }

    u32 Run(A32::Jit& jit, u32 blocks, u32 start = 0) {
        jit.SetCpsr(0x1d0);
        jit.Regs()[0] = 0;
        jit.Regs()[15] = start;
        ticks_left = 2 * blocks;
        jit.Run();
        return jit.Regs()[0];
    }

    u32 read_limit = UINT32_MAX;
    unsigned reads = 0;
};

A32::UserConfig RecordChain(ChainEnv& env, u32 blocks, u32 start = 0) {
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = 4 << 20;
    cfg.translation_cache = std::make_shared<Bank>(cfg, 1 << 20);
    A32::Jit seed{cfg};
    REQUIRE(env.Run(seed, blocks, start) == blocks);
    REQUIRE(cfg.translation_cache->Inspect().blocks == blocks);
    return cfg;
}
}  // namespace

TEST_CASE("arm: snapshot restoration overlaps construction only", "[A32][templates][startup]") {
    ChainEnv env;
    auto cfg = RecordChain(env, 32);
    const auto source = cfg.translation_cache;
    const auto original = source->Inspect();
    struct Pending {
        const std::byte* data;
        std::promise<void> reading, proceed;
        static bool Read(void* ctx, std::byte* dst, size_t bytes) {
            auto& pending = *static_cast<Pending*>(ctx);
            pending.reading.set_value();
            pending.proceed.get_future().wait();
            std::memcpy(dst, pending.data, bytes);
            return true;
        }
    } pending{original.data, {}, {}};
    cfg.translation_cache = std::make_shared<Bank>(cfg, 1 << 20);
    // Deliberately park the reader during attachment, even on a single core.
    bool loaded = false;
    std::thread loader([&] {
        loaded = cfg.translation_cache->Restore(original.bytes, Pending::Read, &pending);
    });
    pending.reading.get_future().wait();
    A32::Jit main{cfg};
    auto other = cfg;
    other.processor_id = 1;
    A32::Jit worker{other};
    pending.proceed.set_value();
    loader.join();
    REQUIRE(loaded);
    REQUIRE(env.Run(main, 32) == 32);
    REQUIRE(env.Run(worker, 32) == 32);
    REQUIRE(cfg.translation_cache->Inspect().disk_hits == 64);
}

TEST_CASE("arm: translation observer distinguishes compiles, replay and disabled collection", "[A32][templates][startup]") {
    ChainEnv env;
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = 4 << 20;
    cfg.translation_cache = std::make_shared<Bank>(cfg, 65536);
    static thread_local size_t compiled, installed, groups, last_id;
    static thread_local bool enabled;
    compiled = installed = groups = last_id = 0;
    enabled = true;
    const A32::UserConfig::TranslationObserver observer{
        []() -> std::uint64_t { return enabled ? 17 : 0; },
        [](std::uint64_t token, size_t processor, size_t replayed) {
            if (token != 17)
                return;
            last_id = processor;
            if (replayed) {
                installed += replayed;
                ++groups;
            } else {
                ++compiled;
            }
        }};
    cfg.translation_observer = &observer;
    A32::Jit main{cfg};
    REQUIRE(env.Run(main, 32) == 32);
    REQUIRE(compiled == 32);
    REQUIRE(last_id == 0);
    cfg.processor_id = 2;
    A32::Jit worker{cfg};
    REQUIRE(env.Run(worker, 32) == 32);
    REQUIRE(last_id == 2);
    REQUIRE(installed == 32);
    REQUIRE(groups == 1);
    enabled = false;
    worker.ClearCache();
    REQUIRE(env.Run(worker, 32) == 32);
    REQUIRE(groups == 1);
    REQUIRE(compiled == 32);
}

TEST_CASE("arm: bounded linked replay, exact invalidation and snapshot restore", "[A32][templates][batch]") {
    ChainEnv env;
    auto cfg = RecordChain(env, 32);
    const auto original = cfg.translation_cache->Inspect();
    std::vector<std::byte> bytes(original.data, original.data + original.bytes);
    cfg.translation_cache = std::make_shared<Bank>(cfg, 1 << 20);
    REQUIRE(cfg.translation_cache->Restore(bytes.size(), CopyBank, bytes.data()));
    cfg.compact_code_cache = true;
    cfg.code_cache_size = (3 << 20) - A32::UserConfig::compact_savings;
    A32::Jit jit{cfg};
    REQUIRE(env.Run(jit, 1) == 1);
    REQUIRE(jit.Regs()[15] == 8);
    const auto first = cfg.translation_cache->Inspect();
    REQUIRE(first.batches == 1);
    REQUIRE(first.disk_hits == 32);
    REQUIRE(first.ahead == 31);
    REQUIRE(env.reads == 32);

    // The block at 24 has been installed but has never executed. Unlink
    // its predecessor, recompile the changed block, and link to its successor.
    env.code_mem[6] = 0xe2800005;  // ADD r0, #5
    jit.InvalidateCacheRange(25, 1);
    REQUIRE(env.Run(jit, 32) == 36);
    const auto next = cfg.translation_cache->Inspect();
    REQUIRE(next.rejected == 1);
    REQUIRE(next.disk_hits == 32);
    REQUIRE(next.batches == 1);
    env.code_mem[6] = 0xe2800001;
    jit.ClearCache();
    REQUIRE(env.Run(jit, 32) == 32);
    REQUIRE(cfg.translation_cache->Inspect().disk_hits == 64);
}

TEST_CASE("arm: replay crosses RX page boundary and stops at permission, changed code and step boundaries", "[A32][templates][batch]") {
    ChainEnv env{4, 1020};
    auto cfg = RecordChain(env, 4, 4080);
    cfg.processor_id = 2;
    const auto inspect = [&] { return cfg.translation_cache->Inspect(); };
    A32::Jit jit{cfg};
    REQUIRE(env.Run(jit, 1, 4080) == 1);
    REQUIRE(inspect().shared_hits == 4);  // crosses into 4096 RX page
    REQUIRE(env.reads == 4);
    env.read_limit = 4088;
    jit.ClearCache();
    REQUIRE(env.Run(jit, 1, 4080) == 1);
    REQUIRE(inspect().shared_hits == 5);
    env.read_limit = 0;  // demand-only fallback
    jit.ClearCache();
    REQUIRE(env.Run(jit, 2, 4080) == 2);
    REQUIRE(inspect().shared_hits == 7);
    REQUIRE(inspect().batches == 1);
    env.read_limit = UINT32_MAX;
    env.code_mem[1022] = 0xe2800003;
    jit.ClearCache();
    REQUIRE(env.Run(jit, 2, 4080) == 4);
    REQUIRE(inspect().rejected == 1);
    REQUIRE(inspect().ahead == 3);
    env.reads = 0;
    for (int i = 0; i < 2; ++i) {
        jit.ClearCache();
        jit.Regs()[15] = 4080;
        env.ticks_left = 1;
        jit.Step();
        REQUIRE(jit.Regs()[15] == 4084);
    }
    REQUIRE(env.reads == 0);
}

TEST_CASE("arm: replay requires same-JIT continuity and real direct edges", "[A32][templates][batch]") {
    ChainEnv env;
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = 4 << 20;
    cfg.translation_cache = std::make_shared<Bank>(cfg, 65536);
    A32::Jit seed{cfg};
    A32::Jit other{cfg};  // Even the same processor ID cannot join unrelated runs.
    REQUIRE(env.Run(seed, 1) == 1);
    REQUIRE(env.Run(other, 1, 8) == 1);
    REQUIRE(env.Run(other, 1, 24) == 1);
    other.ClearCache();
    REQUIRE(env.Run(other, 1, 32) == 1);
    A32::Jit replay{cfg};
    for (u32 addr : {0u, 8u, 24u})
        REQUIRE(env.Run(replay, 1, addr) == 1);
    REQUIRE(cfg.translation_cache->Inspect().local_hits == 3);
    REQUIRE(cfg.translation_cache->Inspect().batches == 0);
}

TEST_CASE("thumb: linked replay retains the Thumb descriptor", "[A32][templates][batch]") {
    ChainEnv env{0};
    env.code_mem.assign(8, 0xe7ff3001);  // ADDS r0, #1 then B next
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = 4 << 20;
    cfg.translation_cache = std::make_shared<Bank>(cfg, 65536);
    for (unsigned i = 0; i < 2; ++i) {
        A32::Jit jit{cfg};
        jit.SetCpsr(0x1f0);
        env.ticks_left = 16;
        jit.Run();
        REQUIRE(jit.Regs()[0] == 8);
        REQUIRE(jit.Regs()[15] == 32);
    }
    REQUIRE(cfg.translation_cache->Inspect().ahead == 7);
}

TEST_CASE("arm: replay stays clear of the growth reserve", "[A32][templates][batch]") {
    ChainEnv env;
    auto cfg = RecordChain(env, 32);
    cfg.code_cache_size = (2 << 20) + 8192;
    A32::Jit jit{cfg};
    REQUIRE(env.Run(jit, 1) == 1);
    REQUIRE(cfg.translation_cache->Inspect().local_hits == 1);
    REQUIRE(cfg.translation_cache->Inspect().ahead == 0);
}

TEST_CASE("arm: a large template installs on its own", "[A32][templates][batch]") {
    ChainEnv env{0};
    env.code_mem.assign(100, 0xeca00a20);  // VSTMIA r0!, {s0-s31} (~40 KiB, >32 KiB batch limit, <64 KiB max)
    env.code_mem.insert(env.code_mem.end(), {0xeaffffff, 0xe2800001, 0xeaffffff});
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = 4 << 20;
    cfg.translation_cache = std::make_shared<Bank>(cfg, 1 << 20);
    for (unsigned i = 0; i < 2; ++i) {
        A32::Jit jit{cfg};
        jit.SetCpsr(0x1d0);
        jit.Regs()[0] = 0x10000;
        env.ticks_left = 103;
        jit.Run();
        REQUIRE(jit.Regs()[0] == 0x10000 + 100 * 128 + 1);
    }
    const auto result = cfg.translation_cache->Inspect();
    REQUIRE(result.blocks == 2);
    REQUIRE(result.bytes > 32768);
    REQUIRE(result.local_hits == 2);
    REQUIRE(result.ahead == 0);
}

TEST_CASE("arm: private batch links survive concurrent worker clears", "[A32][templates][batch]") {
    ChainEnv env;
    auto cfg = RecordChain(env, 32);
    std::array<std::thread, 4> workers;
    std::array<unsigned, 4> passed{};
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, i] {
            ChainEnv local;
            auto conf = cfg;
            conf.callbacks = &local;
            conf.processor_id = i + 1;
            A32::Jit jit{conf};
            for (size_t j = 0; j < 50; ++j) {
                jit.ClearCache();
                if (local.Run(jit, 32) == 32)
                    ++passed[i];
            }
        });
    }
    for (auto& thread : workers)
        thread.join();
    for (auto n : passed)
        REQUIRE(n == 50);
    REQUIRE(cfg.translation_cache->Inspect().shared_hits == 6400);
    REQUIRE(cfg.translation_cache->Inspect().batches == 200);
}

TEST_CASE("arm: compact cache preserves long ARM and Thumb blocks", "[A32][compact]") {
    for (bool thumb : {false, true}) {
        ArmTestEnv env;
        env.code_mem.assign(thumb ? 256 : 512, thumb ? 0x30013001 : 0xe2800001);  // ADD r0, #1
        env.code_mem.push_back(thumb ? 0xe7fee7fe : 0xeafffffe);  // B .
        auto cfg = GetUserConfig(&env);
        cfg.compact_code_cache = true;
        cfg.code_cache_size = (3 << 20) - A32::UserConfig::compact_savings;
        cfg.translation_cache = std::make_shared<Bank>(cfg, 65536);
        A32::Jit jit{cfg};
        for (int pass = 0; pass < 2; ++pass) {
            jit.ClearCache();
            jit.SetCpsr(thumb ? 0x1f0 : 0x1d0);
            jit.Regs()[0] = jit.Regs()[15] = 0;
            env.ticks_left = 256;
            jit.Run();
            // As with a full cache the whole block runs before checking ticks.
            REQUIRE(jit.Regs()[0] == 512);
            REQUIRE(jit.Regs()[15] == (thumb ? 1024 : 2048));
            jit.Regs()[15] = 0;
            env.ticks_left = 1;
            jit.Step();
            REQUIRE(jit.Regs()[0] == 513);
        }
        REQUIRE(cfg.translation_cache->Inspect().local_hits >= 1);
    }
}

TEST_CASE("arm: oversized worker emission retries with bounded chunks before publishing", "[A32][compact]") {
    struct Env : ArmTestEnv {
        unsigned starts = 0;
        unsigned reads = 0;
        std::optional<u32> MemoryReadCode(u32 address) override {
            ++reads;
            if (!address)
                ++starts;
            return ArmTestEnv::MemoryReadCode(address);
        }
    };
    for (bool thumb : {false, true}) {
        Env env;
        env.code_mem.assign(256, thumb ? 0x0a20eca0 : 0xeca00a20);  // VSTMIA r0!, {s0-s31}
        env.code_mem.push_back(thumb ? 0xe7fee7fe : 0xeafffffe);
        auto cfg = GetUserConfig(&env);
        cfg.compact_code_cache = true;
        cfg.code_cache_size = A32::UserConfig::compact_reserve + 262144;
        if (thumb)
            cfg.translation_cache = std::make_shared<Bank>(cfg, 262144);
        A32::Jit jit{cfg};
        jit.SetCpsr(thumb ? 0x1f0 : 0x1d0);
        jit.Regs()[0] = 0x10000;
        jit.Regs()[15] = 0;
        env.ticks_left = 1;
        jit.Run();
        // First attempt at PC=0 overflows compact_block_limit and retries with a bounded chunk (> 1 inst).
        const u32 chunk_bytes = jit.Regs()[15];
        REQUIRE(chunk_bytes >= 64);
        REQUIRE(chunk_bytes < 256 * 4);
        REQUIRE((chunk_bytes & 3) == 0);
        REQUIRE(jit.Regs()[0] == 0x10000u + (chunk_bytes / 4) * 128);
        REQUIRE(env.starts == 2u);
        // Second pass reuses the already-compiled entry without recompiling.
        jit.Regs()[15] = 0;
        env.ticks_left = 1;
        jit.Run();
        REQUIRE(jit.Regs()[15] == chunk_bytes);
        REQUIRE(jit.Regs()[0] == 0x10000u + 2 * (chunk_bytes / 4) * 128);
        REQUIRE(env.starts == 2u);
        // Running the full 256-instruction dense block stays O(N) instead of O(N^2).
        jit.Regs()[0] = 0x10000;
        jit.Regs()[15] = 0;
        env.ticks_left = 256;
        while (env.ticks_left)
            jit.Run();
        REQUIRE(jit.Regs()[15] == 256 * 4);
        REQUIRE(jit.Regs()[0] == 0x10000u + 256 * 128);
        REQUIRE(env.reads < 4096u);
        if (cfg.translation_cache)
            REQUIRE(cfg.translation_cache->Inspect().blocks >= 2);
    }
}

TEST_CASE("arm: compact worker retains the same usable cache", "[A32][compact]") {
    ArmTestEnv env;
    for (size_t n = 0; n < 4096; ++n) {
        env.code_mem.push_back(0xe2800001);  // ADD r0, #1
        env.code_mem.push_back(0xeaffffff);  // B next
    }
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = (2 << 20) + 81920;
    const auto run = [&] {
        A32::Jit jit{cfg};
        jit.SetCpsr(0x1d0);
        env.ticks_left = 8192;
        const auto reason = jit.Run();
        REQUIRE(Has(reason, HaltReason::CacheInvalidation));
        REQUIRE(jit.Regs()[0] > 0);
        REQUIRE(jit.Regs()[0] < 4096);
        return jit.Regs()[0];
    };
    const auto baseline = run();
    cfg.compact_code_cache = true;
    cfg.code_cache_size -= A32::UserConfig::compact_savings;
    REQUIRE(run() == baseline);
}

TEST_CASE("arm: compact worker clears or grows between runs under pressure", "[A32][compact]") {
    static unsigned requests;
    static bool allow_growth;
    for (bool grow : {false, true}) {
        ArmTestEnv env;
        for (size_t n = 0; n < 4096; ++n) {
            env.code_mem.push_back(0xe2800001);  // ADD r0, #1
            env.code_mem.push_back(0xeaffffff);  // B next
        }
        auto cfg = GetUserConfig(&env);
        cfg.compact_code_cache = true;
        cfg.code_cache_size = A32::UserConfig::compact_reserve + 81920;
        cfg.code_cache_max_size = 4 << 20;
        requests = 0;
        allow_growth = grow;
        cfg.prepare_code_cache_growth = [](size_t) { ++requests; return allow_growth; };
        cfg.translation_cache = std::make_shared<Bank>(cfg, 1 << 20);
        A32::Jit jit{cfg};
        for (int pass = 0; pass < 2; ++pass) {
            jit.ClearCache();
            jit.SetCpsr(0x1d0);
            jit.Regs()[0] = jit.Regs()[15] = 0;
            env.ticks_left = 8192;
            for (int i = 0; i < 100 && env.ticks_left; ++i) {
                jit.Run();
                REQUIRE(jit.Regs()[15] == jit.Regs()[0] * 8);
            }
            REQUIRE(jit.Regs()[0] == 4096);
            REQUIRE(env.ticks_left == 0);
        }
        REQUIRE(cfg.translation_cache->Inspect().local_hits >= 4096);
        if (grow)
            REQUIRE(requests == 1);
        else
            REQUIRE(requests > 2);
    }
}

TEST_CASE("arm: replay templates privately, invalidate and restore", "[arm][A32][templates]") {
    ArmTestEnv first;
    // BL 12, LDR r1,[r0], B ., MOV r0,#128, BX lr
    first.code_mem = {0xeb000001, 0xe5901000, 0xeafffffe, 0xe3a00080, 0xe12fff1e};
    auto cfg = GetUserConfig(&first);
    cfg.code_cache_size = 4 << 20;
    auto bank = std::make_shared<Bank>(cfg, 65536);
    cfg.translation_cache = bank;
    const auto run = [](A32::Jit& jit, ArmTestEnv& env) {
        jit.SetCpsr(0x1d0);
        jit.Regs()[15] = 0;
        env.ticks_left = 5;
        jit.Run();
        return jit.Regs()[1];
    };
    A32::Jit main{cfg};
    REQUIRE(run(main, first) == 0x83828180);
    const auto cold = bank->Inspect();
    REQUIRE(cold.blocks >= 3);

    ArmTestEnv worker = first;
    worker.modified_memory[128] = 42;
    cfg.callbacks = &worker;
    cfg.processor_id = 1;
    A32::Jit other{cfg};
    REQUIRE(run(other, worker) == 0x8382812a);
    REQUIRE(bank->Inspect().shared_hits == cold.blocks);
    main.ClearCache();
    REQUIRE(run(main, first) == 0x83828180);
    REQUIRE(bank->Inspect().local_hits == cold.blocks);

    worker.code_mem[3] = 0xe3a00084;
    other.InvalidateCacheRange(12, 4);
    REQUIRE(run(other, worker) == 0x87868584);
    REQUIRE(bank->Inspect().rejected == 1);
    REQUIRE(run(main, first) == 0x83828180);

    std::vector<std::byte> copy(cold.data, cold.data + cold.bytes);
    auto replay = std::make_shared<Bank>(cfg, 65536);
    REQUIRE_FALSE(replay->Restore(copy.size(), [](void*, std::byte*, size_t) { return false; }, nullptr));
    REQUIRE_FALSE(replay->Restore(copy.size() - 1, CopyBank, copy.data()));
    REQUIRE_FALSE(replay->Restore(65537, CopyBank, copy.data()));
    REQUIRE(replay->Inspect().blocks == 0);
    REQUIRE(replay->Restore(copy.size(), CopyBank, copy.data()));
    cfg.translation_cache = replay;
    worker.code_mem = first.code_mem;
    A32::Jit restored{cfg};
    REQUIRE(run(restored, worker) == 0x8382812a);
    REQUIRE(replay->Inspect().disk_hits == cold.blocks);
    cfg.hook_isb = !cfg.hook_isb;
    Bank mismatch{cfg, 65536};
    REQUIRE_FALSE(mismatch.Restore(copy.size(), CopyBank, copy.data()));
    A32::Jit different{cfg};
    REQUIRE(run(different, worker) == 0x8382812a);
    REQUIRE(replay->Inspect().disk_hits == cold.blocks);
}

TEST_CASE("arm: concurrent template replay and private clears", "[arm][A32][templates]") {
    ArmTestEnv env;
    env.code_mem = {0xe5901000, 0xeafffffe};
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = 4 << 20;
    auto bank = std::make_shared<Bank>(cfg, 65536);
    cfg.translation_cache = bank;
    std::array<std::thread, 6> workers;
    std::array<size_t, 6> passed{};
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, i] {
            auto guest = env;
            guest.modified_memory[128] = static_cast<u8>(i);
            auto conf = cfg;
            conf.callbacks = &guest;
            conf.processor_id = i;
            A32::Jit jit{conf};
            for (size_t n = 0; n < 100; ++n) {
                jit.ClearCache();
                jit.SetCpsr(0x1d0);
                jit.Regs()[15] = 0;
                jit.Regs()[0] = 128;
                guest.ticks_left = 2;
                jit.Run();
                if (jit.Regs()[1] == 0x83828100 + i)
                    ++passed[i];
            }
        });
    }
    for (auto& worker : workers)
        worker.join();
    for (auto count : passed)
        REQUIRE(count == 100);
    REQUIRE(bank->Inspect().shared_hits >= 495);
}

TEST_CASE("thumb: replay checks both words of a straddling instruction", "[A32][templates]") {
    ArmTestEnv env;
    // At PC 2: movw r0,#1, b .
    env.code_mem = {0xf240bf00, 0xe7fe0001};
    auto cfg = GetUserConfig(&env);
    auto bank = std::make_shared<Bank>(cfg, 65536);
    cfg.translation_cache = bank;
    for (const auto value : {1u, 1u, 2u}) {
        env.code_mem[1] = 0xe7fe0000 | value;
        A32::Jit jit{cfg};
        jit.SetCpsr(0x1f0);
        jit.Regs()[15] = 2;
        env.ticks_left = 2;
        jit.Run();
        REQUIRE(jit.Regs()[0] == value);
    }
    REQUIRE(bank->Inspect().local_hits > 0);
    REQUIRE(bank->Inspect().rejected == 1);
}

TEST_CASE("arm: replay checks execute permission and tolerates a full bank", "[A32][templates]") {
    struct Env final : ArmTestEnv {
        bool executable = true;
        std::optional<A32::Exception> fault;
        std::optional<u32> MemoryReadCode(u32 addr) override {
            return executable ? ArmTestEnv::MemoryReadCode(addr) : std::nullopt;
        }
        void ExceptionRaised(u32, A32::Exception exception) override {
            fault = exception;
            ticks_left = 0;
        }
    } env;
    env.code_mem = {0xe3a00018, 0xeafffffe};
    auto cfg = GetUserConfig(&env);
    cfg.code_cache_size = 4 << 20;
    for (const size_t capacity : {80, 65536}) {
        auto bank = std::make_shared<Bank>(cfg, capacity);
        cfg.translation_cache = bank;
        for (const bool executable : {true, false}) {
            env.fault.reset();
            env.executable = executable;
            env.ticks_left = 2;
            A32::Jit jit{cfg};
            jit.SetCpsr(0x1d0);
            jit.Run();
            if (executable) {
                REQUIRE_FALSE(env.fault);
                REQUIRE(jit.Regs()[0] == 24);
            } else {
                REQUIRE(env.fault == A32::Exception::NoExecuteFault);
                REQUIRE(jit.Regs()[0] == 0);
            }
        }
        const auto snapshot = bank->Inspect();
        REQUIRE(snapshot.bytes <= capacity);
        REQUIRE(snapshot.rejected == (capacity == 80 ? 0u : 1u));
        REQUIRE(snapshot.blocks == (capacity == 80 ? 0u : 1u));
    }
}

TEST_CASE("arm: shared slab grows seamlessly across 256 KiB chunks without clears", "[A32][slab]") {
    ArmTestEnv env;
    for (size_t n = 0; n < 6144; ++n) {
        env.code_mem.push_back(0xe2800001);  // ADD r0, #1
        env.code_mem.push_back(0xeaffffff);  // B next
    }
    auto slab = std::make_shared<oaknut::CodeSlab>(2 << 20, 2);
    auto cfg = GetUserConfig(&env);
    cfg.code_slab = slab;
    cfg.code_slab_max_bytes = 2 << 20;
    A32::Jit jit{cfg};
    jit.SetCpsr(0x1d0);
    jit.Regs()[0] = 0;
    jit.Regs()[15] = 0;
    env.ticks_left = 12288;
    const auto reason = jit.Run();
    REQUIRE_FALSE(Has(reason, HaltReason::CacheInvalidation));
    REQUIRE(jit.Regs()[0] == 6144);
    REQUIRE(env.ticks_left == 0);
    // Must have grown across multiple 256 KiB chunks without halting.
    const auto stats = slab->GetStats();
    REQUIRE(stats.total_chunks == 8);
    REQUIRE(stats.total_chunks - stats.free_chunks >= 2);
}

TEST_CASE("arm: shared slab enforces per-JIT cap, reserved floor, and non-monotonic recycling", "[A32][slab]") {
    ArmTestEnv envA, envB;
    for (size_t n = 0; n < 4096; ++n) {
        envA.code_mem.push_back(0xe2800001);  // ADD r0, #1
        envA.code_mem.push_back(0xeaffffff);  // B next
        envB.code_mem.push_back(0xe2800002);  // ADD r0, #2
        envB.code_mem.push_back(0xeaffffff);  // B next
    }
    // 1.5 MiB = 6 chunks total, 2 reserved floor chunks for fresh JITs.
    auto slab = std::make_shared<oaknut::CodeSlab>(6 * oaknut::CodeSlab::kChunkSize, 2);
    auto cfgA = GetUserConfig(&envA);
    cfgA.code_slab = slab;
    cfgA.code_slab_max_bytes = 3 * oaknut::CodeSlab::kChunkSize;
    cfgA.processor_id = 0;
    auto cfgB = GetUserConfig(&envB);
    cfgB.code_slab = slab;
    cfgB.code_slab_max_bytes = 3 * oaknut::CodeSlab::kChunkSize;
    cfgB.processor_id = 1;

    A32::Jit jitA{cfgA};
    A32::Jit jitB{cfgB};
    REQUIRE(slab->GetStats().free_chunks == 4);

    // Run jitA until it hits its 3-chunk cap and requests between-runs clear.
    jitA.SetCpsr(0x1d0);
    jitA.Regs()[0] = jitA.Regs()[15] = 0;
    envA.ticks_left = 8192;
    for (int i = 0; i < 64 && envA.ticks_left; ++i) {
        jitA.Run();
    }
    REQUIRE(jitA.Regs()[0] == 4096);

    // Clear jitA -> returns chunks[1..N] (non-monotonic relative to jitB's chunks).
    jitA.ClearCache();
    jitA.Regs()[0] = jitA.Regs()[15] = 0;
    envA.ticks_left = 10;
    jitA.Run();
    REQUIRE(jitA.Regs()[0] == 5);

    // Run jitB -> allocates recycled chunks at lower/higher addresses and runs cleanly.
    jitB.SetCpsr(0x1d0);
    jitB.Regs()[0] = jitB.Regs()[15] = 0;
    envB.ticks_left = 8192;
    for (int i = 0; i < 64 && envB.ticks_left; ++i) {
        jitB.Run();
    }
    REQUIRE(jitB.Regs()[0] == 8192);

    // Even when growth chunks are exhausted, reserved floor lets a fresh JIT construct!
    ArmTestEnv envC = envA;
    auto cfgC = GetUserConfig(&envC);
    cfgC.code_slab = slab;
    cfgC.code_slab_max_bytes = 2 * oaknut::CodeSlab::kChunkSize;
    cfgC.processor_id = 2;
    A32::Jit jitC{cfgC};
    jitC.SetCpsr(0x1d0);
    jitC.Regs()[0] = jitC.Regs()[15] = 0;
    envC.ticks_left = 20;
    jitC.Run();
    REQUIRE(jitC.Regs()[0] == 10);
}

TEST_CASE("arm: shared slab handles concurrent workers and template replay", "[A32][slab][templates]") {
    ArmTestEnv base;
    for (size_t n = 0; n < 512; ++n) {
        base.code_mem.push_back(0xe2800001);
        base.code_mem.push_back(0xeaffffff);
    }
    auto slab = std::make_shared<oaknut::CodeSlab>(8 << 20, 8);
    auto cfg0 = GetUserConfig(&base);
    cfg0.code_slab = slab;
    cfg0.code_slab_max_bytes = 2 << 20;
    auto bank = std::make_shared<Bank>(cfg0, 1 << 20);
    cfg0.translation_cache = bank;

    std::array<std::thread, 8> workers;
    std::array<u32, 8> results{};
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::thread([&, i] {
            ArmTestEnv env = base;
            auto cfg = cfg0;
            cfg.callbacks = &env;
            cfg.processor_id = i;
            A32::Jit jit{cfg};
            jit.SetCpsr(0x1d0);
            jit.Regs()[0] = static_cast<u32>(i * 10);
            jit.Regs()[15] = 0;
            env.ticks_left = 1024;
            while (env.ticks_left) {
                jit.Run();
            }
            results[i] = jit.Regs()[0];
        });
    }
    for (auto& t : workers) t.join();
    for (size_t i = 0; i < results.size(); ++i) {
        REQUIRE(results[i] == i * 10 + 512);
    }
    REQUIRE(slab->GetStats().free_chunks == slab->GetStats().total_chunks);
    REQUIRE(bank->Inspect().shared_hits > 0);
}

TEST_CASE("arm: slab splits massive branchless ARM and Thumb blocks in linear time", "[A32][slab][compact]") {
    struct CountingEnv : ArmTestEnv {
        unsigned reads = 0;
        std::optional<u32> MemoryReadCode(u32 address) override {
            ++reads;
            return ArmTestEnv::MemoryReadCode(address);
        }
    };
    for (bool thumb : {false, true}) {
        CountingEnv env;
        constexpr size_t inst_count = 4096;
        // 4096 branchless ADD r0, #1 followed by B .
        env.code_mem.assign(thumb ? inst_count / 2 : inst_count, thumb ? 0x30013001 : 0xe2800001);
        env.code_mem.push_back(thumb ? 0xe7fee7fe : 0xeafffffe);
        auto slab = std::make_shared<oaknut::CodeSlab>(4 << 20, 2);
        auto cfg = GetUserConfig(&env);
        cfg.code_slab = slab;
        cfg.code_slab_max_bytes = 2 << 20;
        A32::Jit jit{cfg};
        jit.SetCpsr(thumb ? 0x1f0 : 0x1d0);
        jit.Regs()[0] = jit.Regs()[15] = 0;
        env.ticks_left = inst_count;
        while (env.ticks_left) {
            jit.Run();
        }
        REQUIRE(jit.Regs()[0] == inst_count);
        REQUIRE(jit.Regs()[15] == (thumb ? inst_count * 2 : inst_count * 4));
        // Linear fetch count (no quadratic BufferFull retry blowup).
        REQUIRE(env.reads <= inst_count + 16);
    }
}

TEST_CASE("arm: slab packs chunk tails (>90% capacity) and ClearCacheNow frees extra chunks", "[A32][slab][compact]") {
    ArmTestEnv env;
    // 5500 distinct 4-inst ARM blocks exceed one 240 KiB usable chunk (spanning >=2 chunks),
    // while 3000 blocks (~200 KiB) fit inside chunk 0 (exceeding the old 192 KiB cutoff).
    constexpr size_t pack_blocks = 3000;
    constexpr size_t block_count = 5500;
    env.code_mem.reserve(block_count * 4 + 1);
    for (size_t i = 0; i < block_count; ++i) {
        // ADD r0, r0, #1; ADD r1, r1, #1; ADD r2, r2, #1; B next_block (PC+8-4 = +4)
        env.code_mem.push_back(0xe2800001);
        env.code_mem.push_back(0xe2811001);
        env.code_mem.push_back(0xe2822001);
        env.code_mem.push_back(0xeaffffff);  // B +4 (next block)
    }
    env.code_mem.push_back(0xeafffffe);  // B .

    auto slab = std::make_shared<oaknut::CodeSlab>(2 << 20, 0);
    auto cfg = GetUserConfig(&env);
    cfg.code_slab = slab;
    cfg.code_slab_max_bytes = 2 << 20;
    A32::Jit jit{cfg};
    jit.SetCpsr(0x1d0);
    jit.Regs()[0] = jit.Regs()[1] = jit.Regs()[2] = jit.Regs()[15] = 0;
    env.ticks_left = pack_blocks * 4;
    while (env.ticks_left && jit.Regs()[15] < pack_blocks * 16) {
        jit.Run();
    }
    // Packed into chunk 0 past the old 192 KiB threshold without spilling yet.
    const auto mid = slab->GetStats();
    REQUIRE(mid.total_chunks - mid.free_chunks == 1);

    env.ticks_left = (block_count - pack_blocks) * 4;
    while (env.ticks_left && jit.Regs()[15] < block_count * 16) {
        jit.Run();
    }
    REQUIRE(jit.Regs()[0] == block_count);
    REQUIRE(jit.Regs()[1] == block_count);
    REQUIRE(jit.Regs()[2] == block_count);

    const auto before = slab->GetStats();
    REQUIRE(before.total_chunks == 8);
    REQUIRE(before.peak_used_chunks >= 2);
    const size_t used_before = before.total_chunks - before.free_chunks;
    REQUIRE(used_before >= 2);

    // ClearCacheNow synchronously returns chunks[1..N-1] to the slab before next Run().
    jit.ClearCacheNow();
    const auto after = slab->GetStats();
    REQUIRE(after.total_chunks - after.free_chunks == 1);
    REQUIRE(after.peak_used_chunks == before.peak_used_chunks);

    // Re-running after ClearCacheNow still works cleanly.
    jit.Regs()[0] = jit.Regs()[1] = jit.Regs()[2] = jit.Regs()[15] = 0;
    env.ticks_left = 16;
    jit.Run();
    REQUIRE(jit.Regs()[0] >= 4);
}
#endif
