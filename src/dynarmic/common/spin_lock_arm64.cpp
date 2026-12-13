/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/common/spin_lock.h"

namespace Dynarmic {

using Backend::Arm64::Wscratch0;
using Backend::Arm64::Wscratch1;
using namespace oaknut::util;

void EmitSpinLockLock(oaknut::CodeGenerator& code, oaknut::XReg ptr) {
    oaknut::Label start, loop;

    code.MOV(Wscratch1, 1);
    code.SEVL();
    code.l(start);
    code.WFE();
    code.l(loop);
    code.LDAXR(Wscratch0, ptr);
    code.CBNZ(Wscratch0, start);
    code.STXR(Wscratch0, Wscratch1, ptr);
    code.CBNZ(Wscratch0, loop);
}

void EmitSpinLockUnlock(oaknut::CodeGenerator& code, oaknut::XReg ptr) {
    code.STLR(WZR, ptr);
}

void SpinLock::Lock() {
    int tmp = 0;
    const int one = 1;
    asm volatile(
        "sevl\n"
        "1:\n"
        "wfe\n"
        "2:\n"
        "ldaxr %w[tmp], [%[ptr]]\n"
        "cbnz %w[tmp], 1b\n"
        "stxr %w[tmp], %w[one], [%[ptr]]\n"
        "cbnz %w[tmp], 2b\n"
        : [tmp] "=&r"(tmp), "+m"(storage)
        : [ptr] "r"(&storage), [one] "r"(one)
        : "memory");
}

void SpinLock::Unlock() {
    asm volatile(
        "stlr wzr, [%[ptr]]\n"
        : "+m"(storage)
        : [ptr] "r"(&storage)
        : "memory");
}

}  // namespace Dynarmic
