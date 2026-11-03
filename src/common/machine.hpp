// SPDX-License-Identifier: LGPL-3.0-or-later
// The machine primitives portable code uses (docs/design/layout.md 2.2), in namespace sbn4::machine; each target
// provides them (common/x86_64/machine.hpp):
//   pause(): a spin-wait hint;
//   cycles(): a constant-rate cycle counter (team's spin budgets: tsc_per_ns calibrates it);
//   fp_control() / set_fp_control(c): the floating-point control state the team copies to its workers;
//   addc(c, x, y, s) / subb(b, x, y, d): s = x + y + c, d = x - y - b (c, b in {0, 1}); the carry, borrow out;
//   div_2by1(hi, lo, d, r): (hi B + lo) / d for hi < d, its remainder into r (the hardware division);
//   has_monitorx(): whether the user-mode line monitor wait exists (the team's idle wait, team/x86_64/wait.inc);
// and, target-independent here, SBN4_OPAQUE(x): x's value hidden from the optimizer (no instruction), so a loop
// counter or a pointer is not transformed across it.
#pragma once
#include <cstdint>

#define SBN4_OPAQUE(x) asm("" : "+r"(x))

#if defined(__x86_64__)
#include "common/x86_64/machine.hpp"
#else
#error "machine: no primitives for this target (docs/design/layout.md 2.2)"
#endif
