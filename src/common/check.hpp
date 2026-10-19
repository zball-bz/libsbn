// SPDX-License-Identifier: LGPL-3.0-or-later
// Precondition checks. Release builds trust the caller (violations are undefined
// behaviour, contract 01/03); checked builds (-DSBN4_CHECKED=1) abort with a message.
// sbn4_invariant guards internal invariants in every build; each use names the
// invariant it protects (contract 02: abort only for library defects).
#pragma once

#ifndef SBN4_CHECKED
#define SBN4_CHECKED 0
#endif

namespace sbn4::detail {
[[noreturn]] void fail(const char *kind, const char *what, const char *file, int line) noexcept;
}

#if SBN4_CHECKED
#define SBN4_REQUIRE(cond, what) \
    ((cond) ? (void)0 : ::sbn4::detail::fail("precondition", (what), __FILE__, __LINE__))
#else
// Unevaluated, so variables used only by checks do not trip -Wunused warnings.
#define SBN4_REQUIRE(cond, what) ((void)sizeof((cond) ? 1 : 0))
#endif

#define SBN4_INVARIANT(cond, what) \
    ((cond) ? (void)0 : ::sbn4::detail::fail("invariant", (what), __FILE__, __LINE__))
