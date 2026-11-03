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
// where: "file:line", one string literal, so a check's location is data only (moving code or adding lines changes no
// instruction: tools/same_code.py)
[[noreturn]] void fail(const char *kind, const char *what, const char *where) noexcept;
}
#define SBN4_STR2(x) #x
#define SBN4_STR(x) SBN4_STR2(x)
#define SBN4_WHERE __FILE__ ":" SBN4_STR(__LINE__)

#if SBN4_CHECKED
#define SBN4_REQUIRE(cond, what) \
    ((cond) ? (void)0 : ::sbn4::detail::fail("precondition", (what), SBN4_WHERE))
#else
// Unevaluated, so variables used only by checks do not trip -Wunused warnings.
#define SBN4_REQUIRE(cond, what) ((void)sizeof((cond) ? 1 : 0))
#endif

#define SBN4_INVARIANT(cond, what) \
    ((cond) ? (void)0 : ::sbn4::detail::fail("invariant", (what), SBN4_WHERE))

// An invariant an earlier check established for the data in use (a tuning table's entries run their intervals:
// tuning_check), verified again in checked builds only, where the gates run it on every call.
#if SBN4_CHECKED
#define SBN4_CHECKED_INVARIANT(cond, what) SBN4_INVARIANT(cond, what)
#else
#define SBN4_CHECKED_INVARIANT(cond, what) ((void)sizeof((cond) ? 1 : 0))
#endif
