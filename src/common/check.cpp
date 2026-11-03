// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common/check.hpp"
#include <cstdio>
#include <cstdlib>

[[noreturn]] void sbn4::detail::fail(const char *kind, const char *what, const char *where) noexcept {
    std::fprintf(stderr, "libsbn4 %s violated: %s (%s)\n", kind, what, where);
    std::abort();
}
