// SPDX-License-Identifier: LGPL-3.0-or-later
#include "common/check.hpp"
#include <cstdio>
#include <cstdlib>

[[noreturn]] void sbn4::detail::fail(const char *kind, const char *what, const char *file, int line) noexcept {
    std::fprintf(stderr, "libsbn4 %s violated: %s (%s:%d)\n", kind, what, file, line);
    std::abort();
}
