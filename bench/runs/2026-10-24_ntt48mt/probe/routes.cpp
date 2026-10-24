// SPDX-License-Identifier: LGPL-3.0-or-later
// The route plan::mul_query takes per size and thread limit (2026-10-24): tier, width, NTT48 primes and width.
//   routes THREADS N...
#include "plan/mul.hpp"
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
    const unsigned threads = unsigned(atoi(argv[1]));
    static const char *tier[] = {"basecase", "u52", "pq16", "ntt48", "pq16_fold"};
    for (int i = 2; i < argc; ++i) {
        const size_t n = strtoull(argv[i], nullptr, 10);
        sbn4::plan::mul_plan p;
        const auto s = sbn4::plan::mul_query(n, n, false, {0, threads}, p);
        std::printf("n %zu threads %u: %s tier %s width %u", n, threads, s.ok() ? "ok" : "refused", tier[p.tier], p.width);
        if (p.tier == 3) std::printf(" (ntt48 np %u flat %u width %u C 2^%u M2 2^%u)", p.ntt.np, p.ntt.flat, p.ntt.width, p.ntt.column_log, p.ntt.row_log);
        if (p.tier == 2 || p.tier == 4) std::printf(" (pq16 nfull %u radix %u)", p.nfull, p.radix);
        std::printf("\n");
    }
}
