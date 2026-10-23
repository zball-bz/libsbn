// SPDX-License-Identifier: LGPL-3.0-or-later
// The cost of the queries a fresh call makes (2026-10-24): mul_query with a thread limit, ntt48_query, one forced
// candidate. qcost THREADS N
#include "plan/mul.hpp"
#include "plan/ntt48.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
    const unsigned threads = unsigned(atoi(argv[1]));
    const size_t n = strtoull(argv[2], nullptr, 10);
    auto time = [](auto fn) {
        for (int i = 0; i < 100; ++i) fn();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 2000; ++i) fn();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000;
    };
    sbn4::plan::mul_plan mp;
    sbn4::plan::ntt48_plan np;
    sbn4::plan::ntt48_limits l;
    l.threads = threads;
    const double a = time([&] { sbn4::plan::mul_query(n, n, false, {0, threads}, mp); });
    const double b = time([&] { sbn4::plan::ntt48_query(n, n, false, l, np); });
    sbn4::plan::ntt48_query(n, n, false, l, np);
    const unsigned k = np.np, w = np.width;
    const double c = time([&] { sbn4::plan::ntt48_query_candidate(n, n, false, k, false, np, w); });
    std::printf("n %zu threads %u: mul_query %.2f us, ntt48_query %.2f us, one candidate %.2f us\n", n, threads, a, b, c);
}
