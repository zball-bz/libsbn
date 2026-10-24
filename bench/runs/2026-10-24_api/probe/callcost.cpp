// Call-cost probe (2026-10-24, mul-api): plan::mul against the kernels it dispatches to, and mul_query alone.
#include "core/u52.hpp"
#include "core/word.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

using sbn4::core::limb;

static double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
static uint64_t st = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; }

template <class F> double per_call(F &&f, size_t calls) {
    double best[9];
    for (int s = 0; s < 9; ++s) {
        const double t0 = now_ns();
        for (size_t i = 0; i < calls; ++i) f(i);
        best[s] = (now_ns() - t0) / double(calls);
    }
    std::sort(best, best + 9);
    return best[4];
}

int main(int argc, char **argv) {
    const int part = argc > 1 ? atoi(argv[1]) : 0;
    sbn4::region reg;
    if (!reg.create({}).ok()) return 1;
    const sbn4::exec &e = reg.exec();
    if (part == 0) {
        std::printf("n  mul_plan  mul_kernel  sqr_plan  sqr_kernel (ns/call, 16 operand sets)\n");
        for (size_t n = 1; n <= 16; ++n) {
            std::vector<limb> a(16 * n), b(16 * n), r(32 * n + 8);
            for (auto &x : a) x = rnd();
            for (auto &x : b) x = rnd();
            const size_t calls = 20000;
            auto A = [&](size_t i) { return a.data() + (i & 15) * n; };
            auto B = [&](size_t i) { return b.data() + (i & 15) * n; };
            auto Rr = [&](size_t i) { return r.data() + (i & 15) * 2 * n; };
            const double mp = per_call([&](size_t i) { (void)sbn4::plan::mul(e, Rr(i), A(i), n, B(i), n); }, calls);
            const double mk = per_call([&](size_t i) {
                if (n <= 8) sbn4::core::mul_small[sbn4::core::small_index(n, n)](Rr(i), A(i), B(i), n);
                else sbn4::core::mul_basecase(Rr(i), A(i), n, B(i), n);
            }, calls);
            const double sp = per_call([&](size_t i) { (void)sbn4::plan::mul(e, Rr(i), A(i), n, A(i), n); }, calls);
            const double sk = per_call([&](size_t i) {
                if (n <= 8) sbn4::core::sqr_fixed[n - 1](Rr(i), A(i));
                else sbn4::core::sqr_basecase(Rr(i), A(i), n);
            }, calls);
            std::printf("%2zu %8.2f %10.2f %9.2f %10.2f\n", n, mp, mk, sp, sk);
        }
    } else if (part == 1) {
        std::printf("total threads tier width query_ns\n");
        const size_t ns[] = {300, 1000, 2048, 4096, 8192, 20000, 36000, 65536, 100000, 200000, 600000, 2000000};
        for (unsigned th : {1u, 2u, 8u, 16u})
            for (size_t n : ns) {
                for (bool sq : {false, true}) {
                    sbn4::plan::mul_plan p;
                    volatile size_t vn = n;
                    const double q = per_call([&](size_t) {
                        (void)sbn4::plan::mul_query(vn, vn, sq, {0, th}, p);
                    }, n >= 65536 ? 2000 : 20000);
                    std::printf("%7zu %2u %s %u %u %8.1f\n", 2 * n, th, sq ? "sqr" : "mul", p.tier, p.width, q);
                }
            }
    } else if (part == 2) {
        // Fresh (plan::mul) against execute of a held plan, W1, M tier.
        std::printf("n  fresh_ns  execute_ns  diff\n");
        for (size_t n : {300, 400, 600, 1000, 2048, 4096, 8192, 16384}) {
            std::vector<limb> a(4 * n), b(4 * n), r(8 * n + 8);
            for (auto &x : a) x = rnd();
            for (auto &x : b) x = rnd();
            sbn4::plan::mul_plan p;
            (void)sbn4::plan::mul_query(n, n, false, {0, 1}, p);
            const size_t calls = n <= 1000 ? 4000 : n <= 4096 ? 1000 : 200;
            auto A = [&](size_t i) { return a.data() + (i & 3) * n; };
            auto B = [&](size_t i) { return b.data() + (i & 3) * n; };
            auto Rr = [&](size_t i) { return r.data() + (i & 3) * 2 * n; };
            double f = 0, x = 0;
            for (int rep = 0; rep < 3; ++rep) {
                f += per_call([&](size_t i) { (void)sbn4::plan::mul(e, Rr(i), A(i), n, B(i), n); }, calls);
                x += per_call([&](size_t i) { sbn4::plan::mul_execute(p, e, Rr(i), A(i), B(i)); }, calls);
            }
            std::printf("%6zu %9.1f %10.1f %6.1f\n", n, f / 3, x / 3, (f - x) / 3);
        }
    }
    return 0;
}
