// Pilot probe (contract 08's pilot; roadmap phase 1 item 4): sbn4::Integer without a scope (blocks from mimalloc), with a
// scope (small values on the region's value stack) and GMP's mpz_class (the distribution's gmpxx.h / libgmp), ns per
// statement on 16 rotating operand sets of n limbs: c = a + b, c = a * b, acc += a, acc = (acc * x + y) % m, and the
// procedural add(c, a, b), mul(c, a, b) (mpz_add, mpz_mul for mpz_class). The minimum
// over 7 rounds, the three interleaved. Scratch-built and run by probe.sh (binaries not kept).
#include "cxx/integer.hpp"
#include <gmpxx.h>
#include <cstdio>
#include <ctime>
#include <vector>

namespace {
using sbn4::Integer;
uint64_t rs = 0x9e3779b97f4a7c15ull;
uint64_t rnd() { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; return rs; }
double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
volatile uint64_t sink;
constexpr int S = 16;

struct sets {
    std::vector<std::vector<uint64_t>> a, b;
};
sets make(size_t n) {
    sets s;
    for (int i = 0; i < S; ++i) {
        std::vector<uint64_t> x(n), y(n);
        for (auto &w : x) w = rnd();
        for (auto &w : y) w = rnd();
        x[n - 1] |= 1ull << 63, y[n - 1] |= 1ull << 62;
        s.a.push_back(x), s.b.push_back(y);
    }
    return s;
}
mpz_class mz(const std::vector<uint64_t> &v) {
    mpz_class r;
    mpz_import(r.get_mpz_t(), v.size(), -1, 8, 0, 0, v.data());
    return r;
}

template <class T, class Mk> double bench(int op, const sets &st, Mk mk, int reps) {
    std::vector<T> A, B;
    for (int i = 0; i < S; ++i) A.push_back(mk(st.a[size_t(i)])), B.push_back(mk(st.b[size_t(i)]));
    T c = A[0], acc = A[1], m = B[2], x = A[3], y = B[4];
    const double t0 = now();
    for (int r = 0; r < reps; ++r)
        for (int i = 0; i < S; ++i) {
            if (op == 0) c = A[size_t(i)] + B[size_t(i)];
            else if (op == 1) c = A[size_t(i)] * B[size_t(i)];
            else if (op == 2) acc += A[size_t(i)];
            else if (op == 3) acc = (acc * x + y) % m;
            else if (op == 4) {
                if constexpr (std::is_same_v<T, Integer>) sbn4::cxx::add(c, A[size_t(i)], B[size_t(i)]);
                else mpz_add(c.get_mpz_t(), A[size_t(i)].get_mpz_t(), B[size_t(i)].get_mpz_t());
            } else {
                if constexpr (std::is_same_v<T, Integer>) sbn4::cxx::mul(c, A[size_t(i)], B[size_t(i)]);
                else mpz_mul(c.get_mpz_t(), A[size_t(i)].get_mpz_t(), B[size_t(i)].get_mpz_t());
            }
        }
    const double t = (now() - t0) / (double(reps) * S);
    if constexpr (std::is_same_v<T, Integer>) sink += c.size() + acc.size();
    else sink += mpz_size(c.get_mpz_t()) + mpz_size(acc.get_mpz_t());
    return t;
}
}  // namespace

int main() {
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 28;
    if (!reg.create(o).ok()) return 1;
    const char *ops[] = {"c=a+b", "c=a*b", "acc+=a", "acc=(acc*x+y)%m", "add(c,a,b)", "mul(c,a,b)"};
    std::printf("op n heap scope mpz_class (ns per statement; min of 7)\n");
    for (int op = 0; op < 6; ++op)
        for (size_t n : {1, 2, 4, 8, 16, 32, 64, 128}) {
            const sets st = make(n);
            const int reps = int(200000 / (n * (op == 1 || op == 3 || op == 5 ? n : 1) + 8)) + 1;
            auto mki = [](const std::vector<uint64_t> &v) { return Integer::from_limbs(v.data(), v.size(), false); };
            double best[3] = {1e30, 1e30, 1e30};
            for (int round = 0; round < 7; ++round) {
                best[0] = std::min(best[0], bench<Integer>(op, st, mki, reps));
                {
                    sbn4::cxx::scope sc(reg);
                    best[1] = std::min(best[1], bench<Integer>(op, st, mki, reps));
                }
                best[2] = std::min(best[2], bench<mpz_class>(op, st, mz, reps));
            }
            std::printf("%s %zu %.1f %.1f %.1f\n", ops[op], n, best[0], best[1], best[2]);
            std::fflush(stdout);
        }
}
