// P6a (docs/design/bsplit.md section 6): the cost of expanding a factor set into an integer, against one product.
// The set: m distinct primes of 20..32 bits with exponent 1 (the bulk of a node's tracked primes; small primes with
// large exponents compress by squaring and cost less), b = n limbs in total. Expansion: a balanced product tree
// (words multiplied in by mul_1 up to a leaf of 16 limbs, then mul_by_rule pairs). Unit M(n) = one balanced product
// with an n-limb result (n/2 x n/2). One CPU; min over rounds.
// usage: p6expand N...
#include "core/word.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4;
using namespace sbn4::plan;
using limb = uint64_t;
static uint64_t seed = 0x1234567887654321ull;
static limb rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static std::vector<uint8_t> arena(size_t(3) << 30);
template <class F> static double best(F f, double min_ns = 2e7, int rounds = 5) {
    f();
    double t0 = now();
    f();
    const double one = std::max(now() - t0, 1.0);
    const int reps = std::max(1, int(min_ns / one));
    double b = 1e300;
    for (int r = 0; r < rounds; ++r) {
        t0 = now();
        for (int i = 0; i < reps; ++i) f();
        b = std::min(b, (now() - t0) / reps);
    }
    return b;
}
static const mul_rule rule{&default_tuning(), 1, false};
// r = prod of p[lo, hi) (r has room for the bits plus a limb); returns its limbs. Temporaries from e.stack.
static size_t tree(const exec &e, limb *r, const uint32_t *p, size_t lo, size_t hi) {
    if (hi - lo <= 32) {   // about 16 limbs of 32-bit primes: word products
        size_t n = 1;
        r[0] = p[lo];
        for (size_t i = lo + 1; i < hi; ++i) {
            unsigned __int128 c = 0;
            for (size_t k = 0; k < n; ++k) { c += (unsigned __int128)r[k] * p[i]; r[k] = limb(c); c >>= 64; }
            if (c) r[n++] = limb(c);
        }
        return n;
    }
    const size_t mid = (lo + hi) / 2;
    frame_scope s(e.stack);
    limb *x = e.stack.take<limb>((mid - lo) / 2 + 2), *y = e.stack.take<limb>((hi - mid) / 2 + 2);
    const size_t xn = tree(e, x, p, lo, mid), yn = tree(e, y, p, mid, hi);
    if (xn >= yn) mul_by_rule(e, r, x, xn, y, yn, false, rule);
    else mul_by_rule(e, r, y, yn, x, xn, false, rule);
    size_t n = xn + yn;
    while (n > 1 && !r[n - 1]) --n;
    return n;
}
int main(int argc, char **argv) {
    printf("%9s %9s %12s %12s %8s\n", "n", "primes", "M(n) ns", "expand ns", "E/M");
    for (int i = 1; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 0), m = 2 * n;   // 2 primes of ~32 bits per limb
        std::vector<uint32_t> p(m);
        for (auto &x : p) x = uint32_t(rnd() | 0x80000001u);   // odd 32-bit values stand in for primes (same sizes)
        std::vector<limb> u(n / 2), v(n - n / 2), r(n + 2), out(n + 8);
        for (auto *w : {&u, &v}) for (auto &x : *w) x = rnd();
        frame fr(arena.data(), arena.size());
        const exec e{fr};
        const double tm = best([&] { mul_by_rule(e, r.data(), u.data(), u.size(), v.data(), v.size(), false, rule); });
        const double te = best([&] { tree(e, out.data(), p.data(), 0, m); });
        printf("%9zu %9zu %12.0f %12.0f %8.2f\n", n, m, tm, te, te / tm);
        fflush(stdout);
    }
}
