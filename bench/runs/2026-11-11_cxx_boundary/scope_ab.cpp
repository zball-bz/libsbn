// R3 A timer (README.md here): every sbn4::Integer operation that can need a frame, without a scope (heap scratch) and in
// a scope (a 4 GiB region's value stack, no team), n = 16 .. 10^6 limbs: mul n x n, sqr n, divrem / div / rem (2n - 1)
// by n, sqrt of 2n limbs, gcd n and n, to_string of n limbs (base 10), from_string of 19 n decimal digits. The procedural
// forms into targets that already hold the result (no block taken: the call's scratch and plan alone). Per case:
// iterations for about 1 ms (at least one), then REPS measurements, the cases round-robin and each one's two arms back to
// back (alternating which goes first); the median ns. Output: "op n arm<TAB>ns" (arm: free = no scope, scope).
// Usage: scope_ab REPS [MAXN [ARMS]] (MAXN: the largest n, default 10^6; ARMS: both (default), free or scope: the one arm
// alone, no call of the other between its measurements).
#include "cxx/integer.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using sbn4::Integer;
using sbn4::cxx::limb;
namespace cx = sbn4::cxx;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
volatile uint64_t sink;
uint64_t S = 0x9e3779b97f4a7c15ull;
uint64_t rnd() { S ^= S << 13, S ^= S >> 7, S ^= S << 17; return S; }
Integer rand_int(size_t n) {
    std::vector<limb> d(n);
    for (auto &w : d) w = rnd();
    d[n - 1] |= limb(1) << 63;
    return Integer::from_limbs(d.data(), n, false);
}
sbn4::region *REG;
struct tcase {
    std::string id;
    std::function<uint64_t()> f;
    int64_t iters = 1;
    std::vector<double> ns[2];   // free, scope
};
double time_it(tcase &c, bool scoped) {
    uint64_t s = 0;
    double t0 = 0, t = 0;
    if (scoped) {
        cx::scope sc(*REG);
        t0 = now();
        for (int64_t i = 0; i < c.iters; ++i) s += c.f();
        t = now() - t0;
    } else {
        t0 = now();
        for (int64_t i = 0; i < c.iters; ++i) s += c.f();
        t = now() - t0;
    }
    sink = s;
    return t;
}
}  // namespace

int main(int argc, char **argv) {
    const int REPS = argc > 1 ? std::atoi(argv[1]) : 7;
    const size_t MAXN = argc > 2 ? size_t(std::atoll(argv[2])) : 1000000;
    const std::string ARMS = argc > 3 ? argv[3] : "both";
    const bool arm_on[2] = {ARMS != "scope", ARMS != "free"};
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(4) << 30;
    if (!reg.create(o).ok()) return 2;
    REG = &reg;
    std::vector<tcase> cs;
    for (size_t n : {16, 64, 256, 1024, 4096, 16384, 65536, 140000, 262144, 400000, 1000000}) {
        if (n > MAXN) continue;
        const std::string ns = " " + std::to_string(n);
        auto a = std::make_shared<Integer>(rand_int(n)), b = std::make_shared<Integer>(rand_int(n));
        auto a2 = std::make_shared<Integer>(rand_int(2 * n - 1)), a3 = std::make_shared<Integer>(rand_int(2 * n));
        auto c = std::make_shared<Integer>(rand_int(2 * n + 8)), d = std::make_shared<Integer>(rand_int(2 * n + 8));
        auto text = std::make_shared<std::string>(19 * n, '7');
        for (size_t i = 0; i < text->size(); i += 7) (*text)[i] = char('0' + rnd() % 10);
        (*text)[0] = '9';
        cs.push_back({"mul" + ns, [a, b, c] { cx::mul(*c, *a, *b); return uint64_t(c->limbs()[3]); }, 1, {}});
        cs.push_back({"sqr" + ns, [a, c] { cx::sqr(*c, *a); return uint64_t(c->limbs()[3]); }, 1, {}});
        cs.push_back({"divrem" + ns, [a2, b, c, d] { (void)cx::divrem(*c, *d, *a2, *b); return uint64_t(c->limbs()[0] + d->limbs()[0]); }, 1, {}});
        cs.push_back({"div" + ns, [a2, b, c] { (void)cx::div(*c, *a2, *b); return uint64_t(c->limbs()[0]); }, 1, {}});
        cs.push_back({"rem" + ns, [a2, b, d] { (void)cx::rem(*d, *a2, *b); return uint64_t(d->limbs()[0]); }, 1, {}});
        cs.push_back({"sqrt" + ns, [a3, c] { (void)cx::sqrt(*c, *a3); return uint64_t(c->limbs()[0]); }, 1, {}});
        cs.push_back({"gcd" + ns, [a, b, c] { cx::gcd(*c, *a, *b); return uint64_t(c->size()); }, 1, {}});
        cs.push_back({"to_string" + ns, [a] { const std::string s = cx::to_string(*a); return uint64_t(s.size() + s[s.size() / 2]); }, 1, {}});
        cs.push_back({"from_string" + ns, [text, c] { (void)cx::from_string(*c, *text); return uint64_t(c->limbs()[1]); }, 1, {}});
    }
    const bool cal = !arm_on[0];   // (the arm the iterations are calibrated on)
    for (tcase &c : cs) {   // warm the arms (the region's pages, the heap), then the iterations for about 1 ms
        for (int k = 0; k < 2; ++k)
            if (arm_on[k]) (void)time_it(c, k);
        int64_t n = 1;
        double t = time_it(c, cal);
        while (t < 2e-4) n *= 2, c.iters = n, t = time_it(c, cal);
        c.iters = std::max<int64_t>(1, int64_t(double(c.iters) * 1e-3 / t));
    }
    for (int r = 0; r < REPS; ++r)
        for (tcase &c : cs)
            for (int k = 0; k < 2; ++k) {
                const bool scoped = (k + r) % 2;
                if (arm_on[scoped]) c.ns[scoped].push_back(1e9 * time_it(c, scoped) / double(c.iters));
            }
    for (tcase &c : cs)
        for (int k = 0; k < 2; ++k) {
            if (!arm_on[k]) continue;
            std::sort(c.ns[k].begin(), c.ns[k].end());
            std::printf("%s %s\t%.3f\n", c.id.c_str(), k ? "scope" : "free", c.ns[k][c.ns[k].size() / 2]);
        }
}
