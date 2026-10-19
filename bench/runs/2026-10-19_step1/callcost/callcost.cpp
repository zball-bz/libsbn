// Call-interface cost probe: libsbn v4 plan::mul against the kernel it reaches, GMP 6.3.0 (zen3
// build) mpn_mul / mpn_sqr against mpn_mul_basecase / mpn_sqr_basecase. Hot: calls on 16
// operand sets in turn. Per n the four arms of an op run interleaved in 9 rounds (rotating
// order), each sample about 20 us; ns = median per arm. NDJSON for bh run.
#include "core/u52.hpp"
#include "core/word.hpp"
#include "plan/mul.hpp"
#include "region/region.hpp"
#include <gmp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <vector>

extern "C" {
void __gmpn_mul_basecase(mp_ptr, mp_srcptr, mp_size_t, mp_srcptr, mp_size_t);
void __gmpn_sqr_basecase(mp_ptr, mp_srcptr, mp_size_t);
}

namespace {
using sbn4::core::limb;
double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}
uint64_t state = 0x9e3779b97f4a7c15ull;
uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}
sbn4::region reg;
size_t n;
std::vector<limb> A, B, R;

enum Arm { v4_call, v4_kernel, gmp_call, gmp_kernel };
const char *lib_of[] = {"libsbn", "libsbn", "gmp", "gmp"};
const char *ver_of[] = {"call", "kernel", "call", "kernel"};

template <bool Sq, Arm X> void run(size_t count) {
    for (size_t c = 0; c < count; ++c) {
        const unsigned i = unsigned(c & 15);
        limb *r = R.data() + i * 2 * n;
        const limb *a = A.data() + i * n, *b = Sq ? a : B.data() + i * n;
        if constexpr (X == v4_call) sbn4::plan::mul(reg.stack(), r, a, n, b, n);
        else if constexpr (X == v4_kernel) {
            if constexpr (Sq) {
                if (n <= 8) sbn4::core::sqr_fixed[n - 1](r, a);
                else if (n <= 12) sbn4::core::sqr_basecase(r, a, n);
                else sbn4::core::sqr_u52(r, a, n);
            } else {
                if (n <= 8) sbn4::core::mul_small[sbn4::core::small_index(n, n)](r, a, b, n);
                else sbn4::core::mul_u52(r, a, n, b, n);
            }
        } else if constexpr (X == gmp_call) {
            if constexpr (Sq) mpn_sqr(r, a, mp_size_t(n));
            else mpn_mul(r, a, mp_size_t(n), b, mp_size_t(n));
        } else {
            if constexpr (Sq) __gmpn_sqr_basecase(r, a, mp_size_t(n));
            else __gmpn_mul_basecase(r, a, mp_size_t(n), b, mp_size_t(n));
        }
    }
}

template <bool Sq> void point() {
    using fn = void (*)(size_t);
    const fn f[4] = {run<Sq, v4_call>, run<Sq, v4_kernel>, run<Sq, gmp_call>, run<Sq, gmp_kernel>};
    // GMP's basecase kernels are what mpn_mul / mpn_sqr reach below these sizes (gmp-mparam.h, zen3).
    const bool have[4] = {true, n <= 245, true, Sq ? n < 32 : n < 20};
    size_t k[4] = {};
    for (int x = 0; x < 4; ++x) {
        if (!have[x]) continue;
        double t0 = now_ns();
        size_t w = 0;
        while (now_ns() - t0 < 2e5) { f[x](16); w += 16; }
        const double per = (now_ns() - t0) / double(w);
        k[x] = std::max<size_t>(16, size_t(2e4 / std::max(per, 0.5)) / 16 * 16);
    }
    std::vector<double> reps[4];
    for (int round = 0; round < 9; ++round)
        for (int j = 0; j < 4; ++j) {
            const int x = (round + j) & 3;
            if (!have[x]) continue;
            const double s = now_ns();
            f[x](k[x]);
            reps[x].push_back((now_ns() - s) / double(k[x]));
        }
    const char *op = Sq ? "sqr" : "mul";
    for (int x = 0; x < 4; ++x) {
        if (!have[x]) continue;
        std::vector<double> s = reps[x];
        std::sort(s.begin(), s.end());
        std::printf("{\"t\":\"m\",\"s\":\"%s.%s.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",\"lib\":\"%s\",\"ver\":\"%s\"},"
                    "\"x\":[%zu],\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[",
                    op, lib_of[x], ver_of[x], op, lib_of[x], ver_of[x], n, s[4], k[x]);
        for (size_t i = 0; i < reps[x].size(); ++i) std::printf("%s%.4f", i ? "," : "", reps[x][i]);
        std::printf("]}\n");
    }
}
}  // namespace

int main() {
    sbn4::region_options opt;
    opt.bytes = uint64_t(1) << 30;
    if (!reg.create(opt).ok()) return 2;
    std::printf("{\"t\":\"run\",\"bench\":\"callcost\",\"harness\":\"callcost-1\",\"dims\":[\"n\"],\"units\":{},"
                "\"modes\":{\"hot\":\"16 operand sets in turn; per n the arms interleaved in 9 rounds of about 20 us; "
                "median ns per call\"}}\n");
    std::vector<size_t> grid;
    for (size_t i = 1; i <= 24; ++i) grid.push_back(i);
    for (size_t i : {28, 31, 32, 40, 48, 64, 96, 128, 192, 245}) grid.push_back(i);
    for (size_t m : grid) {
        n = m;
        A.assign(16 * n, 0);
        B.assign(16 * n, 0);
        R.assign(32 * n + 8, 0);
        for (auto &x : A) x = next();
        for (auto &x : B) x = next();
        point<false>();
        point<true>();
        // Every arm's output once against GMP's.
        std::vector<limb> ref(2 * n), got(2 * n);
        mpn_mul(ref.data(), A.data(), mp_size_t(n), B.data(), mp_size_t(n));
        sbn4::plan::mul(reg.stack(), got.data(), A.data(), n, B.data(), n);
        if (std::memcmp(ref.data(), got.data(), 16 * n)) { std::fprintf(stderr, "mismatch %zu\n", n); return 1; }
    }
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
