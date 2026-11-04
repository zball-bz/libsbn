// scratch: factors_prod's build vs its final product
#include "core/fp/exp.cpp"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <algorithm>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
template <class F> static double best(F &&f) {
    f(); double one = now(); f(); one = now() - one;
    const long n = std::max(1L, long(2e-3 / std::max(one, 1e-9))); double b = 1e30;
    for (int r = 0; r < 7; ++r) { const double a = now(); for (long i = 0; i < n; ++i) f(); b = std::min(b, (now() - a) / double(n)); }
    return b * 1e9;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t nx() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static long steps, limbops; static int64_t gL;
static void build(limb *ws, int64_t W, int i0, int R, const uint64_t *used, int extra, bool count) {
    const int64_t cap = 64 * (W + 2), mcap = W + 12;
    limb *buf[2] = {ws, ws + mcap}; int cur = 0; limb *m = buf[0]; int64_t mlen = 1, Bm = 0; m[0] = 1;
    auto apply = [&](int i) {
        limb *t = buf[cur ^ 1]; const int64_t q = i >> 6; const unsigned b = unsigned(i & 63);
        for (int64_t k = 0; k < q; ++k) t[k] = 0;
        int64_t tl;
        if (b) { t[q] = m[0] << b; for (int64_t k = 1; k < mlen; ++k) t[q + k] = (m[k] << b) | (m[k - 1] >> (64 - b)); t[q + mlen] = m[mlen - 1] >> (64 - b); tl = q + mlen + 1; }
        else { std::memcpy(t + q, m, size_t(mlen) * 8); tl = q + mlen; }
        limb c = core::add_n(t, t, m, size_t(mlen));
        if (c && tl > mlen) c = core::add_1(t + mlen, size_t(tl - mlen), c);
        if (c) t[tl++] = c;
        while (tl > 1 && t[tl - 1] == 0) --tl;
        Bm += i; int64_t d = (Bm - cap) >> 6; if (d > 0) { t += d; tl -= d; Bm -= 64 * d; }
        if (count) ++steps, limbops += mlen;
        m = t; mlen = tl; cur ^= 1; };
    for (int i = i0; i <= R; ++i) if (used[(i - 1) >> 6] >> ((i - 1) & 63) & 1) apply(i);
    for (int e = 0; e < extra; ++e) apply(R);
    gL = (Bm + 2 + 63) / 64;
}
int main(int argc, char **argv) {
    for (int ci = 1; ci < argc; ++ci) {
        const int64_t W = atol(argv[ci]);
        const frac_params pr = params.p[W];
        std::vector<limb> t(W + 8), u(W + 8), y(W + 8), q(W + 8), pw(size_t(prod_ws(W)) + 64), Q(W + 8), r(2 * W + 16);
        for (int64_t i = 0; i < W; ++i) t[i] = nx();
        t[W - 1] = nx() % 0xb17217f7d1cf79abull;
        const bool tang = W <= tab::tang_limbs; const int i0 = tang ? 16 : 1;
        std::memcpy(u.data(), t.data(), size_t(W) * 8); if (tang) u[W - 1] &= (limb(1) << 48) - 1;
        uint64_t used[USED_WORDS] = {}; const int extra = reduce_greedy(u.data(), W, i0, pr.R, used);
        steps = limbops = 0; build(pw.data(), W, i0, pr.R, used, extra, true);
        const double mh = best([&] { asm volatile("" ::: "memory"); core::mulhigh(q.data(), t.data(), t.data(), size_t(W + 1)); });
        const double tb = best([&] { asm volatile("" ::: "memory"); build(pw.data(), W, i0, pr.R, used, extra, false); });
        for (int64_t i = 0; i <= W; ++i) y[i] = nx(), Q[i] = nx();
        const int64_t n = W + 1, L = gL;
        double tp;
        if (L <= n / 2) tp = best([&] { asm volatile("" ::: "memory"); if (L <= 8) core::mul_basecase(r.data(), y.data(), size_t(n), Q.data(), size_t(L)); else core::mul_u52(r.data(), y.data(), size_t(n), Q.data(), size_t(L)); });
        else tp = best([&] { asm volatile("" ::: "memory"); core::mulhigh(r.data(), y.data(), Q.data(), size_t(n)); });
        std::printf("W %4ld R %3d: %3ld steps, %6ld limb-ops (%.1f per step), L %3ld | build %7.0f ns = %5.2f c/limb-op (%5.1f mh), final product %6.0f ns (%4.1f mh)\n",
                    W, pr.R, steps, limbops, double(limbops) / double(steps), L, tb, tb * 4.55 / double(limbops), tb / mh, tp, tp / mh);
    }
}
