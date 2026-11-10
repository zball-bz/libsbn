// zeta(s) for real s > 1 without Bernoulli numbers (bench/runs/2026-11-09_lowmem): Borwein's algorithm 2 (P. Borwein,
// An efficient algorithm for the Riemann zeta function, 2000), zeta(s) = eta(s) / (1 - 2^(1-s)), eta(s) ~ sum_{k<n}
// (-1)^k e_k (k + 1)^-s with e_k = (d_n - d_k) / d_n (d_k exact integers, generated twice in O(p) memory: d_n first),
// the error below 2 / ((3 + sqrt 8)^n Gamma(s) (1 - 2^(1-s))); every term (k + 1)^-s = exp(-s log(k + 1)) on the
// absolute grid 2^-(p + g) (the library's fp log and exp), (d_n - d_k) W_k accumulated exactly (GMP). Checked against
// MPFR's mpfr_zeta.
//
// usage: lz MODE p
//   MODE bw    this method: O(p) memory (a log and an exp per term)
//   MODE bws   the same with the primes' logs kept (log m from m's factorization: an exp per term, pi(n) logs; memory
//              pi(n) p bits)
//   MODE bwp   the primes' powers q^-s kept (pi(n) logs and exps), m^-s the product of its primes' powers (about
//              Omega(m) - 1 products per term; memory pi(n) p bits)
//   MODE arb   arb_zeta (Euler-Maclaurin over its Bernoulli cache): the first call in this process and the second, the
//              resident set's growth over the first
//   MODE mpfr  mpfr_zeta the same way
// s = a + a p-bit random fraction, a in {1, 3, 10} (p >= 65536: a = 3 alone); the median, each the best of 3 runs
#include <gmp.h>
#include <mpfr.h>
#include <flint/flint.h>
#include <flint/arb.h>
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/resource.h>
#include <vector>
using namespace sbn4;
using limb = uint64_t;
using fp::fx;
using fp::fxr;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static long rss_kb() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_maxrss;
}
static void to_mpfr(mpfr_t r, const fx &x) {
    const int64_t n = fp::len(x.ns);
    if (!n) { mpfr_set_zero(r, 1); return; }
    mpz_t z;
    mpz_init(z);
    mpz_import(z, size_t(n), -1, 8, 0, 0, x.d);
    mpfr_set_z(r, z, MPFR_RNDN);
    mpfr_mul_2si(r, r, 64 * (x.e - n), MPFR_RNDN);
    if (x.ns & fp::sign_bit) mpfr_neg(r, r, MPFR_RNDN);
    mpz_clear(z);
}
struct Arg {
    std::vector<limb> d;
    fx s;
    double sd;
};
static Arg make_arg(long p, uint64_t a) {
    Arg g;
    const size_t xl = size_t(p / 64) + 1;
    g.d.assign(xl + 1, 0);
    uint64_t r = 0x2545F4914F6CDD1Dull ^ a ^ uint64_t(p);
    for (size_t i = 0; i < xl; ++i) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; g.d[i] = r; }
    g.d[xl] = a;
    g.s = fx{g.d.data(), 1, uint64_t(xl + 1)};
    g.sd = double(a) + double(g.d[xl - 1]) / 18446744073709551616.0;
    return g;
}
// v (an fx, |v| < 2^63) times 2^F as an mpz (truncated)
static void fx_to_fixed(mpz_t r, const fx &v, int64_t F) {
    const int64_t n = fp::len(v.ns);
    mpz_import(r, size_t(n), -1, 8, 0, 0, v.d);
    const int64_t sh = F + 64 * (v.e - n);
    if (sh >= 0) mpz_mul_2exp(r, r, uint64_t(sh));
    else mpz_tdiv_q_2exp(r, r, uint64_t(-sh));
    if (v.ns & fp::sign_bit) mpz_neg(r, r);
}

// zeta(s) into zf (relative p + 16 bits); *bytes: the values' bytes
static void zeta_bw(const exec &e, const Arg &g, long p, int variant, std::vector<limb> &zb, fx &zf, uint64_t *bytes, long *nout) {
    const bool sieved = variant >= 1, powers = variant == 2;
    const double sd = g.sd;
    const int64_t bits = p + 16 + 24 + int64_t(std::log2(sd + 2));   // eta's absolute bits (eta in [1/2, 1))
    // n: 2 / ((3 + sqrt 8)^n Gamma(s) (1 - 2^(1-s))) < 2^-(bits + 2)
    const double lb = 1 - std::lgamma(sd) / 0.6931471805599453 - std::log2(1 - std::exp2(1 - sd));
    const long n = long(std::ceil((double(bits) + 2 + lb) / 2.5431066)) + 1;
    *nout = n;
    const int64_t F = 64 * ((bits + 63) / 64 + 1);
    const size_t L = size_t(F / 64) * 2 + 16;
    std::vector<limb> lgb(L), yb(L), wb(L), sb(L);
    uint64_t by = 4 * L * 8;
    // s on the working grid
    const int64_t ns = fp::len(g.s.ns), keep = (bits + 128) / 64 + 2;
    const fx s = ns > keep ? fx{g.s.d + (ns - keep), g.s.e, uint64_t(keep)} : g.s;
    const int64_t ls = int64_t(std::ceil(std::log2(sd))) + 1;
    // the primes' logs (sieved)
    std::vector<std::vector<limb>> plog;
    std::vector<fx> plv;
    std::vector<int> spf;
    if (sieved) {
        spf.assign(size_t(n + 2), 0);
        for (long i = 2; i <= n; ++i)
            if (!spf[size_t(i)])
                for (long j = i; j <= n; j += i)
                    if (!spf[size_t(j)]) spf[size_t(j)] = int(i);
        plog.resize(size_t(n + 1)), plv.resize(size_t(n + 1));
        for (long q = 2; q <= n; ++q)
            if (spf[size_t(q)] == q) {
                plog[size_t(q)].assign(L, 0);
                limb ql = limb(q);
                fxr r{0, 0};
                if (!fp::log(e, r, plog[size_t(q)].data(), fx{&ql, 1, 1}, -bits - ls - 24).ok()) std::abort();
                plv[size_t(q)] = fx{plog[size_t(q)].data(), r.e, r.ns};
                if (powers) {   // q^-s = exp(-s log q), kept instead of the log
                    fxr ry{0, 0}, rw{0, 0};
                    if (!fp::mul(e, ry, yb.data(), s, plv[size_t(q)], -bits - 24).ok()) std::abort();
                    const fx y{yb.data(), ry.e, ry.ns ^ fp::sign_bit};
                    if (!fp::exp(e, rw, wb.data(), y, -bits - 24 - 8).ok()) std::abort();
                    std::memcpy(plog[size_t(q)].data(), wb.data(), size_t(fp::len(rw.ns)) * 8);
                    plv[size_t(q)] = fx{plog[size_t(q)].data(), rw.e, rw.ns};
                }
                by += L * 8;
            }
    }
    mpz_t t, dn, dk, acc, W, tmp;
    mpz_inits(t, dn, dk, acc, W, tmp, (mpz_ptr)0);
    // d_n
    mpz_set_ui(t, 1), mpz_set_ui(dn, 1);
    for (long i = 1; i <= n; ++i) {
        mpz_mul_ui(t, t, uint64_t(n + i - 1)), mpz_mul_ui(t, t, uint64_t(n - i + 1)), mpz_mul_ui(t, t, 4);
        mpz_divexact_ui(t, t, uint64_t(2 * i)), mpz_divexact_ui(t, t, uint64_t(2 * i - 1));
        mpz_add(dn, dn, t);
    }
    // the sum of (-1)^k (d_n - d_k) W_k, W_k = floor((k + 1)^-s 2^F)
    mpz_set_ui(t, 1), mpz_set_ui(dk, 1), mpz_set_ui(acc, 0);
    for (long k = 0; k < n; ++k) {
        if (k) {
            mpz_mul_ui(t, t, uint64_t(n + k - 1)), mpz_mul_ui(t, t, uint64_t(n - k + 1)), mpz_mul_ui(t, t, 4);
            mpz_divexact_ui(t, t, uint64_t(2 * k)), mpz_divexact_ui(t, t, uint64_t(2 * k - 1));
            mpz_add(dk, dk, t);
        }
        const long m = k + 1;
        if (m == 1) {
            mpz_set_ui(W, 1), mpz_mul_2exp(W, W, uint64_t(F));
        } else if (powers) {   // m^-s = prod of its primes' powers (each product on the absolute grid)
            long mm = m;
            fx v{nullptr, 0, 0};
            bool first = true;
            while (mm > 1) {
                const long q = spf[size_t(mm)];
                mm /= q;
                if (first) { v = plv[size_t(q)]; first = false; continue; }
                fxr r{0, 0};
                if (!fp::mul(e, r, sb.data(), v, plv[size_t(q)], -bits - 28).ok()) std::abort();
                std::memcpy(lgb.data(), sb.data(), size_t(fp::len(r.ns)) * 8);
                v = fx{lgb.data(), r.e, r.ns};
            }
            fx_to_fixed(W, v, F);
        } else {
            fx lg;
            if (!sieved) {
                limb ml = limb(m);
                fxr r{0, 0};
                if (!fp::log(e, r, lgb.data(), fx{&ml, 1, 1}, -bits - ls - 24).ok()) std::abort();
                lg = fx{lgb.data(), r.e, r.ns};
            } else {   // log m = sum of its primes' logs
                long mm = m;
                bool first = true;
                while (mm > 1) {
                    const long q = spf[size_t(mm)];
                    mm /= q;
                    if (first) { lg = plv[size_t(q)]; first = false; continue; }
                    const fxr r = core::fp::add(sb.data(), lg, plv[size_t(q)], -bits - ls - 24);
                    std::memcpy(lgb.data(), sb.data(), size_t(fp::len(r.ns)) * 8);
                    lg = fx{lgb.data(), r.e, r.ns};
                }
            }
            fxr ry{0, 0}, rw{0, 0};
            if (!fp::mul(e, ry, yb.data(), s, lg, -bits - 24).ok()) std::abort();
            const fx y{yb.data(), ry.e, ry.ns ^ fp::sign_bit};   // -s log m
            if (!fp::exp(e, rw, wb.data(), y, -bits - 20).ok()) std::abort();
            fx_to_fixed(W, fx{wb.data(), rw.e, rw.ns}, F);
        }
        mpz_sub(tmp, dn, dk);
        if (k & 1) mpz_submul(acc, tmp, W);
        else mpz_addmul(acc, tmp, W);
    }
    by += 8 * (mpz_size(dn) * 3 + mpz_size(acc) + mpz_size(W) * 2);
    // eta = acc / (d_n 2^F); zeta = eta / (1 - 2^(1-s)), 2^(1-s) = exp((1 - s) log 2)
    mpz_tdiv_q(acc, acc, dn);   // acc ~ d_n eta 2^F: the quotient ~ eta 2^F
    std::vector<limb> etab(L), l2b(L), ab(L), pb(L), qb(L);
    size_t ne = 0;
    mpz_export(etab.data(), &ne, -1, 8, 0, 0, acc);
    const fx eta{etab.data(), int64_t(ne) - F / 64, uint64_t(ne)};
    limb two = 2;
    fxr r{0, 0};
    if (!fp::log(e, r, l2b.data(), fx{&two, 1, 1}, -bits - ls - 8).ok()) std::abort();
    const fx l2{l2b.data(), r.e, r.ns};
    limb onel = 1;
    const fx one{&onel, 1, 1};
    const fxr r1 = core::fp::sub(ab.data(), one, s, 64 * (s.e - int64_t(fp::len(s.ns))) - 64);   // 1 - s exact
    const fx oms{ab.data(), r1.e, r1.ns};
    if (!fp::mul(e, r, pb.data(), oms, l2, -bits - 8).ok()) std::abort();
    const fx a2{pb.data(), r.e, r.ns};
    if (!fp::exp(e, r, qb.data(), a2, -bits - 8).ok()) std::abort();   // 2^(1-s) < 1
    const fx p2{qb.data(), r.e, r.ns};
    const fxr r2 = core::fp::sub(pb.data(), one, p2, -bits - 8);
    const fx den{pb.data(), r2.e, r2.ns};
    zb.assign(L, 0);
    if (!fp::div(e, r, zb.data(), eta, den, -p - 40 + int64_t(std::floor(std::log2(1 / (1 - std::exp2(1 - sd)))))).ok()) std::abort();
    zf = fx{zb.data(), r.e, r.ns};
    *bytes = by + 6 * L * 8;
    mpz_clears(t, dn, dk, acc, W, tmp, (mpz_ptr)0);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const std::string mode = argv[1];
    const long p = atol(argv[2]);
    region reg;
    region_options ro;
    ro.bytes = uint64_t(16) << 30;
    if (!reg.create(ro).ok()) return 5;
    const exec &e = reg.exec();
    std::vector<uint64_t> as = {1, 3, 10};
    if (p >= 65536) as = {3};
    if (mode == "bw" || mode == "bws" || mode == "bwp") {
        std::vector<double> tv;
        uint64_t bytes = 0;
        long n = 0;
        double worst = -1e9;
        for (uint64_t a : as) {
            const Arg g = make_arg(p, a);
            std::vector<limb> zb;
            fx zf{nullptr, 0, 0};
            double best = 1e30;
            for (int r = 0; r < (p >= 16384 ? 1 : 3); ++r) {
                frame_scope sc(e.stack);
                const double t0 = now();
                zeta_bw(e, g, p, mode == "bw" ? 0 : mode == "bws" ? 1 : 2, zb, zf, &bytes, &n);
                best = std::min(best, now() - t0);
            }
            tv.push_back(best);
            mpfr_t ms, mf, mz;
            mpfr_inits2(mpfr_prec_t(64 * (p / 64 + 3)), ms, (mpfr_ptr)0);
            mpfr_inits2(mpfr_prec_t(p + 64), mf, mz, (mpfr_ptr)0);
            to_mpfr(ms, g.s);
            if (p < 65536) mpfr_zeta(mf, ms, MPFR_RNDN);
            else {   // arb from 65536 bits (MPFR's first calls are minutes there)
                arb_t ax, ay;
                arb_init(ax), arb_init(ay);
                arf_set_mpfr(arb_midref(ax), ms);
                arb_zeta(ay, ax, p + 64);
                arf_get_mpfr(mf, arb_midref(ay), MPFR_RNDN);
                arb_clear(ax), arb_clear(ay);
            }
            to_mpfr(mz, zf);
            if (getenv("LZ_DEBUG")) mpfr_printf("z = %.40Re\nf = %.40Re (len %lld)\n", mz, mf, (long long)fp::len(zf.ns));
            mpfr_sub(mz, mz, mf, MPFR_RNDN);
            mpfr_div(mz, mz, mf, MPFR_RNDN);
            worst = std::max(worst, mpfr_zero_p(mz) ? -1e9 : double(mpfr_get_exp(mz)));
            mpfr_clears(ms, mf, mz, (mpfr_ptr)0);
        }
        std::sort(tv.begin(), tv.end());
        std::printf("%s p %6ld n %7ld: %10.3f ms  values %.3g B  rel err 2^%.0f (need < 2^-%ld)\n", mode.c_str(), p, n,
                    tv[tv.size() / 2] * 1e3, double(bytes), worst, p);
        return 0;
    }
    if (mode == "arb" || mode == "mpfr") {
        const Arg g = make_arg(p, 3);
        mpfr_t ms, my;
        mpfr_init2(ms, mpfr_prec_t(64 * (p / 64 + 3)));
        mpfr_init2(my, mpfr_prec_t(p));
        to_mpfr(ms, g.s);
        arb_t ax, ay;
        arb_init(ax), arb_init(ay);
        arf_set_mpfr(arb_midref(ax), ms);
        const long r0 = rss_kb();
        double t0 = now();
        if (mode == "arb") arb_zeta(ay, ax, p);
        else mpfr_zeta(my, ms, MPFR_RNDN);
        const double first = now() - t0;
        const long r1 = rss_kb();
        double second = 1e30;
        for (int r = 0; r < (p >= 65536 ? 1 : 3); ++r) {
            t0 = now();
            if (mode == "arb") arb_zeta(ay, ax, p);
            else mpfr_zeta(my, ms, MPFR_RNDN);
            second = std::min(second, now() - t0);
        }
        std::printf("%s p %6ld: first call %10.3f ms, second %10.3f ms, resident growth %.3g B\n", mode.c_str(), p, first * 1e3,
                    second * 1e3, double(r1 - r0) * 1024);
        return 0;
    }
    return 3;
}
