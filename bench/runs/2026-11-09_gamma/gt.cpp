// special::gamma_call against MPFR (mpfr_gamma, mpfr_lgamma, 1/mpfr_gamma at p + 128 bits): |z - f| < 2^leps with
// leps = floor(log2 |f|) - p, x = a + a p-bit random fraction (a in a list), with and without a context; timing of the call
// usage: gt [p ...]
#include <gmp.h>
#include <mpfr.h>
#include "special/gamma.hpp"
#include "region/region.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sbn4;
using namespace sbn4::special;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void to_mpfr(mpfr_t r, const fx &x) {
    const int64_t n = fp::len(x.ns);
    mpz_t z; mpz_init(z);
    mpz_import(z, size_t(n), -1, 8, 0, 0, x.d);
    mpfr_set_z(r, z, MPFR_RNDN);
    mpfr_mul_2si(r, r, 64 * (x.e - n), MPFR_RNDN);
    if (x.ns & fp::sign_bit) mpfr_neg(r, r, MPFR_RNDN);
    mpz_clear(z);
}
int main(int argc, char **argv) {
    std::vector<long> ps;
    for (int i = 1; i < argc; ++i) ps.push_back(atol(argv[i]));
    if (ps.empty()) ps = {64, 256, 1024, 4096};
    region reg; region_options o; o.bytes = uint64_t(16) << 30;
    if (!reg.create(o).ok()) return 5;
    const exec &e = reg.exec();
    const uint64_t as[] = {0, 1, 2, 3, 10, 100, 1000, 123456};
    const bool negs[] = {false, true};
    unsigned bad = 0, checked = 0;
    for (long p : ps) {
        gamma_ctx_plan cp;
        if (!gamma_ctx_query(p + 64, gamma_limits{}, cp).ok()) return 6;
        std::vector<uint64_t> cst(cp.storage_bytes / 8 + 1 + 64, 0xC0FFEEull);
        gamma_ctx ctx;
        double tc0 = now();
        {
            frame_scope sc(e.stack);
            if (!gamma_ctx_execute(cp, e, cst.data(), ctx).ok()) { std::printf("ctx execute failed\n"); return 7; }
        }
        const double tctx = now() - tc0;
        for (size_t i = cp.storage_bytes / 8 + 1; i < cst.size(); ++i) if (cst[i] != 0xC0FFEEull) { std::printf("p %ld: context storage overrun at +%zu\n", p, i - cp.storage_bytes / 8); break; }
        double tsum[3] = {0, 0, 0}; unsigned tn = 0;
        for (bool ng : negs) for (uint64_t a : as) {
            const size_t xl = size_t(p / 64) + 2;
            std::vector<uint64_t> xd(xl + 1);
            uint64_t s = 0x9E3779B97F4A7C15ull ^ (a * 1315423911ull) ^ uint64_t(p);
            for (size_t i = 0; i < xl; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; xd[i] = s; }
            xd[xl] = a;
            fx x{xd.data(), a ? 1 : 0, (a ? uint64_t(xl + 1) : uint64_t(xl)) | (ng ? fp::sign_bit : 0)};
            mpfr_t mx, mf, mz, md;
            mpfr_inits2(mpfr_prec_t(64 * (xl + 2)), mx, (mpfr_ptr)0);
            to_mpfr(mx, x);
            mpfr_inits2(mpfr_prec_t(p + 128), mf, mz, md, (mpfr_ptr)0);
            for (int fn = 0; fn < 3; ++fn) {
                int sg = 0;
                if (fn == 0) mpfr_gamma(mf, mx, MPFR_RNDN);
                else if (fn == 1) { mpfr_gamma(mf, mx, MPFR_RNDN); mpfr_ui_div(mf, 1, mf, MPFR_RNDN); }
                else mpfr_lgamma(mf, &sg, mx, MPFR_RNDN);
                const int64_t lf = mpfr_zero_p(mf) ? -100000 : int64_t(mpfr_get_exp(mf)) - 1;   // floor(log2 |f|)
                const int64_t leps = lf - p;
                for (int withctx = 0; withctx < 2; ++withctx) {
                    const size_t zn = size_t(gamma_need(x, leps, gamma_fn(fn)));
                    std::vector<uint64_t> z(zn + 64, 0xC0FFEEull);
                    fxr r{0, 0};
                    frame_scope sc(e.stack);
                    const double t0 = now();
                    int sgn = 0;
                    const status st = gamma_call(e, r, z.data(), x, leps, gamma_fn(fn), withctx ? &ctx : nullptr, &sgn);
                    const double dt = now() - t0;
                    if (withctx) tsum[fn] += dt;
                    for (size_t i = zn; i < z.size(); ++i) if (z[i] != 0xC0FFEEull) { std::printf("p %ld a %llu fn %d: z overrun (need %zu, written %zu)\n", p, (unsigned long long)a, fn, zn, size_t(fp::len(r.ns))); break; }
                    ++checked;
                    if (!st.ok()) { std::printf("p %ld a %s%llu fn %d ctx %d: status %d\n", p, ng ? "-" : "", (unsigned long long)a, fn, withctx, int(st.c)); ++bad; continue; }
                    if (fn == 2 && sgn != (sg < 0 ? -1 : 1)) { std::printf("p %ld a -%llu: sign %d, MPFR %d\n", p, (unsigned long long)a, sgn, sg); ++bad; }
                    to_mpfr(mz, fx{z.data(), r.e, r.ns});
                    mpfr_sub(md, mz, mf, MPFR_RNDN);
                    const double err = mpfr_zero_p(md) ? -1e9 : double(mpfr_get_exp(md) - 1) - double(leps);   // log2 |d| / 2^leps
                    if (err >= 0) { std::printf("p %ld a %s%llu fn %d ctx %d: error 2^%.0f units over\n", p, ng ? "-" : "", (unsigned long long)a, fn, withctx, err); ++bad; }
                }
            }
            ++tn;
            mpfr_clears(mx, mf, mz, md, (mpfr_ptr)0);
        }
        std::printf("p %ld: ctx %.3f ms (N %llu, K0 %llu, zmin %llu); calls with ctx: gamma %.3f rgamma %.3f lgamma %.3f ms\n", p, tctx * 1e3,
                    (unsigned long long)cp.n, (unsigned long long)cp.k0, (unsigned long long)cp.zmin, tsum[0] / tn * 1e3, tsum[1] / tn * 1e3, tsum[2] / tn * 1e3);
    }
    std::printf("%u checks, %u bad\n", checked, bad);
    return bad != 0;
}
