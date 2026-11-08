// Pilot probe (roadmap phase 1 item 2; contract 04 待定 1's measurement): the radius's share of a small ball operation.
// Per op (add, mul, div, sqrt) and k = 1 .. 8 limbs (p = 64 k - 16 bits), ns per call over 64 rotating inputs:
//   fp     the fp operation alone at the leps the ball plan picks (api/fp.hpp, inline S kernels)
//   ball0  ball/ball.hpp with exact inputs (radius 0: no radius arithmetic but the plan and the rounding term)
//   ball   ball/ball.hpp with radii ~2^(top - p + 8) (the propagation in mag, 30-bit mantissa)
//   ballD  the same plan with the radius as a double mantissa in [1, 2) and an int64 exponent (rounded to nearest, one
//          factor 1 + 2^-50 at the end): the alternative ball-radius.md section 2 names
//   rad    the plan alone (the radius and leps, no fp operation: ball/ball.hpp's detail plan)
//   arb0, arb  (built with WITH_ARB: FLINT 3.7-dev's arb_add / arb_mul / arb_div / arb_sqrt at prec p on the same
//          midpoints, exact and with the same radii)
// Minimum over 9 rounds of the variants interleaved. Scratch-built, never kept (bench/runs/2026-11-06_ball/README.md).
#include "ball/ball.hpp"
#include "region/region.hpp"
#ifdef WITH_ARB
#include <flint/arb.h>
#endif
#include <bit>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

namespace {
using namespace sbn4::ball;
uint64_t rs = 0x9e3779b97f4a7c15ull;
uint64_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return rs;
}
sbn4::region reg;
volatile uint64_t sink = 0;

double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) * 1e9 + double(t.tv_nsec);
}

// ---- the double-mantissa radius (value d 2^e, d in [1, 2); d = 0 zero) ----
struct dmag {
    double d;
    int64_t e;
};
inline dmag dnorm(double d, int64_t e) {
    if (d == 0) return {0, 0};
    uint64_t b = std::bit_cast<uint64_t>(d);
    const int64_t x = int64_t((b >> 52) & 0x7ff) - 1023;
    b = (b & ~(uint64_t(0x7ff) << 52)) | (uint64_t(1023) << 52);
    return {std::bit_cast<double>(b), e + x};
}
inline double p2(int64_t k) { return k < -1000 ? 0.0 : std::bit_cast<double>(uint64_t(1023 + k) << 52); }
inline dmag dmul(dmag a, dmag b) { return a.d == 0 || b.d == 0 ? dmag{0, 0} : dnorm(a.d * b.d, a.e + b.e); }
inline dmag dadd(dmag a, dmag b) {
    if (a.d == 0) return b;
    if (b.d == 0) return a;
    if (a.e < b.e) std::swap(a, b);
    return dnorm(a.d + b.d * p2(b.e - a.e), a.e);
}
inline dmag dup(dmag a) { return dnorm(a.d * (1 + 0x1p-50), a.e); }
inline dmag dof(const fx &x) {
    const int64_t n = sbn4::fp::len(x.ns);
    return n ? dnorm(double(x.d[n - 1]) * (1 + 0x1p-52), 64 * (x.e - 1)) : dmag{0, 0};
}
inline dmag dlow(const fx &x) {
    const int64_t n = sbn4::fp::len(x.ns);
    return n ? dnorm(double(x.d[n - 1]) * (1 - 0x1p-52), 64 * (x.e - 1)) : dmag{0, 0};
}
struct dbx {
    fx m;
    dmag r;
};
struct dbxr {
    sbn4::fp::fxr m;
    dmag r;
};
inline int64_t dpick(int64_t tb, int64_t p, dmag R, int c) {
    int64_t l = tb - p - guard_bits;
    if (R.d != 0 && R.e + 1 - trim_bits > l) l = R.e + 1 - trim_bits;
    if (l > tb) l = tb;
    return ((l - c) >> 6) * 64 + c;
}
inline dbxr dadd_op(limb *z, const dbx &a, const dbx &b, int64_t p) {
    const dmag R = dadd(a.r, b.r);
    const int64_t ta = detail::top_bits(a.m), tb = detail::top_bits(b.m);
    const int64_t leps = dpick((ta > tb ? ta : tb) + 1, p, R, 1);
    const sbn4::fp::fxr m = sbn4::core::fp::add(z, a.m, b.m, leps);
    return dbxr{m, sbn4::fp::addsub_exact(a.m, b.m, leps) ? dup(R) : dup(dadd(R, dmag{1, leps}))};
}
inline dbxr dmul_op(const sbn4::exec &e, limb *z, const dbx &a, const dbx &b, int64_t p) {
    const dmag A = dof(a.m), B = dof(b.m);
    const dmag R = dadd(dadd(dmul(A, b.r), dmul(B, a.r)), dmul(a.r, b.r));
    const int64_t leps = dpick(detail::top_bits(a.m) + detail::top_bits(b.m), p, R, 2);
    sbn4::fp::fxr m{};
    (void)sbn4::fp::mul(e, m, z, a.m, b.m, leps);
    return dbxr{m, sbn4::fp::mul_exact(a.m, b.m, leps) ? dup(R) : dup(dadd(R, dmag{1, leps}))};
}
inline dbxr ddiv_op(const sbn4::exec &e, limb *z, const dbx &a, const dbx &b, int64_t p) {
    const dmag Bl = dlow(b.m);
    dmag D = Bl;   // |mb| - rb (the probe's inputs keep it positive)
    {
        dmag t = b.r;
        D = dnorm(Bl.d - t.d * p2(t.e - Bl.e), Bl.e);
        D = dnorm(D.d * (1 - 0x1p-50), D.e);
    }
    const dmag q = dnorm(dof(a.m).d / Bl.d, dof(a.m).e - Bl.e);
    dmag R = dadd(a.r, dmul(q, b.r));
    R = dnorm(R.d / D.d, R.e - D.e);
    const int64_t leps = dpick(detail::top_bits(a.m) - detail::top_bits(b.m) + 1, p, R, 2);
    sbn4::fp::fxr m{};
    (void)sbn4::fp::div(e, m, z, a.m, b.m, leps);
    return dbxr{m, dup(dadd(R, dmag{1, leps}))};
}

struct inputs {
    std::vector<limb> d;   // 2 * 64 operands of k limbs
    std::vector<bx> a, b, a0, b0;
    std::vector<dbx> da, db;
    std::vector<int64_t> leps;
};
inputs make(int op, int64_t k, int64_t p) {
    inputs in;
    in.d.resize(size_t(128 * k));
    for (auto &w : in.d) w = rnd();
    for (int i = 0; i < 64; ++i) {
        limb *x = in.d.data() + 2 * i * k, *y = x + k;
        x[k - 1] |= limb(1) << 62;
        y[k - 1] |= limb(1) << 63;
        const fx X{x, int64_t(rnd() % 3), uint64_t(k) | (op == 3 ? 0 : (rnd() & sbn4::fp::sign_bit))};
        const fx Y{y, int64_t(rnd() % 3), uint64_t(k) | (op == 3 ? 0 : (rnd() & sbn4::fp::sign_bit))};
        const mag rx = mag_pow2(detail::top_bits(X) - p + 8), ry = mag_pow2(detail::top_bits(Y) - p + 8);
        in.a.push_back(bx{X, rx});
        in.b.push_back(bx{Y, ry});
        in.a0.push_back(bx{X, mag_zero()});
        in.b0.push_back(bx{Y, mag_zero()});
        in.da.push_back(dbx{X, dmag{1, rx.e - 1}});
        in.db.push_back(dbx{Y, dmag{1, ry.e - 1}});
        detail::plan q{};
        if (op == 0) q = detail::add_plan(in.a[size_t(i)], Y, ry, p);
        else if (op == 1) q = detail::mul_plan(in.a[size_t(i)], in.b[size_t(i)], p);
        else if (op == 2) q = detail::div_plan(in.a[size_t(i)], in.b[size_t(i)], p);
        else q = detail::sqrt_plan(in.a[size_t(i)], p);
        in.leps.push_back(q.leps);
    }
    return in;
}

const char *names[] = {"add", "mul", "div", "sqrt"};

// one variant over the 64 inputs, `reps` times: ns per call
template <class F> double timed(int reps, F &&f) {
    const double t0 = now();
    for (int r = 0; r < reps; ++r)
        for (int i = 0; i < 64; ++i) f(i);
    return (now() - t0) / (64.0 * reps);
}

}  // namespace

int main(int argc, char **argv) {
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 28;
    if (!reg.create(o).ok()) return 1;
    const sbn4::exec e = reg.exec();
    std::vector<limb> z(4096);
    const std::string ops = argc > 1 ? argv[1] : "add,mul,div,sqrt";
    std::printf("op k p fp ball0 ball ballD rad arb0 arb (ns per call; min of 9 rounds)\n");
    for (int op = 0; op < 4; ++op) {
        if (ops.find(names[op]) == std::string::npos) continue;
        for (int64_t k = 1; k <= 8; ++k) {
            const int64_t p = 64 * k - 16;
            inputs in = make(op, k, p);
            const int reps = int(20000 / k);
            double best[5] = {1e30, 1e30, 1e30, 1e30, 1e30};
            for (int round = 0; round < 9; ++round) {
                double t[5] = {0, 0, 0, 0, 0};
                t[0] = timed(reps, [&](int i) {
                    sbn4::fp::fxr m{};
                    const fx &X = in.a[size_t(i)].m, &Y = in.b[size_t(i)].m;
                    const int64_t l = in.leps[size_t(i)];
                    if (op == 0) m = sbn4::core::fp::add(z.data(), X, Y, l);
                    else if (op == 1) (void)sbn4::fp::mul(e, m, z.data(), X, Y, l);
                    else if (op == 2) (void)sbn4::fp::div(e, m, z.data(), X, Y, l);
                    else (void)sbn4::fp::sqrt(e, m, z.data(), X, l);
                    sink += m.ns + z[0];
                });
                for (int v = 1; v <= 2; ++v) {
                    const std::vector<bx> &A = v == 1 ? in.a0 : in.a, &B = v == 1 ? in.b0 : in.b;
                    t[v] = timed(reps, [&](int i) {
                        bxr r{};
                        if (op == 0) r = add(z.data(), A[size_t(i)], B[size_t(i)], p);
                        else if (op == 1) (void)mul(e, r, z.data(), A[size_t(i)], B[size_t(i)], p);
                        else if (op == 2) (void)div(e, r, z.data(), A[size_t(i)], B[size_t(i)], p);
                        else (void)sqrt(e, r, z.data(), A[size_t(i)], p);
                        sink += r.m.ns + r.r.m + uint64_t(r.r.e) + z[0];
                    });
                }
                if (op < 3)
                    t[3] = timed(reps, [&](int i) {
                        dbxr r{};
                        if (op == 0) r = dadd_op(z.data(), in.da[size_t(i)], in.db[size_t(i)], p);
                        else if (op == 1) r = dmul_op(e, z.data(), in.da[size_t(i)], in.db[size_t(i)], p);
                        else r = ddiv_op(e, z.data(), in.da[size_t(i)], in.db[size_t(i)], p);
                        sink += r.m.ns + uint64_t(r.r.e) + std::bit_cast<uint64_t>(r.r.d) + z[0];
                    });
                t[4] = timed(reps, [&](int i) {
                    detail::plan q{};
                    if (op == 0) q = detail::add_plan(in.a[size_t(i)], in.b[size_t(i)].m, in.b[size_t(i)].r, p);
                    else if (op == 1) q = detail::mul_plan(in.a[size_t(i)], in.b[size_t(i)], p);
                    else if (op == 2) q = detail::div_plan(in.a[size_t(i)], in.b[size_t(i)], p);
                    else q = detail::sqrt_plan(in.a[size_t(i)], p);
                    sink += uint64_t(q.leps) + q.rad.m + uint64_t(q.rad.e);
                });
                for (int v = 0; v < 5; ++v)
                    if (t[v] < best[v]) best[v] = t[v];
            }
            double arb_t0 = 0, arb_t1 = 0;
#ifdef WITH_ARB
            {
                arb_ptr X = _arb_vec_init(64), Y = _arb_vec_init(64), X0 = _arb_vec_init(64), Y0 = _arb_vec_init(64),
                        Z = _arb_vec_init(1);
                for (int i = 0; i < 64; ++i) {
                    for (int s2 = 0; s2 < 2; ++s2) {
                        const fx &m = s2 ? in.b[size_t(i)].m : in.a[size_t(i)].m;
                        const mag &r = s2 ? in.b[size_t(i)].r : in.a[size_t(i)].r;
                        arb_ptr t = s2 ? Y + i : X + i, t0 = s2 ? Y0 + i : X0 + i;
                        fmpz_t mz, ez;
                        fmpz_init(mz);
                        fmpz_init(ez);
                        const int64_t n = sbn4::fp::len(m.ns);
                        for (int64_t j = n - 1; j >= 0; --j) {
                            fmpz_mul_2exp(mz, mz, 64);
                            fmpz_add_ui(mz, mz, m.d[j]);
                        }
                        if (m.ns >> 63) fmpz_neg(mz, mz);
                        arb_set_fmpz(t0, mz);
                        arb_mul_2exp_si(t0, t0, 64 * (m.e - n));
                        arb_set(t, t0);
                        fmpz_set_si(ez, r.e - 30);
                        mag_set_ui_2exp_si(arb_radref(t), r.m, r.e - 30);
                        fmpz_clear(mz);
                        fmpz_clear(ez);
                    }
                }
                double bt[2] = {1e30, 1e30};
                for (int round = 0; round < 9; ++round)
                    for (int v = 0; v < 2; ++v) {
                        arb_srcptr A = v ? X : X0, B = v ? Y : Y0;
                        const double t = timed(reps, [&](int i) {
                            if (op == 0) arb_add(Z, A + i, B + i, p);
                            else if (op == 1) arb_mul(Z, A + i, B + i, p);
                            else if (op == 2) arb_div(Z, A + i, B + i, p);
                            else arb_sqrt(Z, A + i, p);
                            sink += uint64_t(MAG_MAN(arb_radref(Z)));
                        });
                        if (t < bt[v]) bt[v] = t;
                    }
                arb_t0 = bt[0], arb_t1 = bt[1];
                _arb_vec_clear(X, 64), _arb_vec_clear(Y, 64), _arb_vec_clear(X0, 64), _arb_vec_clear(Y0, 64);
                _arb_vec_clear(Z, 1);
            }
#endif
            std::printf("%s %lld %lld %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n", names[op], (long long)k, (long long)p, best[0],
                        best[1], best[2], op < 3 ? best[3] : 0.0, best[4], arb_t0, arb_t1);
        }
    }
    return int(sink & 0);
}
