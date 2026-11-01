// P3 (docs/design/bsplit.md section 6): the Common merge T = T_L D_R + U_L T_R, D = D_L D_R, U = U_L U_R on NTT48
// Flat plans, both with the spectra of D_R and U_L stored:
//   A (v3's 6F+4I): T_L x s(D_R), D_L x s(D_R), T_R x s(U_L), U_R x s(U_L) by ntt48_apply on the cheapest linear Flat
//     plan, then T's two parts added or subtracted;
//   B (6F+3I): T by one two-term dot (ntt48_mac: T_L s(D_R) + T_R' s(U_L), one inverse per prime) on the cheapest
//     mac plan, D and U by ntt48_apply on the same plan's spectra. Signs differ: T_R' = B^n - 1 - T_R (the GCD's
//     complement), then T = X - U_L B^n + U_L, negated if it borrows out.
// Every operand n limbs, the stored ones n + 1 (a zero top limb: the dot's sum stays within its limbs). Checks B
// against A. Times execution only (tables prepared once each, outside); one CPU; min over rounds.
// usage: p3dot N...
#include "core/word.hpp"
#include "plan/ntt48.hpp"
#include <algorithm>
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4;
using namespace sbn4::plan;
using limb = uint64_t;
static uint64_t seed = 0x2545f4914f6cdd1dull;
static limb rnd() { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static std::vector<uint8_t> arena(size_t(4) << 30);
template <class F> static double best(F f, double min_ns = 3e7, int rounds = 5) {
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
static bool pick(size_t an, size_t bn, bool mac, ntt48_plan &p) {
    uint64_t bestc = UINT64_MAX;
    for (unsigned np = 4; np <= 10; ++np) {
        ntt48_plan q{};
        const bool ok = mac ? ntt48_query_mac(an, bn, np, q, 1).ok() : ntt48_query_candidate(an, bn, false, np, true, q, 1).ok();
        if (!ok || !ntt48_spectrum_bytes(q)) continue;
        const uint64_t c = ntt48_flat_cost(q, 1);
        if (c < bestc) bestc = c, p = q;
    }
    return bestc != UINT64_MAX;
}
// r[0 .. n) += or -= x[0 .. n): plain carries (the probe's linear parts; the library's run on the team)
static limb addn(limb *r, const limb *x, size_t n) { unsigned char c = 0; for (size_t i = 0; i < n; ++i) c = _addcarry_u64(c, r[i], x[i], (unsigned long long *)&r[i]); return c; }
static limb subn(limb *r, const limb *x, size_t n) { unsigned char c = 0; for (size_t i = 0; i < n; ++i) c = _subborrow_u64(c, r[i], x[i], (unsigned long long *)&r[i]); return c; }
struct side {
    ntt48_plan p{};
    const void *tables = nullptr;
    void *sD = nullptr, *sU = nullptr, *work = nullptr;
};
static void setup(side &s, frame &f, const limb *DR, const limb *UL, size_t bn) {
    s.tables = ntt48_prepare(s.p, f);
    s.sD = f.take(ntt48_spectrum_bytes(s.p), 64);
    s.sU = f.take(ntt48_spectrum_bytes(s.p), 64);
    s.work = f.take(s.p.work_bytes, std::max<uint64_t>(s.p.work_alignment, 64));
    (void)DR, (void)UL, (void)bn;
}
int main(int argc, char **argv) {
    printf("%8s %4s %4s %10s %10s %10s %10s %7s %7s %s\n", "n", "npA", "npB", "fwd2 ns", "A ns", "Bsame ns", "Bdiff ns",
           "Bs/A", "Bd/A", "check");
    for (int i = 1; i < argc; ++i) {
        const size_t n = strtoull(argv[i], 0, 0), bn = n + 1, rn = n + bn;
        std::vector<limb> TL(n), DL(n), TR(n), UR(n), DR(bn, 0), UL(bn, 0), TRc(n);
        for (auto *v : {&TL, &DL, &TR, &UR}) for (auto &w : *v) w = rnd();
        for (size_t k = 0; k < n; ++k) DR[k] = rnd(), UL[k] = rnd();
        for (size_t k = 0; k < n; ++k) TRc[k] = ~TR[k];
        side A, B;
        if (!pick(n, bn, false, A.p) || !pick(n, bn, true, B.p)) { printf("%8zu no plan\n", n); continue; }
        frame f(arena.data(), arena.size());
        setup(A, f, DR.data(), UL.data(), bn);
        setup(B, f, DR.data(), UL.data(), bn);
        auto out = [&](size_t limbs) { return static_cast<limb *>(f.take((limbs + 8) * 8, 64)); };
        limb *t1 = out(rn), *t2 = out(rn), *DA = out(rn), *UA = out(rn), *TB = out(rn + 1), *DB = out(rn), *UB = out(rn);
        limb *TA = out(rn + 1);
        const double tf = best([&] {
            ntt48_forward(A.p, A.tables, A.sD, DR.data(), A.work);
            ntt48_forward(A.p, A.tables, A.sU, UL.data(), A.work);
        });
        ntt48_forward(B.p, B.tables, B.sD, DR.data(), B.work);
        ntt48_forward(B.p, B.tables, B.sU, UL.data(), B.work);
        bool diff = false;   // A's T sign handling: same sign adds, different subtracts (magnitudes)
        auto runA = [&] {
            ntt48_apply(A.p, A.tables, t1, TL.data(), A.sD, A.work);
            ntt48_apply(A.p, A.tables, DA, DL.data(), A.sD, A.work);
            ntt48_apply(A.p, A.tables, t2, TR.data(), A.sU, A.work);
            ntt48_apply(A.p, A.tables, UA, UR.data(), A.sU, A.work);
            std::memcpy(TA, t1, rn * 8);
            TA[rn] = diff ? 0 : addn(TA, t2, rn);
            if (diff && subn(TA, t2, rn)) {   // negative: magnitude by two's complement
                unsigned char c = 1;
                for (size_t k = 0; k < rn; ++k) TA[k] = ~TA[k], c = _addcarry_u64(c, TA[k], 0, (unsigned long long *)&TA[k]);
            }
        };
        auto runB = [&] {
            ntt48_mac(B.p, B.tables, TB, TL.data(), B.sD, diff ? TRc.data() : TR.data(), B.sU, B.work);
            if (diff) {   // X - U_L B^n + U_L: subtract U_L at n, add U_L at 0 (the sum fits rn limbs: |T| < B^rn)
                TB[rn] = 0;
                limb bw = subn(TB + n, UL.data(), bn);
                for (size_t k = n + bn; bw && k <= rn; ++k) bw = _subborrow_u64(bw, TB[k], 0, (unsigned long long *)&TB[k]);
                limb cy = addn(TB, UL.data(), bn);
                for (size_t k = bn; cy && k <= rn; ++k) cy = _addcarry_u64(cy, TB[k], 0, (unsigned long long *)&TB[k]);
                if (TB[rn]) {   // negative (two's complement in rn + 1 limbs): magnitude
                    unsigned char c = 1;
                    for (size_t k = 0; k <= rn; ++k) TB[k] = ~TB[k], c = _addcarry_u64(c, TB[k], 0, (unsigned long long *)&TB[k]);
                }
            } else TB[rn] = 0;
            ntt48_apply(B.p, B.tables, DB, DL.data(), B.sD, B.work);
            ntt48_apply(B.p, B.tables, UB, UR.data(), B.sU, B.work);
        };
        bool ok = true;
        double ta = 0, tbs = 0, tbd = 0;
        for (int d = 0; d < 2; ++d) {
            diff = d;
            const double a = best(runA), b = best(runB);
            if (d) tbd = b; else ta = a, tbs = b;
            ok = ok && std::equal(TA, TA + rn, TB) && std::equal(DA, DA + rn, DB) && std::equal(UA, UA + rn, UB);
        }
        printf("%8zu %4u %4u %10.0f %10.0f %10.0f %10.0f %7.3f %7.3f %s\n", n, A.p.np, B.p.np, tf, ta, tbs, tbd,
               (tbs + tf) / (ta + tf), (tbd + tf) / (ta + tf), ok ? "ok" : "MISMATCH");
        fflush(stdout);
    }
}
