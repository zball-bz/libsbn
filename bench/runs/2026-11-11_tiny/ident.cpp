// R1 bit-identity probe: hashes of the results of the tiny-path functions and their callers over a grid of function, k,
// sign, exponent and operand length; one line per point. Linked once against the old archive, once against the new;
// the two outputs are compared line by line (cmp.py).
//   S tier (core::fp, no exec): expm1, log1p, sin, tan, asin, atan, atan2 at k 1 .. 512
//   api (sbn4::fp, an exec: the inline S kernel to 200, the S kernel or the plan above, the plan from 505 / 512):
//     the same, plus sinh, tanh, asinh, atanh (expm1 / log1p inside) and log at 1 + tiny, at k up to 2000
// The operand lengths: 1, 2, k/2, k, k+3, k+4 (bit-identity required) and k+5, 2k+10, 4k+100 (long: may differ within the
// contract); exponents across the tiny threshold and below it, both signs.
#include "api/fp.hpp"
#include "core/fp/kernel.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace sbn4;
using fp::fx;
using fp::fxr;
using fp::limb;
namespace cf = sbn4::core::fp;

namespace {
uint64_t S = 0x243f6a8885a308d3ull;
limb rnd() { S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S; }
uint64_t h64(const limb *z, int64_t n, fxr r) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](uint64_t v) { for (int i = 0; i < 8; ++i) { h ^= (v >> (8 * i)) & 0xff; h *= 0x100000001b3ull; } };
    mix(uint64_t(r.e)), mix(r.ns);
    for (int64_t i = 0; i < n; ++i) mix(z[i]);
    return h;
}
const exec *E = nullptr;
std::vector<limb> Z(1 << 16);

enum F { EXPM1, LOG1P, SIN, TAN, ASIN, ATAN, ATAN2, SINH, TANH, ASINH, ATANH, LOG1 };
const char *names[] = {"expm1", "log1p", "sin", "tan", "asin", "atan", "atan2", "sinh", "tanh", "asinh", "atanh", "log1"};

int64_t top_of(F f, const fx &x, const fx &y) {
    switch (f) {
    case EXPM1: return fp::expm1_top(x);
    case LOG1P: return fp::log1p_top(x);
    case SIN: return fp::sin_top(x);
    case TAN: { int64_t lz = 0; return sbn4_fp_tan_top(&x, &lz); }
    case ASIN: return fp::asin_top(x);
    case ATAN: return fp::atan_top(x);
    case ATAN2: return fp::atan2_top(y, x);
    case SINH: return fp::sinh_top(x);
    case TANH: return fp::tanh_top(x);
    case ASINH: return fp::asinh_top(x);
    case ATANH: return fp::atanh_top(x);
    case LOG1: return fp::log_top(x);
    }
    return 0;
}
// S tier direct: false when the point is outside the S tier
bool call_s(F f, fxr &r, limb *z, const fx &x, const fx &y, int64_t l) {
    switch (f) {
    case EXPM1: if (!(fp::exp_need(x, l) <= cf::exp_max_limbs || (fp::expm1_tiny(x, l) && fp::expm1_need(x, l) <= cf::exp_max_limbs))) return false; r = cf::expm1(z, x, l); return true;
    case LOG1P: if (fp::log1p_need(x, l) > cf::log_max_limbs) return false; r = cf::log1p(z, x, l); return true;
    case SIN: if (!cf::sin_s_tier(x, l)) return false; r = cf::sin(z, x, l); return true;
    case TAN: if (!cf::tan_s_tier(x, l)) return false; r = cf::tan(z, x, l); return true;
    case ASIN: if (!cf::asin_s_tier(x, l)) return false; r = cf::asin(z, x, l); return true;
    case ATAN: if (!cf::atan_s_tier(x, l)) return false; r = cf::atan(z, x, l); return true;
    case ATAN2: if (!cf::atan2_s_tier(y, x, l)) return false; r = cf::atan2(z, y, x, l); return true;
    default: return false;
    }
}
bool call_api(F f, fxr &r, limb *z, const fx &x, const fx &y, int64_t l) {
    status st;
    switch (f) {
    case EXPM1: st = fp::expm1(*E, r, z, x, l); break;
    case LOG1P: st = fp::log1p(*E, r, z, x, l); break;
    case SIN: st = fp::sin(*E, r, z, x, l); break;
    case TAN: st = fp::tan(*E, r, z, x, l); break;
    case ASIN: st = fp::asin(*E, r, z, x, l); break;
    case ATAN: st = fp::atan(*E, r, z, x, l); break;
    case ATAN2: st = fp::atan2(*E, r, z, y, x, l); break;
    case SINH: st = fp::sinh(*E, r, z, x, l); break;
    case TANH: st = fp::tanh(*E, r, z, x, l); break;
    case ASINH: st = fp::asinh(*E, r, z, x, l); break;
    case ATANH: st = fp::atanh(*E, r, z, x, l); break;
    case LOG1: st = fp::log(*E, r, z, x, l); break;
    }
    return st.ok();
}
}  // namespace

int main(int argc, char **argv) {
    const bool big = argc > 1 && !std::strcmp(argv[1], "big");   // the defect's shape (new library only)
    region reg;
    region_options o;
    o.bytes = uint64_t(1) << 31;
    if (!reg.create(o).ok()) return 2;
    const exec e = reg.exec();
    E = &e;
    if (big) {   // n = 60000 and 200000 at k = 202: SIGSEGV on the old library (8 MiB stack)
        for (int64_t n : {int64_t(60000), int64_t(200000)})
            for (int f = 0; f < 2; ++f) {
                std::vector<limb> d(static_cast<size_t>(n));
                for (auto &w : d) w = rnd();
                d.back() |= limb(1) << 63;
                const fx x{d.data(), -200, uint64_t(n)};
                const int64_t l = -64 * 400;
                const fxr r = f ? cf::log1p(Z.data(), x, l) : cf::expm1(Z.data(), x, l);
                std::printf("%s n %lld: %lld limbs, e %lld\n", f ? "log1p" : "expm1", (long long)n, (long long)fp::len(r.ns), (long long)r.e);
            }
        return 0;
    }
    std::vector<limb> xd(1 << 14), yd(1 << 14), one(1 << 14);
    unsigned points = 0;
    auto run = [&](const char *tier, F f, int64_t k, int sg, int64_t ex, int64_t nx, const char *cls) {
        for (auto &w : xd) w = rnd();
        for (auto &w : yd) w = rnd();
        xd[size_t(nx - 1)] |= limb(1) << 63;
        fx x{xd.data(), ex, uint64_t(nx) | (sg < 0 ? fp::sign_bit : 0)}, y{};
        if (f == ATAN2) {   // y of nx limbs at e (tiny: y / x small), x in [1/2, 1) of k + 1 limbs, x's sign the grid's
            yd[size_t(nx - 1)] |= limb(1) << 63;
            y = fx{yd.data(), ex, uint64_t(nx) | (sg < 0 ? fp::sign_bit : 0)};
            xd[size_t(k)] |= limb(1) << 63;
            x = fx{xd.data(), 0, uint64_t(k + 1)};
        }
        if (f == ASIN || f == ATANH) { if (ex > 0) return; }
        if (f == LOG1) {   // 1 + |t| (t's limbs below the units), x = 1, then -ex - 1 zero limbs, then nx limbs
            const int64_t zl = -ex, n = 1 + zl + nx;
            if (n > int64_t(one.size()) || ex > 0) return;
            for (int64_t i = 0; i < n; ++i) one[size_t(i)] = 0;
            for (int64_t i = 0; i < nx; ++i) one[size_t(i)] = xd[size_t(i)];
            one[size_t(n - 1)] = 1;
            x = fx{one.data(), 1, uint64_t(n)};
        }
        if (f == LOG1P && sg < 0 && ex >= 1) return;
        const int64_t top = top_of(f, x, y), l = 64 * (top - k) + 2;
        std::memset(Z.data(), 0, size_t(4 * k + 64) * 8);
        fxr r{0, 0};
        const bool ok = tier[0] == 'S' ? call_s(f, r, Z.data(), x, y, l) : call_api(f, r, Z.data(), x, y, l);
        if (!ok) return;
        ++points;
        // the kernel's own tiny test at this leps (the callers': "-")
        const char *tn = f == EXPM1 ? (fp::expm1_tiny(x, l) ? "tiny" : "general")
                         : f == LOG1P ? (fp::log1p_tiny(x, l) ? "tiny" : "general")
                         : f == ATAN2 ? (cf::atan2_tiny(y, x, l) ? "tiny" : "general")
                         : f == SIN || f == TAN || f == ASIN || f == ATAN ? (fp::trig_tiny(x, l) ? "tiny" : "general") : "-";
        std::printf("%s %s k %lld sg %d e %lld nx %lld %s %s : %016llx\n", tier, names[f], (long long)k, sg, (long long)ex,
                    (long long)nx, cls, tn, (unsigned long long)h64(Z.data(), fp::len(r.ns), r));
    };
    const int64_t ks_s[] = {1, 2, 3, 4, 5, 8, 12, 16, 31, 64, 100, 200, 300, 400, 504, 511, 512};
    const int64_t ks_p[] = {505, 512, 513, 600, 1100, 2000};
    auto grid = [&](const char *tier, F f, int64_t k) {
        // exponents: around the tiny thresholds (expm1 / log1p: -x.e >= about k / 3; trig: about k / 4) and deeper
        std::vector<int64_t> es = {0, -1, -(k / 8) - 1, -(k / 4) - 1, -(k / 4) - 2, -(k / 3) - 1, -(k / 3) - 2, -(k / 2) - 1, -k, -2 * k - 3};
        for (int64_t ex : es)
            for (int sg : {1, -1})
                for (int64_t nx : {int64_t(1), int64_t(2), k / 2, k, k + 3, k + 4, k + 5, 2 * k + 10, 4 * k + 100}) {
                    if (nx < 1 || nx > 8000) continue;
                    run(tier, f, k, sg, ex, nx, nx <= k + 4 ? "short" : "long");
                }
    };
    for (int64_t k : ks_s)
        for (F f : {EXPM1, LOG1P, SIN, TAN, ASIN, ATAN, ATAN2}) grid("S", f, k);
    // (api k <= 300: from about 385 the plan's s_kernel method for expm1 takes non-tiny arguments past the S tier, a
    // defect of e5568abc reported with R1; the plan levels past each S tier: expm1 513, log 512, trig 505)
    for (int64_t k : {int64_t(1), int64_t(4), int64_t(16), int64_t(64), int64_t(200), int64_t(300)})
        for (F f : {EXPM1, LOG1P, SIN, TAN, ASIN, ATAN, ATAN2, SINH, TANH, ASINH, ATANH, LOG1}) grid("api", f, k);
    for (int64_t k : ks_p)
        for (F f : {EXPM1, LOG1P, SIN, TAN, ASIN, ATAN, ATAN2, LOG1}) {
            const int64_t lo = f == EXPM1 ? 513 : f == LOG1P || f == LOG1 ? 512 : 505;
            if (k >= lo) grid("api", f, k);
        }
    std::fprintf(stderr, "%u points\n", points);
}
