// SPDX-License-Identifier: LGPL-3.0-or-later
// The constants (series/constant.hpp).
#include "series/constant.hpp"
#include "api/fp.hpp"
#include "common/check.hpp"
#include "core/word.hpp"
#include "series/catalog.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace sbn4::series {
namespace {

using fp::fx;
using fp::fxr;
using fp::limb;

constexpr uint64_t take_bytes(int64_t limbs) noexcept { return limbs > 0 ? ((uint64_t(limbs) * 8 + 63) & ~uint64_t(63)) + 64 : 0; }
constexpr int64_t grid_of(int64_t leps) noexcept { return (leps - 2) >> 6; }   // the fp results' grid L2

status insufficient(uint64_t needed, uint64_t limit) noexcept {
    status s;
    s.c = code::insufficient, s.about = subject::memory_bytes, s.needed = needed, s.limit = limit;
    return s;
}
status unsupported() noexcept {
    status s;
    s.c = code::unsupported, s.about = subject::size_limit, s.value = series_limit_terms;
    return s;
}

// a series value as an fp number on its own limbs: aligned to a limb exponent in place (its room holds one more limb)
fx as_fx(value &v) noexcept {
    if (!v.n) return fx{v.p, 0, 0};
    const int64_t s = ((v.e2 % 64) + 64) % 64, q = (v.e2 - s) / 64;
    if (s) {
        const limb top = v.p[v.n - 1] >> (64 - s);
        for (uint64_t i = v.n - 1; i > 0; --i) v.p[i] = v.p[i] << s | v.p[i - 1] >> (64 - s);
        v.p[0] <<= s;
        if (top) v.p[v.n++] = top;
        v.e2 -= s;
    }
    return fx{v.p, q + int64_t(v.n), uint64_t(v.n) | (v.neg ? fp::sign_bit : 0)};
}
// v *= c exactly (|c| < 2^63; v's room one more limb)
void times(value &v, int64_t c) noexcept {
    if (c < 0) v.neg ^= 1, c = -c;
    if (!v.n || c == 1) return;
    const limb carry = core::mul_1(v.p, v.p, v.n, limb(c));
    if (carry) v.p[v.n++] = carry;
}

// The fp operations' frames at the shapes execution can meet (their quotes; inline k: none)
uint64_t div_frame(int64_t k, int64_t nb, unsigned threads) noexcept {
    uint64_t f = 0;
    for (int64_t kk = std::max<int64_t>(k - 2, 1); kk <= k; ++kk)
        for (int64_t b : {nb, kk + 2, (kk + 2) / 2, int64_t(3)}) {
            if (kk <= plan::fp_inline_max || b < 1) continue;
            plan::fp_plan q{};
            if (plan::fp_div_query(kk, b, plan::mul_limits{0, threads}, q).ok()) f = std::max(f, q.frame_bytes);
        }
    return f;
}
uint64_t rsqrt_frame(int64_t k, unsigned threads) noexcept {
    plan::fp_plan q{};
    return k > plan::fp_inline_max && plan::fp_rsqrt_query(k, 1, plan::mul_limits{0, threads}, q).ok() ? q.frame_bytes : 0;
}
uint64_t mul_frame(const fp::mulshape &s, unsigned threads) noexcept {
    plan::fp_plan q{};
    return s.k > plan::fp_inline_max && plan::fp_mul_query(s, false, plan::mul_limits{0, threads}, q).ok() ? q.frame_bytes : 0;
}

// the exponent of two the binary recipe's sum carries: S = 2^scale N / D
int64_t binary_scale(const series_plan &c) noexcept {
    return c.F.kind == recipe::binary ? c.F.term.shift - int64_t(c.F.term.stride) * int64_t(c.end - 1) : 0;
}

constexpr double log2_value[constant_count] = {1.6517, 1.4427, -0.5288, 0.2655, -0.1266, 1.6517, -0.5288, 0.2655};   // upper

}  // namespace

const char *constant_name(constant_id id) noexcept {
    static constexpr const char *names[constant_count] = {"pi", "e", "log2", "zeta3", "catalan", "pi_machin", "log2_machin",
                                                          "zeta3_az"};
    return unsigned(id) < constant_count ? names[unsigned(id)] : "?";
}

constant_formula constant_of(constant_id id) noexcept {
    constant_formula f{};
    f.kind = terminal::ratio, f.n = 1, f.coeff[0] = 1, f.divisor = 1;
    f.log2_value = unsigned(id) < constant_count ? log2_value[unsigned(id)] : 0;
    switch (id) {
        case constant_id::pi:
            f.kind = terminal::root_ratio, f.term[0] = chudnovsky(), f.scale = 426880, f.root = 10005;
            break;
        case constant_id::e: f.term[0] = e_minus_one(), f.offset = 1; break;
        case constant_id::log2: f.term[0] = log2_zuniga(), f.divisor = 2; break;
        case constant_id::zeta3: f.term[0] = zeta3_zuniga(), f.divisor = 48; break;
        case constant_id::zeta3_az: f.term[0] = zeta3(), f.divisor = 64; break;
        case constant_id::catalan: f.term[0] = catalan_pilehrood(), f.divisor = 2; break;
        case constant_id::pi_machin:   // pi = 16 acot(5) - 4 acot(239), acot(m) = m S_m
            f.n = 2, f.term[0] = acot(5), f.coeff[0] = 80, f.term[1] = acot(239), f.coeff[1] = -956;
            break;
        case constant_id::log2_machin:   // log 2 = 18 acoth(26) - 2 acoth(4801) + 8 acoth(8749)
            f.n = 3, f.term[0] = acoth(26), f.coeff[0] = 468, f.term[1] = acoth(4801), f.coeff[1] = -9602;
            f.term[2] = acoth(8749), f.coeff[2] = 69992;
            break;
    }
    return f;
}

status constant_query(constant_id id, int64_t leps, const series_limits &lim, const series_switches &sw,
                      constant_plan &p) noexcept {
    if (unsigned(id) >= constant_count) return p = constant_plan{}, unsupported();
    const status s = constant_query(constant_of(id), leps, lim, sw, p);
    p.id = id;
    return s;
}

status constant_query(const constant_formula &f, int64_t leps, const series_limits &lim, const series_switches &sw,
                      constant_plan &p) noexcept {
    p = constant_plan{};
    if (f.n < 1 || f.n > constant_max_components || leps > 0 || leps < -(int64_t(1) << 40) || !f.divisor ||
        f.divisor >> 63)
        return unsupported();
    p.kind = f.kind, p.n = f.n, p.leps = leps, p.divisor = f.divisor, p.offset = f.offset;
    p.log2_value = f.log2_value;
    p.scale = f.scale, p.root = f.root, p.threads = std::max(lim.threads, 1u);
    std::copy(f.coeff, f.coeff + constant_max_components, p.coeff);
    series_limits sl = lim;
    sl.memory_bytes = 0;   // the whole quote is checked below
    uint64_t frame = 0, stack = 0;
    if (f.kind == terminal::ratio) {
        // each component: its series and its division 2^(leps - 1 - L) each (n 2^(leps - L) <= 2^leps, L = ceil log2 n)
        unsigned L = 0;
        while ((1u << L) < f.n) ++L;
        const int64_t dleps = leps - 1 - int64_t(L), g = grid_of(dleps);
        p.op_leps[0] = dleps;
        int64_t etop = 1;   // the sum's (the offset's limb included)
        uint64_t comp_frame = 0;
        for (unsigned i = 0; i < f.n; ++i) {
            series_facts F{};
            if (const status s = series_analyze(f.term[i], F); !s.ok()) return s;
            const double lc = std::log2(double(std::abs(f.coeff[i]))) - std::log2(double(f.divisor));
            const double bits = double(-leps) + 1 + L + lc;
            if (const status s = series_query(F, bits, sl, sw, p.comp[i]); !s.ok()) return s;
            const series_plan &c = p.comp[i];
            // |q_i| <= |c_i| / divisor sum |term_k|: its top limb
            const double lq = lc + series_abs_tail_log2(F, F.term.begin);
            if (!(lq < 0x1p40)) return unsupported();   // (a sum of growing terms can be large: gamma.md 3)
            const int64_t et = int64_t(std::floor(lq / 64)) + 2, k = et - g;
            etop = std::max(etop, et);
            p.room[0] = std::max(p.room[0], k + 2);
            const uint64_t rooms = take_bytes(int64_t(c.n_room) + 3) + take_bytes(int64_t(c.d_room) + 3);
            const uint64_t div = take_bytes(k + 2) + div_frame(k, int64_t(c.d_room) + 2, p.threads);
            comp_frame = std::max(comp_frame, rooms + std::max(c.frame_bytes, div));
            stack = std::max(stack, c.worker_stack_bytes);
        }
        p.room[1] = etop + 2 - g;   // a sum: its top and a carry above the components' grid
        p.limbs = p.room[1] + 1;
        frame = (f.n == 1 ? 0 : 2 * take_bytes(p.room[1])) + comp_frame;   // one component: no sums (execute)
    } else {
        // pi = C R rsqrt(R) D / N: the series, rsqrt, the division q = D / N and r = q y each 2^(leps - 2), weighted by
        // their effect on the value v (v / S, v sqrt(R), v S = C sqrt(R), C R)
        const double lv = f.log2_value, lr = 0.5 * std::log2(double(f.root)), lc = std::log2(double(f.scale));
        const double bits = double(-leps) + 2 + 2 * lv - (lc + lr);
        // y and q two limbs past r's grid besides: r = q y is then the high product (k limbs at its grid L2)
        p.op_leps[2] = leps - 2 - int64_t(std::ceil(lc + 2 * lr));                                // r (C R)
        p.op_leps[0] = std::min(leps - 2 - int64_t(std::ceil(lv + lr)), p.op_leps[2] - 128);    // rsqrt
        p.op_leps[1] = std::min(leps - 2 - int64_t(std::ceil(lc + lr)), p.op_leps[2] - 128);    // q
        series_facts F{};
        if (const status s = series_analyze(f.term[0], F); !s.ok()) return s;
        if (const status s = series_query(F, bits, sl, sw, p.comp[0]); !s.ok()) return s;
        const series_plan &c = p.comp[0];
        const limb rl = limb(f.root);
        const fx x{&rl, 1, 1};
        const int64_t ky = fp::rsqrt_need(x, p.op_leps[0]);
        const int64_t kq = 1 - grid_of(p.op_leps[1]);   // q = D / N < 1
        const fx qd{nullptr, 1, uint64_t(kq)}, yd{nullptr, 0, uint64_t(ky)};
        const fp::mulshape ms = fp::mul_shape(qd, yd, p.op_leps[2]);
        const int64_t kr = ms.k <= 0 ? 1 : ms.full ? ms.ka + ms.kb : ms.k;
        p.room[0] = ky + 1, p.room[1] = kq + 2, p.room[2] = kr + 2;
        p.limbs = std::max(p.room[1], p.room[2] + 1);
        const uint64_t rooms = take_bytes(int64_t(c.n_room) + 3) + take_bytes(int64_t(c.d_room) + 3);
        const uint64_t series_part = rooms + std::max(c.frame_bytes, div_frame(kq, int64_t(c.n_room) + 2, p.threads));
        frame = take_bytes(p.room[0]) + std::max({rsqrt_frame(ky, p.threads), series_part,
                                                  take_bytes(p.room[2]) + mul_frame(ms, p.threads)});
        stack = c.worker_stack_bytes;
    }
    p.frame_bytes = frame + 128, p.worker_stack_bytes = stack;
    if (lim.memory_bytes && p.frame_bytes > lim.memory_bytes) return insufficient(p.frame_bytes, lim.memory_bytes);
    return ok_status();
}

fxr constant_execute(const constant_plan &p, const exec &e, limb *z) noexcept {
    frame_scope scope(e.stack);
    auto take = [&](int64_t limbs) { return e.stack.take<limb>(size_t(limbs)); };
    if (p.kind == terminal::ratio && p.n == 1) {
        // one component: the quotient straight into z (its room: p.limbs >= room[0]) and the offset added there, an
        // exact sum on its own grid (fp::add's result: the same limbs), without the two copies of the general path
        // (2026-11-03: 0.04 s of e's 2.85 s at 10^9 digits on 16 ranks)
        const series_plan &c = p.comp[0];
        value N{take(int64_t(c.n_room) + 3), 0, 0, 0, 0}, D{take(int64_t(c.d_room) + 3), 0, 0, 0, 0};
        series_execute(c, e, N, D);
        times(N, p.coeff[0]);
        times(D, int64_t(p.divisor));
        N.e2 += binary_scale(c);
        const fx a = as_fx(N), b = as_fx(D);
        fxr qr{};
        const status st = fp::div(e, qr, z, a, b, p.op_leps[0]);
        SBN4_INVARIANT(st.ok() && fp::len(qr.ns) <= p.room[0], "constant: a division within its quote");
        if (!p.offset) return qr;
        const int64_t n = fp::len(qr.ns), unit = n - qr.e;   // z[unit]: the limb of weight 1
        if (!(qr.ns & fp::sign_bit) && p.offset > 0 && unit >= 0 && unit < n) {
            if (core::add_1(z + unit, size_t(n - unit), limb(p.offset))) {
                z[n] = 1;
                return fxr{qr.e + 1, uint64_t(n + 1)};
            }
            return qr;
        }
        const limb o = limb(p.offset < 0 ? -p.offset : p.offset);
        const fx ov{&o, 1, 1 | (p.offset < 0 ? fp::sign_bit : 0)};
        limb *q = take(n);
        std::memcpy(q, z, size_t(n) * 8);
        return core::fp::add(z, fx{q, qr.e, qr.ns}, ov, p.op_leps[0] - 256);
    }
    if (p.kind == terminal::ratio) {
        limb *acc[2] = {take(p.room[1]), take(p.room[1])};
        fx sum{acc[0], 0, 0};
        unsigned cur = 0;
        const int64_t add_leps = p.op_leps[0] - 256;   // the sums exact (no limb dropped above the grids)
        for (unsigned i = 0; i < p.n; ++i) {
            const auto mk = e.stack.save();
            const series_plan &c = p.comp[i];
            value N{take(int64_t(c.n_room) + 3), 0, 0, 0, 0}, D{take(int64_t(c.d_room) + 3), 0, 0, 0, 0};
            series_execute(c, e, N, D);
            times(N, p.coeff[i]);   // c_i S_i / divisor = 2^scale c_i N / (divisor D)
            times(D, int64_t(p.divisor));
            N.e2 += binary_scale(c);
            const fx a = as_fx(N), b = as_fx(D);
            limb *q = take(p.room[0]);
            fxr qr{};
            const status st = fp::div(e, qr, q, a, b, p.op_leps[0]);
            SBN4_INVARIANT(st.ok() && fp::len(qr.ns) <= p.room[0], "constant: a division within its quote");
            const fx qv{q, qr.e, qr.ns};
            if (!i) {
                std::memcpy(acc[cur], q, size_t(fp::len(qr.ns)) * 8);
                sum = fx{acc[cur], qr.e, qr.ns};
            } else {
                const fxr s = core::fp::add(acc[cur ^ 1], sum, qv, add_leps);
                SBN4_INVARIANT(fp::len(s.ns) <= p.room[1], "constant: a sum within its room");
                cur ^= 1, sum = fx{acc[cur], s.e, s.ns};
            }
            e.stack.rewind(mk);
        }
        if (p.offset) {
            const limb o = limb(p.offset < 0 ? -p.offset : p.offset);
            const fx ov{&o, 1, 1 | (p.offset < 0 ? fp::sign_bit : 0)};
            return core::fp::add(z, sum, ov, add_leps);
        }
        std::memcpy(z, sum.d, size_t(fp::len(sum.ns)) * 8);
        return fxr{sum.e, sum.ns};
    }
    // pi: y = rsqrt(R), q = D / N into z, r = q y, z = C R r
    const limb rl = limb(p.root);
    const fx x{&rl, 1, 1};
    limb *y = take(p.room[0]);
    fxr yr{};
    SBN4_INVARIANT(fp::rsqrt(e, yr, y, x, p.op_leps[0]).ok(), "constant: rsqrt within its quote");
    fxr qr{};
    {
        const auto mk = e.stack.save();
        const series_plan &c = p.comp[0];
        value N{take(int64_t(c.n_room) + 3), 0, 0, 0, 0}, D{take(int64_t(c.d_room) + 3), 0, 0, 0, 0};
        series_execute(c, e, N, D);
        const fx a = as_fx(D), b = as_fx(N);
        SBN4_INVARIANT(fp::div(e, qr, z, a, b, p.op_leps[1]).ok() && fp::len(qr.ns) <= p.room[1],
                       "constant: the division within its quote");
        e.stack.rewind(mk);
    }
    limb *r = take(p.room[2]);
    fxr rr{};
    SBN4_INVARIANT(fp::mul(e, rr, r, fx{z, qr.e, qr.ns}, fx{y, yr.e, yr.ns}, p.op_leps[2]).ok() &&
                       fp::len(rr.ns) <= p.room[2],
                   "constant: the product within its quote");
    int64_t n = fp::len(rr.ns), ez = rr.e;
    const limb carry = core::mul_1(z, r, size_t(n), limb(p.scale * p.root));
    if (carry) z[n++] = carry, ++ez;
    return fxr{ez, uint64_t(n) | (rr.ns & fp::sign_bit)};
}

// ---------------------------------------------------------------------------------------------- decimal digits

namespace {
constexpr int64_t digits_guard_bits = 66;
// the enclosure's format shape for the plan (the grid's exponent g, the cut j above it), M zero-extended to a fixed top
plan::format_shape digits_shape(const digits_plan &d, int64_t g, int64_t j, int64_t top) noexcept {
    plan::format_shape s;
    s.base = 10, s.exponent = 64 * g + j, s.fraction_digits = d.digits, s.mode = plan::radix_mode::enclosed;
    s.limbs = uint64_t(std::max<int64_t>((64 * top - s.exponent + 63) / 64, 1));
    return s;
}
int64_t result_grid(const constant_plan &p) noexcept {
    return grid_of(p.kind == terminal::ratio ? p.op_leps[0] : p.op_leps[2]);
}
int64_t result_top(const constant_plan &p) noexcept {   // z's limb exponent at most
    return int64_t(std::floor(p.log2_value / 64)) + 2;
}
constexpr uint8_t ascii_digits[64] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
}  // namespace

status constant_digits_query(constant_id id, uint64_t digits, const series_limits &lim, const series_switches &sw,
                             digits_plan &d) noexcept {
    if (unsigned(id) >= constant_count) return d = digits_plan{}, unsupported();
    const status s = constant_digits_query(constant_of(id), digits, lim, sw, d);
    d.value.id = id;
    return s;
}

status constant_digits_query(const constant_formula &f, uint64_t digits, const series_limits &lim,
                             const series_switches &sw, digits_plan &d) noexcept {
    d = digits_plan{};
    d.digits = digits;
    const int64_t leps = -int64_t(std::ceil(double(digits) * 3.3219280948873623)) - digits_guard_bits;
    series_limits vl = lim;
    vl.memory_bytes = 0;
    if (const status s = constant_query(f, leps, vl, sw, d.value); !s.ok()) return s;
    const int64_t g = result_grid(d.value), top = result_top(d.value), t = std::max<int64_t>(0, leps - 64 * g);
    d.layout = plan::format_layout_of(digits_shape(d, g, t + 1, top));
    uint64_t fmt = 0;
    for (int64_t j : {t + 1, t + 2, t + 8, t + 64, t + 128}) {
        plan::format_plan fp_{};
        if (plan::format_query(digits_shape(d, g, j, top), ascii_digits, plan::mul_limits{0, d.value.threads}, fp_).ok())
            fmt = std::max(fmt, fp_.frame_bytes);
    }
    const int64_t mlimbs = std::max<int64_t>(d.value.limbs, int64_t(digits_shape(d, g, t + 1, top).limbs)) + 2;
    d.frame_bytes = take_bytes(mlimbs) + std::max(d.value.frame_bytes, fmt) + 128;
    if (lim.memory_bytes && d.frame_bytes > lim.memory_bytes) return insufficient(d.frame_bytes, lim.memory_bytes);
    return ok_status();
}

plan::format_result constant_digits(const digits_plan &d, const exec &e, uint8_t *out) noexcept {
    frame_scope scope(e.stack);
    const int64_t g = result_grid(d.value), top = result_top(d.value);
    const int64_t mlimbs = std::max<int64_t>(d.value.limbs, int64_t(digits_shape(d, g, 1, top).limbs)) + 2;
    limb *z = e.stack.take<limb>(size_t(mlimbs));
    std::memset(z, 0, size_t(mlimbs) * 8);
    const fxr r = constant_execute(d.value, e, z);
    SBN4_INVARIANT(!(r.ns & fp::sign_bit) && r.e - fp::len(r.ns) == g, "constant: a positive value on its grid");
    // the value lies in (Z - E, Z + E) units 2^(64 g), E = 2^t: lo = Z - E; the cell of 2^j above lo holding lo + 2E - 1
    const int64_t t = std::max<int64_t>(0, d.value.leps - 64 * g);
    const uint64_t n = uint64_t(fp::len(r.ns));
    core::sub_1(z + t / 64, n - uint64_t(t / 64), limb(1) << (t % 64));
    int64_t j = t + 1;
    {
        bool low_zero = true;   // lo mod 2^(t + 1) = 0
        for (int64_t b = 0; b <= t && low_zero; ++b) low_zero = !(z[b / 64] >> (b % 64) & 1);
        if (!low_zero) {   // the carry runs through the ones from bit t + 1: past the first zero
            int64_t b = t + 1;
            while (z[b / 64] >> (b % 64) & 1) ++b;
            j = b + 1;
        }
    }
    // M = lo >> j, in place
    const uint64_t w = uint64_t(j / 64), s = uint64_t(j % 64), mn = n > w ? n - w : 0;
    for (uint64_t i = 0; i < mn; ++i)
        z[i] = s ? (z[i + w] >> s) | (i + w + 1 < n ? z[i + w + 1] << (64 - s) : 0) : z[i + w];
    for (uint64_t i = mn; i < uint64_t(mlimbs); ++i) z[i] = 0;
    const plan::format_shape shape = digits_shape(d, g, j, top);
    plan::format_result res{};
    const status st = plan::format_dyadic(e, out, res, z, shape, ascii_digits);
    SBN4_INVARIANT(st.ok(), "constant: the digits within their quote");
    return res;
}

}  // namespace sbn4::series
