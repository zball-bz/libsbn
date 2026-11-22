// R5 value probe for the split of plan/fp.cpp (README.md here, section 5): the fp operations above the inline S range,
// whose route, quote and ladder functions changed machine code at the cut. One line per point, "route op k n : hash";
// linked once against the old archive (with its tree's headers) and once against the new one, the outputs compared
// (cmp: identical files).
//   api   sbn4::fp::{mul, sqr, inv, rsqrt, div, sqrt, cbrt} on a region's exec (fp_*_call -> fp_*_fresh): the status,
//         the result's exponent and length and its limbs
//   plan  plan::fp_*_query (limits {0, 1}: the plan's bytes, contract 05: no padding) and plan::fp_*_execute in a frame
//         of exactly the quote (a region of the quote's bytes plus the region's own reserve), the result as above
// k: every k 201 .. 1200, then k += k / 32 to 16384; operands at exponent 1 with leps such that the result has k limbs,
// two lengths: k + 2 limbs (the high shapes, the windows) and k / 3 + 1 (the full shapes, the exact residuals); the short
// operands (one- and two-limb divisors, two-limb x) at k 3 .. 1200 by 7 and on the sparse grid. Seeds fixed per point.
#include "api/fp.hpp"
#include "plan/fp.hpp"
#include "region/region.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
namespace fp = sbn4::fp;
namespace plan = sbn4::plan;

namespace {
uint64_t fnv(const void *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const unsigned char *b = static_cast<const unsigned char *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
struct rng {
    uint64_t s;
    uint64_t operator()() { s ^= s << 13, s ^= s >> 7, s ^= s << 17; return s; }
};
struct opnd {
    std::vector<limb> d;
    fx x;
};
opnd make(rng &r, int64_t n) {
    opnd o;
    o.d.resize(size_t(n));
    for (auto &w : o.d) w = r();
    o.d.back() |= limb(1) << 63;
    o.x = fx{o.d.data(), 1, uint64_t(n)};
    return o;
}
std::vector<limb> Z(1 << 16);
void clear() { std::memset(Z.data(), 0x5a, Z.size() * sizeof(limb)); }
uint64_t out_hash(const sbn4::status &st, const fxr &r) {
    uint64_t h = fnv(&st.c, sizeof st.c);
    h = fnv(&st.needed, sizeof st.needed, h);
    if (!st.ok()) return h;
    h = fnv(&r.e, sizeof r.e, h);
    h = fnv(&r.ns, sizeof r.ns, h);
    return fnv(Z.data(), size_t(fp::len(r.ns)) * sizeof(limb), h);
}
int64_t leps_mul(int64_t k) { return 130 - 64 * k; }
int64_t leps_top0(int64_t k) { return 2 - 64 * k; }
int64_t leps_top1(int64_t k) { return 66 - 64 * k; }

enum op_t { MUL, SQR, INV, RSQRT, DIV, SQRT, CBRT };
const char *opname[] = {"mul", "sqr", "inv", "rsqrt", "div", "sqrt", "cbrt"};

// The plan run in a frame of exactly its quote: a region of that many value-stack bytes.
template <class Exec> uint64_t run_plan(const plan::fp_plan &p, Exec &&ex) {
    sbn4::region rg;
    sbn4::region_options o;
    o.bytes = p.frame_bytes + (uint64_t(1) << 16);   // (the region's own header and alignment)
    if (!rg.create(o).ok()) return 1;
    clear();
    const fxr r = ex(rg.exec());
    return out_hash(sbn4::ok_status(), r);
}

void point(op_t op, int64_t k, int64_t n, const sbn4::exec &e) {
    rng r{0x9e3779b97f4a7c15ull ^ (uint64_t(op) << 56) ^ (uint64_t(k) << 20) ^ uint64_t(n)};
    opnd a = make(r, n), b = make(r, op == DIV ? (n > 2 ? n : k + 2) : n);
    if (op == DIV && n <= 2) std::swap(a, b);   // the short divisor: b of n limbs, a long
    const plan::mul_limits lim{0, 1};
    plan::fp_plan p{};
    sbn4::status st, qs;
    fxr out{};
    uint64_t ha = 0, hp = 0;
    clear();
    switch (op) {
    case MUL:
    case SQR: {
        const bool sq = op == SQR;
        const int64_t L = leps_mul(k);
        st = sq ? fp::sqr(e, out, Z.data(), a.x, L) : fp::mul(e, out, Z.data(), a.x, b.x, L);
        ha = out_hash(st, out);
        const fp::mulshape s = fp::mul_shape(a.x, sq ? a.x : b.x, L);
        qs = plan::fp_mul_query(s, sq, lim, p);
        if (qs.ok()) hp = run_plan(p, [&](const sbn4::exec &x) { return plan::fp_mul_execute(p, x, Z.data(), a.x, sq ? a.x : b.x); });
        break;
    }
    case INV: {
        const int64_t L = leps_top0(k);
        st = fp::inv(e, out, Z.data(), a.x, L);
        ha = out_hash(st, out);
        qs = plan::fp_inv_query(fp::inv_need(a.x, L), n, lim, p);
        if (qs.ok()) hp = run_plan(p, [&](const sbn4::exec &x) { return plan::fp_inv_execute(p, x, Z.data(), a.x); });
        break;
    }
    case RSQRT: {
        const int64_t L = leps_top0(k);
        st = fp::rsqrt(e, out, Z.data(), a.x, L);
        ha = out_hash(st, out);
        qs = plan::fp_rsqrt_query(fp::rsqrt_need(a.x, L), n, lim, p);
        if (qs.ok()) hp = run_plan(p, [&](const sbn4::exec &x) { return plan::fp_rsqrt_execute(p, x, Z.data(), a.x); });
        break;
    }
    case DIV: {
        const int64_t L = leps_top1(k);
        st = fp::div(e, out, Z.data(), a.x, b.x, L);
        ha = out_hash(st, out);
        qs = plan::fp_div_query(fp::div_need(a.x, b.x, L), int64_t(fp::len(b.x.ns)), lim, p);
        if (qs.ok()) hp = run_plan(p, [&](const sbn4::exec &x) { return plan::fp_div_execute(p, x, Z.data(), a.x, b.x); });
        break;
    }
    case SQRT: {
        const int64_t L = leps_top1(k);
        st = fp::sqrt(e, out, Z.data(), a.x, L);
        ha = out_hash(st, out);
        qs = plan::fp_sqrt_query(fp::sqrt_need(a.x, L), n, lim, p);
        if (qs.ok()) hp = run_plan(p, [&](const sbn4::exec &x) { return plan::fp_sqrt_execute(p, x, Z.data(), a.x); });
        break;
    }
    case CBRT: {
        const int64_t L = leps_top1(k);
        st = fp::cbrt(e, out, Z.data(), a.x, L);
        ha = out_hash(st, out);
        qs = plan::fp_cbrt_query(fp::cbrt_need(a.x, L), n, lim, p);
        if (qs.ok()) hp = run_plan(p, [&](const sbn4::exec &x) { return plan::fp_cbrt_execute(p, x, Z.data(), a.x); });
        break;
    }
    }
    std::printf("api %s k %lld n %lld : %016llx\n", opname[op], (long long)k, (long long)n, (unsigned long long)ha);
    std::printf("plan %s k %lld n %lld : %d %016llx %016llx\n", opname[op], (long long)k, (long long)n, int(qs.c),
                (unsigned long long)fnv(&p, sizeof p), (unsigned long long)hp);
}
}  // namespace

int main() {
    static sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 30;
    if (!reg.create(o).ok()) return 2;
    const sbn4::exec &e = reg.exec();
    std::vector<int64_t> ks;
    for (int64_t k = 201; k <= 1200; ++k) ks.push_back(k);
    for (int64_t k = 1200 + 1200 / 32; k <= 16384; k += k / 32) ks.push_back(k);
    for (int64_t k : ks)
        for (int op = MUL; op <= CBRT; ++op)
            for (int64_t n : {k + 2, k / 3 + 1}) point(op_t(op), k, n, e);
    for (int64_t k = 3; k <= 16384; k += k < 1200 ? 7 : k / 32)   // the short operands
        for (int op : {INV, DIV, SQRT})
            for (int64_t n : {1, 2}) point(op_t(op), k, n, e);
    return 0;
}
