// Scratch probe (dedup of the burst engine): hashes of the planned transcendental functions' results on one rank and on
// teams of 2 and 4, with and without bases; linked against the old and the new archive, the lines must be equal.
#include "api/fp.hpp"
#include "region/region.hpp"
#include "series/exp_basis.hpp"
#include "series/trig_basis.hpp"
#include "team/team.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <string>
#include <vector>

namespace {
using sbn4::fp::fx;
using sbn4::fp::fxr;
using sbn4::fp::limb;
namespace pl = sbn4::plan;

uint64_t rs = 0x9e3779b97f4a7c15ull;
uint64_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return rs;
}
sbn4::region reg;
sbn4::team *team_t = nullptr;
std::vector<uint8_t> team_store;
uint8_t *mem_p = nullptr;
constexpr size_t mem_n = size_t(3) << 30;

struct inp {
    std::vector<limb> d, d2;
    fx x, y;
};
// x = (top, random limbs below) B^(e - n); sign
inp mk(int64_t n, int64_t e, limb top, bool neg, limb top2 = 0) {
    inp r;
    r.d.resize(size_t(n));
    for (auto &w : r.d) w = rnd();
    r.d[size_t(n - 1)] = top ? top : (r.d[size_t(n - 1)] | (limb(1) << 63));
    r.x = fx{r.d.data(), e, uint64_t(n) | (neg ? sbn4::fp::sign_bit : 0)};
    r.d2.resize(size_t(n));
    for (auto &w : r.d2) w = rnd();
    r.d2[size_t(n - 1)] = top2 ? top2 : (r.d2[size_t(n - 1)] | (limb(1) << 63));
    r.y = fx{r.d2.data(), 0, uint64_t(n)};
    return r;
}

uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

struct exp_slot {
    int64_t k = 0;
    void *blk = nullptr;
    pl::fp_exp_basis v{};
} eb;
struct trig_slot {
    int64_t k = 0;
    void *blk = nullptr;
    pl::fp_trig_basis v{};
} tb;
void ensure(int64_t k) {
    if (eb.k != k) {
        std::free(eb.blk);
        sbn4::series::exp_basis_plan p;
        if (!sbn4::series::exp_basis_query(13, k, {0, 1}, p).ok()) std::abort();
        eb.blk = std::aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
        sbn4::series::exp_basis_build(p, reg.exec(), eb.blk);
        if (!pl::fp_exp_basis_open(eb.blk, p.bytes, eb.v).ok()) std::abort();
        eb.k = k;
    }
    if (tb.k != k) {
        std::free(tb.blk);
        sbn4::series::trig_basis_plan p;
        if (!sbn4::series::trig_basis_query(32, k, {0, 1}, p).ok()) std::abort();
        tb.blk = std::aligned_alloc(64, (p.bytes + 63) & ~uint64_t(63));
        sbn4::series::trig_basis_build(p, reg.exec(), tb.blk);
        if (!pl::fp_trig_basis_open(tb.blk, p.bytes, tb.v).ok()) std::abort();
        tb.k = k;
    }
}

enum F { EXP, EXPM1, LOG, LOG1P, SIN, COS, TAN, ATAN, ASIN, ACOS, ATAN2, SINH, COSH, TANH, ASINH, ACOSH, ATANH, NF };
const char *names[] = {"exp", "expm1", "log", "log1p", "sin", "cos", "tan", "atan", "asin", "acos", "atan2",
                       "sinh", "cosh", "tanh", "asinh", "acosh", "atanh"};
int64_t top_of(F f, const inp &a) {
    switch (f) {
    case EXP: return sbn4::fp::exp_top(a.x);
    case EXPM1: return sbn4::fp::expm1_top(a.x);
    case LOG: return sbn4::fp::log_top(a.x);
    case LOG1P: return sbn4::fp::log1p_top(a.x);
    case SIN: return sbn4::fp::sin_top(a.x);
    case COS: return sbn4::fp::cos_top(a.x);
    case TAN: return sbn4_fp_tan_top(&a.x, nullptr);
    case ATAN: return sbn4::fp::atan_top(a.x);
    case ASIN: return sbn4::fp::asin_top(a.x);
    case ACOS: return sbn4::fp::acos_top(a.x);
    case ATAN2: return sbn4::fp::atan2_top(a.y, a.x);
    case SINH: return sbn4::fp::sinh_top(a.x);
    case COSH: return sbn4::fp::cosh_top(a.x);
    case TANH: return sbn4::fp::tanh_top(a.x);
    case ASINH: return sbn4::fp::asinh_top(a.x);
    case ACOSH: return sbn4::fp::acosh_top(a.x);
    default: return sbn4::fp::atanh_top(a.x);
    }
}
// one call on width w (1: one rank), basis or not; the result's hash (or a marker of failure)
uint64_t call(F f, const inp &a, int64_t k, unsigned w, bool basis, uint64_t h) {
    const int64_t leps = 64 * (top_of(f, a) - k) + 2 + int64_t(rnd() % 64);
    std::vector<limb> z(size_t(k) + 64, 0);
    fxr r{};
    sbn4::frame fr(mem_p, mem_n);
    const sbn4::exec e = w <= 1 ? reg.exec() : sbn4::exec{fr, sbn4::team_view{team_t, 0, w}};
    const auto &tu = pl::default_tuning();
    const pl::fp_exp_basis *xb = basis ? &eb.v : nullptr;
    const pl::fp_trig_basis *tbp = basis ? &tb.v : nullptr;
    sbn4::status st;
    switch (f) {
    case EXP: case EXPM1: st = pl::fp_exp_fresh(e, r, z.data(), a.x, leps, f == EXPM1, tu, xb); break;
    case LOG: case LOG1P: st = pl::fp_log_fresh(e, r, z.data(), a.x, leps, f == LOG1P, tu, xb); break;
    case SIN: st = pl::fp_trig_fresh(e, r, z.data(), a.x, leps, pl::fp_trig_fn::sin, tu, tbp); break;
    case COS: st = pl::fp_trig_fresh(e, r, z.data(), a.x, leps, pl::fp_trig_fn::cos, tu, tbp); break;
    case TAN: st = pl::fp_trig_fresh(e, r, z.data(), a.x, leps, pl::fp_trig_fn::tan, tu, tbp); break;
    case ATAN: st = pl::fp_trig_fresh(e, r, z.data(), a.x, leps, pl::fp_trig_fn::atan, tu, tbp); break;
    case ASIN: st = pl::fp_trig_fresh(e, r, z.data(), a.x, leps, pl::fp_trig_fn::asin, tu, tbp); break;
    case ACOS: st = pl::fp_trig_fresh(e, r, z.data(), a.x, leps, pl::fp_trig_fn::acos, tu, tbp); break;
    case ATAN2: st = pl::fp_atan2_fresh(e, r, z.data(), a.y, a.x, leps, tu, tbp); break;
    default: {
        const pl::fp_hyp_fn hf[] = {pl::fp_hyp_fn::sinh, pl::fp_hyp_fn::cosh, pl::fp_hyp_fn::tanh,
                                    pl::fp_hyp_fn::asinh, pl::fp_hyp_fn::acosh, pl::fp_hyp_fn::atanh};
        st = pl::fp_hyp_fresh(e, r, z.data(), a.x, leps, hf[f - SINH], tu, xb);
    }
    }
    if (!st.ok()) {
        std::fprintf(stderr, "fail %s k %lld w %u basis %d: code %d\n", names[f], (long long)k, w, int(basis), int(st.c));
        const uint64_t m = 0xdead0000u + uint64_t(st.c);
        return fnv(h, &m, 8);
    }
    h = fnv(h, &r.e, 8);
    h = fnv(h, &r.ns, 8);
    return fnv(h, z.data(), size_t(sbn4::fp::len(r.ns)) * 8);
}
// the inputs of f at k
std::vector<inp> inputs(F f, int64_t k) {
    const int64_t n = k + 2;
    std::vector<inp> v;
    switch (f) {
    case EXP: case EXPM1:
        v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 1, 7, false)), v.push_back(mk(n, 1, 1234, true));
        v.push_back(mk(n, -3, 0, false));
        break;
    case LOG:
        v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 1, 1, false)), v.push_back(mk(n, 2, 12345, false));
        break;
    case LOG1P: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, -2, 0, true)), v.push_back(mk(n, 1, 3, false)); break;
    case SIN: case COS: case TAN: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 1, 777, true)); break;
    case ATAN: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 1, 1000, false)), v.push_back(mk(n, -1, 0, true)); break;
    case ASIN: case ACOS: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 0, 0, true)); break;
    case ATAN2: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 0, 0, true)); break;
    case SINH: case COSH: case TANH: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 1, 3, true)); break;
    case ASINH: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 1, 900, true)); break;
    case ACOSH: v.push_back(mk(n, 1, 1, false)), v.push_back(mk(n, 1, 5, false)); break;
    default: v.push_back(mk(n, 0, 0, false)), v.push_back(mk(n, 0, 0, true)); break;
    }
    return v;
}
}  // namespace

// the plans' quotes (frame bytes) for k 505 .. 40000 and widths 1 .. 16, with and without bases: one hash a family
int quotes() {
    uint64_t he = 0xcbf29ce484222325ull, hl = he, ht = he, hh = he;
    for (int64_t k = 505; k <= 40000; k += 37)
        for (unsigned w : {1u, 2u, 3u, 4u, 5u, 8u, 12u, 16u}) {
            const pl::mul_limits lim{0, w};
            for (bool m1 : {false, true}) {
                pl::fp_exp_plan p;
                const auto s1 = pl::fp_exp_query(k, m1, lim, p);
                uint64_t v[2] = {uint64_t(s1.c), s1.ok() ? p.frame_bytes : 0};
                he = fnv(he, v, 16);
                pl::fp_log_plan q;
                const auto s2 = pl::fp_log_query(k, m1, lim, q);
                v[0] = uint64_t(s2.c), v[1] = s2.ok() ? q.frame_bytes : 0;
                hl = fnv(hl, v, 16);
            }
            for (int f = 0; f < 7; ++f) {
                pl::fp_trig_plan p;
                const auto s3 = pl::fp_trig_query(k, pl::fp_trig_fn(f), lim, p);
                uint64_t v[2] = {uint64_t(s3.c), s3.ok() ? p.frame_bytes : 0};
                ht = fnv(ht, v, 16);
            }
            for (int f = 0; f < 6; ++f) {
                pl::fp_hyp_plan p;
                const auto s4 = pl::fp_hyp_query(k, pl::fp_hyp_fn(f), lim, p);
                uint64_t v[2] = {uint64_t(s4.c), s4.ok() ? p.frame_bytes : 0};
                hh = fnv(hh, v, 16);
            }
        }
    std::printf("quotes exp %016llx log %016llx trig %016llx hyp %016llx\n", (unsigned long long)he, (unsigned long long)hl,
                (unsigned long long)ht, (unsigned long long)hh);
    return 0;
}

int main(int argc, char **argv) {
    const char *only = argc > 1 ? argv[1] : nullptr;
    if (only && !std::strcmp(only, "quotes")) return quotes();
    sbn4::region_options ro;
    ro.bytes = uint64_t(1) << 32;
    if (!reg.create(ro).ok()) return std::puts("region"), 1;
    mem_p = static_cast<uint8_t *>(mmap(nullptr, mem_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (mem_p == MAP_FAILED) return 1;
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof set, &set) == 0)
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
    if (cpus.size() < 4) return std::puts("need 4 cpus"), 1;
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);
    sbn4::team_options o;
    o.cpus = cpus.data();
    o.width = 4;
    team_store.resize(sbn4::team_storage_bytes(o));
    if (!sbn4::team_prepare(&team_t, o, team_store.data(), team_store.size()).ok()) return 1;
    const int64_t ks[] = {600, 1400, 3000, 4500, 9000};
    uint64_t all = 0xcbf29ce484222325ull;
    for (int f = 0; f < NF; ++f) {
        if (only && std::strcmp(only, names[f])) continue;
        for (int b = 0; b < 2; ++b)
            for (unsigned w : {1u, 2u, 4u}) {
                uint64_t h = 0xcbf29ce484222325ull;
                rs = 0x9e3779b97f4a7c15ull + uint64_t(f) * 977;
                for (int64_t k : ks) {
                    if (b) ensure(k);
                    for (const inp &a : inputs(F(f), k)) h = call(F(f), a, k, w, b, h);
                }
                std::printf("%-6s basis %d w %u  %016llx\n", names[f], b, w, (unsigned long long)h);
                std::fflush(stdout);
                all = fnv(all, &h, 8);
            }
    }
    std::printf("all %016llx\n", (unsigned long long)all);
    return 0;
}
