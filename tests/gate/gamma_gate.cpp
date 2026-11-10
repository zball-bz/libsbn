// SPDX-License-Identifier: LGPL-3.0-or-later
// The Gamma family (special/gamma.hpp) against MPFR 4.2's values (tests/support/gamma_refs.hpp, tools/refs/gamma_refs.py):
// Gamma, 1/Gamma and log|Gamma| at 64, 256, 1024 and 4096 bits for 8 arguments (and their negatives to 1024 bits: the
// reflection, log|Gamma|'s sign), and 11 special arguments of both signs at 64 .. 2048 bits (near 0, 1, 2 and the poles,
// halves, an integer, the zeros of log|Gamma|, mid |x|: the table route and Stirling, docs/proofs/gamma-fn.md 11), each
// within 2^leps (leps = floor(log2 |f|) - p), with the context and without (one built on the frame); every call and
// every context in a frame of exactly
// its quote with a guard page after it; the limits. `extended` (config/extended.json gamma_extended): Gamma(x + 1) = x
// Gamma(x) and psi(x + 1) = psi(x) + 1/x at 16384 bits.
#include "special/gamma.hpp"
#include "api/fp.hpp"
#include "support/gamma_refs.hpp"
#include "support/gate.hpp"
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::special;

namespace {

// a frame of exactly `bytes` ending at a guard page
struct guarded_frame {
    uint8_t *mem = nullptr;
    size_t room = 0;
    frame f;
    explicit guarded_frame(uint64_t bytes) {
        const size_t page = 4096;
        room = (size_t(bytes) + page - 1) / page * page;
        mem = static_cast<uint8_t *>(mmap(nullptr, room + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(mem != MAP_FAILED && mprotect(mem + room, page, PROT_NONE) == 0);
        f = frame(mem + room - bytes, size_t(bytes));
    }
    ~guarded_frame() { munmap(mem, room + 4096); }
};

int hexval(char c) { return c <= '9' ? c - '0' : c - 'a' + 10; }
// the reference m 2^exp as an fx (limbs in v): m's bits shifted so the exponent is a multiple of 64
fx ref_fx(const gamma_refs::ref &r, std::vector<uint64_t> &v) {
    const size_t nd = std::strlen(r.m);
    std::vector<uint64_t> m((nd * 4 + 63) / 64 + 2, 0);
    for (size_t i = 0; i < nd; ++i) {   // m = m * 16 + digit
        uint64_t c = uint64_t(hexval(r.m[i]));
        for (auto &w : m) {
            const unsigned __int128 t = (unsigned __int128)w * 16 + c;
            w = uint64_t(t), c = uint64_t(t >> 64);
        }
    }
    const int64_t sh = ((r.exp % 64) + 64) % 64;   // m 2^exp = (m 2^sh) 2^(exp - sh)
    v.assign(m.size() + 1, 0);
    for (size_t i = 0; i < m.size(); ++i) {
        v[i] |= m[i] << sh;
        if (sh) v[i + 1] |= m[i] >> (64 - sh);
    }
    size_t n = v.size();
    while (n && !v[n - 1]) --n;
    const int64_t e = (r.exp - sh) / 64 + int64_t(n);
    return fx{v.data(), e, uint64_t(n) | (r.neg ? fp::sign_bit : 0)};
}
int64_t bits_of(const char *m) { return int64_t(std::strlen(m)) * 4 - (hexval(m[0]) < 8 ? (hexval(m[0]) < 4 ? (hexval(m[0]) < 2 ? 3 : 2) : 1) : 0); }

unsigned checked = 0, lows = 0;
void one(const gamma_refs::ref &r, const gamma_ctx *ctx, bool least = false) {
    uint64_t xd[3] = {r.f0, r.f1, r.a};
    int64_t xn = 3, xe = 1;
    if (!r.a) {
        xn = 2, xe = 0;
        while (xn && !xd[xn - 1]) --xn, --xe;
    }
    const fx x{xd, xe, uint64_t(xn) | (r.xneg ? fp::sign_bit : 0)};
    const int64_t lf = r.exp + bits_of(r.m) - 1;   // floor(log2 |f|)
    const int64_t leps = lf - r.p;
    const gamma_fn fn = gamma_fn(r.fn);
    const uint64_t fast = gamma_frame(x, leps, fn, ctx), low = gamma_frame_least(x, leps, fn, ctx);
    CHECK_MSG(low <= fast, "fn %d p %lld a %llu: least frame %llu above the fastest %llu", r.fn, (long long)r.p, (unsigned long long)r.a,
              (unsigned long long)low, (unsigned long long)fast);
    if (least && low >= fast) return;   // (one route here)
    const uint64_t need = least ? low : fast;
    lows += least;
    guarded_frame g(need);
    std::vector<uint64_t> z(size_t(gamma_need(x, leps, fn)) + 1, 0x5555555555555555ull);
    fxr out{0, 0};
    int sg = 0;
    const status s = gamma_call(exec{g.f}, out, z.data(), x, leps, fn, ctx, &sg);
    CHECK_MSG(s.ok(), "fn %d p %lld a %llu ctx %d: status %d", r.fn, (long long)r.p, (unsigned long long)r.a, ctx ? 1 : 0, int(s.c));
    if (!s.ok()) return;
    CHECK_MSG(g.f.peak() <= need && g.f.used() == 0, "fn %d p %lld a %llu: frame %zu over the quote %llu", r.fn, (long long)r.p,
              (unsigned long long)r.a, g.f.peak(), (unsigned long long)need);
    CHECK_MSG(z.back() == 0x5555555555555555ull, "fn %d p %lld a %llu: z beyond gamma_need", r.fn, (long long)r.p, (unsigned long long)r.a);
    CHECK_MSG(r.fn != 2 || sg == r.sign, "fn 2 p %lld a %s%llu: sign %d, MPFR %d", (long long)r.p, r.xneg ? "-" : "", (unsigned long long)r.a, sg, r.sign);
    std::vector<uint64_t> rv, dv(size_t(r.p / 64) + 16);
    const fx ref = ref_fx(r, rv);
    const fx zz{z.data(), out.e, out.ns};
    const fxr d = core::fp::sub(dv.data(), zz, ref, leps - 4);
    // |z - f| <= |d| + 2^(leps - 4) (the subtraction) + 2^(lf - p - 63) (the reference's truncation): below 2^leps when
    // |d| < 2^(leps - 1)
    bool ok = true;
    const int64_t dn = fp::len(d.ns);
    if (dn) {
        const int64_t top = 64 * d.e - __builtin_clzll(dv[size_t(dn - 1)]);   // |d| < 2^top
        ok = top <= leps - 1;
    }
    CHECK_MSG(ok, "fn %d p %lld a %llu ctx %d: off by more than 2^(leps - 1)", r.fn, (long long)r.p, (unsigned long long)r.a, ctx ? 1 : 0);
    ++checked;
}

}  // namespace

int main(int argc, char **argv) {
    const bool extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const double t0 = gate::seconds();
    if (!extended) {
        for (int64_t p : {64, 256, 1024, 2048, 4096}) {
            if ((gate::asan || gate::tsan) && p > 1024) continue;
            gamma_ctx_plan cp;
            CHECK(gamma_ctx_query(p + 64, gamma_limits{}, cp).ok());
            std::vector<uint64_t> st(size_t(cp.storage_bytes / 8) + 1);
            gamma_ctx ctx;
            {
                guarded_frame g(cp.frame_bytes);
                CHECK(gamma_ctx_execute(cp, exec{g.f}, st.data(), ctx).ok());
                CHECK_MSG(g.f.peak() <= cp.frame_bytes && g.f.used() == 0, "context p %lld: frame %zu over the quote %llu",
                          (long long)p, g.f.peak(), (unsigned long long)cp.frame_bytes);
            }
            for (const auto &r : gamma_refs::refs)
                if (r.p == p) {
                    one(r, &ctx);
                    one(r, nullptr);
                    one(r, nullptr, true);   // the low-memory route on a frame of exactly its quote (12)
                }
        }
        {   // the limits
            fxr o{0, 0};
            limb z[4];
            frame f;
            limb big[1] = {limb(1) << 61};
            CHECK(gamma_call(exec{f}, o, z, fx{big, 1, 1}, -64, gamma_fn::gamma).value == gamma_limit_x);
            gamma_ctx_plan cp;
            CHECK(gamma_ctx_query(gamma_max_p + 1, gamma_limits{}, cp).value == gamma_limit_p);
            limb m3[1] = {3};   // x = -3: a pole (1/Gamma = 0, Gamma and log|Gamma| unsupported)
            CHECK(gamma_call(exec{f}, o, z, fx{m3, 1, 1 | fp::sign_bit}, -64, gamma_fn::gamma).about == subject::domain);
            CHECK(gamma_call(exec{f}, o, z, fx{m3, 1, 1 | fp::sign_bit}, -64, gamma_fn::rgamma).ok() && !fp::len(o.ns));
            CHECK(gamma_call(exec{f}, o, z, fx{m3, 0, 0}, -64, gamma_fn::lgamma).about == subject::domain);
            for (limb v : {limb(1), limb(2)}) {   // log Gamma(1) = log Gamma(2) = 0 exactly (the integer route)
                const fx xv{&v, 1, 1};
                std::vector<uint64_t> fm(size_t(gamma_frame(xv, -200, gamma_fn::lgamma, nullptr) / 8) + 2);
                frame fz(fm.data(), fm.size() * 8);
                CHECK(gamma_call(exec{fz}, o, z, xv, -200, gamma_fn::lgamma).ok() && !fp::len(o.ns));
            }
        }
        {   // a tiny u near a pole on the table route (proof 11.3: v = 1 - u~ on its grid; exactly it overran v's room and
            // corrupted the call, the random check's x = -163 + 2^-3867 at 4096 bits): x = -163 + 2^-3904, 1/Gamma(x) =
            // -163! u (1 + O(u)) within 2^-4096 (absolute; the value about 2^-2939)
            std::vector<limb> xd(62, ~limb(0));
            xd[61] = 162;   // 162 + (1 - 2^-3904)
            const fx x{xd.data(), 1, 62 | fp::sign_bit};
            const int64_t lr = -4096;
            std::vector<uint64_t> fm(size_t(gamma_frame(x, lr, gamma_fn::rgamma, nullptr) / 8) + 2);
            frame fr(fm.data(), size_t(gamma_frame(x, lr, gamma_fn::rgamma, nullptr)));
            std::vector<limb> z(size_t(gamma_need(x, lr, gamma_fn::rgamma)) + 1);
            fxr o{0, 0};
            CHECK(gamma_call(exec{fr}, o, z.data(), x, lr, gamma_fn::rgamma).ok());
            limb f[20] = {1};
            size_t fn = 1;
            for (limb k = 2; k <= 163; ++k)
                if (const limb c = core::mul_1(f, f, fn, k)) f[fn++] = c;
            limb dz[96];
            const fxr d = core::fp::add(dz, fx{z.data(), o.e, o.ns}, fx{f, int64_t(fn) - 61, fn}, lr - 8);   // z + 163! 2^-3904
            CHECK_MSG(fp::len(o.ns) && (!fp::len(d.ns) || 64 * d.e <= lr), "1/Gamma(-163 + 2^-3904): off by 2^%lld",
                      (long long)(64 * d.e));
        }
        {   // exact factorials (proof 15.2): Gamma(n) on 2^-64 is (n - 1)! exactly; against single-limb steps to n = 3000,
            // and Gamma(n + 1) = n Gamma(n) across the prime table's end (2^16) and above (the sieve's bitmap), each on a
            // frame of exactly its quote
            auto exact = [&](uint64_t n, std::vector<limb> &v) {
                limb nv = n;
                const fx x{&nv, 1, 1};
                const uint64_t q = gamma_frame(x, -64, gamma_fn::gamma, nullptr);
                std::vector<uint64_t> fm(size_t(q / 8) + 2);
                frame fr(fm.data(), size_t(q));
                std::vector<limb> z(size_t(gamma_need(x, -64, gamma_fn::gamma)) + 1);
                fxr o{0, 0};
                const bool ok = gamma_call(exec{fr}, o, z.data(), x, -64, gamma_fn::gamma).ok() && fr.peak() <= q &&
                                o.e >= fp::len(o.ns);
                v.assign(size_t(o.e - fp::len(o.ns)), 0);   // (the zero limbs below)
                v.insert(v.end(), z.begin(), z.begin() + fp::len(o.ns));
                return ok;
            };
            std::vector<limb> f{1}, g, h;
            uint64_t k = 1;
            for (uint64_t n : {1, 2, 3, 25, 26, 27, 63, 64, 65, 100, 255, 1000, 2376, 2500, 3000}) {
                for (; k + 1 < n; ++k)   // f = k! up to (n - 1)!
                    if (const limb c = core::mul_1(f.data(), f.data(), f.size(), k + 1)) f.push_back(c);
                CHECK_MSG(exact(n, g) && g == f, "Gamma(%llu) is not (n - 1)!", (unsigned long long)n);
            }
            for (uint64_t n : {4095, 65535, 65536, 65537, 100000, 300001}) {
                CHECK(exact(n, g) && exact(n + 1, h));
                if (const limb c = core::mul_1(g.data(), g.data(), g.size(), n)) g.push_back(c);
                CHECK_MSG(g == h, "Gamma(%llu + 1) != %llu Gamma(%llu)", (unsigned long long)n, (unsigned long long)n,
                          (unsigned long long)n);
            }
        }
        std::printf("gamma_gate: %u values against MPFR (%u by the low-memory route), %.2f s\n", checked, lows, gate::seconds() - t0);
        return gate::finish("gamma_gate");
    }
    // extended: the recurrences at 16384 bits
    {
        const int64_t p = 16384;
        gamma_ctx_plan cp;
        CHECK(gamma_ctx_query(p + 64, gamma_limits{}, cp).ok());
        std::vector<uint64_t> st(size_t(cp.storage_bytes / 8) + 1), fm(size_t(cp.frame_bytes / 8) + 1024);
        gamma_ctx ctx;
        frame cf(fm.data(), size_t(cp.frame_bytes));
        CHECK(gamma_ctx_execute(cp, exec{cf}, st.data(), ctx).ok());
        unsigned n = 0;
        for (uint64_t a : {1ull, 7ull, 50ull, 3000ull}) {
            uint64_t xd[3] = {0x0123456789abcdefull ^ a, 0xfedcba9876543210ull ^ (a << 7), a}, x1d[3] = {xd[0], xd[1], a + 1};
            const fx x{xd, 1, 3}, x1{x1d, 1, 3};
            // Gamma(x + 1) and x Gamma(x), both within 2^(lf - p): relative leps (each call on a frame of its quote)
            std::vector<uint64_t> fmm;
            auto val = [&](const fx &v, gamma_fn fn, int64_t leps, std::vector<uint64_t> &z) {
                z.assign(size_t(gamma_need(v, leps, fn)) + 1, 0);
                fmm.assign(size_t(gamma_frame(v, leps, fn, &ctx) / 8) + 16, 0);
                frame f(fmm.data(), fmm.size() * 8);
                fxr o{0, 0};
                CHECK(gamma_call(exec{f}, o, z.data(), v, leps, fn, &ctx).ok());
                return fx{z.data(), o.e, o.ns};
            };
            std::vector<uint64_t> em(1 << 16);
            frame ef(em.data(), em.size() * 8);
            const exec e{ef};
            std::vector<uint64_t> za, zb, zc, zd(size_t(p / 64) + 16);
            const double lg1 = std::lgamma(double(a) + 1.5) / 0.6931471805599453;
            const int64_t leps = int64_t(lg1) - p;
            const fx g1 = val(x1, gamma_fn::gamma, leps, za);
            const fx g0 = val(x, gamma_fn::gamma, leps - 16 - 64, zb);
            zc.assign(size_t(p / 64) + 16, 0);
            fxr pr{0, 0};
            CHECK(fp::mul(e, pr, zc.data(), x, g0, leps - 4).ok());
            const fxr d = core::fp::sub(zd.data(), g1, fx{zc.data(), pr.e, pr.ns}, leps);
            CHECK_MSG(!fp::len(d.ns) || 64 * d.e - __builtin_clzll(zd[size_t(fp::len(d.ns) - 1)]) <= leps + 2,
                      "Gamma(x + 1) and x Gamma(x) differ at a = %llu", (unsigned long long)a);
            ++n;
            {   // psi(x + 1) = psi(x) + 1/x on 2^-p (Stirling, the context's coefficients times 2k - 1)
                const int64_t lp = -p;
                std::vector<uint64_t> pa, pb, pc(size_t(p / 64) + 16), pd(size_t(p / 64) + 16), pe(size_t(p / 64) + 16);
                const fx q1 = val(x1, gamma_fn::digamma, lp - 4, pa), q0 = val(x, gamma_fn::digamma, lp - 4, pb);
                limb one = 1;
                fxr ri{0, 0};
                CHECK(fp::div(e, ri, pc.data(), fx{&one, 1, 1}, x, lp - 4).ok());
                const fxr s1 = core::fp::sub(pd.data(), q1, q0, lp - 4);
                const fxr s2 = core::fp::sub(pe.data(), fx{pd.data(), s1.e, s1.ns}, fx{pc.data(), ri.e, ri.ns}, lp - 4);
                CHECK_MSG(!fp::len(s2.ns) || 64 * s2.e - __builtin_clzll(pe[size_t(fp::len(s2.ns) - 1)]) <= lp,
                          "psi(x + 1) and psi(x) + 1/x differ at a = %llu", (unsigned long long)a);
                ++n;
            }
        }
        std::printf("gamma_extended: %u recurrences at %lld bits, %.2f s\n", n, (long long)p, gate::seconds() - t0);
    }
    return gate::finish("gamma_extended");
}
