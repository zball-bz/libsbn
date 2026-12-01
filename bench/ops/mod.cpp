// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 modular arithmetic and number-theory adapter for the bh perfrun-v2 driver protocol (bench/perf):
// operations on operands/moduli of `limbs` limbs (request n), protocol fresh_operation (every timed call is one
// complete library call):
//   powmod            r = a^e mod m         v4.powmod, gmp.powmod, flint.powmod
//   invmod            r = a^-1 mod m        v4.invmod, gmp.invmod, flint.invmod
//   batch_inv         32 inverses mod m     v4.batch_inv, gmp.batch_inv
//   is_prime          primality on prime n  v4.is_prime, flint.is_prime, gmp.is_prime
//   is_perfect_power  perfect-power test    v4.is_perfect_power, gmp.is_perfect_power, flint.is_perfect_power
//   sqrtmod           r^2 == a mod p        v4.sqrtmod, flint.sqrtmod
//
// Mathematical output checks (oracle "residue"; zero GMP oracle):
//   powmod:           reference r0 certified by split-exponent homomorphism a^e1 * a^e2 == a^(e1+e2) mod m via
//                     sbn4::mul + sbn4::divrem; each sample compares r == r0 limb by limb
//   invmod:           reference r0 certified by (a * r0) % m == 1 via sbn4::mul + sbn4::divrem; sample checks r == r0
//   batch_inv:        each r0[i] certified by (in[i] * r0[i]) % m == 1; sample checks all 32 inverses == r0[i]
//   is_prime:         every prime certified by Fermat check 2^(p-1) == 1 mod p; sample checks prime verdict
//   is_perfect_power: reference certified by base^exp == n when true; sample checks boolean agreement
//   sqrtmod:          every sample checks r < p and (r^2) % p == a directly via sbn4::sqr + sbn4::divrem
#include "../perf/perf.hpp"
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "api/mod.hpp"
#include "api/mul.hpp"
#include "mod_comp.hpp"
#include "nt/word.hpp"
#include "plan/div.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/sqrt.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace perf {

namespace {

constexpr uint64_t region_bytes = uint64_t(2) << 30;
constexpr size_t batch_inv_count = 32;

enum class Op { powmod, invmod, batch_inv, is_prime, is_perfect_power, sqrtmod };
enum class ImplKind { none, v4, gmp, flint };

Op op_of(const std::string &s) {
    if (s == "powmod") return Op::powmod;
    if (s == "invmod") return Op::invmod;
    if (s == "batch_inv") return Op::batch_inv;
    if (s == "is_prime") return Op::is_prime;
    if (s == "sqrtmod") return Op::sqrtmod;
    return Op::is_perfect_power;
}

size_t strip_words(const U *w, size_t n) {
    while (n && w[n - 1] == 0) --n;
    return n;
}

int cmp_words(const U *a, size_t na, const U *b, size_t nb) {
    na = strip_words(a, na), nb = strip_words(b, nb);
    if (na != nb) return na < nb ? -1 : 1;
    for (size_t i = na; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

U mod1_words(const U *a, size_t na, U d) {
    unsigned __int128 rem = 0;
    for (size_t i = na; i-- > 0;) rem = ((rem << 64) | a[i]) % d;
    return U(rem);
}

void mul_mod_cert(const sbn4::exec &ex, U *out, size_t &out_n, const U *a, size_t na, const U *b, size_t nb,
                  const U *m, size_t nm) {
    na = strip_words(a, na), nb = strip_words(b, nb);
    if (!na || !nb) {
        out_n = 0;
        return;
    }
    std::vector<U> prod(na + nb, 0);
    if (!sbn4::mul(ex, prod.data(), a, na, b, nb).ok()) fail("mod cert mul");
    size_t pn = strip_words(prod.data(), prod.size());
    if (cmp_words(prod.data(), pn, m, nm) < 0) {
        std::memcpy(out, prod.data(), pn * sizeof(U));
        out_n = pn;
        return;
    }
    std::vector<U> q(pn - nm + 1, 0), rem(nm, 0);
    if (!sbn4::divrem(ex, q.data(), rem.data(), prod.data(), pn, m, nm).ok()) fail("mod cert divrem");
    out_n = strip_words(rem.data(), nm);
    if (out_n) std::memcpy(out, rem.data(), out_n * sizeof(U));
}

// Fast sieve table of odd primes up to 32768 for prime generation in initialize().
const std::vector<uint32_t> &small_sieve_primes() {
    static const std::vector<uint32_t> primes = [] {
        constexpr uint32_t limit = 32768;
        std::vector<uint8_t> comp(limit + 1, 0);
        std::vector<uint32_t> ps;
        for (uint32_t p = 3; p <= limit; p += 2) {
            if (!comp[p]) {
                ps.push_back(p);
                for (uint32_t m = p * p; m <= limit; m += 2 * p) comp[m] = 1;
            }
        }
        return ps;
    }();
    return primes;
}

void generate_n_limb_prime(const sbn4::exec &ex, Rng &rng, size_t n, U *out) {
    for (size_t i = 0; i < n; ++i) out[i] = rng.next();
    out[n - 1] |= U(1) << 63;
    out[0] |= 1;
    if (n == 1) {
        while (true) {
            if (sbn4::nt::is_prime_word(out[0])) return;
            out[0] = (out[0] + 2) | (U(1) << 63) | 1;
        }
    }
    const auto &ps = small_sieve_primes();
    constexpr size_t win = 16384;
    std::vector<uint8_t> comp(win, 0);
    std::vector<U> cand(n, 0);
    std::vector<U> two(n, 0);
    two[0] = 2;
    for (;;) {
        std::fill(comp.begin(), comp.end(), 0);
        for (uint32_t q : ps) {
            const uint32_t r = uint32_t(mod1_words(out, n, q));
            // r + 2*k == 0 (mod q) => 2*k == (q - r) % q
            uint32_t rem = (r == 0) ? 0u : (q - r);
            uint32_t k0 = (rem & 1u) ? ((rem + q) >> 1) : (rem >> 1);
            for (size_t k = k0; k < win; k += q) comp[k] = 1;
        }
        for (size_t k = 0; k < win; ++k) {
            if (comp[k]) continue;
            std::memcpy(cand.data(), out, n * sizeof(U));
            const U inc = U(2 * k);
            const U prev = cand[0];
            cand[0] += inc;
            if (cand[0] < prev) {
                for (size_t i = 1; i < n && ++cand[i] == 0; ++i) {}
            }
            bool is_p = false;
            if (!sbn4::is_prime(ex, is_p, nullptr, cand.data(), n).ok()) fail("prime gen is_prime");
            if (is_p) {
                std::memcpy(out, cand.data(), n * sizeof(U));
                return;
            }
        }
        // Advance start by 2 * win
        const U inc = U(2 * win);
        const U prev = out[0];
        out[0] += inc;
        if (out[0] < prev) {
            for (size_t i = 1; i < n && ++out[i] == 0; ++i) {}
        }
        out[n - 1] |= U(1) << 63;
    }
}

void generate_coprime_lt_m(const sbn4::exec &ex, Rng &rng, const U *m, size_t n, U *a_out) {
    for (size_t i = 0; i < n; ++i) a_out[i] = rng.next();
    // Ensure a < m while keeping most random bits
    if (cmp_words(a_out, n, m, n) >= 0) {
        a_out[n - 1] = m[n - 1] >> 1;
    }
    if (strip_words(a_out, n) == 0) a_out[0] = 3;
    std::vector<U> g(n, 0);
    size_t gn = 0;
    for (;;) {
        if (!sbn4::gcd(ex, g.data(), gn, a_out, n, m, n).ok()) fail("coprime gen gcd");
        if (gn == 1 && g[0] == 1) return;
        const U prev = a_out[0];
        a_out[0] += 1;
        if (a_out[0] < prev) {
            for (size_t i = 1; i < n && ++a_out[i] == 0; ++i) {}
        }
        if (cmp_words(a_out, n, m, n) >= 0) {
            std::memset(a_out, 0, n * sizeof(U));
            a_out[0] = 3;
        }
    }
}

void generate_random_lt_m(Rng &rng, const U *m, size_t n, U *a_out) {
    for (size_t i = 0; i < n; ++i) a_out[i] = rng.next();
    if (cmp_words(a_out, n, m, n) >= 0) a_out[n - 1] = m[n - 1] >> 1;
    if (strip_words(a_out, n) == 0) a_out[0] = 2;
}

const char *v4_algo_name(Op op, size_t n) {
    switch (op) {
    case Op::powmod:
        return n == 1 ? "mont64" : n == 2 ? "mont2_adx" : n <= 12 ? "small_mont_cios" : n <= 16 ? "small_mont_u52_redc"
               : n < 28 ? "big_mont_mul" : n < 384 ? "big_mont_mulhigh" : "big_mont_spectrum";
    case Op::invmod:
        return n == 1 ? "invmod_u64" : n == 2 ? "pornin_u128" : n <= 112 ? "gcdext_lehmer" : "gcdext_hgcd";
    case Op::batch_inv:
        return n <= 16 ? "small_mont_trick" : "big_mont_trick";
    case Op::is_prime:
        return n == 1 ? "bpsw_word" : n <= 16 ? "bpsw_small_mont" : "bpsw_big_mont";
    case Op::is_perfect_power:
        return n <= 2 ? "pp_u128" : "pp_newton";
    case Op::sqrtmod:
        return n == 1 ? "sqrtmod_u64" : n <= 16 ? "sqrtmod_small_mont" : "sqrtmod_big_mont";
    }
    return "v4";
}

uint64_t query_v4_storage(Op op, size_t n, bool &supported) {
    using namespace sbn4::plan;
    supported = true;
    const mul_limits lim{region_bytes, 1};
    switch (op) {
    case Op::powmod: {
        if (n <= 16) return 0;
        mul_plan mp{};
        div_plan dp{};
        if (!mul_query(n, n, false, lim, mp).ok() || !div_query(2 * n + 1, n, residue_want::remainder, lim, dp).ok()) {
            supported = false;
            return 0;
        }
        return uint64_t(80) * n * 8 + std::max(mp.frame_bytes, dp.frame_bytes);
    }
    case Op::invmod: {
        if (n <= gcdext_small_max) return 0;
        gcd_plan gp{};
        if (!gcdext_query(n, n, gcdext_x, lim, gp).ok()) {
            supported = false;
            return 0;
        }
        return gp.frame_bytes + 4 * ((n + 2) * 8 + 64);
    }
    case Op::batch_inv: {
        if (n <= 16) return 0;
        mul_plan mp{};
        gcd_plan gp{};
        if (!mul_query(n, n, false, lim, mp).ok() || !gcdext_query(n, n, gcdext_x, lim, gp).ok()) {
            supported = false;
            return 0;
        }
        return (batch_inv_count + 11) * n * 8 + std::max(mp.frame_bytes, gp.frame_bytes);
    }
    case Op::is_prime: {
        if (n <= 16) return 0;
        mul_plan mp{};
        sqrt_plan sp{};
        gcd_plan gp{};
        if (!mul_query(n, n, false, lim, mp).ok() || !sqrt_query(n, root_want::remainder, lim, sp).ok() ||
            (n >= gcd_hgcd_min && !jacobi_query(n, n, lim, gp).ok())) {
            supported = false;
            return 0;
        }
        return 30 * n * 8 + std::max({mp.frame_bytes, sp.frame_bytes, gp.frame_bytes});
    }
    case Op::is_perfect_power: {
        if (n <= 2) return 0;
        mul_plan mp{};
        sqrt_plan sp{};
        if (!mul_query(n, n, false, lim, mp).ok() || !sqrt_query(n, root_want::remainder, lim, sp).ok()) {
            supported = false;
            return 0;
        }
        return 20 * n * 8 + std::max(mp.frame_bytes, sp.frame_bytes);
    }
    case Op::sqrtmod: {
        if (n <= 16) return 0;
        mul_plan mp{};
        gcd_plan gp{};
        if (!mul_query(n, n, false, lim, mp).ok() || (n >= gcd_hgcd_min && !jacobi_query(n, n, lim, gp).ok())) {
            supported = false;
            return 0;
        }
        return 60 * n * 8 + std::max(mp.frame_bytes, gp.frame_bytes);
    }
    }
    return 0;
}

struct ModValue {
    Buffer a, e, m, r, r0, batch_in, batch_out, batch_r0;
    size_t an = 0, rn = 0, r0n = 0;
    bool res_bool = false, ref_bool = false;
    bool all_inv = false;
    size_t bad_index = 0;
    U ah = 0, mh = 0;
    std::optional<GmpModSlot> gmp;
    std::optional<FlintModSlot> flint;

    ModValue(size_t n, Op op, bool need_gmp, bool need_flint)
        : a(n * 8),
          e((op == Op::powmod ? n : 1) * 8),
          m(n * 8),
          r(n * 8),
          r0(n * 8),
          batch_in((op == Op::batch_inv ? batch_inv_count * n : 1) * 8),
          batch_out((op == Op::batch_inv ? batch_inv_count * n : 1) * 8),
          batch_r0((op == Op::batch_inv ? batch_inv_count * n : 1) * 8) {
        if (need_gmp) gmp.emplace(op == Op::batch_inv ? batch_inv_count : 0);
        if (need_flint) flint.emplace();
    }
};

struct Mod : Case {
    const size_t n;
    const Op op;
    bool need_gmp = false, need_flint = false;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<ModValue> values;
    size_t cursor = 0;
    ImplKind active = ImplKind::none;

    ModValue &next() {
        ModValue &v = values[cursor];
        cursor = cursor + 1 == values.size() ? 0 : cursor + 1;
        return v;
    }

    static void b_v4_powmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            ModValue &v = c.next();
            const sbn4::status s =
                sbn4::powmod(*c.ex, v.r.words(), v.rn, v.a.words(), v.an, v.e.words(), c.n, v.m.words(), c.n);
            if (!s.ok()) fail("v4.powmod refused", s.needed, s.limit);
        }
    }
    static void b_gmp_powmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::gmp;
        for (size_t i = 0; i < calls; ++i) gmp_run_powmod(*c.next().gmp);
    }
    static void b_flint_powmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_run_powmod(*c.next().flint);
    }

    static void b_v4_invmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            ModValue &v = c.next();
            const sbn4::status s =
                sbn4::invmod(*c.ex, v.r.words(), v.rn, v.res_bool, v.a.words(), v.an, v.m.words(), c.n);
            if (!s.ok()) fail("v4.invmod refused", s.needed, s.limit);
        }
    }
    static void b_gmp_invmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::gmp;
        for (size_t i = 0; i < calls; ++i) gmp_run_invmod(*c.next().gmp);
    }
    static void b_flint_invmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_run_invmod(*c.next().flint);
    }

    static void b_v4_batch_inv(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            ModValue &v = c.next();
            const sbn4::status s = sbn4::batch_inv(*c.ex, v.batch_out.words(), v.batch_in.words(), batch_inv_count,
                                                   v.m.words(), c.n, v.all_inv, v.bad_index);
            if (!s.ok()) fail("v4.batch_inv refused", s.needed, s.limit);
        }
    }
    static void b_gmp_batch_inv(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::gmp;
        for (size_t i = 0; i < calls; ++i) gmp_run_batch_inv(*c.next().gmp);
    }

    static void b_v4_is_prime(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            ModValue &v = c.next();
            const sbn4::status s = sbn4::is_prime(*c.ex, v.res_bool, nullptr, v.m.words(), c.n);
            if (!s.ok()) fail("v4.is_prime refused", s.needed, s.limit);
        }
    }
    static void b_gmp_is_prime(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::gmp;
        for (size_t i = 0; i < calls; ++i) gmp_run_is_prime(*c.next().gmp);
    }
    static void b_flint_is_prime(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_run_is_prime(*c.next().flint);
    }

    static void b_v4_is_pp(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            ModValue &v = c.next();
            const sbn4::status s = sbn4::is_perfect_power(*c.ex, v.res_bool, nullptr, nullptr, nullptr, v.m.words(), c.n);
            if (!s.ok()) fail("v4.is_perfect_power refused", s.needed, s.limit);
        }
    }
    static void b_gmp_is_pp(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::gmp;
        for (size_t i = 0; i < calls; ++i) gmp_run_is_perfect_power(*c.next().gmp);
    }
    static void b_flint_is_pp(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_run_is_perfect_power(*c.next().flint);
    }

    static void b_v4_sqrtmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            ModValue &v = c.next();
            const sbn4::status s =
                sbn4::sqrtmod(*c.ex, v.r.words(), v.rn, v.res_bool, v.a.words(), v.an, v.m.words(), c.n);
            if (!s.ok()) fail("v4.sqrtmod refused", s.needed, s.limit);
        }
    }
    static void b_flint_sqrtmod(void *p, size_t calls) {
        auto &c = *static_cast<Mod *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_run_sqrtmod(*c.next().flint);
    }

    explicit Mod(const Request &r) : Case(r), n(r.n), op(op_of(r.operation)) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            a.output = (op == Op::is_prime || op == Op::is_perfect_power) ? 8
                       : (op == Op::batch_inv ? batch_inv_count * n * 8 : n * 8);

            auto set_v4 = [&](Batch b) {
                bool sup = true;
                const uint64_t storage = query_v4_storage(op, n, sup);
                if (!sup) {
                    a.status = "unsupported";
                    a.reason = "query refused within the driver's region";
                    return;
                }
                j.batch = b;
                a.storage = storage;
                a.allocation_free = true;
                a.geometry = "{\"algorithm\":" + quote(v4_algo_name(op, n)) + ",\"frame_bytes\":" +
                             std::to_string(storage) + "}";
            };
            auto set_gmp = [&](Batch b, const char *fn_name) {
                need_gmp = true;
                j.batch = b;
                a.allocation_free = false;
                a.geometry = "{\"algorithm\":" + quote(fn_name) + ",\"version\":" + quote(gmp_version_string()) + "}";
            };
            auto set_flint = [&](Batch b, const char *fn_name) {
                need_flint = true;
                j.batch = b;
                a.allocation_free = false;
                a.geometry = "{\"algorithm\":" + quote(fn_name) + ",\"version\":" + quote(flint_version_string()) + "}";
            };

            if (op == Op::powmod) {
                if (sel.name == "v4.powmod") set_v4(b_v4_powmod);
                else if (sel.name == "gmp.powmod") set_gmp(b_gmp_powmod, "mpz_powm");
                else if (sel.name == "flint.powmod") set_flint(b_flint_powmod, "fmpz_powm");
                else { a.status = "unsupported"; a.reason = "unknown impl for powmod"; }
            } else if (op == Op::invmod) {
                if (sel.name == "v4.invmod") set_v4(b_v4_invmod);
                else if (sel.name == "gmp.invmod") set_gmp(b_gmp_invmod, "mpz_invert");
                else if (sel.name == "flint.invmod") set_flint(b_flint_invmod, "fmpz_invmod");
                else { a.status = "unsupported"; a.reason = "unknown impl for invmod"; }
            } else if (op == Op::batch_inv) {
                if (sel.name == "v4.batch_inv") set_v4(b_v4_batch_inv);
                else if (sel.name == "gmp.batch_inv") set_gmp(b_gmp_batch_inv, "mpz_invert_loop32");
                else { a.status = "unsupported"; a.reason = "unknown impl for batch_inv"; }
            } else if (op == Op::is_prime) {
                if (sel.name == "v4.is_prime") set_v4(b_v4_is_prime);
                else if (sel.name == "gmp.is_prime") set_gmp(b_gmp_is_prime, "mpz_probab_prime_p(25)");
                else if (sel.name == "flint.is_prime") set_flint(b_flint_is_prime, "fmpz_is_probabprime");
                else { a.status = "unsupported"; a.reason = "unknown impl for is_prime"; }
            } else if (op == Op::is_perfect_power) {
                if (sel.name == "v4.is_perfect_power") set_v4(b_v4_is_pp);
                else if (sel.name == "gmp.is_perfect_power") set_gmp(b_gmp_is_pp, "mpz_perfect_power_p");
                else if (sel.name == "flint.is_perfect_power") set_flint(b_flint_is_pp, "fmpz_is_perfect_power");
                else { a.status = "unsupported"; a.reason = "unknown impl for is_perfect_power"; }
            } else if (op == Op::sqrtmod) {
                if (sel.name == "v4.sqrtmod") set_v4(b_v4_sqrtmod);
                else if (sel.name == "flint.sqrtmod") set_flint(b_flint_sqrtmod, "fmpz_sqrtmod");
                else { a.status = "unsupported"; a.reason = "unknown impl for sqrtmod"; }
            }
            jobs.push_back(j);
        }
    }

    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("mod region");
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{}});
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (n * 0x9e3779b97f4a7c15ULL + static_cast<U>(op) * 0x517cc1b727220a95ULL)) | 1};
        for (int k = 0; k < 4; ++k) rng.next();

        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(n, op, need_gmp, need_flint);
            auto &v = values.back();
            U *a_w = v.a.words(), *m_w = v.m.words(), *e_w = v.e.words();

            if (op == Op::is_prime || op == Op::sqrtmod) {
                generate_n_limb_prime(*ex, rng, n, m_w);
                // Certify p mathematically via Fermat test 2^(p-1) == 1 (mod p).
                if (n > 1 || m_w[0] > 2) {
                    std::vector<U> pm1(m_w, m_w + n), two_pow(n, 0);
                    pm1[0] -= 1;
                    const U two_val = 2;
                    size_t pn = 0;
                    if (!sbn4::powmod(*ex, two_pow.data(), pn, &two_val, 1, pm1.data(), n, m_w, n).ok() || pn != 1 ||
                        two_pow[0] != 1)
                        fail("prime cert fermat");
                }
                if (op == Op::sqrtmod) {
                    std::vector<U> root(n, 0);
                    generate_random_lt_m(rng, m_w, n, root.data());
                    mul_mod_cert(*ex, a_w, v.an, root.data(), n, root.data(), n, m_w, n);
                    if (v.an == 0) {
                        a_w[0] = 1;
                        v.an = 1;
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) m_w[i] = rng.next();
                m_w[n - 1] |= U(1) << 63;
                m_w[0] |= 1;
                if (op == Op::powmod) {
                    generate_random_lt_m(rng, m_w, n, a_w);
                    v.an = strip_words(a_w, n);
                    for (size_t i = 0; i < n; ++i) e_w[i] = rng.next();
                    e_w[n - 1] |= U(1) << 63;
                    e_w[0] |= 1;
                    // Compute and mathematically certify r0 via split-exponent homomorphism:
                    // a^e1 * a^e2 == a^e (mod m).
                    if (!sbn4::powmod(*ex, v.r0.words(), v.r0n, a_w, v.an, e_w, n, m_w, n).ok()) fail("powmod ref");
                    std::vector<U> e1(n, 0), e2(n, 0), p1(n, 0), p2(n, 0), prod(n, 0);
                    for (size_t i = 0; i < n; ++i) {
                        e1[i] = (e_w[i] >> 1) | (i + 1 < n ? (e_w[i + 1] << 63) : 0);
                    }
                    std::memcpy(e2.data(), e_w, n * sizeof(U));
                    (void)sbn4::core::sub_n(e2.data(), e2.data(), e1.data(), n);
                    size_t e1n = strip_words(e1.data(), n), e2n = strip_words(e2.data(), n);
                    size_t p1n = 0, p2n = 0, pn = 0;
                    if (!sbn4::powmod(*ex, p1.data(), p1n, a_w, v.an, e1.data(), e1n, m_w, n).ok() ||
                        !sbn4::powmod(*ex, p2.data(), p2n, a_w, v.an, e2.data(), e2n, m_w, n).ok())
                        fail("powmod split cert");
                    mul_mod_cert(*ex, prod.data(), pn, p1.data(), p1n, p2.data(), p2n, m_w, n);
                    if (pn != v.r0n || std::memcmp(prod.data(), v.r0.words(), pn * sizeof(U)) != 0)
                        fail("powmod homomorphism cert");
                } else if (op == Op::invmod) {
                    generate_coprime_lt_m(*ex, rng, m_w, n, a_w);
                    v.an = strip_words(a_w, n);
                    bool inv = false;
                    if (!sbn4::invmod(*ex, v.r0.words(), v.r0n, inv, a_w, v.an, m_w, n).ok() || !inv) fail("invmod ref");
                    std::vector<U> prod(n, 0);
                    size_t pn = 0;
                    mul_mod_cert(*ex, prod.data(), pn, a_w, v.an, v.r0.words(), v.r0n, m_w, n);
                    if (pn != 1 || prod[0] != 1) fail("invmod product cert");
                } else if (op == Op::batch_inv) {
                    U *in_w = v.batch_in.words();
                    std::memset(v.batch_r0.data, 0, v.batch_r0.bytes);
                    for (size_t i = 0; i < batch_inv_count; ++i) {
                        U *ai = in_w + i * n;
                        U *ri = v.batch_r0.words() + i * n;
                        generate_coprime_lt_m(*ex, rng, m_w, n, ai);
                        size_t ain = strip_words(ai, n), rin = 0;
                        bool inv = false;
                        if (!sbn4::invmod(*ex, ri, rin, inv, ai, ain, m_w, n).ok() || !inv) fail("batch_inv ref");
                        std::vector<U> prod(n, 0);
                        size_t pn = 0;
                        mul_mod_cert(*ex, prod.data(), pn, ai, ain, ri, rin, m_w, n);
                        if (pn != 1 || prod[0] != 1) fail("batch_inv product cert");
                    }
                } else if (op == Op::is_perfect_power) {
                    std::vector<U> b_buf((n + 1) / 2 + 2, 0);
                    size_t bn = 0;
                    uint64_t ke = 0;
                    if (!sbn4::is_perfect_power(*ex, v.ref_bool, b_buf.data(), &bn, &ke, m_w, n).ok())
                        fail("is_pp ref");
                    if (v.ref_bool) {
                        // Certify b_buf^ke == m
                        std::vector<U> pw(n + 2, 0), tmp(2 * n + 2, 0);
                        pw[0] = 1;
                        size_t pwn = 1;
                        for (uint64_t t = 0; t < ke; ++t) {
                            if (!sbn4::mul(*ex, tmp.data(), pw.data(), pwn, b_buf.data(), bn).ok()) fail("pp cert mul");
                            pwn = strip_words(tmp.data(), pwn + bn);
                            if (pwn > n) fail("pp cert len");
                            std::memcpy(pw.data(), tmp.data(), pwn * sizeof(U));
                        }
                        if (pwn != n || std::memcmp(pw.data(), m_w, n * sizeof(U)) != 0) fail("pp power cert");
                    }
                }
            }

            if (v.gmp) {
                if (op == Op::batch_inv) {
                    gmp_slot_set_batch(*v.gmp, v.batch_in.words(), batch_inv_count, n, m_w, n);
                } else {
                    gmp_slot_set(*v.gmp, (op == Op::powmod || op == Op::invmod) ? a_w : nullptr, v.an,
                                 (op == Op::powmod) ? e_w : nullptr, n, m_w, n);
                }
            }
            if (v.flint) {
                flint_slot_set(*v.flint, (op == Op::powmod || op == Op::invmod || op == Op::sqrtmod) ? a_w : nullptr,
                               v.an, (op == Op::powmod) ? e_w : nullptr, n, m_w, n);
            }
            v.ah = hash(v.a.data, v.a.bytes);
            v.mh = hash(v.m.data, v.m.bytes);
        }
    }

    void poison() override {
        active = ImplKind::none;
        for (auto &v : values) {
            std::memset(v.r.data, 0xa5, v.r.bytes);
            std::memset(v.batch_out.data, 0xa5, v.batch_out.bytes);
            v.rn = 0;
            v.res_bool = false;
            v.all_inv = false;
            v.bad_index = 0;
            if (v.gmp) gmp_slot_poison(*v.gmp);
            if (v.flint) flint_slot_poison(*v.flint);
        }
    }

    bool verify() override {
        if (active == ImplKind::none) return false;
        for (auto &v : values) {
            if (hash(v.m.data, v.m.bytes) != v.mh || hash(v.a.data, v.a.bytes) != v.ah) return false;
            if (active == ImplKind::gmp) {
                if (op == Op::powmod) gmp_slot_get_r(*v.gmp, v.r.words(), n, v.rn);
                else if (op == Op::invmod) {
                    v.res_bool = gmp_slot_ok(*v.gmp);
                    gmp_slot_get_r(*v.gmp, v.r.words(), n, v.rn);
                } else if (op == Op::batch_inv) {
                    v.all_inv = gmp_slot_ok(*v.gmp);
                    std::memset(v.batch_out.data, 0, v.batch_out.bytes);
                    for (size_t i = 0; i < batch_inv_count; ++i) {
                        size_t wn = 0;
                        gmp_slot_get_batch_r(*v.gmp, i, v.batch_out.words() + i * n, n, wn);
                    }
                } else if (op == Op::is_prime) v.res_bool = gmp_slot_status_int(*v.gmp) > 0;
                else if (op == Op::is_perfect_power) v.res_bool = gmp_slot_status_int(*v.gmp) != 0;
            } else if (active == ImplKind::flint) {
                if (op == Op::powmod) flint_slot_get_r(*v.flint, v.r.words(), n, v.rn);
                else if (op == Op::invmod || op == Op::sqrtmod) {
                    v.res_bool = flint_slot_ok(*v.flint);
                    flint_slot_get_r(*v.flint, v.r.words(), n, v.rn);
                } else if (op == Op::is_prime || op == Op::is_perfect_power) {
                    v.res_bool = flint_slot_status_int(*v.flint) != 0;
                }
            }

            if (op == Op::powmod) {
                if (v.rn != v.r0n || std::memcmp(v.r.data, v.r0.data, v.rn * sizeof(U)) != 0) return false;
            } else if (op == Op::invmod) {
                if (!v.res_bool || v.rn != v.r0n || std::memcmp(v.r.data, v.r0.data, v.rn * sizeof(U)) != 0)
                    return false;
            } else if (op == Op::batch_inv) {
                if (!v.all_inv || std::memcmp(v.batch_out.data, v.batch_r0.data, v.batch_out.bytes) != 0) return false;
            } else if (op == Op::is_prime) {
                if (!v.res_bool) return false;
            } else if (op == Op::is_perfect_power) {
                if (v.res_bool != v.ref_bool) return false;
            } else if (op == Op::sqrtmod) {
                if (!v.res_bool || v.rn > n || cmp_words(v.r.words(), v.rn, v.m.words(), n) >= 0) return false;
                std::vector<U> sq(n, 0);
                size_t sqn = 0;
                mul_mod_cert(*ex, sq.data(), sqn, v.r.words(), v.rn, v.r.words(), v.rn, v.m.words(), n);
                if (sqn != v.an || std::memcmp(sq.data(), v.a.words(), sqn * sizeof(U)) != 0) return false;
            }
        }
        return true;
    }

    U output_fingerprint() const override {
        if (values.empty()) return 0;
        const auto &v = values[0];
        if (op == Op::is_prime || op == Op::is_perfect_power) return U(v.res_bool ? 1 : 0);
        if (op == Op::batch_inv) return hash(v.batch_out.data, v.batch_out.bytes);
        return hash(v.r.data, v.rn * sizeof(U));
    }

    U input_fingerprint() const override {
        U h = 1469598103934665603ULL;
        for (const auto &v : values) h = (h ^ v.mh ^ (v.ah << 1)) * 1099511628211ULL;
        return h;
    }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    const bool mine = r.operation == "powmod" || r.operation == "invmod" || r.operation == "batch_inv" ||
                      r.operation == "is_prime" || r.operation == "is_perfect_power" || r.operation == "sqrtmod";
    return mine ? std::make_unique<Mod>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"mod-v4\",\"operations\":[\"powmod\",\"invmod\",\"batch_inv\",\"is_prime\","
           "\"is_perfect_power\",\"sqrtmod\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.powmod\",\"gmp.powmod\",\"flint.powmod\","
           "\"v4.invmod\",\"gmp.invmod\",\"flint.invmod\","
           "\"v4.batch_inv\",\"gmp.batch_inv\","
           "\"v4.is_prime\",\"gmp.is_prime\",\"flint.is_prime\","
           "\"v4.is_perfect_power\",\"gmp.is_perfect_power\",\"flint.is_perfect_power\","
           "\"v4.sqrtmod\",\"flint.sqrtmod\"]}";
}

}  // namespace perf
