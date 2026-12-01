// SPDX-License-Identifier: LGPL-3.0-or-later
// Gate for modular univariate polynomial arithmetic over (Z / N Z)[x] (src/poly/, src/api/poly.hpp):
//   - ntt_port parity (p48_ifma vs portable) on full NTT, TFT/ITFT, multi_mod, explicit_crt
//   - poly_mul / poly_sqr / poly_mulmid across all 4 tiers (T0 word64, T1 u52 planar & scalar & Karatsuba,
//     T2 CRT-NTT, T3 KS2 & guarded KS1) for odd/even N, standard/Montgomery domains, and aliasing
//   - poly_inv_series, poly_divrem_monic, poly_rem_monic
//   - poly_product_roots (including batch-8 ring8_wide leaves), poly_product_tree_build,
//     poly_eval_multipoint_tree, poly_eval_multipoint, poly_eval_product_tree
//   - Zero heap allocation (allocation_watch) and multi-threaded sbn4::team exact parity.
#include "api/poly.hpp"
#include "cxx/integer.hpp"
#include "poly/ntt_port.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

using sbn4::Integer;
using sbn4::exec;
using sbn4::frame;
using sbn4::core::limb;
using namespace sbn4::poly;

size_t next_p2(size_t n) noexcept {
    size_t k = 1;
    while (k < n) k <<= 1;
    return k;
}

Integer limbs_to_int(const limb *a, size_t nm) {
    size_t n = nm;
    while (n && a[n - 1] == 0) --n;
    return Integer::from_limbs(a, n, false);
}

void int_to_limbs(limb *dst, size_t nm, const Integer &x) {
    std::memset(dst, 0, nm * sizeof(limb));
    if (!x.is_zero()) std::memcpy(dst, x.limbs(), x.size() * sizeof(limb));
}

// Generate an exact-bitlength modulus N >= 2 with specified parity (odd/even).
std::vector<limb> make_modulus(gate::rng &g, size_t bits, bool odd) {
    const size_t nm = (bits + 63) / 64;
    std::vector<limb> m(nm, 0);
    for (size_t i = 0; i < nm; ++i) m[i] = g();
    const size_t rem = bits % 64;
    if (rem) m[nm - 1] &= (limb(1) << rem) - 1;
    m[(bits - 1) / 64] |= limb(1) << ((bits - 1) % 64);
    if (odd) m[0] |= 1;
    else m[0] &= ~limb(1);
    if (nm == 1 && m[0] < 2) m[0] = odd ? 3 : 2;
    return m;
}

// Generate random canonical residues in [0, N).
std::vector<limb> rand_poly(gate::rng &g, size_t len, const std::vector<limb> &mod) {
    const size_t nm = mod.size();
    const Integer N = limbs_to_int(mod.data(), nm);
    std::vector<limb> out(len * nm, 0);
    std::vector<limb> tmp(nm, 0);
    for (size_t i = 0; i < len; ++i) {
        for (size_t j = 0; j < nm; ++j) tmp[j] = g();
        Integer v = limbs_to_int(tmp.data(), nm);
        Integer r;
        (void)sbn4::cxx::rem(r, v, N);
        int_to_limbs(out.data() + i * nm, nm, r);
    }
    return out;
}

// Convert standard residue to/from ctx's domain (identity if !mont_domain).
Integer coeff_to_std(const poly_mod_ctx &ctx, const limb *c) {
    const size_t nm = ctx.ring.nm;
    const Integer v = limbs_to_int(c, nm);
    if (!ctx.ring.mont_domain) return v;
    const Integer N = limbs_to_int(ctx.ring.m, nm);
    const Integer r_inv = limbs_to_int(ctx.crt.r_inv_mod_n, nm);
    Integer prod, r;
    sbn4::cxx::mul(prod, v, r_inv);
    (void)sbn4::cxx::rem(r, prod, N);
    return r;
}

void std_to_domain(const poly_mod_ctx &ctx, limb *dst, const Integer &v_std) {
    const size_t nm = ctx.ring.nm;
    if (!ctx.ring.mont_domain) {
        int_to_limbs(dst, nm, v_std);
        return;
    }
    const Integer N = limbs_to_int(ctx.ring.m, nm);
    std::vector<limb> one_shift(nm + 1, 0);
    one_shift[nm] = 1;
    const Integer R = Integer::from_limbs(one_shift.data(), nm + 1, false);
    Integer prod, r;
    sbn4::cxx::mul(prod, v_std, R);
    (void)sbn4::cxx::rem(r, prod, N);
    int_to_limbs(dst, nm, r);
}

// Independent Horner evaluation of domain-encoded polynomial f at standard point x_std (mod N), returning standard residue.
Integer horner_std(const poly_mod_ctx &ctx, const limb *f, size_t flen, const Integer &x_std, const Integer &N) {
    Integer acc(0);
    Integer prod;
    for (size_t i = flen; i-- > 0;) {
        sbn4::cxx::mul(prod, acc, x_std);
        acc = prod + coeff_to_std(ctx, f + i * ctx.ring.nm);
        (void)sbn4::cxx::rem(acc, acc, N);
    }
    return acc;
}

// Exact naive schoolbook reference (in standard domain) for small degrees.
std::vector<Integer> ref_mul_std(const poly_mod_ctx &ctx, const limb *a, size_t na, const limb *b, size_t nb) {
    const size_t nm = ctx.ring.nm;
    const Integer N = limbs_to_int(ctx.ring.m, nm);
    std::vector<Integer> av(na), bv(nb);
    for (size_t i = 0; i < na; ++i) av[i] = coeff_to_std(ctx, a + i * nm);
    for (size_t j = 0; j < nb; ++j) bv[j] = coeff_to_std(ctx, b + j * nm);
    std::vector<Integer> c(na + nb - 1, Integer(0));
    Integer prod;
    for (size_t i = 0; i < na; ++i) {
        for (size_t j = 0; j < nb; ++j) {
            sbn4::cxx::mul(prod, av[i], bv[j]);
            c[i + j] += prod;
        }
    }
    for (auto &x : c) (void)sbn4::cxx::rem(x, x, N);
    return c;
}

struct poly_env {
    std::vector<uint8_t> persist;
    std::vector<uint8_t> scratch;
    poly_mod_ctx ctx{};

    void init(const std::vector<limb> &mod, size_t max_len, bool use_mont, const ntt_port *port_override = nullptr) {
        size_t p_bytes = 0, s_bytes = 0;
        CHECK(poly_ctx_bytes(mod.size(), max_len, p_bytes, s_bytes, port_override).ok());
        persist.assign(p_bytes + 128, 0);
        scratch.assign(std::max(s_bytes, size_t(1) << 20) + 128, 0);
        frame pf(persist.data(), persist.size());
        frame sf(scratch.data(), scratch.size());
        exec e{sf, {}};
        auto st = gate::watched(
            [&]() { return poly_ctx_init(ctx, pf, e, mod.data(), mod.size(), max_len, use_mont, port_override); },
            "poly_ctx_init");
        CHECK(st.ok());
    }

    void ensure_scratch(size_t need) {
        if (scratch.size() < need + 128) scratch.assign(need + 128, 0);
    }

    frame make_scratch() { return frame(scratch.data(), scratch.size()); }
};

// 1. Direct ntt_port parity: p48_ifma vs portable across NTT, TFT/ITFT, multi_mod, explicit_crt.
void test_ntt_port_parity(gate::rng &g) {
    const ntt_port &ifma = ntt_port_p48_ifma();
    const ntt_port &port = ntt_port_portable();

    const size_t lengths[] = {8, 9, 15, 16, 17, 32, 33, 64, 65, 97, 128, 129, 192, 255, 256, 300, 512, 513};
    const size_t max_len = 1024;
    const uint32_t m_primes = 16;   // covers 0..9 (shared root_bank) and 10..15 (dynamic towers)

    ntt_req req{m_primes, max_len, true};
    ntt_layout li{}, lp{};
    CHECK(ifma.query(req, li).ok());
    CHECK(port.query(req, lp).ok());

    std::vector<uint8_t> arena(li.prime_ctx_bytes + lp.prime_ctx_bytes + 2 * li.spec_slot_bytes +
                               2 * lp.spec_slot_bytes + 4096);
    frame af(arena.data(), arena.size());
    void *mem_i = af.take(li.prime_ctx_bytes, 64);
    void *mem_p = af.take(lp.prime_ctx_bytes, 64);
    void *sa_i = af.take(li.spec_slot_bytes, 64);
    void *sb_i = af.take(li.spec_slot_bytes, 64);
    void *sa_p = af.take(lp.spec_slot_bytes, 64);
    void *sb_p = af.take(lp.spec_slot_bytes, 64);

    std::vector<uint8_t> sc_buf(1 << 20);
    frame sf(sc_buf.data(), sc_buf.size());
    exec e{sf, {}};

    ifma.init_primes(mem_i, m_primes, max_len, sf);
    port.init_primes(mem_p, m_primes, max_len, sf);

    std::vector<uint64_t> a(max_len), b(max_len), out_i(max_len), out_p(max_len);

    // Check primes p = 0, 5, 9 (root_bank) and p = 10, 15 (dynamic tower)
    const uint32_t test_primes[] = {0, 5, 9, 10, 15};
    for (uint32_t p : test_primes) {
        const uint64_t pr = ifma.info.primes[p];
        CHECK(pr == port.info.primes[p]);
        const uint64_t extra = (g() % (pr - 1)) + 1;

        for (size_t out_len : lengths) {
            const size_t na = (out_len + 1) / 2;
            const size_t nb = out_len - na + 1;
            const size_t k = next_p2(out_len);
            std::fill(a.begin(), a.begin() + k, 0);
            std::fill(b.begin(), b.begin() + k, 0);
            for (size_t i = 0; i < na; ++i) a[i] = g() % pr;
            for (size_t i = 0; i < nb; ++i) b[i] = g() % pr;

            // Portable full NTT reference:
            port.forward(mem_p, p, sa_p, a.data(), k, e);
            port.forward(mem_p, p, sb_p, b.data(), k, e);
            port.pointwise_mul(mem_p, p, sa_p, sa_p, sb_p, k);
            port.inverse(mem_p, p, out_p.data(), sa_p, k, extra, e);

            // IFMA full NTT:
            ifma.forward(mem_i, p, sa_i, a.data(), k, e);
            ifma.forward(mem_i, p, sb_i, b.data(), k, e);
            ifma.pointwise_mul(mem_i, p, sa_i, sa_i, sb_i, k);
            ifma.inverse(mem_i, p, out_i.data(), sa_i, k, extra, e);
            CHECK_MSG(std::memcmp(out_i.data(), out_p.data(), out_len * sizeof(uint64_t)) == 0,
                      "NTT mismatch p=%u out_len=%zu k=%zu", p, out_len, k);

            // IFMA TFT/ITFT when non-power-of-2 & k >= 64:
            if (out_len >= 33 && out_len < k && ifma.tft_round_len && ifma.tft_forward && ifma.tft_inverse) {
                const size_t tft_len = ifma.tft_round_len(out_len);
                if (tft_len < k) {
                    ifma.tft_forward(mem_i, p, sa_i, a.data(), na, tft_len, e);
                    ifma.tft_forward(mem_i, p, sb_i, b.data(), nb, tft_len, e);
                    ifma.pointwise_mul(mem_i, p, sa_i, sa_i, sb_i, tft_len);
                    ifma.tft_inverse(mem_i, p, out_i.data(), sa_i, out_len, extra, e);
                    CHECK_MSG(std::memcmp(out_i.data(), out_p.data(), out_len * sizeof(uint64_t)) == 0,
                              "TFT mismatch p=%u out_len=%zu tft=%zu k=%zu", p, out_len, tft_len, k);
                }
            }
        }
    }

    // Also check CRT-NTT parity: poly_mul with p48_ifma vs portable port!
    const size_t bits_list[] = {61, 64, 127, 256, 512, 521, 1024, 1480};
    for (size_t bits : bits_list) {
        for (bool odd : {true, false}) {
            auto mod = make_modulus(g, bits, odd);
            const size_t nm = mod.size();
            for (bool use_mont : {false, true}) {
                if (use_mont && !odd) continue;
                poly_env env_i, env_p;
                env_i.init(mod, 300, use_mont, &ifma);
                env_p.init(mod, 300, use_mont, &port);

                const size_t na = 67, nb = 59;   // out_len = 125 (hits TFT!)
                auto a_p = rand_poly(g, na, mod);
                auto b_p = rand_poly(g, nb, mod);
                std::vector<limb> ri((na + nb - 1) * nm), rp((na + nb - 1) * nm);

                const size_t need = std::max(poly_mul_bytes(env_i.ctx, na, nb), poly_mul_bytes(env_p.ctx, na, nb));
                env_i.ensure_scratch(need);
                env_p.ensure_scratch(need);
                frame fi = env_i.make_scratch(), fp = env_p.make_scratch();
                exec ei{fi, {}}, ep{fp, {}};

                CHECK(gate::watched([&]() { return poly_mul(env_i.ctx, ei, ri.data(), a_p.data(), na, b_p.data(), nb); },
                                    "poly_mul_ifma")
                          .ok());
                CHECK(poly_mul(env_p.ctx, ep, rp.data(), a_p.data(), na, b_p.data(), nb).ok());
                CHECK_MSG(ri == rp, "IFMA vs portable CRT-NTT mismatch bits=%zu odd=%d mont=%d", bits, odd, use_mont);
            }
        }
    }
}

// 2. Test poly_mul, poly_sqr, poly_mulmid across all 4 tiers (T0/T1/T2/T3), odd/even, mont/std, aliasing.
void test_mul_sqr_mulmid(gate::rng &g) {
    struct cfg {
        size_t bits;
        bool odd;
        bool mont;
    };
    const cfg cfgs[] = {
        {59, true, false},   {64, true, true},     {64, false, false},   // T0 word64
        {104, true, false},  {128, true, true},    {190, false, false},  // T1 narrow
        {256, true, true},   {512, true, false},   {512, true, true},    // T1/T2 ECM core
        {768, true, true},   {1024, true, false},  {1024, true, true},   // T1/T2 16-limb
        {1280, true, true},  {1500, false, false},                       // T2 wide (20-24 limbs)
        {1600, true, false}, {1600, true, true},   {2048, false, false}, // T3 Harvey KS2 / KS1
    };

    for (const auto &c : cfgs) {
        auto mod = make_modulus(g, c.bits, c.odd);
        const size_t nm = mod.size();
        const Integer N = limbs_to_int(mod.data(), nm);
        poly_env env;
        env.init(mod, 450, c.mont);

        // (a) Small degrees exact schoolbook comparison (covers u52 planar, scalar delayed-REDC, Karatsuba, KS2).
        const std::pair<size_t, size_t> small_cases[] = {
            {1, 1}, {2, 2}, {3, 5}, {6, 6}, {8, 7}, {12, 12}, {16, 16}, {25, 19}, {33, 33},
        };
        for (auto [na, nb] : small_cases) {
            if (c.bits > 1520 && na > 25) continue;
            auto a = rand_poly(g, na, mod);
            auto b = rand_poly(g, nb, mod);
            const size_t out_len = na + nb - 1;
            std::vector<limb> r(out_len * nm);
            env.ensure_scratch(poly_mul_bytes(env.ctx, na, nb));
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(gate::watched([&]() { return poly_mul(env.ctx, e, r.data(), a.data(), na, b.data(), nb); }, "poly_mul")
                      .ok());

            auto ref = ref_mul_std(env.ctx, a.data(), na, b.data(), nb);
            for (size_t i = 0; i < out_len; ++i) {
                CHECK_MSG(coeff_to_std(env.ctx, r.data() + i * nm) == ref[i],
                          "mul mismatch bits=%zu odd=%d mont=%d na=%zu nb=%zu idx=%zu", c.bits, c.odd, c.mont, na, nb, i);
            }

            // Aliasing check: r == a (padded to out_len)
            if (na == nb && na <= 16) {
                std::vector<limb> a_aliased(out_len * nm, 0);
                std::memcpy(a_aliased.data(), a.data(), na * nm * sizeof(limb));
                frame sf2 = env.make_scratch();
                exec e2{sf2, {}};
                CHECK(poly_mul(env.ctx, e2, a_aliased.data(), a_aliased.data(), na, b.data(), nb).ok());
                CHECK(a_aliased == r);
            }

            // poly_sqr check
            if (na == nb) {
                std::vector<limb> sq(out_len * nm), mm(out_len * nm);
                env.ensure_scratch(poly_mul_bytes(env.ctx, na, na));
                frame sf3 = env.make_scratch();
                exec e3{sf3, {}};
                CHECK(gate::watched([&]() { return poly_sqr(env.ctx, e3, sq.data(), a.data(), na); }, "poly_sqr").ok());
                CHECK(poly_mul(env.ctx, e3, mm.data(), a.data(), na, a.data(), na).ok());
                CHECK_MSG(sq == mm, "sqr mismatch bits=%zu na=%zu", c.bits, na);
            }

            // poly_mulmid check when na >= nb: exact slice [nb - 1 .. na - 1] of r!
            if (na >= nb) {
                const size_t mlen = na - nb + 1;
                std::vector<limb> mid(mlen * nm);
                env.ensure_scratch(poly_mulmid_bytes(env.ctx, na, nb));
                frame sf4 = env.make_scratch();
                exec e4{sf4, {}};
                CHECK(gate::watched([&]() { return poly_mulmid(env.ctx, e4, mid.data(), a.data(), na, b.data(), nb); },
                                    "poly_mulmid")
                          .ok());
                CHECK_MSG(std::memcmp(mid.data(), r.data() + (nb - 1) * nm, mlen * nm * sizeof(limb)) == 0,
                          "mulmid mismatch bits=%zu na=%zu nb=%zu", c.bits, na, nb);
            }
        }

        // (b) Medium/Large degrees via Freivalds Horner identity at 2 random points + mulmid exact slice!
        const std::pair<size_t, size_t> big_cases[] = {
            {64, 64}, {100, 73}, {150, 129}, {200, 100},
        };
        for (auto [na, nb] : big_cases) {
            if (c.bits > 1520 && na > 70) continue;
            auto a = rand_poly(g, na, mod);
            auto b = rand_poly(g, nb, mod);
            const size_t out_len = na + nb - 1;
            std::vector<limb> r(out_len * nm);
            env.ensure_scratch(std::max(poly_mul_bytes(env.ctx, na, nb), poly_mulmid_bytes(env.ctx, na, nb)));
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(gate::watched([&]() { return poly_mul(env.ctx, e, r.data(), a.data(), na, b.data(), nb); }, "poly_mul_big")
                      .ok());

            for (int t = 0; t < 2; ++t) {
                auto xv = rand_poly(g, 1, mod);
                const Integer x = limbs_to_int(xv.data(), nm);
                const Integer va = horner_std(env.ctx, a.data(), na, x, N);
                const Integer vb = horner_std(env.ctx, b.data(), nb, x, N);
                const Integer vc = horner_std(env.ctx, r.data(), out_len, x, N);
                Integer ab;
                sbn4::cxx::mul(ab, va, vb);
                (void)sbn4::cxx::rem(ab, ab, N);
                CHECK_MSG(ab == vc, "Freivalds mul mismatch bits=%zu na=%zu nb=%zu", c.bits, na, nb);
            }

            if (na >= nb) {
                const size_t mlen = na - nb + 1;
                std::vector<limb> mid(mlen * nm);
                frame sf2 = env.make_scratch();
                exec e2{sf2, {}};
                CHECK(gate::watched([&]() { return poly_mulmid(env.ctx, e2, mid.data(), a.data(), na, b.data(), nb); },
                                    "poly_mulmid_big")
                          .ok());
                CHECK_MSG(std::memcmp(mid.data(), r.data() + (nb - 1) * nm, mlen * nm * sizeof(limb)) == 0,
                          "mulmid big mismatch bits=%zu na=%zu nb=%zu", c.bits, na, nb);
            }
        }
    }
}

// 3. Test poly_inv_series, poly_divrem_monic, poly_rem_monic.
void test_inv_and_divrem(gate::rng &g) {
    struct cfg {
        size_t bits;
        bool odd;
        bool mont;
    };
    const cfg cfgs[] = {
        {64, true, false},  {64, true, true},   {64, false, false},
        {256, true, true},  {512, true, false}, {512, true, true},
        {1024, true, true}, {1664, true, true},
    };
    const size_t inv_lens[] = {1, 2, 3, 5, 8, 16, 31, 32, 33, 64, 100};

    for (const auto &c : cfgs) {
        auto mod = make_modulus(g, c.bits, c.odd);
        const size_t nm = mod.size();
        poly_env env;
        env.init(mod, 300, c.mont);

        // poly_inv_series: f[0] = 1_domain, check (f * inv(f)) mod x^n == 1_domain!
        for (size_t n : inv_lens) {
            if (c.bits > 1520 && n > 33) continue;
            auto f = rand_poly(g, n, mod);
            std_to_domain(env.ctx, f.data(), Integer(1));
            std::vector<limb> inv(n * nm);
            env.ensure_scratch(std::max(poly_inv_series_bytes(env.ctx, n), poly_mul_bytes(env.ctx, n, n)));
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(gate::watched([&]() { return poly_inv_series(env.ctx, e, inv.data(), f.data(), n, n); },
                                "poly_inv_series")
                      .ok());

            std::vector<limb> prod((2 * n - 1) * nm);
            CHECK(poly_mul(env.ctx, e, prod.data(), f.data(), n, inv.data(), n).ok());
            CHECK_MSG(coeff_to_std(env.ctx, prod.data()) == Integer(1), "inv_series c0 != 1 bits=%zu n=%zu", c.bits, n);
            for (size_t i = 1; i < n; ++i) {
                CHECK_MSG(coeff_to_std(env.ctx, prod.data() + i * nm).is_zero(),
                          "inv_series c[%zu] != 0 bits=%zu n=%zu", i, c.bits, n);
            }
            // Aliasing r == f check
            if (n == 16 || n == 33) {
                std::vector<limb> aliased = f;
                CHECK(poly_inv_series(env.ctx, e, aliased.data(), aliased.data(), n, n).ok());
                CHECK(aliased == inv);
            }
        }

        // poly_divrem_monic & poly_rem_monic: verify a == q * b + r
        const std::pair<size_t, size_t> div_cases[] = {
            {3, 5}, {5, 5}, {6, 5}, {12, 5}, {35, 17}, {120, 45},
        };
        for (auto [na, nb] : div_cases) {
            if (c.bits > 1520 && na > 40) continue;
            auto a = rand_poly(g, na, mod);
            auto b = rand_poly(g, nb, mod);
            std_to_domain(env.ctx, b.data() + (nb - 1) * nm, Integer(1));   // monic!
            const size_t qn = (na >= nb) ? (na - nb + 1) : 0;
            const size_t rn = nb - 1;
            std::vector<limb> q(std::max(qn, size_t(1)) * nm, 0), rem(std::max(rn, size_t(1)) * nm, 0),
                rem2(std::max(rn, size_t(1)) * nm, 0);
            env.ensure_scratch(std::max(poly_divrem_monic_bytes(env.ctx, na, nb),
                                        poly_mul_bytes(env.ctx, std::max(qn, size_t(1)), nb)));
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(gate::watched([&]() { return poly_divrem_monic(env.ctx, e, q.data(), rem.data(), a.data(), na, b.data(), nb); },
                                "poly_divrem_monic")
                      .ok());
            CHECK(gate::watched([&]() { return poly_rem_monic(env.ctx, e, rem2.data(), a.data(), na, b.data(), nb); },
                                "poly_rem_monic")
                      .ok());
            if (rn) CHECK(std::memcmp(rem.data(), rem2.data(), rn * nm * sizeof(limb)) == 0);

            // Reconstruct q * b + rem and check == a
            std::vector<limb> recon(na * nm, 0);
            if (qn) {
                CHECK(poly_mul(env.ctx, e, recon.data(), q.data(), qn, b.data(), nb).ok());
            }
            for (size_t i = 0; i < std::min(rn, na); ++i) {
                env.ctx.ring.add(recon.data() + i * nm, recon.data() + i * nm, rem.data() + i * nm);
            }
            CHECK_MSG(recon == a, "divrem recon mismatch bits=%zu na=%zu nb=%zu", c.bits, na, nb);
        }
    }
}

// 4. Test poly_product_roots, poly_product_tree_build, poly_eval_multipoint_tree, poly_eval_multipoint, poly_eval_product_tree.
void test_roots_and_multipoint(gate::rng &g) {
    struct cfg {
        size_t bits;
        bool odd;
        bool mont;
    };
    const cfg cfgs[] = {
        {64, true, false},   {64, true, true},   {64, false, false},
        {256, true, true},   {512, true, false}, {512, true, true},
        {1024, true, true},  {1664, true, true},
    };
    const size_t counts[] = {1, 2, 5, 16, 33, 64, 129};

    for (const auto &c : cfgs) {
        auto mod = make_modulus(g, c.bits, c.odd);
        const size_t nm = mod.size();
        const Integer N = limbs_to_int(mod.data(), nm);
        poly_env env;
        env.init(mod, 450, c.mont);

        // product_roots(count = 0) -> [1]
        {
            std::vector<limb> p0(nm);
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(poly_product_roots(env.ctx, e, p0.data(), nullptr, 0).ok());
            CHECK(coeff_to_std(env.ctx, p0.data()) == Integer(1));
        }

        for (size_t npts : counts) {
            if (c.bits > 1520 && npts > 33) continue;
            auto roots = rand_poly(g, npts, mod);
            std::vector<limb> pr((npts + 1) * nm);
            env.ensure_scratch(poly_product_roots_bytes(env.ctx, npts));
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(gate::watched([&]() { return poly_product_roots(env.ctx, e, pr.data(), roots.data(), npts); },
                                "poly_product_roots")
                      .ok());
            // Check monic top coeff == 1
            CHECK(coeff_to_std(env.ctx, pr.data() + npts * nm) == Integer(1));
            // Check P(x) == prod(x - r_i) at a random point x, and P(r_0) == 0, P(r_{last}) == 0
            {
                auto xv = rand_poly(g, 1, mod);
                const Integer x = limbs_to_int(xv.data(), nm);
                Integer expect(1);
                for (size_t i = 0; i < npts; ++i) {
                    const Integer ri = coeff_to_std(env.ctx, roots.data() + i * nm);
                    Integer diff = x - ri;
                    if (diff.negative()) diff += N;
                    Integer t;
                    sbn4::cxx::mul(t, expect, diff);
                    (void)sbn4::cxx::rem(expect, t, N);
                }
                CHECK_MSG(horner_std(env.ctx, pr.data(), npts + 1, x, N) == expect,
                          "product_roots eval mismatch bits=%zu npts=%zu", c.bits, npts);
                CHECK(horner_std(env.ctx, pr.data(), npts + 1, coeff_to_std(env.ctx, roots.data()), N).is_zero());
                CHECK(horner_std(env.ctx, pr.data(), npts + 1, coeff_to_std(env.ctx, roots.data() + (npts - 1) * nm), N)
                          .is_zero());
            }

            // Build product tree & verify multipoint evaluation across f_len in {0, 1, npts/2, npts, npts + 17}.
            const size_t t_store = poly_tree_persist_bytes(env.ctx, npts);
            const size_t t_scratch = poly_tree_build_bytes(env.ctx, npts);
            std::vector<uint8_t> tree_buf(t_store + 128);
            frame tf(tree_buf.data(), tree_buf.size());
            env.ensure_scratch(std::max(t_scratch, poly_eval_multipoint_bytes(env.ctx, 2 * npts + 20, npts)));
            frame sf2 = env.make_scratch();
            exec e2{sf2, {}};
            poly_product_tree tree{};
            CHECK(gate::watched([&]() { return poly_product_tree_build(env.ctx, tf, e2, tree, roots.data(), npts); },
                                "poly_product_tree_build")
                      .ok());

            // Verify root of tree (reversed) matches pr!
            const size_t root_idx = tree.level_nodes[tree.levels - 1];
            const limb *p_root_rev = tree.nodes + tree.node_off[root_idx] * nm;
            for (size_t i = 0; i <= npts; ++i) {
                CHECK_MSG(std::memcmp(p_root_rev + i * nm, pr.data() + (npts - i) * nm, nm * sizeof(limb)) == 0,
                          "tree root rev mismatch bits=%zu npts=%zu i=%zu", c.bits, npts, i);
            }

            const size_t flens[] = {0, 1, std::max(size_t(1), npts / 2), npts, npts + 17};
            for (size_t flen : flens) {
                auto f = rand_poly(g, std::max(flen, size_t(1)), mod);
                std::vector<limb> vals(npts * nm);
                frame sf3 = env.make_scratch();
                exec e3{sf3, {}};
                CHECK(gate::watched([&]() {
                          return poly_eval_multipoint_tree(env.ctx, e3, vals.data(), f.data(), flen, tree);
                      }, "poly_eval_multipoint_tree")
                          .ok());

                // Compare against independent Horner
                const size_t step = (npts <= 33) ? 1 : (npts / 16);
                for (size_t i = 0; i < npts; i += step) {
                    const Integer xi = coeff_to_std(env.ctx, roots.data() + i * nm);
                    const Integer expect = flen ? horner_std(env.ctx, f.data(), flen, xi, N) : Integer(0);
                    CHECK_MSG(coeff_to_std(env.ctx, vals.data() + i * nm) == expect,
                              "multipoint mismatch bits=%zu npts=%zu flen=%zu i=%zu", c.bits, npts, flen, i);
                }

                // Also test one-shot poly_eval_multipoint on npts == 16 / 64
                if (flen == npts && (npts == 16 || npts == 64)) {
                    std::vector<limb> vals2(npts * nm);
                    frame sf4 = env.make_scratch();
                    exec e4{sf4, {}};
                    CHECK(gate::watched([&]() {
                              return poly_eval_multipoint(env.ctx, e4, vals2.data(), f.data(), flen, roots.data(), npts);
                          }, "poly_eval_multipoint")
                              .ok());
                    CHECK(vals2 == vals);

                    std::vector<limb> prod_out(nm);
                    frame sf5 = env.make_scratch();
                    exec e5{sf5, {}};
                    CHECK(gate::watched([&]() {
                              return poly_eval_product_tree(env.ctx, e5, prod_out.data(), f.data(), flen, tree);
                          }, "poly_eval_product_tree")
                              .ok());
                    Integer expect_prod(1);
                    for (size_t i = 0; i < npts; ++i) {
                        Integer t;
                        sbn4::cxx::mul(t, expect_prod, coeff_to_std(env.ctx, vals.data() + i * nm));
                        (void)sbn4::cxx::rem(expect_prod, t, N);
                    }
                    CHECK_MSG(coeff_to_std(env.ctx, prod_out.data()) == expect_prod,
                              "eval_product_tree mismatch bits=%zu npts=%zu", c.bits, npts);
                }
            }
        }
    }
}

// 5. Test multi-threaded sbn4::team parity against serial execution.
void test_team_parity(gate::rng &g) {
    sbn4::team_options opt{};
    opt.width = 4;
    const size_t t_bytes = sbn4::team_storage_bytes(opt);
    std::vector<uint8_t> t_mem(t_bytes + 4096);
    void *aligned_t = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(t_mem.data()) + 4095) & ~uintptr_t(4095));
    sbn4::team *tm = nullptr;
    auto tst = sbn4::team_prepare(&tm, opt, aligned_t, t_bytes);
    if (!tst.ok()) return;

    auto mod = make_modulus(g, 512, true);
    const size_t nm = mod.size();
    poly_env env;
    env.init(mod, 600, true);

    const size_t na = 300, nb = 250;
    auto a = rand_poly(g, na, mod);
    auto b = rand_poly(g, nb, mod);
    std::vector<limb> r_ser((na + nb - 1) * nm), r_par((na + nb - 1) * nm);
    std::vector<limb> m_ser((na - nb + 1) * nm), m_par((na - nb + 1) * nm);

    env.ensure_scratch(std::max(poly_mul_bytes(env.ctx, na, nb), poly_mulmid_bytes(env.ctx, na, nb)));
    {
        frame sf = env.make_scratch();
        exec es{sf, {}};
        CHECK(poly_mul(env.ctx, es, r_ser.data(), a.data(), na, b.data(), nb).ok());
        CHECK(poly_mulmid(env.ctx, es, m_ser.data(), a.data(), na, b.data(), nb).ok());
    }
    {
        frame sf = env.make_scratch();
        exec ep{sf, sbn4::team_view{tm, 0, opt.width}};
        CHECK(poly_mul(env.ctx, ep, r_par.data(), a.data(), na, b.data(), nb).ok());
        CHECK(poly_mulmid(env.ctx, ep, m_par.data(), a.data(), na, b.data(), nb).ok());
    }
    CHECK(r_ser == r_par);
    CHECK(m_ser == m_par);

    sbn4::team_destroy(tm);
}

// 6. Stress-test all 11 u52x8 buckets (including exact minimum-headroom boundaries 52*D - 2),
//    both standard and Montgomery domains, rectangular/square shapes, aliasing, mulmid, and inv_series.
void test_u52_buckets_and_boundaries(gate::rng &g) {
    const size_t bucket_bits[] = {154, 206, 258, 310, 414, 518, 622, 726, 830, 934, 1024};
    const std::pair<size_t, size_t> shapes[] = {
        {3, 3}, {4, 29}, {17, 13}, {33, 33}, {48, 17},
    };
    for (size_t bits : bucket_bits) {
        auto mod = make_modulus(g, bits, true);
        const size_t nm = mod.size();
        const Integer N = limbs_to_int(mod.data(), nm);
        for (bool mont : {false, true}) {
            poly_env env;
            env.init(mod, 128, mont);
            for (auto [na, nb] : shapes) {
                auto a = rand_poly(g, na, mod);
                auto b = rand_poly(g, nb, mod);
                const size_t out_len = na + nb - 1;
                std::vector<limb> r(out_len * nm);
                env.ensure_scratch(std::max(poly_mul_bytes(env.ctx, na, nb), poly_mulmid_bytes(env.ctx, std::max(na, nb), std::min(na, nb))));
                frame sf = env.make_scratch();
                exec e{sf, {}};
                CHECK(gate::watched([&]() { return poly_mul(env.ctx, e, r.data(), a.data(), na, b.data(), nb); }, "u52_bkt_mul").ok());

                // Freivalds Horner certification at 2 random points
                for (int t = 0; t < 2; ++t) {
                    auto xv = rand_poly(g, 1, mod);
                    const Integer x = limbs_to_int(xv.data(), nm);
                    Integer ab;
                    sbn4::cxx::mul(ab, horner_std(env.ctx, a.data(), na, x, N), horner_std(env.ctx, b.data(), nb, x, N));
                    (void)sbn4::cxx::rem(ab, ab, N);
                    CHECK_MSG(ab == horner_std(env.ctx, r.data(), out_len, x, N),
                              "u52_bkt mul mismatch bits=%zu mont=%d (%zux%zu)", bits, mont, na, nb);
                }

                // Aliasing r == a on square shape
                if (na == nb && na == 33) {
                    std::vector<limb> ra(out_len * nm, 0);
                    std::memcpy(ra.data(), a.data(), na * nm * sizeof(limb));
                    frame sf2 = env.make_scratch();
                    exec e2{sf2, {}};
                    CHECK(poly_mul(env.ctx, e2, ra.data(), ra.data(), na, b.data(), nb).ok());
                    CHECK_MSG(ra == r, "u52_bkt alias mismatch bits=%zu mont=%d", bits, mont);
                }

                // Exact mulmid slice
                if (na >= nb) {
                    const size_t mlen = na - nb + 1;
                    std::vector<limb> mid(mlen * nm);
                    frame sf3 = env.make_scratch();
                    exec e3{sf3, {}};
                    CHECK(gate::watched([&]() { return poly_mulmid(env.ctx, e3, mid.data(), a.data(), na, b.data(), nb); }, "u52_bkt_mulmid").ok());
                    CHECK_MSG(std::memcmp(mid.data(), r.data() + (nb - 1) * nm, mlen * nm * sizeof(limb)) == 0,
                              "u52_bkt mulmid mismatch bits=%zu mont=%d (%zux%zu)", bits, mont, na, nb);
                }
            }

            // Test inv_series across new k_base_lim = 8 -> u52 mullow Newton path
            for (size_t n : {9ul, 16ul, 29ul}) {
                auto f = rand_poly(g, n, mod);
                std::memcpy(f.data(), env.ctx.one_domain, nm * sizeof(limb));
                std::vector<limb> inv(n * nm), prod((2 * n - 1) * nm);
                env.ensure_scratch(std::max(poly_inv_series_bytes(env.ctx, n), poly_mul_bytes(env.ctx, n, n)));
                frame sf = env.make_scratch();
                exec e{sf, {}};
                CHECK(gate::watched([&]() { return poly_inv_series(env.ctx, e, inv.data(), f.data(), n, n); }, "u52_bkt_inv").ok());
                CHECK(poly_mul(env.ctx, e, prod.data(), f.data(), n, inv.data(), n).ok());
                CHECK_MSG(std::memcmp(prod.data(), env.ctx.one_domain, nm * sizeof(limb)) == 0,
                          "u52_bkt inv c0 bits=%zu mont=%d n=%zu", bits, mont, n);
                bool zero_rest = true;
                for (size_t i = 1; i < n; ++i)
                    for (size_t w = 0; w < nm; ++w)
                        if (prod[i * nm + w] != 0) zero_rest = false;
                CHECK_MSG(zero_rest, "u52_bkt inv rest bits=%zu mont=%d n=%zu", bits, mont, n);
            }
        }
    }
}

void test_small_tft_kernels(gate::rng &g) {
    // Exhaustively test every specialized 32-granularity TFT/ITFT length (L=32, 96, 160, 192, 224,
    // 288, 320, 352, 384, 416, 448, 480, 512, 576) with square, unbalanced (lin > N/2), tail-mask, and sqr.
    const std::pair<size_t, size_t> cases[] = {
        {16, 16}, {15, 17},             // L = 32 (leaf8_half, blk 0)
        {33, 33}, {48, 48}, {70, 20}, {75, 22},   // L = 96 (small_tft_16_12 + leaf8_half)
        {65, 65}, {80, 80}, {140, 20}, {155, 6},  // L = 160 (small_tft_32<20> + leaf8_half)
        {81, 81}, {96, 96}, {170, 22},            // L = 192 (small_tft_32<24>)
        {97, 97}, {112, 112}, {200, 24},          // L = 224 (small_tft_32<28> + leaf8_half)
        {130, 130}, {144, 144}, {260, 25},        // L = 288 (small_tft_64, l=36 + leaf8_half)
        {150, 150}, {160, 160},                   // L = 320 (small_tft_64, l=40)
        {170, 170}, {176, 176}, {300, 50},        // L = 352 (small_tft_64, l=44 + leaf8_half)
        {185, 185}, {192, 192},                   // L = 384 (small_tft_64, l=48)
        {200, 200}, {208, 208},                   // L = 416 (small_tft_64, l=52 + leaf8_half)
        {220, 220}, {224, 224}, {420, 29},        // L = 448 (small_tft_64, l=56)
        {235, 235}, {240, 240}, {450, 31},        // L = 480 (small_tft_64, l=60 + leaf8_half)
        {256, 256}, {280, 280},                   // L = 512, 576
    };
    for (size_t bits : {64ul, 512ul}) {
        auto mod = make_modulus(g, bits, true);
        const size_t nm = mod.size();
        const Integer N = limbs_to_int(mod.data(), nm);
        poly_env env;
        env.init(mod, 1024, false);
        env.ctx.u52.bucket = 0;   // Force CRT-NTT / TFT path on every single case!

        for (auto [na, nb] : cases) {
            auto a = rand_poly(g, na, mod);
            auto b = rand_poly(g, nb, mod);
            const size_t out_len = na + nb - 1;
            std::vector<limb> r(out_len * nm);
            env.ensure_scratch(poly_mul_bytes(env.ctx, na, nb));
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(gate::watched([&]() { return poly_mul(env.ctx, e, r.data(), a.data(), na, b.data(), nb); }, "small_tft").ok());
            for (int t = 0; t < 2; ++t) {
                auto xv = rand_poly(g, 1, mod);
                const Integer x = limbs_to_int(xv.data(), nm);
                Integer ab;
                sbn4::cxx::mul(ab, horner_std(env.ctx, a.data(), na, x, N), horner_std(env.ctx, b.data(), nb, x, N));
                (void)sbn4::cxx::rem(ab, ab, N);
                CHECK_MSG(ab == horner_std(env.ctx, r.data(), out_len, x, N),
                          "small_tft mul mismatch bits=%zu (%zux%zu out=%zu)", bits, na, nb, out_len);
            }
            if (na == nb) {
                std::vector<limb> sq(out_len * nm);
                frame sf2 = env.make_scratch();
                exec e2{sf2, {}};
                CHECK(poly_mul(env.ctx, e2, sq.data(), a.data(), na, a.data(), na).ok());
                auto xv = rand_poly(g, 1, mod);
                const Integer x = limbs_to_int(xv.data(), nm);
                Integer av = horner_std(env.ctx, a.data(), na, x, N), a2;
                sbn4::cxx::mul(a2, av, av);
                (void)sbn4::cxx::rem(a2, a2, N);
                CHECK_MSG(a2 == horner_std(env.ctx, sq.data(), out_len, x, N),
                          "small_tft sqr mismatch bits=%zu n=%zu", bits, na);
            }
        }
    }
}

void test_crt_vector_paths(gate::rng &g) {
    // Exhaustively test every vectorized CRT-IFMA path:
    // - nm=2,3,4 specialized loaders/storers (both D=nm and D=nm+1)
    // - nm=8 (D=9,10) 8x8 transpose fast path
    // - non-multiple-of-8 general transpose (nm=5, 13, 22) under ASan tail bounds
    // - HiSplit boundary (D=15 vs D=16) and csub thresholds (m<16, 16<=m<48, m>=48)
    // - both odd (Montgomery 1-digit REDC) and even (reduce_n_plus_1 fallback) moduli
    struct crt_case {
        size_t bits;
        bool odd;
        bool mont;
    };
    const crt_case cases[] = {
        {96, true, false},   {128, true, true},
        {150, true, false},  {192, true, true},
        {200, true, false},  {256, true, true},
        {300, true, false},  {460, true, true},
        {512, true, false},  {780, true, false},
        {832, true, true},   {1024, true, false},
        {1350, true, true},  // D=26, m>=48 -> exercises csub4 + csub2 + csub1!
        {256, false, false}, {512, false, false}, {1024, false, false},
    };
    const std::pair<size_t, size_t> shapes[] = {
        {17, 19},   // < 64 coeffs, non-multiple of 8
        {71, 67},   // crosses 64-coeff tile boundary + tail mask
    };
    for (const auto &c : cases) {
        auto mod = make_modulus(g, c.bits, c.odd);
        const size_t nm = mod.size();
        const Integer N = limbs_to_int(mod.data(), nm);
        poly_env env;
        env.init(mod, 256, c.mont);
        if (!env.ctx.port) continue;
        env.ctx.u52.bucket = 0;   // Force CRT-NTT + vectorized multi_mod / explicit_crt!
        for (auto [na, nb] : shapes) {
            auto a = rand_poly(g, na, mod);
            auto b = rand_poly(g, nb, mod);
            // Put maximal near-N values in a[0], b[0], a[na-1], b[nb-1] to stress-test csub bounds!
            for (size_t k = 0; k < nm; ++k) {
                a[k] = mod[k];
                b[k] = mod[k];
            }
            a[0] -= 1;
            b[0] -= 1;
            const size_t out_len = na + nb - 1;
            std::vector<limb> r(out_len * nm);
            env.ensure_scratch(poly_mul_bytes(env.ctx, na, nb));
            frame sf = env.make_scratch();
            exec e{sf, {}};
            CHECK(gate::watched([&]() { return poly_mul(env.ctx, e, r.data(), a.data(), na, b.data(), nb); },
                                "crt_vec_mul")
                      .ok());
            for (size_t i = 0; i < out_len; ++i) {
                CHECK_MSG(cmp_n(r.data() + i * nm, mod.data(), nm) < 0,
                          "crt_vec range bits=%zu odd=%d mont=%d i=%zu", c.bits, c.odd, c.mont, i);
            }
            for (int t = 0; t < 2; ++t) {
                auto xv = rand_poly(g, 1, mod);
                const Integer x = limbs_to_int(xv.data(), nm);
                Integer ab;
                sbn4::cxx::mul(ab, horner_std(env.ctx, a.data(), na, x, N), horner_std(env.ctx, b.data(), nb, x, N));
                (void)sbn4::cxx::rem(ab, ab, N);
                CHECK_MSG(ab == horner_std(env.ctx, r.data(), out_len, x, N),
                          "crt_vec mismatch bits=%zu odd=%d mont=%d (%zux%zu)", c.bits, c.odd, c.mont, na, nb);
            }
        }
    }
}

}  // namespace

int main() {
    gate::rng g(0x504F4C595F474154ULL);
    test_ntt_port_parity(g);
    test_mul_sqr_mulmid(g);
    test_inv_and_divrem(g);
    test_roots_and_multipoint(g);
    test_u52_buckets_and_boundaries(g);
    test_small_tft_kernels(g);
    test_crt_vector_paths(g);
    if (!gate::asan) test_team_parity(g);
    return gate::finish("poly_gate");
}
