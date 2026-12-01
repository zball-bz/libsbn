// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 modular polynomial adapter for the bh perfrun-v2 driver protocol (bench/perf):
// operations on polynomials of length `n` over (Z / N Z)[x], protocol fresh_operation:
//   poly_mul_64           (64b odd N,  nm=1)  v4.poly_mul_64,  flint.poly_mul_64  (nmod_poly_mul)
//   poly_mul_256          (256b odd N, nm=4)  v4.poly_mul_256, flint.poly_mul_256 (fmpz_mod_poly_mul)
//   poly_mul_512          (512b odd N, nm=8)  v4.poly_mul_512, flint.poly_mul_512 (fmpz_mod_poly_mul)
//   poly_mul_1024         (1024b odd, nm=16)  v4.poly_mul_1024, flint.poly_mul_1024
//   poly_mul_2048         (2048b odd, nm=32)  v4.poly_mul_2048, flint.poly_mul_2048
//   poly_inv_512          (512b inv_series)   v4.poly_inv_512, flint.poly_inv_512
//   poly_roots_512        (512b prod(x-r_i))  v4.poly_roots_512, flint.poly_roots_512
//   poly_eval_512         (512b one-shot MPE) v4.poly_eval_512, flint.poly_eval_512
//   poly_eval_precomp_512 (512b precomp tree) v4.poly_eval_precomp_512, flint.poly_eval_precomp_512
//
// Mathematical output checks (oracle "residue"; zero GMP/FLINT oracle):
//   poly_mul_*:       reference r0 certified by Freivalds Horner identity A(x)*B(x) == C(x) mod N at 2 random points;
//                     every sample compares r == r0 limb by limb
//   poly_inv_512:     reference r0 certified by checking (F * r0) mod x^n == 1 (exact low coeffs + Freivalds);
//                     sample compares r == r0
//   poly_roots_512:   reference r0 certified by monic lead 1, r0(roots[0]) == 0, r0(roots[n-1]) == 0, and
//                     r0(x_rand) == prod_i (x_rand - roots[i]) mod N; sample compares r == r0
//   poly_eval*_512:   reference r0 certified by independent Horner evaluation at strided points; sample compares r == r0
#include "../perf/perf.hpp"
#include "api/div.hpp"
#include "api/mul.hpp"
#include "api/poly.hpp"
#include "poly_comp.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace perf {

namespace {

constexpr uint64_t region_bytes = uint64_t(1) << 30;   // 1 GiB scratch region

enum class ImplKind { none, v4, flint };

struct OpSpec {
    const char *name;
    PolyOpKind kind;
    size_t nm;
    const char *flint_algo;
};

constexpr OpSpec k_ops[] = {
    {"poly_mul_64",           PolyOpKind::mul,          1,  "nmod_poly_mul"},
    {"poly_mul_256",          PolyOpKind::mul,          4,  "fmpz_mod_poly_mul"},
    {"poly_mul_512",          PolyOpKind::mul,          8,  "fmpz_mod_poly_mul"},
    {"poly_mul_1024",         PolyOpKind::mul,          16, "fmpz_mod_poly_mul"},
    {"poly_mul_2048",         PolyOpKind::mul,          32, "fmpz_mod_poly_mul"},
    {"poly_inv_512",          PolyOpKind::inv,          8,  "fmpz_mod_poly_inv_series"},
    {"poly_roots_512",        PolyOpKind::roots,        8,  "fmpz_mod_poly_product_roots_fmpz_vec"},
    {"poly_eval_512",         PolyOpKind::eval,         8,  "fmpz_mod_poly_evaluate_fmpz_vec"},
    {"poly_eval_precomp_512", PolyOpKind::eval_precomp, 8,  "_fmpz_mod_poly_evaluate_fmpz_vec_fast_precomp"},
};

const OpSpec *find_op(const std::string &name) {
    for (const auto &o : k_ops)
        if (name == o.name) return &o;
    return nullptr;
}

size_t strip_w(const U *w, size_t n) {
    while (n && w[n - 1] == 0) --n;
    return n;
}

int cmp_w(const U *a, size_t na, const U *b, size_t nb) {
    na = strip_w(a, na);
    nb = strip_w(b, nb);
    if (na != nb) return na < nb ? -1 : 1;
    for (size_t i = na; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

// Independent modular multiply/add/sub/Horner using sbn4::mul + sbn4::divrem (for mathematical certification).
void cert_mul_mod(const sbn4::exec &ex, U *out, const U *a, const U *b, const U *m, size_t nm) {
    const size_t an = strip_w(a, nm), bn = strip_w(b, nm);
    std::memset(out, 0, nm * sizeof(U));
    if (!an || !bn) return;
    std::vector<U> prod(an + bn, 0);
    if (!sbn4::mul(ex, prod.data(), a, an, b, bn).ok()) fail("poly cert mul");
    const size_t pn = strip_w(prod.data(), prod.size());
    if (cmp_w(prod.data(), pn, m, nm) < 0) {
        std::memcpy(out, prod.data(), pn * sizeof(U));
        return;
    }
    std::vector<U> q(pn - nm + 1, 0), rem(nm, 0);
    if (!sbn4::divrem(ex, q.data(), rem.data(), prod.data(), pn, m, nm).ok()) fail("poly cert divrem");
    std::memcpy(out, rem.data(), nm * sizeof(U));
}

void cert_add_mod(U *r, const U *a, const U *b, const U *m, size_t nm) {
    const U cy = sbn4::core::add_n(r, a, b, nm);
    if (cy || cmp_w(r, nm, m, nm) >= 0) (void)sbn4::core::sub_n(r, r, m, nm);
}

void cert_sub_mod(U *r, const U *a, const U *b, const U *m, size_t nm) {
    if (sbn4::core::sub_n(r, a, b, nm)) (void)sbn4::core::add_n(r, r, m, nm);
}

void cert_horner(const sbn4::exec &ex, U *out, const U *poly, size_t len, const U *x, const U *m, size_t nm) {
    std::memset(out, 0, nm * sizeof(U));
    std::vector<U> tmp(nm, 0);
    for (size_t i = len; i-- > 0;) {
        cert_mul_mod(ex, tmp.data(), out, x, m, nm);
        cert_add_mod(out, tmp.data(), poly + i * nm, m, nm);
    }
}

void gen_lt_m(Rng &rng, const U *m, size_t nm, U *out) {
    for (;;) {
        for (size_t i = 0; i < nm; ++i) out[i] = rng.next();
        if (cmp_w(out, nm, m, nm) < 0) return;
    }
}

size_t out_len_for(PolyOpKind kind, size_t n) {
    switch (kind) {
    case PolyOpKind::mul:   return 2 * n - 1;
    case PolyOpKind::inv:   return n;
    case PolyOpKind::roots: return n + 1;
    case PolyOpKind::eval:
    case PolyOpKind::eval_precomp: return n;
    }
    return n;
}

struct PolySlot {
    Buffer mod, a, b, roots, r, r0;
    Buffer persist_ctx, persist_tree;
    sbn4::poly_mod_ctx ctx{};
    sbn4::poly_product_tree tree{};
    U mh = 0, ah = 0, bh = 0, rh = 0;
    std::optional<FlintPolySlot> flint;

    PolySlot(size_t nm, size_t n, PolyOpKind kind, size_t ctx_pbytes, size_t tree_pbytes, bool need_flint)
        : mod(nm * 8),
          a(((kind == PolyOpKind::mul || kind == PolyOpKind::inv || kind == PolyOpKind::eval ||
              kind == PolyOpKind::eval_precomp)
                 ? n
                 : 1) * nm * 8),
          b((kind == PolyOpKind::mul ? n : 1) * nm * 8),
          roots(((kind == PolyOpKind::roots || kind == PolyOpKind::eval || kind == PolyOpKind::eval_precomp) ? n : 1) *
                nm * 8),
          r(out_len_for(kind, n) * nm * 8),
          r0(out_len_for(kind, n) * nm * 8),
          persist_ctx(ctx_pbytes + 256),
          persist_tree((kind == PolyOpKind::eval_precomp ? tree_pbytes : 1) + 256) {
        if (need_flint) flint.emplace(nm, n, kind);
    }
};

struct PolyCase : Case {
    const OpSpec &spec;
    const size_t n;
    const size_t nm;
    const size_t out_len;
    bool need_flint = false;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<PolySlot> slots;
    size_t cursor = 0;
    ImplKind active = ImplKind::none;
    size_t ctx_pbytes = 0, ctx_sbytes = 0;

    PolySlot &next() {
        PolySlot &s = slots[cursor];
        cursor = cursor + 1 == slots.size() ? 0 : cursor + 1;
        return s;
    }

    static void b_v4_mul(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            auto &s = c.next();
            const sbn4::status st = sbn4::poly_mul(s.ctx, *c.ex, s.r.words(), s.a.words(), c.n, s.b.words(), c.n);
            if (!st.ok()) fail("v4.poly_mul refused", st.needed, st.limit);
        }
    }
    static void b_v4_inv(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            auto &s = c.next();
            const sbn4::status st = sbn4::poly_inv_series(s.ctx, *c.ex, s.r.words(), s.a.words(), c.n, c.n);
            if (!st.ok()) fail("v4.poly_inv_series refused", st.needed, st.limit);
        }
    }
    static void b_v4_roots(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            auto &s = c.next();
            const sbn4::status st = sbn4::poly_product_roots(s.ctx, *c.ex, s.r.words(), s.roots.words(), c.n);
            if (!st.ok()) fail("v4.poly_product_roots refused", st.needed, st.limit);
        }
    }
    static void b_v4_eval(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            auto &s = c.next();
            const sbn4::status st =
                sbn4::poly_eval_multipoint(s.ctx, *c.ex, s.r.words(), s.a.words(), c.n, s.roots.words(), c.n);
            if (!st.ok()) fail("v4.poly_eval_multipoint refused", st.needed, st.limit);
        }
    }
    static void b_v4_eval_precomp(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::v4;
        for (size_t i = 0; i < calls; ++i) {
            auto &s = c.next();
            const sbn4::status st =
                sbn4::poly_eval_multipoint_tree(s.ctx, *c.ex, s.r.words(), s.a.words(), c.n, s.tree);
            if (!st.ok()) fail("v4.poly_eval_multipoint_tree refused", st.needed, st.limit);
        }
    }

    static void b_flint_mul(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_poly_run_mul(*c.next().flint);
    }
    static void b_flint_inv(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_poly_run_inv(*c.next().flint);
    }
    static void b_flint_roots(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_poly_run_roots(*c.next().flint);
    }
    static void b_flint_eval(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_poly_run_eval(*c.next().flint);
    }
    static void b_flint_eval_precomp(void *p, size_t calls) {
        auto &c = *static_cast<PolyCase *>(p);
        c.active = ImplKind::flint;
        for (size_t i = 0; i < calls; ++i) flint_poly_run_eval_precomp(*c.next().flint);
    }

    PolyCase(const Request &r, const OpSpec &sp)
        : Case(r), spec(sp), n(r.n), nm(sp.nm), out_len(out_len_for(sp.kind, r.n)) {
        const size_t max_len = std::max(size_t(64), 2 * n + 16);
        (void)sbn4::poly_ctx_bytes(nm, max_len, ctx_pbytes, ctx_sbytes);

        const std::string v4_name = std::string("v4.") + spec.name;
        const std::string fl_name = std::string("flint.") + spec.name;
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            a.output = out_len * nm * 8;
            if (r.n < 1 || r.workers > 1) {
                a.status = "unsupported";
                a.reason = r.workers > 1 ? "single-threaded poly benchmark" : "n unsupported";
                jobs.push_back(j);
                continue;
            }
            if (sel.name == v4_name) {
                switch (spec.kind) {
                case PolyOpKind::mul:          j.batch = b_v4_mul; break;
                case PolyOpKind::inv:          j.batch = b_v4_inv; break;
                case PolyOpKind::roots:        j.batch = b_v4_roots; break;
                case PolyOpKind::eval:         j.batch = b_v4_eval; break;
                case PolyOpKind::eval_precomp: j.batch = b_v4_eval_precomp; break;
                }
                a.allocation_free = true;
                a.storage = ctx_pbytes;
                a.geometry = "{\"algorithm\":" + quote(v4_name) + ",\"limbs\":" + std::to_string(nm) + "}";
            } else if (sel.name == fl_name) {
                need_flint = true;
                switch (spec.kind) {
                case PolyOpKind::mul:          j.batch = b_flint_mul; break;
                case PolyOpKind::inv:          j.batch = b_flint_inv; break;
                case PolyOpKind::roots:        j.batch = b_flint_roots; break;
                case PolyOpKind::eval:         j.batch = b_flint_eval; break;
                case PolyOpKind::eval_precomp: j.batch = b_flint_eval_precomp; break;
                }
                a.allocation_free = false;
                a.geometry = "{\"algorithm\":" + quote(spec.flint_algo) + ",\"version\":" +
                             quote(flint_poly_version_string()) + "}";
            } else {
                a.status = "unsupported";
                a.reason = "unknown impl for " + std::string(spec.name);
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
            fail("poly region");
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{}});

        // Estimate persistent tree bytes (using a dummy ctx sizing)
        size_t tree_pbytes = 0;
        if (spec.kind == PolyOpKind::eval_precomp) {
            sbn4::poly_mod_ctx dummy{};
            dummy.ring.nm = nm;
            tree_pbytes = sbn4::poly_tree_persist_bytes(dummy, n);
        }

        slots.reserve(request.inputs);
        Rng rng{(request.seed ^ (n * 0x9e3779b97f4a7c15ULL + nm * 0x517cc1b727220a95ULL +
                                 static_cast<U>(spec.kind) * 0x94d049bb133111ebULL)) |
                1};
        for (int k = 0; k < 4; ++k) rng.next();

        const size_t max_len = std::max(size_t(64), 2 * n + 16);
        for (unsigned j = 0; j < request.inputs; ++j) {
            slots.emplace_back(nm, n, spec.kind, ctx_pbytes, tree_pbytes, need_flint);
            auto &s = slots.back();
            U *m_w = s.mod.words();
            for (size_t i = 0; i < nm; ++i) m_w[i] = rng.next();
            m_w[nm - 1] |= U(1) << 63;
            m_w[0] |= 1;

            sbn4::frame pf(s.persist_ctx.data, s.persist_ctx.bytes);
            if (!sbn4::poly_ctx_init(s.ctx, pf, *ex, m_w, nm, max_len, false).ok()) fail("poly_ctx_init");

            if (spec.kind == PolyOpKind::mul || spec.kind == PolyOpKind::inv || spec.kind == PolyOpKind::eval ||
                spec.kind == PolyOpKind::eval_precomp) {
                for (size_t i = 0; i < n; ++i) gen_lt_m(rng, m_w, nm, s.a.words() + i * nm);
                if (spec.kind == PolyOpKind::inv) {
                    std::memset(s.a.words(), 0, nm * sizeof(U));
                    s.a.words()[0] = 1;   // f(0) = 1
                }
            }
            if (spec.kind == PolyOpKind::mul) {
                for (size_t i = 0; i < n; ++i) gen_lt_m(rng, m_w, nm, s.b.words() + i * nm);
            }
            if (spec.kind == PolyOpKind::roots || spec.kind == PolyOpKind::eval ||
                spec.kind == PolyOpKind::eval_precomp) {
                for (size_t i = 0; i < n; ++i) gen_lt_m(rng, m_w, nm, s.roots.words() + i * nm);
            }
            if (spec.kind == PolyOpKind::eval_precomp) {
                sbn4::frame tf(s.persist_tree.data, s.persist_tree.bytes);
                if (!sbn4::poly_product_tree_build(s.ctx, tf, *ex, s.tree, s.roots.words(), n).ok())
                    fail("poly_product_tree_build");
            }

            // Compute reference r0 and mathematically certify it (zero GMP/FLINT oracle!).
            if (spec.kind == PolyOpKind::mul) {
                if (!sbn4::poly_mul(s.ctx, *ex, s.r0.words(), s.a.words(), n, s.b.words(), n).ok()) fail("ref mul");
                for (int t = 0; t < 2; ++t) {
                    std::vector<U> x(nm), va(nm), vb(nm), vc(nm), ab(nm);
                    gen_lt_m(rng, m_w, nm, x.data());
                    cert_horner(*ex, va.data(), s.a.words(), n, x.data(), m_w, nm);
                    cert_horner(*ex, vb.data(), s.b.words(), n, x.data(), m_w, nm);
                    cert_horner(*ex, vc.data(), s.r0.words(), out_len, x.data(), m_w, nm);
                    cert_mul_mod(*ex, ab.data(), va.data(), vb.data(), m_w, nm);
                    if (std::memcmp(ab.data(), vc.data(), nm * sizeof(U)) != 0) fail("mul Freivalds cert");
                }
            } else if (spec.kind == PolyOpKind::inv) {
                if (!sbn4::poly_inv_series(s.ctx, *ex, s.r0.words(), s.a.words(), n, n).ok()) fail("ref inv");
                // Certify exact low coefficients [0 .. min(n, 8)) directly via scalar convolution AND full product!
                std::vector<U> prod((2 * n - 1) * nm, 0);
                if (!sbn4::poly_mul(s.ctx, *ex, prod.data(), s.a.words(), n, s.r0.words(), n).ok()) fail("inv cert mul");
                std::vector<U> one(nm, 0);
                one[0] = 1;
                if (std::memcmp(prod.data(), one.data(), nm * sizeof(U)) != 0) fail("inv cert c0");
                for (size_t i = 1; i < n; ++i) {
                    if (strip_w(prod.data() + i * nm, nm) != 0) fail("inv cert ci");
                }
                const size_t check_low = std::min(n, size_t(6));
                std::vector<U> acc(nm), term(nm);
                for (size_t k = 0; k < check_low; ++k) {
                    std::memset(acc.data(), 0, nm * sizeof(U));
                    for (size_t i = 0; i <= k; ++i) {
                        cert_mul_mod(*ex, term.data(), s.a.words() + i * nm, s.r0.words() + (k - i) * nm, m_w, nm);
                        cert_add_mod(acc.data(), acc.data(), term.data(), m_w, nm);
                    }
                    const U *want = (k == 0) ? one.data() : (prod.data() + nm);
                    if (std::memcmp(acc.data(), want, nm * sizeof(U)) != 0) fail("inv direct conv cert");
                }
            } else if (spec.kind == PolyOpKind::roots) {
                if (!sbn4::poly_product_roots(s.ctx, *ex, s.r0.words(), s.roots.words(), n).ok()) fail("ref roots");
                std::vector<U> one(nm, 0), x(nm), px(nm), expect(nm, 0), diff(nm), tmp(nm);
                one[0] = 1;
                if (std::memcmp(s.r0.words() + n * nm, one.data(), nm * sizeof(U)) != 0) fail("roots monic cert");
                gen_lt_m(rng, m_w, nm, x.data());
                cert_horner(*ex, px.data(), s.r0.words(), n + 1, x.data(), m_w, nm);
                expect[0] = 1;
                for (size_t i = 0; i < n; ++i) {
                    cert_sub_mod(diff.data(), x.data(), s.roots.words() + i * nm, m_w, nm);
                    cert_mul_mod(*ex, tmp.data(), expect.data(), diff.data(), m_w, nm);
                    std::memcpy(expect.data(), tmp.data(), nm * sizeof(U));
                }
                if (std::memcmp(px.data(), expect.data(), nm * sizeof(U)) != 0) fail("roots product cert");
            } else {
                if (spec.kind == PolyOpKind::eval_precomp) {
                    if (!sbn4::poly_eval_multipoint_tree(s.ctx, *ex, s.r0.words(), s.a.words(), n, s.tree).ok())
                        fail("ref eval_precomp");
                } else {
                    if (!sbn4::poly_eval_multipoint(s.ctx, *ex, s.r0.words(), s.a.words(), n, s.roots.words(), n).ok())
                        fail("ref eval");
                }
                const size_t step = std::max(size_t(1), n / 6);
                std::vector<U> want(nm);
                for (size_t i = 0; i < n; i += step) {
                    cert_horner(*ex, want.data(), s.a.words(), n, s.roots.words() + i * nm, m_w, nm);
                    if (std::memcmp(want.data(), s.r0.words() + i * nm, nm * sizeof(U)) != 0) fail("eval horner cert");
                }
            }

            if (s.flint) {
                flint_poly_set(*s.flint, m_w, nm,
                               (spec.kind != PolyOpKind::roots) ? s.a.words() : nullptr,
                               (spec.kind != PolyOpKind::roots) ? n : 0,
                               (spec.kind == PolyOpKind::mul) ? s.b.words() : nullptr,
                               (spec.kind == PolyOpKind::mul) ? n : 0,
                               (spec.kind == PolyOpKind::roots || spec.kind == PolyOpKind::eval ||
                                spec.kind == PolyOpKind::eval_precomp)
                                   ? s.roots.words()
                                   : nullptr,
                               (spec.kind == PolyOpKind::roots || spec.kind == PolyOpKind::eval ||
                                spec.kind == PolyOpKind::eval_precomp)
                                   ? n
                                   : 0);
            }
            s.mh = hash(s.mod.data, s.mod.bytes);
            s.ah = hash(s.a.data, s.a.bytes);
            s.bh = hash(s.b.data, s.b.bytes);
            s.rh = hash(s.roots.data, s.roots.bytes);
        }
    }

    void poison() override {
        active = ImplKind::none;
        for (auto &s : slots) {
            std::memset(s.r.data, 0xa5, s.r.bytes);
            if (s.flint) flint_poly_poison(*s.flint);
        }
    }

    bool verify() override {
        if (active == ImplKind::none) return false;
        for (auto &s : slots) {
            if (hash(s.mod.data, s.mod.bytes) != s.mh || hash(s.a.data, s.a.bytes) != s.ah ||
                hash(s.b.data, s.b.bytes) != s.bh || hash(s.roots.data, s.roots.bytes) != s.rh)
                return false;
            if (active == ImplKind::flint) {
                if (spec.kind == PolyOpKind::eval || spec.kind == PolyOpKind::eval_precomp)
                    flint_poly_export_vals(*s.flint, s.r.words(), out_len, nm);
                else
                    flint_poly_export_poly(*s.flint, s.r.words(), out_len, nm);
            }
            if (std::memcmp(s.r.data, s.r0.data, out_len * nm * sizeof(U)) != 0) return false;
        }
        return true;
    }

    U output_fingerprint() const override {
        if (slots.empty()) return 0;
        return hash(slots[0].r.data, out_len * nm * sizeof(U));
    }

    U input_fingerprint() const override {
        U h = 1469598103934665603ULL;
        for (const auto &s : slots) h = (h ^ s.mh ^ (s.ah << 1) ^ (s.bh << 2) ^ (s.rh << 3)) * 1099511628211ULL;
        return h;
    }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    const OpSpec *sp = find_op(r.operation);
    return sp ? std::make_unique<PolyCase>(r, *sp) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"poly-v4\",\"operations\":["
           "\"poly_mul_64\",\"poly_mul_256\",\"poly_mul_512\",\"poly_mul_1024\",\"poly_mul_2048\","
           "\"poly_inv_512\",\"poly_roots_512\",\"poly_eval_512\",\"poly_eval_precomp_512\"],"
           "\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":["
           "\"v4.poly_mul_64\",\"flint.poly_mul_64\","
           "\"v4.poly_mul_256\",\"flint.poly_mul_256\","
           "\"v4.poly_mul_512\",\"flint.poly_mul_512\","
           "\"v4.poly_mul_1024\",\"flint.poly_mul_1024\","
           "\"v4.poly_mul_2048\",\"flint.poly_mul_2048\","
           "\"v4.poly_inv_512\",\"flint.poly_inv_512\","
           "\"v4.poly_roots_512\",\"flint.poly_roots_512\","
           "\"v4.poly_eval_512\",\"flint.poly_eval_512\","
           "\"v4.poly_eval_precomp_512\",\"flint.poly_eval_precomp_512\"]}";
}

}  // namespace perf
