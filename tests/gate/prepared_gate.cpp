// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 01 "预备对象": a prepared object (a plan, tables, a stored spectrum, a basis) is immutable after its prepare
// and may be read by several threads at once. For each kind: its bytes are hashed, it runs once alone (the reference),
// then on four threads at once (each with its own region for the temporaries), twice each; every run's result equals
// the reference and the object's hash is unchanged after them. Kinds: the product plans (PQ16 and NTT48 routes), the
// middle product's, division, square root, gcd, both radix directions, an fp division, a constant, the prime sieve; the
// PQ16 tables (core::pq16_prepare), NTT48's (ntt48_prepare), a stored PQ16 spectrum with its tables, an exp basis.
#include "api/fp.hpp"
#include "api/radix.hpp"
#include "core/pq16/pq16.hpp"
#include "nt/prime_sieve.hpp"
#include "plan/div.hpp"
#include "plan/fexp.hpp"
#include "plan/gcd.hpp"
#include "plan/mul.hpp"
#include "plan/mulmid.hpp"
#include "plan/ntt48.hpp"
#include "plan/spectrum.hpp"
#include "plan/sqrt.hpp"
#include "region/region.hpp"
#include "series/constant.hpp"
#include "series/exp_basis.hpp"
#include "support/gate.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

using sbn4::core::limb;
namespace pl = sbn4::plan;
namespace se = sbn4::series;
using vec = std::vector<limb>;
using bytes = std::vector<uint8_t>;
gate::rng R(0x70726570);
constexpr unsigned threads = 4, rounds = 2;
unsigned kinds = 0;

vec random(size_t n) {
    vec v(n);
    for (auto &w : v) w = R();
    v.back() |= limb(1) << 63;
    return v;
}
uint64_t fnv(const void *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t *>(p)[i]) * 0x100000001b3ull;
    return h;
}
template <class T> bytes of(const T *p, size_t n) {
    const auto *b = reinterpret_cast<const uint8_t *>(p);
    return bytes(b, b + n * sizeof(T));
}
// 64-byte aligned storage the caller holds (tables, spectra, scratch)
struct block {
    void *p;
    size_t n;
    explicit block(size_t bytes) : p(std::aligned_alloc(64, (bytes + 63) / 64 * 64 + 64)), n(bytes) {}
    ~block() { std::free(p); }
};
// a region of its own for one runner (ok: created; the workers report through the job's count, CHECK is not
// thread-safe)
struct own {
    sbn4::region reg;
    bool ok;
    own() {
        sbn4::region_options o;
        o.bytes = uint64_t(1) << 28;
        ok = reg.create(o).ok();
    }
};

// The object [obj, obj + n) and the job job(exec) -> the result's bytes: the reference alone, then threads x rounds at
// once; every result as the reference, the object's bytes as before. parts: further objects (tables, a spectrum).
struct span {
    const void *p;
    size_t n;
};
template <class Job> void shared(const char *name, std::initializer_list<span> objects, Job &&job) {
    std::vector<uint64_t> h0;
    for (const span &s : objects) h0.push_back(fnv(s.p, s.n));
    bytes want;
    {
        own o;
        CHECK(o.ok);
        want = job(o.reg.exec());
    }
    std::atomic<unsigned> ready{0};
    std::atomic<unsigned> bad{0};
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < threads; ++t)
        ts.emplace_back([&] {
            own o;
            ready.fetch_add(1);
            if (!o.ok) {
                bad.fetch_add(rounds);
                return;
            }
            const sbn4::exec e = o.reg.exec();
            while (ready.load() < threads) {
            }
            for (unsigned r = 0; r < rounds; ++r)
                if (job(e) != want) bad.fetch_add(1);
        });
    for (auto &t : ts) t.join();
    CHECK_MSG(!bad.load(), "%s: %u of %u shared runs differ from the run alone", name, bad.load(), threads * rounds);
    unsigned i = 0;
    for (const span &s : objects) CHECK_MSG(fnv(s.p, s.n) == h0[i++], "%s: object %u changed by its runs", name, i);
    ++kinds;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    const pl::mul_limits lim{};
    own main_region;
    CHECK(main_region.ok);
    const sbn4::exec me = main_region.reg.exec();

    // product plans: a PQ16 route and an NTT48 one
    for (size_t n : {size_t(20000), size_t(120000)}) {
        const vec a = random(n), b = random(n);
        pl::mul_plan p;
        CHECK(pl::mul_query(n, n, false, lim, p).ok());
        shared(n < 50000 ? "mul plan (M)" : "mul plan (L)", {{&p, sizeof p}}, [&](const sbn4::exec &e) {
            vec r(2 * n);
            pl::mul_execute(p, e, r.data(), a.data(), b.data());
            return of(r.data(), r.size());
        });
    }
    {   // the middle product
        const vec a = random(20000), b = random(8000);
        pl::mulmid_plan p;
        CHECK(pl::mulmid_query(20000, 8000, lim, p).ok() && !p.spare);
        shared("mulmid plan", {{&p, sizeof p}}, [&](const sbn4::exec &e) {
            vec r(12001);
            pl::mulmid_execute(p, e, r.data(), a.data(), b.data());
            return of(r.data(), r.size());
        });
    }
    {   // division, square root, gcd
        const vec a = random(40000), b = random(15000);
        pl::div_plan dp;
        CHECK(pl::div_query(40000, 15000, pl::residue_want::remainder, lim, dp).ok());
        shared("div plan", {{&dp, sizeof dp}}, [&](const sbn4::exec &e) {
            vec q(25001), r(15000);
            pl::div_execute(dp, e, q.data(), r.data(), a.data(), b.data());
            bytes out = of(q.data(), q.size()), rb = of(r.data(), r.size());
            out.insert(out.end(), rb.begin(), rb.end());
            return out;
        });
        pl::sqrt_plan sp;
        CHECK(pl::sqrt_query(40000, pl::root_want::remainder, lim, sp).ok());
        shared("sqrt plan", {{&sp, sizeof sp}}, [&](const sbn4::exec &e) {
            vec s(20000), r(20001);
            pl::sqrt_execute(sp, e, s.data(), r.data(), a.data());
            bytes out = of(s.data(), s.size()), rb = of(r.data(), r.size());
            out.insert(out.end(), rb.begin(), rb.end());
            return out;
        });
        const vec g1 = random(6000), g2 = random(5500);
        pl::gcd_plan gp;
        CHECK(pl::gcd_query(6000, 5500, lim, gp).ok());
        shared("gcd plan", {{&gp, sizeof gp}}, [&](const sbn4::exec &e) {
            vec g(5500);
            const size_t gn = pl::gcd_execute(gp, e, g.data(), g1.data(), g2.data());
            return of(g.data(), gn);
        });
    }
    {   // radix both ways
        const vec m = random(20000);
        const sbn4::format_shape fs{10, 20000, 0, 0, sbn4::radix_mode::exact};
        pl::format_plan fp;
        CHECK(pl::format_query(fs, nullptr, lim, fp).ok());
        shared("format plan", {{&fp, sizeof fp}}, [&](const sbn4::exec &e) {
            bytes out(fp.layout.bytes);
            (void)pl::format_execute(fp, e, out.data(), m.data());
            return out;
        });
        bytes digits(300000);
        for (auto &c : digits) c = uint8_t('0' + R.below(10));
        const sbn4::parse_shape ps{10, 300000, 0, 0};
        pl::parse_plan pp;
        CHECK(pl::parse_query(ps, nullptr, lim, pp).ok());
        shared("parse plan", {{&pp, sizeof pp}}, [&](const sbn4::exec &e) {
            vec out(pp.limbs);
            (void)pl::parse_execute(pp, e, out.data(), digits.data());
            return of(out.data(), out.size());
        });
    }
    {   // an fp division (k 3000)
        const vec da = random(3000), db = random(3000);
        const sbn4::fp::fx x{da.data(), 0, 3000}, y{db.data(), 0, 3000};
        pl::fp_plan p;
        CHECK(pl::fp_div_query(3000, 3000, lim, p).ok());
        shared("fp division plan", {{&p, sizeof p}}, [&](const sbn4::exec &e) {
            vec z(3100);
            const sbn4::fp::fxr o = pl::fp_div_execute(p, e, z.data(), x, y);
            bytes out = of(z.data(), sbn4::fp::len(o.ns));
            const bytes head = of(&o, 1);
            out.insert(out.end(), head.begin(), head.end());
            return out;
        });
    }
    {   // a constant (pi to 10000 limbs) and the prime sieve
        auto cp = std::make_unique<se::constant_plan>();
        CHECK(se::constant_query(se::constant_id::pi, -64 * 10000, {}, {}, *cp).ok());
        shared("constant plan", {{cp.get(), sizeof *cp}}, [&](const sbn4::exec &e) {
            vec z(cp->limbs + 8);
            const sbn4::fp::fxr o = se::constant_execute(*cp, e, z.data());
            return of(z.data(), sbn4::fp::len(o.ns));
        });
        sbn4::nt::prime_sieve_plan p;
        const uint64_t a = uint64_t(1) << 40;
        CHECK(sbn4::nt::prime_sieve_query(a, a + 20000000, {}, p).ok());
        shared("prime sieve plan", {{&p, sizeof p}}, [&](const sbn4::exec &e) {
            const uint64_t n = sbn4::nt::prime_sieve_count(p, e);
            return of(&n, 1);
        });
    }
    {   // PQ16 tables, each thread with its own scratch
        const size_t n = 8000;
        const vec a = random(n), b = random(n);
        const sbn4::core::pq16_shape s = sbn4::core::pq16_search(n, n, false);
        CHECK(s.nfull && sbn4::core::pq16_supported(s, n, n));
        block tb(sbn4::core::pq16_table_bytes(s) + 128);   // (its take at 128-byte alignment)
        sbn4::frame f(tb.p, tb.n);
        const auto *t = sbn4::core::pq16_prepare(f, s);
        const size_t sb = sbn4::core::pq16_scratch_bytes(s, n, n);
        shared("PQ16 tables", {{tb.p, tb.n}}, [&](const sbn4::exec &) {
            block w(sb);
            vec r(2 * n);
            sbn4::core::mul_pq16(r.data(), a.data(), n, b.data(), n, *t, w.p, sb);
            return of(r.data(), r.size());
        });
    }
    {   // NTT48 tables, each thread with its own work
        const size_t n = 100000;
        const vec a = random(n), b = random(n);
        pl::ntt48_plan p;
        CHECK(pl::ntt48_query(n, n, false, {}, p).ok());
        block tb(p.table_bytes);
        sbn4::frame f(tb.p, tb.n);
        const void *h = pl::ntt48_prepare(p, f);
        shared("NTT48 tables", {{tb.p, tb.n}, {&p, sizeof p}}, [&](const sbn4::exec &) {
            void *w = std::aligned_alloc(p.work_alignment < 64 ? 64 : p.work_alignment,
                                         (p.work_bytes + 4095) / 4096 * 4096 + 4096);
            vec r(2 * n);
            pl::ntt48_execute(p, h, r.data(), a.data(), b.data(), w);
            std::free(w);
            return of(r.data(), r.size());
        });
    }
    {   // a stored PQ16 spectrum (b of 3000 limbs) applied to different a: the tables and the spectrum shared
        const pl::spectrum_use u[1] = {{6000, 3000, pl::spectrum_mode::linear}};
        pl::spectrum_plan p;
        CHECK(pl::spectrum_query(0, u, 1, p).ok());
        const vec b = random(3000), a = random(6000);
        block tb(p.table_bytes + 128), spec(p.spectrum_bytes);
        sbn4::frame f(tb.p, tb.n);
        const void *t = pl::spectrum_tables(p, f);
        pl::spectrum_forward(p, t, me, spec.p, b.data(), 3000);
        shared("stored spectrum", {{tb.p, tb.n}, {spec.p, spec.n}, {&p, sizeof p}}, [&](const sbn4::exec &e) {
            vec r(9000);
            pl::spectrum_apply(p, t, e, r.data(), a.data(), 6000, spec.p, b.data(), 3000, pl::spectrum_mode::linear);
            return of(r.data(), r.size());
        });
    }
    {   // an exp basis (13 primes, k 4200) read by fp exp at 4000 limbs
        se::exp_basis_plan bp;
        CHECK(se::exp_basis_query(13, 4200, {}, bp).ok());
        block blk(bp.bytes);
        se::exp_basis_build(bp, me, blk.p);
        pl::fp_exp_basis v;
        CHECK(pl::fp_exp_basis_open(blk.p, bp.bytes, v).ok());
        const vec dx = random(4000);
        const sbn4::fp::fx x{dx.data(), 0, 4000};
        shared("exp basis", {{blk.p, bp.bytes}}, [&](const sbn4::exec &e) {
            vec z(4100);
            sbn4::fp::fxr o{};
            if (!pl::fp_exp_call(e, o, z.data(), x, -64 * 4000, v).ok()) return bytes{};   // (differs: counted)
            return of(z.data(), sbn4::fp::len(o.ns));
        });
    }
    std::printf("prepared_gate: %u kinds of prepared object, each on %u threads at once x %u rounds, unchanged, %.2f s\n",
                kinds, threads, rounds, gate::seconds() - t0);
    return gate::finish("prepared_gate");
}
