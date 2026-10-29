// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 integer square root adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/sqrt.md).
// Operations on a of `limbs` limbs (request n), m = ceil(n / 2), protocol fresh_operation (every timed call is one
// complete library call):
//   sqrtrem    s = floor(sqrt(a)), r = a - s^2
//     v4.sqrtrem     sbn4::sqrtrem
//   sqrt       s = floor(sqrt(a))
//     v4.sqrt        sbn4::sqrt
//   sqrtexact  s = sqrt(a), a = t^2 (t random of m limbs, a of exactly n limbs)
//     v4.sqrtexact   sbn4::sqrtexact
// each on the region's value stack and the process team's first `workers` ranks, the exec made once before timing.
// The output check (oracle "residue"; owner 2026-10-22: no GMP oracle): sqrtrem: r <= 2 s limb by limb, and s^2 + r = a
// modulo three primes 2^64 - c (c = 59, 83, 95), a's residues once per input outside the timed window, s's and r's after
// every sample. sqrt: the reference (s0, r0) by sbn4::sqrtrem once per input outside timing, checked the same way, then
// s = s0 limb by limb after every sample; sqrtexact: s = t.
#include "../perf/perf.hpp"
#include "api/mul.hpp"
#include "api/sqrt.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace perf {

namespace {

constexpr uint64_t region_bytes = uint64_t(16) << 30;

constexpr unsigned residue_primes = 3;
constexpr U residue_c[residue_primes] = {59, 83, 95};
struct Residues {
    U r[residue_primes] = {};
};
U fold_mod(unsigned __int128 x, U c) {
    while (x >> 64) x = (x >> 64) * c + U(x);
    const U v = U(x), p = U(0) - c;
    return v >= p ? v - p : v;
}
Residues residues(const U *w, size_t n) {
    Residues out;
    for (size_t i = n; i-- > 0;)
        for (unsigned k = 0; k < residue_primes; ++k)
            out.r[k] = fold_mod((unsigned __int128)out.r[k] * residue_c[k] + w[i], residue_c[k]);
    return out;
}
// r <= 2 s limb by limb (s of m limbs, r of m + 1) and s^2 + r = a modulo the primes.
bool residue_check(const U *s, size_t m, const U *r, const Residues &ar) {
    std::vector<U> t(m + 1);
    t[m] = sbn4::core::add_n(t.data(), s, s, m);
    size_t i = m + 1;
    while (i > 0 && r[i - 1] == t[i - 1]) --i;
    if (i && r[i - 1] > t[i - 1]) return false;
    const Residues sr = residues(s, m), rr = residues(r, m + 1);
    for (unsigned k = 0; k < residue_primes; ++k) {
        const U p = U(0) - residue_c[k];
        if (U(((unsigned __int128)sr.r[k] * sr.r[k] + rr.r[k]) % p) != ar.r[k]) return false;
    }
    return true;
}

enum class Op { sqrtrem, sqrt, sqrtexact };
Op op_of(const std::string &s) { return s == "sqrt" ? Op::sqrt : s == "sqrtexact" ? Op::sqrtexact : Op::sqrtrem; }
sbn4::plan::root_want want_of(Op o) {
    using sbn4::plan::root_want;
    return o == Op::sqrtrem ? root_want::remainder : o == Op::sqrt ? root_want::root : root_want::exact;
}

// bh's facts: the method, the residue's product, the frame (0 on the one-call path without a frame).
std::string geometry(size_t na, sbn4::plan::root_want want, uint64_t frame) {
    using namespace sbn4::plan;
    const sqrt_method m = sqrt_method_for(na);
    std::string g = "{\"algorithm\":" + quote(sqrt_method_name(m)) + ",\"frame_bytes\":" + std::to_string(frame);
    sqrt_plan p;
    if (m == sqrt_method::single && want != root_want::exact && sqrt_query(na, root_want::remainder, {0, 1}, p).ok()) {
        const sqrt_info d = sqrt_describe(p);
        g += ",\"residue\":" +
             quote(d.residue == residue_kind::ring ? "ring" : d.residue == residue_kind::ntt48_ring ? "ntt48 ring" : "low") +
             ",\"ring_limbs\":" + std::to_string(d.ring);
    }
    return g + "}";
}

struct RootValue {
    Buffer a, s, r, s0;
    Residues ar;
    U ah = 0;
    RootValue(size_t n, size_t m) : a(n * 8), s(m * 8), r((m + 1) * 8), s0(m * 8) {}
};

struct Root : Case {
    const size_t n, m;
    const Op op;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<RootValue> values;
    size_t cursor = 0;

    RootValue &next() {
        RootValue &v = values[cursor];
        cursor = cursor + 1 == values.size() ? 0 : cursor + 1;
        return v;
    }
    static void batch_sqrtrem(void *p, size_t calls) {
        auto &c = *static_cast<Root *>(p);
        for (size_t i = 0; i < calls; ++i) {
            RootValue &v = c.next();
            const sbn4::status s = sbn4::sqrtrem(*c.ex, v.s.words(), v.r.words(), v.a.words(), c.n);
            if (!s.ok()) fail("v4.sqrtrem refused", s.needed, s.limit);
        }
    }
    static void batch_sqrt(void *p, size_t calls) {
        auto &c = *static_cast<Root *>(p);
        for (size_t i = 0; i < calls; ++i) {
            RootValue &v = c.next();
            const sbn4::status s = sbn4::sqrt(*c.ex, v.s.words(), v.a.words(), c.n);
            if (!s.ok()) fail("v4.sqrt refused", s.needed, s.limit);
        }
    }
    static void batch_sqrtexact(void *p, size_t calls) {
        auto &c = *static_cast<Root *>(p);
        for (size_t i = 0; i < calls; ++i) {
            RootValue &v = c.next();
            const sbn4::status s = sbn4::sqrtexact(*c.ex, v.s.words(), v.a.words(), c.n);
            if (!s.ok()) fail("v4.sqrtexact refused", s.needed, s.limit);
        }
    }

    explicit Root(const Request &r) : Case(r), n(r.n), m((r.n + 1) / 2), op(op_of(r.operation)) {
        using namespace sbn4::plan;
        const root_want want = want_of(op);
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            const bool mine = (op == Op::sqrtrem && sel.name == "v4.sqrtrem") || (op == Op::sqrt && sel.name == "v4.sqrt") ||
                              (op == Op::sqrtexact && sel.name == "v4.sqrtexact");
            if (!mine) {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            } else {
                j.batch = op == Op::sqrtrem ? batch_sqrtrem : op == Op::sqrt ? batch_sqrt : batch_sqrtexact;
                a.recipe = 32;
                uint64_t frame = 0;
                if (n > sqrt_small_max) {
                    sqrt_plan p;
                    if (!sqrt_query(n, want, {region_bytes, r.workers}, p).ok()) {
                        a.status = "unsupported";
                        a.reason = "sqrt_query refused within the driver's region";
                    }
                    frame = p.frame_bytes;
                }
                a.storage = frame;
                a.geometry = geometry(n, want, frame);
            }
            a.output = (m + (op == Op::sqrtrem ? m + 1 : 0)) * 8;
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("root region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("root team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (n * 0x2345671 + 0x5917)) | 1};
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(n, m);
            auto &v = values.back();
            U *a = v.a.words();
            if (op == Op::sqrtexact) {   // a = t^2 of exactly n limbs: t's top limb at least 2^32 (n even) or below (n odd)
                U *t = v.s0.words();
                for (size_t i = 0; i < m; ++i) t[i] = rng.next();
                if (n % 2) t[m - 1] = (t[m - 1] >> 32) | 1;
                else t[m - 1] |= U(1) << 63;
                std::vector<U> sq(2 * m);
                const sbn4::status s = sbn4::sqr(*ex, sq.data(), t, m);
                if (!s.ok() || sq[n - 1] == 0 || (n < 2 * m && sq[n])) fail("sqrtexact square");
                std::memcpy(a, sq.data(), n * 8);
            } else {
                for (size_t i = 0; i < n; ++i) a[i] = rng.next();
                if (request.data_class == "normalized_random") a[n - 1] |= U(1) << 63;
                if (!a[n - 1]) a[n - 1] = 1;
            }
            v.ar = residues(a, n);
            if (op == Op::sqrt) {   // the reference root, checked by residues
                const sbn4::status s = sbn4::sqrtrem(*ex, v.s0.words(), v.r.words(), a, n);
                if (!s.ok() || !residue_check(v.s0.words(), m, v.r.words(), v.ar)) fail("root reference");
            }
            v.ah = hash(v.a.data, v.a.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) {
            memset(v.s.data, 0xa5, v.s.bytes);
            if (op == Op::sqrtrem) memset(v.r.data, 0xa5, v.r.bytes);
        }
    }
    bool verify() override {
        for (auto &v : values) {
            if (op == Op::sqrtrem) {
                if (!residue_check(v.s.words(), m, v.r.words(), v.ar)) return false;
            } else if (memcmp(v.s.data, v.s0.data, m * 8)) {
                return false;
            }
            if (hash(v.a.data, v.a.bytes) != v.ah) return false;
        }
        return true;
    }
    U output_fingerprint() const override {
        if (values.empty()) return 0;
        const U h = hash(values[0].s.data, m * 8);
        return op == Op::sqrtrem ? h ^ hash(values[0].r.data, (m + 1) * 8) : h;
    }
    U input_fingerprint() const override {
        U h = 1469598103934665603ULL;
        for (const auto &v : values) h = (h ^ v.ah) * 1099511628211ULL;
        return h;
    }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    const bool root = r.operation == "sqrtrem" || r.operation == "sqrt" || r.operation == "sqrtexact";
    return root ? std::make_unique<Root>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"sqrt-v4\",\"operations\":[\"sqrtrem\",\"sqrt\",\"sqrtexact\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.sqrtrem\",\"v4.sqrt\",\"v4.sqrtexact\"]}";
}

}  // namespace perf
