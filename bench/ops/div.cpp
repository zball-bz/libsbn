// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 integer division adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/div.md).
// Operations, a (numerator_limbs) by b (denominator_limbs), protocol fresh_operation (every timed call is one complete
// library call):
//   divrem     q = floor(a / b), r = a - q b
//     v4.divrem             sbn4::divrem
//   div        q = floor(a / b)
//     v4.div                sbn4::div
//   divexact   q = a / b, a = k b (a's random value less its remainder)
//     v4.divexact           sbn4::divexact
//     v4.divexact.blocks    (libsbn/diag) the plan of div's dispatch for the same want (fdiv_residue's blocks: single or
//                           blocks, nearest on the last block), queried and executed per call: divexact before the
//                           Hensel methods (4237fd3f)
// each on the region's value stack and the process team's first `workers` ranks, the exec made once before timing.
// The output check (oracle "residue"; owner 2026-10-22: no GMP oracle): divrem: r < b limb by limb, and q b + r = a modulo
// three primes 2^64 - c (c = 59, 83, 95), a's and b's residues once per input outside the timed window, q's and r's after
// every sample. A wrong (q, r) with r < b passes only if q b + r - a is a multiple of all three (~2^192). div and
// divexact: the reference (q0, r0) by sbn4::divrem once per input outside timing, checked the same way, then q = q0
// limb by limb after every sample.
#include "../perf/perf.hpp"
#include "api/div.hpp"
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
// r < b limb by limb and q b + r = a modulo the primes.
bool residue_check(const U *q, size_t qn, const U *r, const U *b, size_t nb, const Residues &ar, const Residues &br) {
    size_t i = nb;
    while (i > 0 && r[i - 1] == b[i - 1]) --i;
    if (!i || r[i - 1] > b[i - 1]) return false;
    const Residues qr = residues(q, qn), rr = residues(r, nb);
    for (unsigned k = 0; k < residue_primes; ++k) {
        const U p = U(0) - residue_c[k];
        if (U(((unsigned __int128)qr.r[k] * br.r[k] + rr.r[k]) % p) != ar.r[k]) return false;
    }
    return true;
}

enum class Op { divrem, div, divexact };
Op op_of(const std::string &s) { return s == "div" ? Op::div : s == "divexact" ? Op::divexact : Op::divrem; }
sbn4::plan::residue_want want_of(Op o) {
    using sbn4::plan::residue_want;
    return o == Op::divrem ? residue_want::remainder : o == Op::div ? residue_want::quotient : residue_want::exact;
}

// bh's facts: the method, its blocks or split, the residue's product.
std::string geometry(size_t na, size_t nb, sbn4::plan::residue_want want, sbn4::plan::div_method m, size_t s,
                     uint64_t frame) {
    using namespace sbn4::plan;
    std::string g = "{\"algorithm\":" + quote(div_method_name(m)) + ",\"frame_bytes\":" + std::to_string(frame);
    if (m == div_method::single || m == div_method::blocks || m == div_method::halves) {
        div_plan p;
        if (div_query_method(na, nb, want, m, s, {0, 1}, p).ok()) {
            const div_info d = div_describe(p);
            g += ",\"s\":" + std::to_string(d.s) + ",\"t\":" + std::to_string(d.t);
            if (m != div_method::halves)
                g += ",\"residue\":" +
                     quote(d.residue == residue_kind::ring ? "ring" : d.residue == residue_kind::ntt48_ring ? "ntt48 ring" : "low") +
                     ",\"ring_limbs\":" + std::to_string(d.ring) + ",\"yspec\":" + (d.yspec ? "1" : "0");
        }
    }
    return g + "}";
}

struct DivValue {
    Buffer a, b, q, r, q0;
    Residues ar, br;
    U ah = 0, bh = 0;
    DivValue(size_t na, size_t nb) : a(na * 8), b(nb * 8), q((na - nb + 1) * 8), r(nb * 8), q0((na - nb + 1) * 8) {}
};

struct Division : Case {
    const size_t na, nb, qn;
    const Op op;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<DivValue> values;
    size_t cursor = 0;
    sbn4::plan::div_method forced = sbn4::plan::div_method::word;   // v4.divexact.blocks: div's method and block length
    size_t forced_s = 0;

    DivValue &next() {
        DivValue &v = values[cursor];
        cursor = cursor + 1 == values.size() ? 0 : cursor + 1;
        return v;
    }
    static void batch_divrem(void *p, size_t calls) {
        auto &c = *static_cast<Division *>(p);
        for (size_t i = 0; i < calls; ++i) {
            DivValue &v = c.next();
            const sbn4::status s = sbn4::divrem(*c.ex, v.q.words(), v.r.words(), v.a.words(), c.na, v.b.words(), c.nb);
            if (!s.ok()) fail("v4.divrem refused", s.needed, s.limit);
        }
    }
    static void batch_div(void *p, size_t calls) {
        auto &c = *static_cast<Division *>(p);
        for (size_t i = 0; i < calls; ++i) {
            DivValue &v = c.next();
            const sbn4::status s = sbn4::div(*c.ex, v.q.words(), v.a.words(), c.na, v.b.words(), c.nb);
            if (!s.ok()) fail("v4.div refused", s.needed, s.limit);
        }
    }
    static void batch_divexact(void *p, size_t calls) {
        auto &c = *static_cast<Division *>(p);
        for (size_t i = 0; i < calls; ++i) {
            DivValue &v = c.next();
            const sbn4::status s = sbn4::divexact(*c.ex, v.q.words(), v.a.words(), c.na, v.b.words(), c.nb);
            if (!s.ok()) fail("v4.divexact refused", s.needed, s.limit);
        }
    }
    static void batch_divexact_blocks(void *p, size_t calls) {
        using namespace sbn4::plan;
        auto &c = *static_cast<Division *>(p);
        const sbn4::exec &e = *c.ex;
        for (size_t i = 0; i < calls; ++i) {
            DivValue &v = c.next();
            div_plan pl;
            const sbn4::status s = div_query_method(c.na, c.nb, residue_want::exact, c.forced, c.forced_s,
                                                    {e.stack.room(1), e.team.t ? e.team.width : 1u}, pl);
            if (!s.ok()) fail("v4.divexact.blocks refused", s.needed, s.limit);
            div_execute(pl, e, v.q.words(), nullptr, v.a.words(), v.b.words());
        }
    }

    explicit Division(const Request &r)
        : Case(r), na(r.nn), nb(r.n), qn(r.nn >= r.n && r.n ? r.nn - r.n + 1 : 0), op(op_of(r.operation)) {
        using namespace sbn4::plan;
        const residue_want want = want_of(op);
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            const bool diag = sel.name == "v4.divexact.blocks";
            const bool mine = (op == Op::divrem && sel.name == "v4.divrem") || (op == Op::div && sel.name == "v4.div") ||
                              (op == Op::divexact && (sel.name == "v4.divexact" || diag));
            if (!nb || na < nb) {
                a.status = "unsupported";
                a.reason = "division needs numerator_limbs >= denominator_limbs >= 1";
            } else if (!mine) {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            } else {
                j.batch = op == Op::divrem ? batch_divrem : op == Op::div ? batch_div : diag ? batch_divexact_blocks : batch_divexact;
                a.recipe = 31;
                div_method m = div_method_for(na, nb, want);
                size_t s = 0;
                if (diag) {   // div's method and its block length, for divexact
                    m = forced = div_method_for(na, nb, residue_want::quotient);
                    div_plan p;
                    if (m == div_method::blocks && div_query(na, nb, residue_want::quotient, {0, 1}, p).ok())
                        s = forced_s = size_t(p.s);
                }
                uint64_t frame = 0;
                if (m == div_method::single || m == div_method::blocks || m == div_method::halves || diag) {
                    div_plan p;
                    if (!div_query_method(na, nb, want, m, s, {region_bytes, r.workers}, p).ok()) {
                        a.status = "unsupported";
                        a.reason = "div_query refused within the driver's region";
                    }
                    frame = p.frame_bytes;
                }
                a.storage = frame;
                a.geometry = geometry(na, nb, want, m, s, frame);
            }
            a.output = (qn + (op == Op::divrem ? nb : 0)) * 8;
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("division region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("division team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (na * 0x2345671 + nb)) | 1};
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(na, nb);
            auto &v = values.back();
            U *a = v.a.words(), *b = v.b.words();
            for (;;) {
                for (size_t i = 0; i < na; ++i) a[i] = rng.next();
                for (size_t i = 0; i < nb; ++i) b[i] = rng.next();
                if (request.data_class == "normalized_random") {
                    a[na - 1] |= U(1) << 63;
                    b[nb - 1] |= U(1) << 63;
                }
                if (!b[nb - 1]) b[nb - 1] = 1;
                if (op == Op::divexact && na == nb && a[na - 1] <= b[nb - 1]) a[na - 1] = b[nb - 1] + 1;   // q0 >= 1
                if (!a[na - 1]) a[na - 1] = 1;
                if (op == Op::divrem) break;
                // the reference quotient and remainder, checked by residues
                const Residues ar = residues(a, na), br = residues(b, nb);
                const sbn4::status s = sbn4::divrem(*ex, v.q0.words(), v.r.words(), a, na, b, nb);
                if (!s.ok() || !residue_check(v.q0.words(), qn, v.r.words(), b, nb, ar, br)) fail("division reference");
                if (op == Op::div) break;
                // divexact: a - r = q0 b; its top limb nonzero, else draw again
                const U borrow = sbn4::core::sub_n(a, a, v.r.words(), nb);
                if (borrow) (void)sbn4::core::sub_1(a + nb, na - nb, borrow);
                if (a[na - 1]) break;
            }
            v.ar = residues(a, na);
            v.br = residues(b, nb);
            v.ah = hash(v.a.data, v.a.bytes);
            v.bh = hash(v.b.data, v.b.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) {
            memset(v.q.data, 0xa5, v.q.bytes);
            if (op == Op::divrem) memset(v.r.data, 0xa5, v.r.bytes);
        }
    }
    bool verify() override {
        for (auto &v : values) {
            if (op == Op::divrem) {
                if (!residue_check(v.q.words(), qn, v.r.words(), v.b.words(), nb, v.ar, v.br)) return false;
            } else if (memcmp(v.q.data, v.q0.data, qn * 8)) {
                return false;
            }
            if (hash(v.a.data, v.a.bytes) != v.ah || hash(v.b.data, v.b.bytes) != v.bh) return false;
        }
        return true;
    }
    U output_fingerprint() const override {
        if (values.empty()) return 0;
        const U h = hash(values[0].q.data, qn * 8);
        return op == Op::divrem ? h ^ hash(values[0].r.data, nb * 8) : h;
    }
    U input_fingerprint() const override {
        U h = 1469598103934665603ULL;
        for (const auto &v : values) {
            h = (h ^ v.ah) * 1099511628211ULL;
            h = (h ^ v.bh) * 1099511628211ULL;
        }
        return h;
    }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    const bool division = r.operation == "divrem" || r.operation == "div" || r.operation == "divexact";
    return division ? std::make_unique<Division>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"div-v4\",\"operations\":[\"divrem\",\"div\",\"divexact\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.divrem\",\"v4.div\",\"v4.divexact\",\"v4.divexact.blocks\"]}";
}

}  // namespace perf
