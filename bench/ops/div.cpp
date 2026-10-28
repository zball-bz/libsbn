// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 integer division adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/div.md).
// Operation divrem: a (numerator_limbs) by b (denominator_limbs), q = floor(a / b), r = a - q b. Protocol
// fresh_operation: every timed call is one complete library call.
//   v4.divrem   sbn4::divrem on the region's value stack and the process team's first `workers` ranks, the exec made
//               once before timing
// The output check (oracle "residue"; owner 2026-10-22: no GMP oracle): r < b limb by limb, and q b + r = a modulo three
// primes 2^64 - c (c = 59, 83, 95), a's and b's residues once per input outside the timed window, q's and r's after
// every sample. A wrong (q, r) with r < b passes only if q b + r - a is a multiple of all three (~2^192).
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

// bh's facts: the method, its blocks, the residue's product.
std::string geometry(size_t na, size_t nb, uint64_t frame) {
    using namespace sbn4::plan;
    const div_method m = div_method_for(na, nb, residue_want::remainder, 0);
    std::string g = "{\"algorithm\":" + quote(div_method_name(m)) + ",\"frame_bytes\":" + std::to_string(frame);
    if (m == div_method::single || m == div_method::blocks) {
        div_plan p;
        if (div_query(na, nb, residue_want::remainder, 0, {0, 1}, p).ok()) {
            const div_info d = div_describe(p);
            g += ",\"s\":" + std::to_string(d.s) + ",\"t\":" + std::to_string(d.t) + ",\"residue\":" +
                 quote(d.residue == residue_kind::ring ? "ring" : d.residue == residue_kind::ntt48_ring ? "ntt48 ring" : "low") + ",\"ring_limbs\":" + std::to_string(d.ring) +
                 ",\"yspec\":" + (d.yspec ? "1" : "0");
        }
    }
    return g + "}";
}

struct DivValue {
    Buffer a, b, q, r;
    Residues ar, br;
    U ah = 0, bh = 0;
    DivValue(size_t na, size_t nb) : a(na * 8), b(nb * 8), q((na - nb + 1) * 8), r(nb * 8) {}
};

struct Division : Case {
    const size_t na, nb, qn;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<DivValue> values;
    size_t cursor = 0;

    static void batch(void *p, size_t calls) {
        auto &c = *static_cast<Division *>(p);
        const sbn4::exec &e = *c.ex;
        for (size_t i = 0; i < calls; ++i) {
            DivValue &v = c.values[c.cursor];
            c.cursor = c.cursor + 1 == c.values.size() ? 0 : c.cursor + 1;
            const sbn4::status s = sbn4::divrem(e, v.q.words(), v.r.words(), v.a.words(), c.na, v.b.words(), c.nb);
            if (!s.ok()) fail("v4.divrem refused", s.needed, s.limit);
        }
    }

    explicit Division(const Request &r) : Case(r), na(r.nn), nb(r.n), qn(r.nn >= r.n && r.n ? r.nn - r.n + 1 : 0) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            if (!nb || na < nb) {
                a.status = "unsupported";
                a.reason = "divrem needs numerator_limbs >= denominator_limbs >= 1";
            } else if (sel.name == "v4.divrem") {
                j.batch = batch;
                a.recipe = 31;
                uint64_t frame = 0;
                using namespace sbn4::plan;
                const div_method m = div_method_for(na, nb, residue_want::remainder, 0);
                if (m == div_method::single || m == div_method::blocks) {
                    div_plan p;
                    if (!div_query(na, nb, residue_want::remainder, 0, {region_bytes, r.workers}, p).ok()) {
                        a.status = "unsupported";
                        a.reason = "div_query refused within the driver's region";
                    }
                    frame = p.frame_bytes;
                }
                a.storage = frame;
                a.geometry = geometry(na, nb, frame);
            } else {
                a.status = "unsupported";
                a.reason = "unknown implementation";
            }
            a.output = (qn + nb) * 8;
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("divrem region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("divrem team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (na * 0x2345671 + nb)) | 1};
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(na, nb);
            auto &v = values.back();
            for (size_t i = 0; i < na; ++i) v.a.words()[i] = rng.next();
            for (size_t i = 0; i < nb; ++i) v.b.words()[i] = rng.next();
            if (request.data_class == "normalized_random") {
                v.a.words()[na - 1] |= U(1) << 63;
                v.b.words()[nb - 1] |= U(1) << 63;
            }
            if (!v.b.words()[nb - 1]) v.b.words()[nb - 1] = 1;
            v.ar = residues(v.a.words(), na);
            v.br = residues(v.b.words(), nb);
            v.ah = hash(v.a.data, v.a.bytes);
            v.bh = hash(v.b.data, v.b.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) memset(v.q.data, 0xa5, v.q.bytes), memset(v.r.data, 0xa5, v.r.bytes);
    }
    bool verify() override {
        for (auto &v : values) {
            const U *r = v.r.words(), *b = v.b.words();
            size_t i = nb;
            while (i > 0 && r[i - 1] == b[i - 1]) --i;
            if (!i || r[i - 1] > b[i - 1]) return false;   // r < b
            const Residues qr = residues(v.q.words(), qn), rr = residues(r, nb);
            for (unsigned k = 0; k < residue_primes; ++k) {
                const U p = U(0) - residue_c[k];
                const U lhs = U(((unsigned __int128)qr.r[k] * v.br.r[k] + rr.r[k]) % p);
                if (lhs != v.ar.r[k]) return false;
            }
            if (hash(v.a.data, v.a.bytes) != v.ah || hash(v.b.data, v.b.bytes) != v.bh) return false;
        }
        return true;
    }
    U output_fingerprint() const override { return values.empty() ? 0 : hash(values[0].q.data, qn * 8) ^ hash(values[0].r.data, nb * 8); }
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

std::unique_ptr<Case> make_case(const Request &r) { return r.operation == "divrem" ? std::make_unique<Division>(r) : nullptr; }

const char *registry() {
    return "{\"adapter\":\"div-v4\",\"operations\":[\"divrem\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.divrem\"]}";
}

}  // namespace perf
