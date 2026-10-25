// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 middle-product adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/mulmid.md).
// Operation mulmid: a (an limbs) x b (bn limbs), an >= bn, the window r[0 .. an-bn+1) (bh's case at n: the Newton shape
// (2n - 1) x n, GMP's mpn_mulmid_n shape). Protocol fresh_operation: every timed call is one complete library call.
//   v4.mulmid       sbn4::mulmid on the region's value stack and the process team's first `workers` ranks, the exec
//                   made once before timing
//   v4.mulmid.full  sbn4::mul of the same operands, the whole product: what the middle product saves against
//   v4.mulmid.nn    sbn4::mul of a's top bn limbs by b, the bn x bn product: the cost the middle product approaches,
//                   timed in the same processes (its output checked by the hash of its product)
// The output check (oracle "window"): the exact window of the product, from sbn4::mul once per input outside the timed
// window; after every sample the middle product's output is that window plus c within its plan's [c_min, c_max]
// (docs/proofs/mulmid-error.md), the full product's window the window itself; the operands unchanged.
#include "../perf/perf.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace perf {

namespace {

// The region: address space (pages commit on first use), wide enough for every grid point to 2^23 limbs to take its
// plan's first ladder step (the query's limit is the same constant).
constexpr uint64_t region_bytes = uint64_t(16) << 30;

// bh's facts (bench/perf/mulmid_facts.py): the algorithm by name, the team ranks, the transform's primes, trunk or digit
// bits and codec, the ring's limbs, the window error.
std::string geometry(const sbn4::mulmid_plan &p) {
    const sbn4::mulmid_info d = sbn4::mulmid_describe(p);
    using A = sbn4::mulmid_algorithm;
    using M = sbn4::mul_algorithm;
    std::string name = d.algorithm == A::basecase ? "basecase band" : d.algorithm == A::u52 ? "u52 middle"
                     : d.algorithm == A::pq16_ring ? "PQ16 FFT ring" : d.algorithm == A::pq16_fold ? "PQ16 FFT ring folded"
                     : d.algorithm == A::ntt48_ring ? "Flat NTT ring"
                     : d.algorithm == A::ntt48_middle ? "Flat NTT middle (transposed TFT)"
                     : d.algorithm == A::ntt48_middle_bailey ? "Bailey NTT middle (transposed TFT)" : "";
    if (d.algorithm == A::full) {
        const M m = d.product.algorithm;
        name = std::string("full product: ") + (m == M::basecase ? "scalar" : m == M::u52 ? "u52" : m == M::pq16 ? "PQ16 FFT"
                                                : m == M::pq16_fold ? "PQ16 FFT fold" : m == M::ntt48_flat ? "Flat NTT"
                                                : m == M::ntt48_bailey ? "Bailey NTT" : "Flat NTT fold");
    }
    std::string g = "{\"algorithm\":" + quote(name) + ",\"name\":" + quote(sbn4::mulmid_algorithm_name(d.algorithm)) +
                    ",\"workers\":" + std::to_string(d.product.width ? d.product.width : 1) + ",\"frame_bytes\":" +
                    std::to_string(p.frame_bytes) + ",\"c_min\":" + std::to_string(d.c_min) + ",\"c_max\":" +
                    std::to_string(d.c_max);
    const bool pq = d.algorithm == A::pq16_ring || d.algorithm == A::pq16_fold || (d.algorithm == A::full && (d.product.algorithm == M::pq16 ||
                                                                               d.product.algorithm == M::pq16_fold));
    const bool ntt = d.algorithm == A::ntt48_ring || d.algorithm == A::ntt48_middle || d.algorithm == A::ntt48_middle_bailey ||
                     (d.algorithm == A::full && (d.product.algorithm == M::ntt48_flat || d.product.algorithm == M::ntt48_bailey ||
                                                  d.product.algorithm == M::ntt48_fold));
    if (pq)
        g += ",\"codec\":" + std::to_string(d.product.codec) + ",\"trunk_bits\":" + std::to_string(d.product.bits) +
             ",\"N\":" + std::to_string(d.product.transform) + ",\"radix\":" + std::to_string(d.product.radix);
    if (ntt) g += ",\"np\":" + std::to_string(d.product.np) + ",\"trunk_bits\":" + std::to_string(d.product.bits);
    if (d.product.ring) g += ",\"ring_limbs\":" + std::to_string(d.product.ring);
    return g + "}";
}

// v4.mulmid.alt: the middle product with another tuning table, for same-run comparisons of two tables on one archive
// (as mul's v4.service.alt): the blob at $SBN4_ALT_TUNING, loaded once; null when unset or refused.
const sbn4::plan::tuning *alt_tuning() {
    static std::vector<uint64_t> mem(1 << 16), scratch(1 << 17);
    static const sbn4::plan::tuning *t = [] {
        const char *p = std::getenv("SBN4_ALT_TUNING");
        const sbn4::plan::tuning *out = nullptr;
        if (!p) return out;
        sbn4::frame tables(mem.data(), mem.size() * 8), s(scratch.data(), scratch.size() * 8);
        return sbn4::plan::tuning_load(tables, s, p, out).ok() ? out : nullptr;
    }();
    return t;
}

struct MidValue {
    Buffer a, b, out, want;   // out: the whole product's room (v4.mulmid writes its window, v4.mulmid.full all of it)
    U ah = 0, bh = 0, nnh = 0;   // nnh: the hash of v4.mulmid.nn's product
    MidValue(size_t an, size_t bn) : a(an * 8), b(bn * 8), out((an + bn) * 8), want((an - bn + 1) * 8) {}
};

struct Middle : Case {
    const size_t an, bn, len;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<MidValue> values;
    size_t cursor = 0;
    int c_min = -1, c_max = 1;
    unsigned last = 0;   // the implementation of the last sample: 0 the middle product, 1 the full product, 2 n x n
    bool nn = false;     // a v4.mulmid.nn selection (its reference product is hashed at initialize)

    MidValue &next_input() {
        MidValue &v = values[cursor];
        cursor = cursor + 1 == values.size() ? 0 : cursor + 1;
        return v;
    }
    static void mid_batch(void *p, size_t calls) {
        auto &c = *static_cast<Middle *>(p);
        c.last = 0;
        const sbn4::exec &e = *c.ex;
        for (size_t i = 0; i < calls; ++i) {
            MidValue &v = c.next_input();
            const sbn4::status s = sbn4::mulmid(e, v.out.words(), v.a.words(), c.an, v.b.words(), c.bn);
            if (!s.ok()) fail("v4.mulmid refused", s.needed, s.limit);
        }
    }
    static void alt_batch(void *p, size_t calls) {
        auto &c = *static_cast<Middle *>(p);
        c.last = 0;
        const sbn4::exec &e = *c.ex;
        const sbn4::plan::tuning &tu = *alt_tuning();
        for (size_t i = 0; i < calls; ++i) {
            MidValue &v = c.next_input();
            const sbn4::status s = sbn4::mulmid(e, v.out.words(), v.a.words(), c.an, v.b.words(), c.bn, tu);
            if (!s.ok()) fail("v4.mulmid.alt refused", s.needed, s.limit);
        }
    }
    static void full_batch(void *p, size_t calls) {
        auto &c = *static_cast<Middle *>(p);
        c.last = 1;
        const sbn4::exec &e = *c.ex;
        for (size_t i = 0; i < calls; ++i) {
            MidValue &v = c.next_input();
            const sbn4::status s = sbn4::mul(e, v.out.words(), v.a.words(), c.an, v.b.words(), c.bn);
            if (!s.ok()) fail("v4.mulmid.full refused", s.needed, s.limit);
        }
    }
    // v4.mulmid.nn (2026-10-25): sbn4::mul of the long side's top bn limbs by the short side, the bn x bn product the
    // middle product's cost approaches (the curve it is read against, in the same processes: bh pairs the two).
    static void nn_batch(void *p, size_t calls) {
        auto &c = *static_cast<Middle *>(p);
        c.last = 2;
        const sbn4::exec &e = *c.ex;
        for (size_t i = 0; i < calls; ++i) {
            MidValue &v = c.next_input();
            const sbn4::status s = sbn4::mul(e, v.out.words(), v.a.words() + (c.an - c.bn), c.bn, v.b.words(), c.bn);
            if (!s.ok()) fail("v4.mulmid.nn refused", s.needed, s.limit);
        }
    }

    explicit Middle(const Request &r) : Case(r), an(r.n), bn(r.nn), len(r.n >= r.nn ? r.n - r.nn + 1 : 0) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            if (!bn || bn > an) {
                a.status = "unsupported";
                a.reason = "mulmid needs an >= bn >= 1";
            } else if (sel.name == "v4.mulmid" || (sel.name == "v4.mulmid.alt" && alt_tuning())) {
                const bool alt = sel.name == "v4.mulmid.alt";
                j.batch = alt ? alt_batch : mid_batch;
                a.recipe = alt ? 23 : 21;
                sbn4::mulmid_plan p;
                const sbn4::status qs = alt ? sbn4::mulmid_query(an, bn, {region_bytes, r.workers}, p, *alt_tuning())
                                            : sbn4::mulmid_query(an, bn, {region_bytes, r.workers}, p);
                if (!qs.ok()) {
                    a.status = "unsupported";
                    a.reason = "mulmid_query refused within the driver's region";
                } else {
                    a.storage = p.frame_bytes;
                    a.geometry = geometry(p);
                    c_min = p.c_min;
                    c_max = p.c_max;
                }
            } else if (sel.name == "v4.mulmid.full") {
                j.batch = full_batch;
                a.recipe = 22;
                sbn4::mul_plan p;
                if (!sbn4::mul_query(an, bn, false, {region_bytes, r.workers}, p).ok()) {
                    a.status = "unsupported";
                    a.reason = "mul_query refused within the driver's region";
                } else {
                    a.storage = p.frame_bytes;
                    sbn4::mulmid_plan m{};
                    m.product = p;
                    m.tier = uint8_t(sbn4::plan::mulmid_tier::full);
                    a.geometry = geometry(m);
                }
            } else if (sel.name == "v4.mulmid.nn") {
                j.batch = nn_batch;
                a.recipe = 24;
                nn = true;
                sbn4::mul_plan p;
                if (!sbn4::mul_query(bn, bn, false, {region_bytes, r.workers}, p).ok()) {
                    a.status = "unsupported";
                    a.reason = "mul_query refused within the driver's region";
                } else {
                    a.storage = p.frame_bytes;
                    sbn4::mulmid_plan m{};
                    m.product = p;
                    m.tier = uint8_t(sbn4::plan::mulmid_tier::full);
                    a.geometry = geometry(m);
                }
            } else {
                a.status = "unsupported";
                a.reason = "unknown implementation";
            }
            a.output = (an + bn) * 8;
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("mulmid region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("mulmid team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (an * 0x2345671 + bn)) | 1};
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(an, bn);
            auto &v = values.back();
            for (size_t i = 0; i < an; ++i) v.a.words()[i] = rng.next();
            for (size_t i = 0; i < bn; ++i) v.b.words()[i] = rng.next();
            if (request.data_class == "normalized_random") {
                v.a.words()[an - 1] |= U(1) << 63;
                v.b.words()[bn - 1] |= U(1) << 63;
            }
            if (nn) {   // v4.mulmid.nn's product, hashed (outside timing)
                if (!sbn4::mul(*ex, v.out.words(), v.a.words() + (an - bn), bn, v.b.words(), bn).ok()) fail("mulmid nn product");
                v.nnh = hash(v.out.data, 2 * bn * 8);
            }
            // The exact window, by the full product (outside timing; its own gate checks it against the oracle).
            if (!sbn4::mul(*ex, v.out.words(), v.a.words(), an, v.b.words(), bn).ok()) fail("mulmid reference product");
            std::memcpy(v.want.data, v.out.words() + (bn - 1), len * 8);
            v.ah = hash(v.a.data, v.a.bytes);
            v.bh = hash(v.b.data, v.b.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) memset(v.out.data, 0xa5, v.out.bytes);
    }
    // c with out = want + c mod B^len, or 2 when further off.
    int error(const MidValue &v) const {
        const U *r = static_cast<const U *>(v.out.data) + (last ? bn - 1 : 0), *t = static_cast<const U *>(v.want.data);
        U borrow = 0, d0 = 0;
        bool zero = true, ones = true;
        for (size_t i = 0; i < len; ++i) {
            const unsigned __int128 x = (unsigned __int128)r[i] - t[i] - borrow;
            const U d = U(x);
            borrow = U(x >> 64) & 1;
            if (!i) d0 = d;
            else zero &= d == 0, ones &= d == ~U(0);
        }
        if (zero && d0 <= 1) return int(d0);
        if (ones && d0 == ~U(0)) return -1;
        return 2;
    }
    bool verify() override {
        for (auto &v : values) {
            if (last == 2) {
                if (hash(v.out.data, 2 * bn * 8) != v.nnh || hash(v.a.data, v.a.bytes) != v.ah || hash(v.b.data, v.b.bytes) != v.bh)
                    return false;
                continue;
            }
            const int c = error(v);
            if ((last ? c != 0 : c < c_min || c > c_max) || hash(v.a.data, v.a.bytes) != v.ah || hash(v.b.data, v.b.bytes) != v.bh)
                return false;
        }
        return true;
    }
    U output_fingerprint() const override { return values.empty() ? 0 : hash(values[0].out.data, len * 8); }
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

std::unique_ptr<Case> make_case(const Request &r) { return r.operation == "mulmid" ? std::make_unique<Middle>(r) : nullptr; }

const char *registry() {
    return "{\"adapter\":\"mulmid-v4\",\"operations\":[\"mulmid\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.mulmid\",\"v4.mulmid.full\",\"v4.mulmid.alt\",\"v4.mulmid.nn\"]}";
}

}  // namespace perf
