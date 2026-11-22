// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 GCD adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/gcd.md). Operations on a, b of
// `n`, `nn` limbs (bh: both x limbs), random with the top bit set as v3's adapter (b odd for jacobi), protocol
// fresh_operation (every timed call is one complete library call):
//   gcd      g = gcd(a, b)                      v4.gcd     sbn4::gcd
//   exgcd    g = x a + y b, both cofactors     v4.exgcd   sbn4::gcdext
//   jacobi   (a/b)                               v4.jacobi  sbn4::jacobi
// each on the region's value stack and the process team's first `workers` ranks, the exec made once before timing.
// The output check (oracle "residue"; owner 2026-10-22: no GMP oracle): per input, outside the timed window, a
// certificate: sbn4::gcdext's (g, x, y) with x a + y b = g modulo three primes 2^64 - c (c = 59, 83, 95) and g | a,
// g | b by sbn4::divrem, so g = gcd(a, b); the symbol by a plan with other switches (leaf 16, finish 40 to 4096 limbs,
// else leaf 48, finish 256). After every sample: g limb by limb, exgcd's identity modulo the primes, the symbol.
#include "../perf/perf.hpp"
#include "api/div.hpp"
#include "api/gcd.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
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
// x a + y b = g modulo the primes (x, y signed).
bool identity(const Residues &ar, const Residues &br, const U *x, size_t xn, bool xneg, const U *y, size_t yn,
              bool yneg, const U *g, size_t gn) {
    const Residues xr = residues(x, xn), yr = residues(y, yn), gr = residues(g, gn);
    for (unsigned k = 0; k < residue_primes; ++k) {
        const U p = U(0) - residue_c[k];
        const U xa = U((unsigned __int128)xr.r[k] * ar.r[k] % p), yb = U((unsigned __int128)yr.r[k] * br.r[k] % p);
        const U sx = xneg && xa ? p - xa : xa, sy = yneg && yb ? p - yb : yb;
        const U s = U(((unsigned __int128)sx + sy) % p);
        if (s != gr.r[k] % p) return false;
    }
    return true;
}

enum class Op { gcd, exgcd, jacobi };
Op op_of(const std::string &s) { return s == "exgcd" ? Op::exgcd : s == "jacobi" ? Op::jacobi : Op::gcd; }
const char *impl_of(Op o) { return o == Op::gcd ? "v4.gcd" : o == Op::exgcd ? "v4.exgcd" : "v4.jacobi"; }

// bh's facts: the method and the frame (0 on the one-call path without a frame).
std::string geometry(const char *method, uint64_t frame, const sbn4::plan::gcd_plan *p) {
    std::string g = "{\"algorithm\":" + quote(method) + ",\"frame_bytes\":" + std::to_string(frame);
    if (p) g += ",\"leaf\":" + std::to_string(p->leaf) + ",\"finish\":" + std::to_string(p->finish);
    return g + "}";
}

struct GcdValue {
    Buffer a, b, g, x, y, g0;
    Residues ar, br;
    size_t g0n = 0, gn = 0;
    sbn4::signed_limbs xs{}, ys{};
    int symbol = 0, symbol0 = 0;
    U ah = 0, bh = 0;
    GcdValue(size_t n, size_t nn)
        : a(n * 8), b(nn * 8), g((std::max(n, nn) + 1) * 8), x((nn + 1) * 8), y((n + 1) * 8), g0((std::max(n, nn) + 1) * 8) {}
};

struct Gcd : Case {
    const size_t n, nn;
    const Op op;
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<GcdValue> values;
    size_t cursor = 0;

    GcdValue &next() {
        GcdValue &v = values[cursor];
        cursor = cursor + 1 == values.size() ? 0 : cursor + 1;
        return v;
    }
    static void batch_gcd(void *p, size_t calls) {
        auto &c = *static_cast<Gcd *>(p);
        for (size_t i = 0; i < calls; ++i) {
            GcdValue &v = c.next();
            const sbn4::status s = sbn4::gcd(*c.ex, v.g.words(), v.gn, v.a.words(), c.n, v.b.words(), c.nn);
            if (!s.ok()) fail("v4.gcd refused", s.needed, s.limit);
        }
    }
    static void batch_exgcd(void *p, size_t calls) {
        auto &c = *static_cast<Gcd *>(p);
        for (size_t i = 0; i < calls; ++i) {
            GcdValue &v = c.next();
            v.xs = {v.x.words(), 0, false}, v.ys = {v.y.words(), 0, false};
            const sbn4::status s =
                sbn4::gcdext(*c.ex, v.g.words(), v.gn, &v.xs, &v.ys, v.a.words(), c.n, v.b.words(), c.nn);
            if (!s.ok()) fail("v4.exgcd refused", s.needed, s.limit);
        }
    }
    static void batch_jacobi(void *p, size_t calls) {
        auto &c = *static_cast<Gcd *>(p);
        for (size_t i = 0; i < calls; ++i) {
            GcdValue &v = c.next();
            const sbn4::status s = sbn4::jacobi(*c.ex, v.symbol, v.a.words(), c.n, false, v.b.words(), c.nn);
            if (!s.ok()) fail("v4.jacobi refused", s.needed, s.limit);
        }
    }

    explicit Gcd(const Request &r) : Case(r), n(r.n), nn(r.nn ? r.nn : r.n), op(op_of(r.operation)) {
        using namespace sbn4::plan;
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            if (sel.name != impl_of(op)) {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            } else {
                j.batch = op == Op::gcd ? batch_gcd : op == Op::exgcd ? batch_exgcd : batch_jacobi;
                a.recipe = 32;
                gcd_plan p{};
                sbn4::status st = sbn4::ok_status();
                const bool frameless = op != Op::exgcd && (std::max(n, nn) <= gcd_small_max || std::min(n, nn) <= 2);
                if (!frameless) {
                    const mul_limits lim{region_bytes, r.workers};
                    st = op == Op::gcd      ? gcd_query(n, nn, lim, p)
                         : op == Op::exgcd  ? gcdext_query(n, nn, gcdext_x | gcdext_y, lim, p)
                                            : jacobi_query(n, nn, lim, p);
                }
                if (!st.ok()) {
                    a.status = "unsupported";
                    a.reason = "the query refused within the driver's region";
                }
                a.storage = frameless ? 0 : p.frame_bytes;
                a.geometry = geometry(frameless ? "small" : gcd_method(p.method) == gcd_method::small ? "small" : "hgcd",
                                      a.storage, frameless ? nullptr : &p);
            }
            a.output = (std::min(n, nn) + (op == Op::exgcd ? n + nn : 0)) * 8;
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("gcd region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("gcd team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (n * 1777 + nn * 31 + 0x6cd)) | 1};
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(n, nn);
            auto &v = values.back();
            U *a = v.a.words(), *b = v.b.words();
            for (size_t i = 0; i < n; ++i) a[i] = rng.next();
            for (size_t i = 0; i < nn; ++i) b[i] = rng.next();
            a[n - 1] |= U(1) << 63;
            b[nn - 1] |= U(1) << 63;
            if (op == Op::jacobi) b[0] |= 1;
            v.ar = residues(a, n), v.br = residues(b, nn);
            v.ah = hash(v.a.data, v.a.bytes), v.bh = hash(v.b.data, v.b.bytes);
            if (op == Op::jacobi) {   // the symbol by other switches
                using namespace sbn4::plan;
                gcd_plan p{};
                const bool small = std::max(n, nn) <= 4096;
                if (!jacobi_query_forced(n, nn, gcd_method::hgcd, small ? 16 : 48, small ? 40 : 256, {}, p).ok())
                    fail("jacobi reference query");
                std::vector<U> w(p.frame_bytes / 8 + 64);
                sbn4::frame f(w.data(), w.size() * 8);
                v.symbol0 = jacobi_execute(p, sbn4::exec{f}, a, b);
                continue;
            }
            // The certificate: g = x a + y b modulo the primes, g | a, g | b.
            sbn4::signed_limbs xs{v.x.words(), 0, false}, ys{v.y.words(), 0, false};
            if (!sbn4::gcdext(*ex, v.g0.words(), v.g0n, &xs, &ys, a, n, b, nn).ok()) fail("gcd reference");
            if (!identity(v.ar, v.br, xs.p, xs.n, xs.negative, ys.p, ys.n, ys.negative, v.g0.words(), v.g0n))
                fail("gcd reference identity");
            for (const U *t : {a, b}) {
                const size_t tn = t == a ? n : nn;
                if (tn < v.g0n) fail("gcd reference length");
                std::vector<U> q(tn - v.g0n + 1), rem(v.g0n);
                if (!sbn4::divrem(*ex, q.data(), rem.data(), t, tn, v.g0.words(), v.g0n).ok()) fail("gcd reference division");
                for (U w : rem)
                    if (w) fail("gcd reference: g does not divide an operand");
            }
        }
    }
    void poison() override {
        for (auto &v : values) {
            memset(v.g.data, 0xa5, v.g.bytes);
            memset(v.x.data, 0xa5, v.x.bytes);
            memset(v.y.data, 0xa5, v.y.bytes);
            v.gn = 0, v.symbol = 7;
        }
    }
    bool verify() override {
        for (auto &v : values) {
            if (op == Op::jacobi) {
                if (v.symbol != v.symbol0) return false;
            } else {
                if (v.gn != v.g0n || memcmp(v.g.data, v.g0.data, v.gn * 8)) return false;
                if (op == Op::exgcd && !identity(v.ar, v.br, v.xs.p, v.xs.n, v.xs.negative, v.ys.p, v.ys.n,
                                                 v.ys.negative, v.g.words(), v.gn))
                    return false;
            }
            if (hash(v.a.data, v.a.bytes) != v.ah || hash(v.b.data, v.b.bytes) != v.bh) return false;
        }
        return true;
    }
    U output_fingerprint() const override {
        if (values.empty()) return 0;
        if (op == Op::jacobi) return U(values[0].symbol + 2);
        return hash(values[0].g.data, values[0].gn * 8);
    }
    U input_fingerprint() const override {
        U h = 1469598103934665603ULL;
        for (const auto &v : values) h = (h ^ v.ah ^ (v.bh << 1)) * 1099511628211ULL;
        return h;
    }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    const bool mine = r.operation == "gcd" || r.operation == "exgcd" || r.operation == "jacobi";
    return mine ? std::make_unique<Gcd>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"gcd-v4\",\"operations\":[\"gcd\",\"exgcd\",\"jacobi\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.gcd\",\"v4.exgcd\",\"v4.jacobi\"]}";
}

}  // namespace perf
