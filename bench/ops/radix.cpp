// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 radix conversion adapter for the bh perfrun-v2 driver protocol (bench/perf; docs/design/radix.md). bh's
// shapes (bh/perfrun.py shape_of, the same as the v3 adapter's): base b (default 10), digits in the conventional
// alphabet (sbn4::radix_alphabet: ASCII "0123456789" in decimal), protocol fresh_operation (every timed call is one
// complete library call, sbn4::format / sbn4::parse):
//   format_int       M of n limbs (top limb nonzero), exponent 0               v4.format
//   format_fraction  M of n limbs, exponent -64 n, D = floor(64 n / log2 b)     v4.format
//   parse_int        d = request digits, no fraction                            v4.parse
//   parse_fraction   d fraction digits, bits = request bits (ceil(d log2 b))    v4.parse
// each on the region's value stack and the process team's first `workers` ranks, the exec made once before timing.
// The output check (oracle "residue"; owner 2026-10-22: no GMP oracle), three primes 2^64 - c (c = 59, 83, 95): the
// digit string's residues by Horner over its bytes, the limbs' by folding, both independent of the library.
// format_int: the integer area's residues = M's. parse_int: the result's residues = the digits'. format_fraction: the
// fraction digits' residues = those of floor(M b^D / B^n), computed once per input outside timing with sbn4::mul / sqr
// (b^D by squaring). parse_fraction: the result = floor(N 2^bits / b^d) limb by limb, computed once per input outside
// timing by sbn4::div, N by sbn4::parse checked against the digits' residues.
#include "../perf/perf.hpp"
#include "api/div.hpp"
#include "api/mul.hpp"
#include "api/radix.hpp"
#include "region/region.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cmath>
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
    bool operator==(const Residues &o) const { return !memcmp(r, o.r, sizeof r); }
};
U fold_mod(unsigned __int128 x, U c) {
    while (x >> 64) x = (x >> 64) * c + U(x);
    const U v = U(x), p = U(0) - c;
    return v >= p ? v - p : v;
}
Residues limb_residues(const U *w, size_t n) {
    Residues out;
    for (size_t i = n; i-- > 0;)
        for (unsigned k = 0; k < residue_primes; ++k)
            out.r[k] = fold_mod((unsigned __int128)out.r[k] * residue_c[k] + w[i], residue_c[k]);
    return out;
}
Residues digit_residues(const unsigned char *d, size_t count, unsigned base, const uint8_t *decode) {
    Residues out;
    for (size_t j = 0; j < count; ++j)
        for (unsigned k = 0; k < residue_primes; ++k)
            out.r[k] = fold_mod((unsigned __int128)out.r[k] * base + decode[d[j]], residue_c[k]);
    return out;
}

enum class Op { format_int, format_fraction, parse_int, parse_fraction };
Op op_of(const std::string &s) {
    return s == "format_fraction" ? Op::format_fraction : s == "parse_int" ? Op::parse_int
                                                       : s == "parse_fraction" ? Op::parse_fraction : Op::format_int;
}
bool formatting(Op o) { return o == Op::format_int || o == Op::format_fraction; }

// b^count by squaring (sbn4::sqr / mul), trimmed.
std::vector<U> power_of(const sbn4::exec &ex, unsigned base, uint64_t count) {
    std::vector<U> p{1};
    for (int bit = 63 - __builtin_clzll(count | 1); bit >= 0; --bit) {
        std::vector<U> s(2 * p.size());
        if (!sbn4::sqr(ex, s.data(), p.data(), p.size()).ok()) fail("radix reference power");
        p = s;
        if ((count >> bit) & 1) {
            p.push_back(0);
            p.back() = sbn4::core::mul_1(p.data(), p.data(), p.size() - 1, base);
        }
        while (p.size() > 1 && !p.back()) p.pop_back();
    }
    if (!count) p = {1};
    return p;
}

struct RadixValue {
    Buffer in, out, ref;
    Residues want;
    U ih = 0;
};

struct Radix : Case {
    const Op op;
    const unsigned base;
    sbn4::format_shape fs;
    sbn4::parse_shape ps;
    sbn4::format_layout layout;
    size_t in_bytes = 0, out_bytes = 0, out_limbs = 0;
    uint8_t alphabet[64];
    uint8_t decode[256];
    sbn4::region reg;
    std::optional<sbn4::exec> ex;
    std::vector<RadixValue> values;
    size_t cursor = 0;

    RadixValue &next() {
        RadixValue &v = values[cursor];
        cursor = cursor + 1 == values.size() ? 0 : cursor + 1;
        return v;
    }
    static void batch_format(void *p, size_t calls) {
        auto &c = *static_cast<Radix *>(p);
        for (size_t i = 0; i < calls; ++i) {
            RadixValue &v = c.next();
            sbn4::format_result r;
            const sbn4::status s = sbn4::format(*c.ex, v.out.digits(), r, v.in.words(), c.fs, c.alphabet);
            if (!s.ok()) fail("v4.format refused", s.needed, s.limit);
        }
    }
    static void batch_parse(void *p, size_t calls) {
        auto &c = *static_cast<Radix *>(p);
        for (size_t i = 0; i < calls; ++i) {
            RadixValue &v = c.next();
            uint64_t bad = 0;
            const sbn4::status s = sbn4::parse(*c.ex, v.out.words(), bad, v.in.digits(), c.ps, c.alphabet);
            if (!s.ok()) fail("v4.parse refused", s.needed, s.limit);
        }
    }

    explicit Radix(const Request &r) : Case(r), op(op_of(r.operation)), base(r.base) {
        using namespace sbn4;
        radix_alphabet(base, alphabet);
        memset(decode, 0, sizeof decode);
        for (unsigned v = 0; v < base; ++v) decode[alphabet[v]] = uint8_t(v);
        if (formatting(op)) {
            const bool fraction = op == Op::format_fraction;
            fs = format_shape{base, r.n, fraction ? -int64_t(64 * r.n) : 0, fraction ? r.digits : 0, radix_mode::exact};
            layout = format_layout_of(fs);
            in_bytes = r.n * 8;
            out_bytes = layout.bytes;
        } else {
            const bool fraction = op == Op::parse_fraction;
            ps = parse_shape{base, fraction ? 0 : r.digits, fraction ? r.digits : 0, fraction ? r.bits : 0};
            out_limbs = parse_limbs_of(ps);
            in_bytes = r.digits;
            out_bytes = out_limbs * 8;
        }
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            const bool mine = sel.name == (formatting(op) ? "v4.format" : "v4.parse");
            if (!mine) {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            } else {
                j.batch = formatting(op) ? batch_format : batch_parse;
                a.recipe = 33;
                uint64_t frame = 0;
                bool ok;
                if (formatting(op)) {
                    plan::format_plan p;
                    ok = plan::format_query(fs, alphabet, {region_bytes, r.workers}, p).ok();
                    frame = p.frame_bytes;
                } else {
                    plan::parse_plan p;
                    ok = plan::parse_query(ps, alphabet, {region_bytes, r.workers}, p).ok();
                    frame = p.frame_bytes;
                }
                if (!ok) {
                    a.status = "unsupported";
                    a.reason = "the radix query refused within the driver's region";
                }
                a.storage = frame;
                a.geometry = "{\"frame_bytes\":" + std::to_string(frame) + ",\"bits\":" + ((base & (base - 1)) ? "false" : "true") +
                             (formatting(op) ? ",\"integer_digits\":" + std::to_string(layout.integer_digits) : std::string()) + "}";
            }
            a.output = out_bytes;
            jobs.push_back(j);
        }
    }
    void initialize() override {
        if (!reg.create([] {
                sbn4::region_options o;
                o.bytes = region_bytes;
                return o;
            }()).ok())
            fail("radix region");
        sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
        if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
            fail("radix team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
        ex.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (request.n * 0x2345671 + request.digits * 0x9e37 + 0x5917)) | 1};
        const size_t n = request.n;
        std::vector<U> power;   // b^D (format_fraction) or b^d (parse_fraction)
        if (op == Op::format_fraction) power = power_of(*ex, base, fs.fraction_digits);
        if (op == Op::parse_fraction) power = power_of(*ex, base, ps.fraction_digits);
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back();
            auto &v = values.back();
            v.in.reset(in_bytes);
            v.out.reset(out_bytes);
            if (formatting(op)) {
                U *m = v.in.words();
                for (size_t i = 0; i < n; ++i) m[i] = rng.next();
                if (!m[n - 1]) m[n - 1] = 1;
                if (op == Op::format_int) {
                    v.want = limb_residues(m, n);
                } else {   // floor(M b^D / B^n)
                    std::vector<U> t(n + power.size());
                    if (!sbn4::mul(*ex, t.data(), power.data(), power.size(), m, n).ok()) fail("radix reference product");
                    v.want = limb_residues(t.data() + n, power.size());
                }
            } else {
                unsigned char *d = v.in.digits();
                for (size_t i = 0; i < request.digits; ++i) d[i] = alphabet[rng.next() % base];
                v.want = digit_residues(d, request.digits, base, decode);
                if (op == Op::parse_fraction) {   // floor(N 2^bits / b^d), N by sbn4::parse checked by residues
                    const sbn4::parse_shape is{base, request.digits, 0, 0};
                    std::vector<U> N(sbn4::parse_limbs_of(is));
                    uint64_t bad = 0;
                    if (!sbn4::parse(*ex, N.data(), bad, d, is, alphabet).ok() || bad != request.digits ||
                        !(limb_residues(N.data(), N.size()) == v.want))
                        fail("radix reference integer");
                    const size_t off = ps.bits / 64, sh = ps.bits % 64;
                    std::vector<U> A(N.size() + off + 1, 0);
                    for (size_t i = 0; i < N.size(); ++i) {
                        A[off + i] |= sh ? N[i] << sh : N[i];
                        if (sh) A[off + i + 1] |= N[i] >> (64 - sh);
                    }
                    while (A.size() > 1 && !A.back()) A.pop_back();
                    v.ref.reset(out_limbs * 8);
                    if (A.size() >= power.size()) {
                        std::vector<U> q(A.size() - power.size() + 1);
                        if (!sbn4::div(*ex, q.data(), A.data(), A.size(), power.data(), power.size()).ok())
                            fail("radix reference quotient");
                        for (size_t i = 0; i < q.size(); ++i)
                            if (q[i] && i >= out_limbs) fail("radix reference quotient beyond the output");
                        memcpy(v.ref.data, q.data(), std::min(q.size(), out_limbs) * 8);
                    }
                }
            }
            v.ih = hash(v.in.data, v.in.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) memset(v.out.data, 0xa5, v.out.bytes);
    }
    bool verify() override {
        for (auto &v : values) {
            switch (op) {
            case Op::format_int:
                if (!(digit_residues(v.out.digits(), layout.integer_digits, base, decode) == v.want)) return false;
                break;
            case Op::format_fraction:
                if (!(digit_residues(v.out.digits() + layout.integer_digits, fs.fraction_digits, base, decode) == v.want))
                    return false;
                break;
            case Op::parse_int:
                if (!(limb_residues(v.out.words(), out_limbs) == v.want)) return false;
                break;
            case Op::parse_fraction:
                if (memcmp(v.out.data, v.ref.data, out_limbs * 8)) return false;
                break;
            }
            if (hash(v.in.data, v.in.bytes) != v.ih) return false;
        }
        return true;
    }
    U output_fingerprint() const override {
        if (values.empty()) return 0;
        if (op == Op::format_int) return hash(values[0].out.data, layout.integer_digits);
        if (op == Op::format_fraction)
            return hash(static_cast<const unsigned char *>(values[0].out.data) + layout.integer_digits, fs.fraction_digits);
        return hash(values[0].out.data, out_limbs * 8);
    }
    U input_fingerprint() const override {
        U h = 1469598103934665603ULL;
        for (const auto &v : values) h = (h ^ v.ih) * 1099511628211ULL;
        return h;
    }
};

}  // namespace

std::unique_ptr<Case> make_case(const Request &r) {
    const bool radix = r.operation == "format_int" || r.operation == "format_fraction" || r.operation == "parse_int" ||
                       r.operation == "parse_fraction";
    return radix ? std::make_unique<Radix>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"radix-v4\",\"operations\":[\"format_int\",\"format_fraction\",\"parse_int\",\"parse_fraction\"],"
           "\"protocols\":[\"fresh_operation\"],\"implementations\":[\"v4.format\",\"v4.parse\"]}";
}

}  // namespace perf
