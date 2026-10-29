// SPDX-License-Identifier: LGPL-3.0-or-later
// GMP's integer square root as a bh perfrun-v2 competitor (bench/perf protocol; docs/design/sqrt.md): the same operations,
// inputs and checks as bench/ops/sqrt.cpp, by GMP 6.3.0 (the zen3 build of the v3 night, libgmp.a ea7e418c6060daf8):
//   sqrtrem    gmp.sqrtrem     mpn_sqrtrem(s, r, a, n)
//   sqrt       gmp.sqrt        mpn_sqrtrem(s, NULL, a, n)
//   sqrtexact  gmp.sqrtexact   mpn_sqrtrem(s, NULL, a, n) on a = t^2 (GMP has no exact root; its root alone)
// r of n limbs (GMP's contract), its rn limbs compared; GMP's temporaries may come from the heap (TMP_ALLOC above its
// alloca limit): not allocation-free. Built by build_gmp.sh, outside the library's manifest (no GMP in the library).
#include "../../perf/perf.hpp"
#include <gmp.h>
#include <cstring>
#include <string>
#include <vector>

namespace perf {

namespace {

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
// r <= 2 s limb by limb (s of m limbs, r of rn <= m + 1) and s^2 + r = a modulo the primes.
bool residue_check(const U *s, size_t m, const U *r, size_t rn, const Residues &ar) {
    std::vector<U> t(m + 1, 0), rr(m + 1, 0);
    if (rn > m + 1) return false;
    std::memcpy(rr.data(), r, rn * 8);
    t[m] = mpn_add_n(t.data(), s, s, m);
    size_t i = m + 1;
    while (i > 0 && rr[i - 1] == t[i - 1]) --i;
    if (i && rr[i - 1] > t[i - 1]) return false;
    const Residues sr = residues(s, m), q = residues(rr.data(), m + 1);
    for (unsigned k = 0; k < residue_primes; ++k) {
        const U p = U(0) - residue_c[k];
        if (U(((unsigned __int128)sr.r[k] * sr.r[k] + q.r[k]) % p) != ar.r[k]) return false;
    }
    return true;
}

enum class Op { sqrtrem, sqrt, sqrtexact };
Op op_of(const std::string &s) { return s == "sqrt" ? Op::sqrt : s == "sqrtexact" ? Op::sqrtexact : Op::sqrtrem; }

struct RootValue {
    Buffer a, s, r, s0;
    Residues ar;
    U ah = 0;
    size_t rn = 0;
    RootValue(size_t n, size_t m) : a(n * 8), s(m * 8), r(n * 8), s0(m * 8) {}
};

struct Root : Case {
    const size_t n, m;
    const Op op;
    std::vector<RootValue> values;
    size_t cursor = 0;

    RootValue &next() {
        RootValue &v = values[cursor];
        cursor = cursor + 1 == values.size() ? 0 : cursor + 1;
        return v;
    }
    static void batch_rem(void *p, size_t calls) {
        auto &c = *static_cast<Root *>(p);
        for (size_t i = 0; i < calls; ++i) {
            RootValue &v = c.next();
            v.rn = size_t(mpn_sqrtrem(v.s.words(), v.r.words(), v.a.words(), mp_size_t(c.n)));
        }
    }
    static void batch_root(void *p, size_t calls) {
        auto &c = *static_cast<Root *>(p);
        for (size_t i = 0; i < calls; ++i) {
            RootValue &v = c.next();
            (void)mpn_sqrtrem(v.s.words(), nullptr, v.a.words(), mp_size_t(c.n));
        }
    }

    explicit Root(const Request &r) : Case(r), n(r.n), m((r.n + 1) / 2), op(op_of(r.operation)) {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            const bool mine = (op == Op::sqrtrem && sel.name == "gmp.sqrtrem") || (op == Op::sqrt && sel.name == "gmp.sqrt") ||
                              (op == Op::sqrtexact && sel.name == "gmp.sqrtexact");
            if (!mine) {
                a.status = "unsupported";
                a.reason = "unknown implementation for this operation";
            } else {
                j.batch = op == Op::sqrtrem ? batch_rem : batch_root;
                a.recipe = 0;
                a.allocation_free = false;
                a.geometry = "{\"algorithm\":\"mpn_sqrtrem\"}";
            }
            a.output = (m + (op == Op::sqrtrem ? n : 0)) * 8;
            jobs.push_back(j);
        }
    }
    void initialize() override {
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (n * 0x2345671 + 0x5917)) | 1};   // bench/ops/sqrt.cpp's inputs
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(n, m);
            auto &v = values.back();
            U *a = v.a.words();
            if (op == Op::sqrtexact) {
                U *t = v.s0.words();
                for (size_t i = 0; i < m; ++i) t[i] = rng.next();
                if (n % 2) t[m - 1] = (t[m - 1] >> 32) | 1;
                else t[m - 1] |= U(1) << 63;
                std::vector<U> sq(2 * m);
                mpn_sqr(sq.data(), t, mp_size_t(m));
                if (sq[n - 1] == 0 || (n < 2 * m && sq[n])) fail("sqrtexact square");
                std::memcpy(a, sq.data(), n * 8);
            } else {
                for (size_t i = 0; i < n; ++i) a[i] = rng.next();
                if (request.data_class == "normalized_random") a[n - 1] |= U(1) << 63;
                if (!a[n - 1]) a[n - 1] = 1;
            }
            v.ar = residues(a, n);
            if (op == Op::sqrt) {
                const size_t rn = size_t(mpn_sqrtrem(v.s0.words(), v.r.words(), a, mp_size_t(n)));
                if (!residue_check(v.s0.words(), m, v.r.words(), rn, v.ar)) fail("root reference");
            }
            v.ah = hash(v.a.data, v.a.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) {
            memset(v.s.data, 0xa5, v.s.bytes);
            if (op == Op::sqrtrem) memset(v.r.data, 0xa5, v.r.bytes), v.rn = ~size_t(0);
        }
    }
    bool verify() override {
        for (auto &v : values) {
            if (op == Op::sqrtrem) {
                if (!residue_check(v.s.words(), m, v.r.words(), v.rn, v.ar)) return false;
            } else if (memcmp(v.s.data, v.s0.data, m * 8)) {
                return false;
            }
            if (hash(v.a.data, v.a.bytes) != v.ah) return false;
        }
        return true;
    }
    U output_fingerprint() const override { return values.empty() ? 0 : hash(values[0].s.data, m * 8); }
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
    return "{\"adapter\":\"sqrt-gmp\",\"operations\":[\"sqrtrem\",\"sqrt\",\"sqrtexact\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"gmp.sqrtrem\",\"gmp.sqrt\",\"gmp.sqrtexact\"]}";
}

}  // namespace perf
