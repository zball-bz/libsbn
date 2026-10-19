// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 product adapter for the bh perfrun-v2 driver protocol (bench/perf).
// Operations mul and sqr; protocol fresh_operation: every timed call is one complete
// library call, including whatever routing or planning that implementation does.
// The reference output comes from GMP's mpn_mul / mpn_sqr, outside the timed window.
#include "../perf/perf.hpp"
#include "core/u52.hpp"
#include "core/word.hpp"
#include <gmp.h>

namespace perf {

struct ProductValue {
    Buffer a, b, out, gold;
    U ah = 0, bh = 0;
    ProductValue(size_t an, size_t bn) : a(an * 8), b(bn * 8), out((an + bn) * 8), gold((an + bn) * 8) {}
};

enum class Impl { basecase, u52, v3_u52 };

}  // namespace perf
extern "C" size_t v3_u52_scratch_bytes(size_t an, size_t bn);
extern "C" void v3_u52_multiply(uint64_t *out, const uint64_t *a, size_t an, const uint64_t *b, size_t bn,
                                void *scratch, size_t bytes);
namespace perf {

struct Product : Case {
    size_t an, bn;
    bool square;
    std::vector<ProductValue> values;
    Buffer v3_scratch;   // the v3 arm's caller-owned scratch, sized once outside timing

    template <Impl I> void one(ProductValue &v) {
        if constexpr (I == Impl::basecase) {
            if (square) sbn4::core::sqr_basecase(v.out.words(), v.a.words(), an);
            else sbn4::core::mul_basecase(v.out.words(), v.a.words(), an, v.b.words(), bn);
        } else if constexpr (I == Impl::u52) {
            if (square) sbn4::core::sqr_u52(v.out.words(), v.a.words(), an);
            else sbn4::core::mul_u52(v.out.words(), v.a.words(), an, v.b.words(), bn);
        } else if constexpr (I == Impl::v3_u52) {
            v3_u52_multiply(v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(), bn, v3_scratch.data,
                            v3_scratch.bytes);
        }
    }
    template <Impl I> static void batch(void *p, size_t calls) {
        auto &c = *static_cast<Product *>(p);
        for (size_t i = 0; i < calls; ++i) c.one<I>(c.values[i & (c.request.inputs - 1)]);
    }

    explicit Product(const Request &r)
        : Case(r), an(r.n), bn(r.operation == "sqr" ? r.n : r.nn), square(r.operation == "sqr") {
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            if (sel.name == "v4.basecase") {
                j.batch = batch<Impl::basecase>;
                a.recipe = 0;
                a.geometry = "{\"tier\":\"S\",\"kernel\":\"basecase\"}";
            } else if (sel.name == "v4.u52") {
                j.batch = batch<Impl::u52>;
                a.recipe = 1;
                a.geometry = "{\"tier\":\"S\",\"kernel\":\"u52\"}";
                if (an > sbn4::core::u52_max_limbs || bn > sbn4::core::u52_max_limbs) {
                    a.status = "unsupported";
                    a.reason = "beyond the u52 S-tier range";
                }
            } else if (sel.name == "v3.u52") {
                j.batch = batch<Impl::v3_u52>;
                a.recipe = 101;
                a.geometry = "{\"tier\":\"reference\",\"kernel\":\"v3 u52::multiply\"}";
                if (an > sbn4::core::u52_max_limbs || bn > sbn4::core::u52_max_limbs) {
                    a.status = "unsupported";
                    a.reason = "the v3 reference arm covers the v4 u52 range only";
                } else {
                    a.storage = v3_u52_scratch_bytes(an, bn);
                }
            } else {
                a.status = "unsupported";
                a.reason = "unknown v4 product implementation";
            }
            if (r.mode != "fresh_operation") {
                a.status = "unsupported";
                a.reason = "the v4 pilot driver times fresh_operation only";
            }
            if (!bn) {
                a.status = "unsupported";
                a.reason = "positive product dimensions required";
            }
            if (a.status == "ok") {
                if (sel.name != "v3.u52") a.storage = 0;          // S tier: no caller scratch
                a.output = r.inputs * (an + bn) * 8;
                a.values = r.inputs * (an + bn) * 16;
            }
            jobs.push_back(std::move(j));
        }
    }
    void initialize() override {
        for (const auto &j : jobs)
            if (j.selection.name == "v3.u52" && j.admission.status == "ok") v3_scratch.reset(j.admission.storage);
        values.reserve(request.inputs);
        Rng rng{(request.seed ^ (an * 0x1234567 + bn)) | 1};
        for (unsigned j = 0; j < request.inputs; ++j) {
            values.emplace_back(an, bn);
            auto &v = values.back();
            for (size_t i = 0; i < an; ++i) v.a.words()[i] = rng.next();
            for (size_t i = 0; i < bn; ++i) v.b.words()[i] = rng.next();
            if (request.data_class == "normalized_random") {
                v.a.words()[an - 1] |= U(1) << 63;
                v.b.words()[bn - 1] |= U(1) << 63;
            }
            if (square) mpn_sqr(v.gold.words(), v.a.words(), an);
            else if (an >= bn) mpn_mul(v.gold.words(), v.a.words(), an, v.b.words(), bn);
            else mpn_mul(v.gold.words(), v.b.words(), bn, v.a.words(), an);
            v.ah = hash(v.a.data, v.a.bytes);
            v.bh = hash(v.b.data, v.b.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) memset(v.out.data, 0xa5, v.out.bytes);
    }
    bool verify() override {
        for (auto &v : values)
            if (memcmp(v.out.data, v.gold.data, v.gold.bytes) || hash(v.a.data, v.a.bytes) != v.ah ||
                hash(v.b.data, v.b.bytes) != v.bh)
                return false;
        return true;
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

std::unique_ptr<Case> make_case(const Request &r) {
    return r.operation == "mul" || r.operation == "sqr" ? std::make_unique<Product>(r) : nullptr;
}

const char *registry() {
    return "{\"adapter\":\"product-v4\",\"operations\":[\"mul\",\"sqr\"],\"protocols\":[\"fresh_operation\"],"
           "\"implementations\":[\"v4.basecase\",\"v4.u52\",\"v3.u52\"]}";
}

}  // namespace perf
