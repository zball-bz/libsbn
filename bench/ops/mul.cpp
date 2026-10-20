// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 product adapter for the bh perfrun-v2 driver protocol (bench/perf).
// Operations mul and sqr; protocol fresh_operation: every timed call is one complete
// library call, including whatever routing or planning that implementation does.
// The reference output comes from GMP's mpn_mul / mpn_sqr, outside the timed window.
#include "../perf/perf.hpp"
#include "core/pq16.hpp"
#include "core/u52.hpp"
#include "plan/mul.hpp"
#include "plan/ntt48.hpp"
#include "region/region.hpp"
#include "core/word.hpp"
#include <gmp.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

namespace perf {

struct ProductValue {
    Buffer a, b, out, gold;
    U ah = 0, bh = 0;
    ProductValue(size_t an, size_t bn) : a(an * 8), b(bn * 8), out((an + bn) * 8), gold((an + bn) * 8) {}
};

enum class Impl { basecase, u52, v3_u52, pq16, v3_pq16, ntt48, ntt48_prepared, service, service_alt };

// v4.service.alt: the service with another tuning table, for same-run comparisons of two tables
// on one archive: the blob at $SBN4_ALT_TUNING (tune run ... [nofold]), loaded once; null when the
// variable is unset or the blob is refused.
inline const sbn4::plan::tuning *alt_tuning() {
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

}  // namespace perf
extern "C" size_t v3_u52_scratch_bytes(size_t an, size_t bn);
extern "C" void v3_u52_multiply(uint64_t *out, const uint64_t *a, size_t an, const uint64_t *b, size_t bn,
                                void *scratch, size_t bytes);
extern "C" size_t v3_pq16_table_bytes(const unsigned *f);
extern "C" size_t v3_pq16_scratch_bytes(const unsigned *f, size_t an, size_t bn);
extern "C" const void *v3_pq16_prepare(const unsigned *f, void *tables, size_t bytes);
extern "C" void v3_pq16_multiply(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b, size_t bn, const void *t,
                                 void *scratch, size_t bytes);
namespace perf {

struct Product : Case {
    size_t an, bn;
    bool square;
    std::vector<ProductValue> values;
    Buffer v3_scratch;   // the v3 arm's caller-owned scratch, sized once outside timing
    // PQ16: the rule's shape for this case, its tables prepared once outside timing (in a
    // region they live in the tables segment), and the caller scratch.
    sbn4::core::pq16_shape shape{};
    unsigned shape_fields[7]{};
    Buffer pq16_tables, pq16_scratch, v3_pq16_tables, v3_pq16_scratch;
    const sbn4::core::pq16::Tables *tables = nullptr;
    const void *v3_tables = nullptr;
    // NTT48: workspace and tables sized by the quote; the prepared arm builds tables once.
    sbn4::plan::ntt48_plan ntt{};
    void *ntt_work = nullptr;
    Buffer ntt_tables;
    const void *ntt_handle = nullptr;
    // Each forced candidate keeps its own plan; the workspace and tables are sized for the
    // largest quote among the case's NTT48 jobs.
    struct candidate {
        Product *self;
        sbn4::plan::ntt48_plan plan;
    };
    candidate candidates[16]{};
    unsigned candidate_count = 0;
    size_t ntt_work_bytes = 0, ntt_table_bytes = 0, ntt_alignment = 4096;
    sbn4::region reg;   // the service's memory region, created outside timing
    ~Product() override { std::free(ntt_work); }

    template <Impl I> void one(ProductValue &v) {
        if constexpr (I == Impl::basecase) {
            if (square) sbn4::core::sqr_basecase(v.out.words(), v.a.words(), an);
            else sbn4::core::mul_basecase(v.out.words(), v.a.words(), an, v.b.words(), bn);
        } else if constexpr (I == Impl::u52) {
            if (square) sbn4::core::sqr_u52(v.out.words(), v.a.words(), an);
            else sbn4::core::mul_u52(v.out.words(), v.a.words(), an, v.b.words(), bn);
        } else if constexpr (I == Impl::pq16) {
            // The M-tier fresh call: the O(1) table lookup, the closed-form scratch, the product.
            sbn4::core::pq16_shape s{};
            sbn4::plan::route_mul(an, bn, square, sbn4::plan::default_tuning(), &s);
            const size_t bytes = sbn4::core::pq16_scratch_bytes(s, an, bn);
            sbn4::core::mul_pq16(v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(), bn, *tables,
                                 pq16_scratch.data, bytes);
        } else if constexpr (I == Impl::service) {
            // The pilot's user-facing call: route, then the tier, all temporaries on the value stack.
            sbn4::plan::mul(reg.stack(), v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(), bn);
        } else if constexpr (I == Impl::service_alt) {
            sbn4::plan::mul(reg.stack(), v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(), bn, *alt_tuning());
        } else if constexpr (I == Impl::ntt48) {
            // The L-tier fresh call: query, prepare the plan's tables, execute.
            sbn4::plan::ntt48_plan p;
            sbn4::plan::ntt48_query(an, bn, square, {}, p);
            sbn4::frame f(ntt_tables.data, ntt_tables.bytes);
            const void *h = sbn4::plan::ntt48_prepare(p, f);
            sbn4::plan::ntt48_execute(p, h, v.out.words(), v.a.words(), square ? nullptr : v.b.words(), ntt_work);
        } else if constexpr (I == Impl::ntt48_prepared) {
            sbn4::plan::ntt48_plan p;
            sbn4::plan::ntt48_query(an, bn, square, {}, p);
            sbn4::plan::ntt48_execute(p, ntt_handle, v.out.words(), v.a.words(), square ? nullptr : v.b.words(), ntt_work);
        } else if constexpr (I == Impl::v3_pq16) {
            v3_pq16_multiply(v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(), bn, v3_tables,
                             v3_pq16_scratch.data, v3_pq16_scratch.bytes);
        } else if constexpr (I == Impl::v3_u52) {
            v3_u52_multiply(v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(), bn, v3_scratch.data,
                            v3_scratch.bytes);
        }
    }
    // One forced rule candidate, timed as a fresh call would run it: query the same candidate,
    // prepare its tables, execute (offline rule measurement, contract 05).
    void candidate_call(const candidate &c, ProductValue &v) {
        sbn4::plan::ntt48_plan p;
        sbn4::plan::ntt48_query_candidate(an, bn, square, c.plan.np, c.plan.flat, p);
        sbn4::frame f(ntt_tables.data, ntt_tables.bytes);
        const void *h = sbn4::plan::ntt48_prepare(p, f);
        sbn4::plan::ntt48_execute(p, h, v.out.words(), v.a.words(), square ? nullptr : v.b.words(), ntt_work);
    }
    static void candidate_batch(void *p, size_t calls) {
        auto &c = *static_cast<candidate *>(p);
        for (size_t i = 0; i < calls; ++i) c.self->candidate_call(c, c.self->values[i & (c.self->request.inputs - 1)]);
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
            } else if (sel.name == "v4.pq16" || sel.name == "v3.pq16") {
                const bool v3 = sel.name == "v3.pq16";
                j.batch = v3 ? batch<Impl::v3_pq16> : batch<Impl::pq16>;
                const bool in_m = sbn4::plan::route_mul(an, bn, square, sbn4::plan::default_tuning(), &shape) ==
                                  sbn4::plan::mul_tier::pq16;
                const unsigned f[7] = {shape.nfull, shape.branch, shape.radix, shape.centered, unsigned(shape.recipe),
                                       shape.bits, shape.balanced};
                std::copy(f, f + 7, shape_fields);
                a.recipe = v3 ? 102 : 2;
                a.geometry = "{\"tier\":\"M\",\"kernel\":\"pq16\",\"N\":" + std::to_string(shape.nfull) +
                             ",\"radix\":" + std::to_string(shape.radix) + ",\"bits\":" + std::to_string(shape.bits) +
                             ",\"recipe\":" + std::to_string(unsigned(shape.recipe)) + ",\"balanced\":" +
                             std::to_string(int(shape.balanced)) + ",\"table_bytes\":" +
                             std::to_string(sbn4::core::pq16_table_bytes(shape)) + "}";
                if (!in_m || !sbn4::core::pq16_supported(shape, an, bn)) {
                    a.status = "unsupported";
                    a.reason = "the route does not choose PQ16 here (default tuning tables)";
                } else {
                    a.storage = v3 ? v3_pq16_scratch_bytes(shape_fields, an, bn) : sbn4::core::pq16_scratch_bytes(shape, an, bn);
                }
            } else if (sel.name == "v4.service") {
                j.batch = batch<Impl::service>;
                a.recipe = 9;
                a.geometry = "{\"route\":" + std::to_string(unsigned(sbn4::plan::route_mul(an, bn, square))) + "}";
                a.storage = 0;   // the region's value stack (reserved address space)
            } else if (sel.name == "v4.service.alt") {
                j.batch = batch<Impl::service_alt>;
                a.recipe = 10;
                a.storage = 0;
                if (!alt_tuning()) {
                    a.status = "unsupported";
                    a.reason = "SBN4_ALT_TUNING unset or its blob refused";
                } else {
                    const char *p = std::getenv("SBN4_ALT_TUNING");
                    const char *base = std::strrchr(p, '/');
                    a.geometry = "{\"route\":" + std::to_string(unsigned(sbn4::plan::route_mul(an, bn, square, *alt_tuning()))) +
                                 ",\"tables\":\"" + std::string(base ? base + 1 : p) + "\"}";
                }
            } else if (sel.name == "v4.ntt48" || sel.name == "v4.ntt48p") {
                j.batch = sel.name == "v4.ntt48" ? batch<Impl::ntt48> : batch<Impl::ntt48_prepared>;
                const sbn4::status st = sbn4::plan::ntt48_query(an, bn, square, {}, ntt);
                if (!st.ok()) {
                    a.status = "unsupported";
                    a.reason = "ntt48 query refused";
                } else {
                    ntt_work_bytes = std::max<size_t>(ntt_work_bytes, ntt.work_bytes);
                    ntt_table_bytes = std::max<size_t>(ntt_table_bytes, ntt.table_bytes);
                    ntt_alignment = std::max<size_t>(ntt_alignment, ntt.work_alignment);
                    a.recipe = 3;
                    a.storage = ntt.work_bytes + ntt.table_bytes;
                    a.geometry = "{\"tier\":\"L\",\"kernel\":\"ntt48\",\"np\":" + std::to_string(ntt.np) +
                                 ",\"T\":" + std::to_string(ntt.trunk_bits) + ",\"flat\":" + std::to_string(ntt.flat) +
                                 ",\"fused\":" + std::to_string(ntt.fused) + ",\"C\":" + std::to_string(1u << ntt.column_log) +
                                 ",\"M2\":" + std::to_string(1u << ntt.row_log) + ",\"table_bytes\":" +
                                 std::to_string(ntt.table_bytes) + ",\"work_bytes\":" + std::to_string(ntt.work_bytes) + "}";
                }
            } else if (sel.name.rfind("v4.ntt48.np", 0) == 0) {
                // v4.ntt48.np<k>.flat | v4.ntt48.np<k>.bailey
                const unsigned np = unsigned(std::atoi(sel.name.c_str() + 11));
                const bool flat = sel.name.find(".flat") != std::string::npos;
                auto &c = candidates[candidate_count++];
                c.self = this;
                j.batch = candidate_batch;
                j.context = &c;
                if (!sbn4::plan::ntt48_query_candidate(an, bn, square, np, flat, c.plan).ok()) {
                    a.status = "unsupported";
                    a.reason = "candidate geometry not available at this size";
                } else {
                    a.recipe = 4;
                    a.storage = c.plan.work_bytes + c.plan.table_bytes;
                    ntt_work_bytes = std::max<size_t>(ntt_work_bytes, c.plan.work_bytes);
                    ntt_table_bytes = std::max<size_t>(ntt_table_bytes, c.plan.table_bytes);
                    ntt_alignment = std::max<size_t>(ntt_alignment, c.plan.work_alignment);
                    a.geometry = "{\"tier\":\"L\",\"np\":" + std::to_string(c.plan.np) + ",\"T\":" + std::to_string(c.plan.trunk_bits) +
                                 ",\"flat\":" + std::to_string(c.plan.flat) + ",\"fused\":" + std::to_string(c.plan.fused) +
                                 ",\"C\":" + std::to_string(1u << c.plan.column_log) + ",\"M2\":" + std::to_string(1u << c.plan.row_log) + "}";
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
                if (sel.name == "v4.basecase" || sel.name == "v4.u52") a.storage = 0;   // S tier: no caller scratch
                a.output = r.inputs * (an + bn) * 8;
                a.values = r.inputs * (an + bn) * 16;
            }
            jobs.push_back(std::move(j));
        }
    }
    void initialize() override {
        for (const auto &j : jobs) {
            if (j.admission.status != "ok") continue;
            if (j.selection.name == "v3.u52") v3_scratch.reset(j.admission.storage);
            if ((j.selection.name == "v4.service" || j.selection.name == "v4.service.alt") && !reg.stack().bytes()) {
                sbn4::region_options o;
                o.bytes = uint64_t(4) << 30;   // address space; pages commit on first use (warm-up)
                if (!reg.create(o).ok()) fail("v4 region");
            }
            if (j.selection.name == "v4.pq16") {
                const size_t tb = sbn4::core::pq16_table_bytes(shape) + 4096;
                pq16_tables.reset(tb);
                sbn4::frame f(pq16_tables.data, tb);
                tables = sbn4::core::pq16_prepare(f, shape);
                pq16_scratch.reset(j.admission.storage);
            }
            if ((j.selection.name.rfind("v4.ntt48", 0) == 0) && !ntt_work) {
                ntt_work = std::aligned_alloc(ntt_alignment, (ntt_work_bytes + ntt_alignment - 1) / ntt_alignment * ntt_alignment);
                std::memset(ntt_work, 0, ntt_work_bytes);
                ntt_tables.reset(ntt_table_bytes);
                if (j.selection.name == "v4.ntt48p" || j.selection.name == "v4.ntt48") {
                    sbn4::frame f(ntt_tables.data, ntt_tables.bytes);
                    ntt_handle = sbn4::plan::ntt48_prepare(ntt, f);
                }
            }
            if (j.selection.name == "v3.pq16") {
                const size_t tb = v3_pq16_table_bytes(shape_fields);
                v3_pq16_tables.reset(tb);
                v3_tables = v3_pq16_prepare(shape_fields, v3_pq16_tables.data, tb);
                v3_pq16_scratch.reset(j.admission.storage);
            }
        }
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
           "\"implementations\":[\"v4.basecase\",\"v4.u52\",\"v3.u52\",\"v4.pq16\",\"v3.pq16\",\"v4.ntt48\",\"v4.ntt48p\"]}";
}

}  // namespace perf
