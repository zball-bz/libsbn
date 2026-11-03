// SPDX-License-Identifier: LGPL-3.0-or-later
// libsbn v4 product adapter for the bh perfrun-v2 driver protocol (bench/perf).
// Operations mul and sqr; protocol fresh_operation: every timed call is one complete
// library call, including whatever routing or planning that implementation does.
// The output check (oracle "residue"; owner 2026-10-22: no GMP oracle): the product modulo three primes 2^64 - c
// (c = 59, 83, 95), from the operands' residues once per input outside the timed window, against the output's
// residues after every sample. A wrong product passes only if its error is a multiple of all three (~2^192).
#include "../perf/perf.hpp"
#include "core/pq16/pq16.hpp"
#include "core/u52/u52.hpp"
#include "api/mul.hpp"
#include "plan/mul.hpp"
#include "plan/fold.hpp"
#include "plan/ntt48.hpp"
#include "region/region.hpp"
#include "core/word.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <optional>
#include <vector>
#include <string>

namespace perf {

constexpr unsigned residue_primes = 3;
constexpr U residue_c[residue_primes] = {59, 83, 95};  // p = 2^64 - c, primes
struct Residues {
    U r[residue_primes] = {};
    bool operator==(const Residues &o) const { return !std::memcmp(r, o.r, sizeof r); }
};
// x mod (2^64 - c) for x < 2^128: 2^64 = c (mod p), so fold the high word down until it is gone.
static inline U fold_mod(unsigned __int128 x, U c) {
    while (x >> 64) x = (x >> 64) * c + U(x);
    const U v = U(x), p = U(0) - c;
    return v >= p ? v - p : v;
}
// The residues of w[0 .. n) (little-endian limbs), Horner from the top limb, the three chains interleaved.
static Residues residues(const U *w, size_t n) {
    Residues out;
    for (size_t i = n; i-- > 0;)
        for (unsigned k = 0; k < residue_primes; ++k)
            out.r[k] = fold_mod((unsigned __int128)out.r[k] * residue_c[k] + w[i], residue_c[k]);
    return out;
}
static Residues product_residues(const Residues &a, const Residues &b) {
    Residues out;
    for (unsigned k = 0; k < residue_primes; ++k)
        out.r[k] = U(((unsigned __int128)a.r[k] * b.r[k]) % (U(0) - residue_c[k]));
    return out;
}

struct ProductValue {
    Buffer a, b, out;
    Residues want;   // the product's residues
    U ah = 0, bh = 0;
    ProductValue(size_t an, size_t bn) : a(an * 8), b(bn * 8), out((an + bn) * 8) {}
};

enum class Impl { basecase, u52, v3_u52, pq16, v3_pq16, ntt48, ntt48_prepared, service, service_alt };

static constexpr sbn4::core::pq16_shape ct16_shape(unsigned n, unsigned radix) {
    return {n,n/radix,radix,false,sbn4::core::pq16::Recipe::CooleyTukeyPQ,16,true};
}
static sbn4::core::pq16_shape forced_m1(unsigned n) {
    return ct16_shape(n,1);
}
// Explicit service-substitution vocabulary, sorted by N. Numerical admission
// and the public mode probe are both required; a fold shape is never executed
// through the linear team entry. The six explicit forced-M1 arms stay separate.
static constexpr sbn4::core::pq16_shape ct16_substitutes[] = {
    ct16_shape(4096,1), ct16_shape(8192,1), ct16_shape(16384,1), ct16_shape(32768,1),
    ct16_shape(49152,3), ct16_shape(65536,1), ct16_shape(81920,5), ct16_shape(98304,3),
    ct16_shape(114688,7), ct16_shape(131072,1), ct16_shape(163840,5), ct16_shape(196608,3),
    ct16_shape(229376,7)
};
static constexpr size_t ct16_substitute_count = sizeof(ct16_substitutes) / sizeof(ct16_substitutes[0]);
static bool decimal_unsigned(const std::string &s, unsigned &out) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) return false;
    char *end = nullptr;
    errno = 0;
    const unsigned long value = std::strtoul(s.c_str(),&end,10);
    if (errno || !end || *end || value > UINT_MAX) return false;
    out = unsigned(value);
    return true;
}
static const char *route_name(sbn4::plan::mul_tier tier) {
    switch (tier) {
    case sbn4::plan::mul_tier::basecase: return "basecase";
    case sbn4::plan::mul_tier::u52: return "u52";
    case sbn4::plan::mul_tier::pq16: return "pq16_linear";
    case sbn4::plan::mul_tier::pq16_fold: return "pq16_fold";
    default: return "ntt48";
    }
}
static std::string shape_json(sbn4::core::pq16_shape s) {
    if (!s.nfull) return "null";
    return "{\"N\":" + std::to_string(s.nfull) + ",\"branch\":" + std::to_string(s.branch) +
           ",\"radix\":" + std::to_string(s.radix) + ",\"bits\":" + std::to_string(s.bits) +
           ",\"recipe\":" + std::to_string(unsigned(s.recipe)) + ",\"balanced\":" +
           (s.balanced ? "true" : "false") + "}";
}
// v4.mul's query geometry: what the plan runs (sbn4::mul_describe), with bh's fact keys (bh/convert/perf.py:
// algorithm as bh's mul ids 1 Bailey NTT, 2 Flat NTT, 3 scalar, 4 u52, 5 PQ16 FFT, the folds and the blocked tier by name; np, trunk_bits,
// codec, C, M2, workers) for bench/perf/mul_facts.py, and the shape beside them.
static std::string api_geometry(const sbn4::mul_plan &p) {
    const sbn4::mul_info d = sbn4::mul_describe(p);
    using A = sbn4::mul_algorithm;
    const char *id = d.algorithm == A::basecase ? "3" : d.algorithm == A::u52 ? "4" : d.algorithm == A::pq16 ? "5"
                   : d.algorithm == A::pq16_fold ? "PQ16 FFT fold" : d.algorithm == A::ntt48_flat ? "2"
                   : d.algorithm == A::ntt48_bailey ? "1" : d.algorithm == A::ntt48_fold ? "Flat NTT fold"
                   : d.algorithm == A::blocked_u52 ? "blocked u52" : d.algorithm == A::blocked_pq16 ? "blocked PQ16" : "blocked NTT48";
    std::string g = "{\"algorithm\":" + quote(id) + ",\"name\":" + quote(sbn4::mul_algorithm_name(d.algorithm)) +
                    ",\"workers\":" + std::to_string(d.width) + ",\"frame_bytes\":" + std::to_string(p.frame_bytes);
    if (d.algorithm == A::pq16 || d.algorithm == A::pq16_fold)
        g += ",\"codec\":" + std::to_string(d.codec) + ",\"trunk_bits\":" + std::to_string(d.bits) + ",\"N\":" +
             std::to_string(d.transform) + ",\"radix\":" + std::to_string(d.radix);
    if (d.algorithm == A::ntt48_flat || d.algorithm == A::ntt48_bailey || d.algorithm == A::ntt48_fold)
        g += ",\"np\":" + std::to_string(d.np) + ",\"trunk_bits\":" + std::to_string(d.bits) + ",\"C\":" +
             std::to_string(d.columns) + ",\"M2\":" + std::to_string(d.transform / (8 * d.columns));
    if (d.ring) g += ",\"ring\":" + std::to_string(d.ring);
    return g + "}";
}
// v4.mul's region: address space (pages commit on first use), wide enough that every grid point up to 2^23 limbs
// takes its plan's first ladder step (the query's limit is the same constant).
constexpr uint64_t api_region_bytes = uint64_t(16) << 30;

static bool team_shape(sbn4::core::pq16_shape s) {
    // The public team entries cover wide-codec CT, not PFA/narrow CT. This
    // cheap family filter avoids preparing a known-inapplicable route. It is
    // not a mode prediction: the selected shape is queried with its real frame.
    return s.recipe == sbn4::core::pq16::Recipe::CooleyTukeyPQ && (s.bits > 16 || s.balanced);
}
static bool same_shape(sbn4::core::pq16_shape a, sbn4::core::pq16_shape b) {
    return a.nfull == b.nfull && a.branch == b.branch && a.radix == b.radix && a.centered == b.centered &&
           a.recipe == b.recipe && a.bits == b.bits && a.balanced == b.balanced;
}
static bool fold_inputs(sbn4::core::pq16_shape s, size_t an, size_t bn,
                        size_t &ring, size_t &low, size_t &left, size_t &right) {
    uint64_t lo = 0, hi = 0;
    if (!s.nfull || !sbn4::core::pq16_fold_range(s,lo,hi) || an+bn < lo || an+bn > hi) return false;
    ring = sbn4::core::pq16_ring_limbs(s);
    low = an+bn > ring ? an+bn-ring : 0;
    const size_t longer = std::max(an,bn);
    if (!ring || low >= ring || low >= longer) return false;
    left = std::min(longer,ring);
    right = std::min(an,bn);
    return sbn4::core::pq16_cyclic_code_supported(s,left,right);
}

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
        unsigned width;   // the team ranks of a Bailey candidate (v4.ntt48.np<k>.bailey.w<W>), else 1
    };
    candidate candidates[16]{};
    unsigned candidate_count = 0;
    // Fold-back candidates (v4.ntt48.fold.np<k>): the NTT48 ring below the total + mullo, on the region's value stack.
    struct fold_candidate {
        Product *self;
        unsigned np;
    };
    fold_candidate folds[16]{};
    unsigned fold_count = 0;
    size_t ntt_work_bytes = 0, ntt_table_bytes = 0, ntt_alignment = 4096;
    sbn4::region reg;   // the service's memory region, created outside timing
    size_t input_cursor = 0;
    struct TeamCandidate {
        Product *self = nullptr;
        bool forced = false;
        unsigned n = 0, width = 1;
    };
    std::vector<TeamCandidate> team_candidates;
    struct PlanCandidate {
        Product *self = nullptr;
        unsigned width = 1;
        bool route_splits = false, substituted = false;
        sbn4::plan::mul_tier selected_route = sbn4::plan::mul_tier::basecase;
        sbn4::core::pq16_shape selected_shape{}, replacement{};
        unsigned plan_width = 1;
        uint64_t plan_frame_bytes = 0;
    };
    std::vector<PlanCandidate> plan_candidates;
    struct Attempts {
        unsigned mode_queries = 0;
        bool fold_mode_zero = false;
    };
    struct Execution {
        bool valid = false;
        bool driver_fold = false;
        bool library_plan = false;
        unsigned requested_width = 1, actual_width = 1, mode = 0;
        bool route_splits = false, substituted = false;
        uint64_t epoch_before = 0, epoch_after = 0, regions = 0;
        sbn4::core::pq16_shape replacement{};
        Attempts attempts{};
        size_t ring = 0, low = 0;
        sbn4::plan::mul_tier route = sbn4::plan::mul_tier::basecase;
        sbn4::plan::mul_tier service_route = sbn4::plan::mul_tier::basecase;
        sbn4::core::pq16_shape shape{}, service_shape{};
        const char *path = "service_w1", *fallback_reason = "none";
    } execution;
    sbn4::core::pq16_shape service_shape{};
    sbn4::plan::mul_tier service_route = sbn4::plan::mul_tier::basecase;
    sbn4::core::pq16_shape service_actual_shape{};
    sbn4::plan::mul_tier service_actual_route = sbn4::plan::mul_tier::basecase;
    ~Product() override { std::free(ntt_work); }

    ProductValue &next_input() { return values[input_cursor++ & (request.inputs - 1)]; }

    void service_record(const char *path, const char *reason, unsigned requested = 1) {
        execution = {};
        execution.valid = true;
        execution.requested_width = requested;
        execution.service_route = service_route;
        execution.service_shape = service_shape;
        execution.route = service_actual_route;
        execution.shape = service_actual_shape;
        execution.path = path;
        execution.fallback_reason = reason;
    }
    void service_call(ProductValue &v) {
        const auto status = sbn4::mul(reg.exec(),v.out.words(),v.a.words(),an,
                                      square ? v.a.words() : v.b.words(),bn);
        if (!status.ok()) fail("v4 service execution refused",status.needed,status.limit);
    }
    static size_t fresh_quote(sbn4::core::pq16_shape s, size_t an, size_t bn, unsigned width) {
        if (!s.nfull) return 0;
        const size_t scratch = width > 1 ? sbn4::core::pq16_team_scratch_bytes(s,an,bn,width)
                                         : sbn4::core::pq16_scratch_bytes(s,an,bn);
        return sbn4::core::pq16_table_bytes(s) + scratch + 192; // two frame alignment paddings
    }
    static size_t fold_quote(sbn4::core::pq16_shape s, size_t an, size_t bn, unsigned width) {
        size_t ring = 0, low = 0, left = 0, right = 0;
        if (!fold_inputs(s,an,bn,ring,low,left,right)) return 0;
        const size_t copies = (std::max(an,bn) > ring ? 8*ring : 0) + (an+bn < ring ? 8*ring : 0);
        const size_t phase = copies + sbn4::core::pq16_table_bytes(s) +
                             sbn4::core::pq16_cyclic_team_scratch_bytes(s,width) + 320;
        return phase;
    }
    bool fresh_pq16(ProductValue &v, sbn4::core::pq16_shape s, unsigned width, bool serial_on_refusal,
                    unsigned &mode, Attempts &attempts) {
        sbn4::frame_scope scope(reg.stack());
        const size_t tb = sbn4::core::pq16_table_bytes(s);
        sbn4::frame tables_frame(reg.stack().take(tb,128),tb);
        const auto *table = sbn4::core::pq16_prepare(tables_frame,s);
        const size_t sb = width > 1 ? sbn4::core::pq16_team_scratch_bytes(s,an,bn,width)
                                    : sbn4::core::pq16_scratch_bytes(s,an,bn);
        void *scratch = reg.stack().take(sb,64);
        bool ran = false;
        mode = 0;
        if (width > 1) {
            mode = sbn4::core::pq16_team_mode(*table,an,bn,scratch,sb,width,false);
            ++attempts.mode_queries;
            if (mode) {
                auto *tm = process_team();
                if (!tm || sbn4::team_width(tm) < width) fail("product team not prepared for requested width",width,sbn4::team_width(tm));
                ran = sbn4::core::mul_pq16_team(v.out.words(),v.a.words(),an,square ? v.a.words() : v.b.words(),bn,
                                               *table,scratch,sb,sbn4::team_view{tm,0,width});
            }
        }
        if (!ran && serial_on_refusal)
            sbn4::core::mul_pq16(v.out.words(),v.a.words(),an,square ? v.a.words() : v.b.words(),bn,*table,scratch,sb);
        return ran;
    }
    bool fresh_fold(ProductValue &v, sbn4::core::pq16_shape s, unsigned width, bool &ran,
                     unsigned &mode, Attempts &attempts) {
        size_t ring = 0, low = 0, reduced_an = 0, reduced_bn = 0;
        if (!fold_inputs(s,an,bn,ring,low,reduced_an,reduced_bn)) return false;
        auto *out = v.out.words();
        const auto *a = v.a.words();
        const auto *b = square ? a : v.b.words();
        size_t na = an, nb = bn;
        if (na < nb) { std::swap(a,b); std::swap(na,nb); }
        sbn4::frame_scope scope(reg.stack());
        // Keep the exact order/lifetimes of plan::mul_folded (fold.cpp:48-78).
        // The low product is serial and its temporary frame ends before the ring.
        if (low) sbn4::plan::mullo(reg.exec(),out+ring,a,na,b,nb,low);
        const auto *x = a;
        size_t xn = na;
        if (na > ring) {
            auto *reduced = reg.stack().take<sbn4::core::limb>(ring);
            auto carry = sbn4::core::add_n(reduced,a,a+ring,na-ring);
            std::memcpy(reduced+(na-ring),a+(na-ring),(ring-(na-ring))*sizeof(sbn4::core::limb));
            carry = sbn4::core::add_1(reduced+(na-ring),ring-(na-ring),carry);
            while (carry) carry = sbn4::core::add_1(reduced,ring,carry);
            x = reduced;
            xn = ring;
        }
        if (!sbn4::core::pq16_cyclic_code_supported(s,xn,square ? xn : nb))
            fail("driver fold reduced cyclic inputs outside code domain");
        const size_t tb = sbn4::core::pq16_table_bytes(s);
        const size_t sb = sbn4::core::pq16_cyclic_team_scratch_bytes(s,width);
        sbn4::frame tables_frame(reg.stack().take(tb,128),tb);
        const auto *table = sbn4::core::pq16_prepare(tables_frame,s);
        auto *ring_out = an+bn >= ring ? out : reg.stack().take<sbn4::core::limb>(ring);
        void *scratch = reg.stack().take(sb,64);
        mode = sbn4::core::pq16_team_mode(*table,xn,square ? xn : nb,scratch,sb,width,true);
        ++attempts.mode_queries;
        if (!mode) {
            // C(k) may already have written out[ring..). Subsequent complete
            // linear/service execution overwrites the entire product. Keep the
            // failed preparation cost inside fresh timing and make it visible.
            attempts.fold_mode_zero = true;
            return false;
        }
        auto *tm = process_team();
        if (!tm || sbn4::team_width(tm) < width) fail("fold team not prepared for requested width",width,sbn4::team_width(tm));
        ran = sbn4::core::mul_pq16_cyclic_team(ring_out,x,xn,square ? x : b,square ? xn : nb,
                                               *table,scratch,sb,sbn4::team_view{tm,0,width});
        if (!ran)
            sbn4::core::mul_pq16_cyclic(ring_out,x,xn,square ? x : b,square ? xn : nb,*table,scratch,sb);
        if (!low) {
            if (ring_out != out) std::memcpy(out,ring_out,(an+bn)*sizeof(sbn4::core::limb));
        } else {
            sbn4::plan::fold_bnm1(out,out,ring,out+ring,low);
        }
        service_record(ran ? "driver_fold_team" : "driver_fold_serial_fallback",
                       ran ? "none" : "cyclic_team_split_refused",width);
        execution.driver_fold = true;
        execution.route = sbn4::plan::mul_tier::pq16_fold;
        execution.shape = s;
        execution.actual_width = ran ? width : 1;
        execution.ring = ring;
        execution.low = low;
        return true;
    }
    void team_record(const TeamCandidate &c, sbn4::core::pq16_shape selected, unsigned mode,
                     const char *path, const char *reason, bool ran) {
        service_record(path,reason,c.width);
        execution.route = sbn4::plan::mul_tier::pq16;
        execution.shape = selected;
        execution.actual_width = ran ? c.width : 1;
        execution.mode = ran ? mode : 0;
        if (ran && !mode) fail("team execution has no matching mode receipt");
    }
    void team_call(TeamCandidate &c, ProductValue &v) {
        Attempts attempts;
        unsigned mode = 0;
        if (c.forced) {
            const auto selected = forced_m1(c.n); // choice and admission are part of every fresh call
            if (!sbn4::core::pq16_supported(selected,an,bn)) fail("forced M1 outside numerical admission");
            const bool ran = fresh_pq16(v,selected,c.width,true,mode,attempts);
            team_record(c,selected,mode,"forced_m1",c.width == 1 || ran ? "none" : "team_split_refused",ran);
            execution.attempts = attempts;
            return;
        }
        sbn4::core::pq16_shape routed{};
        const auto tier = sbn4::plan::route_mul(an,bn,square,sbn4::plan::default_tuning(),&routed);
        if (tier == sbn4::plan::mul_tier::pq16_fold && team_shape(routed)) {
            bool ran = false;
            if (fresh_fold(v,routed,c.width,ran,mode,attempts)) {
                execution.mode = ran ? mode : 0;
                execution.attempts = attempts;
                return;
            }
        }
        const bool linear = tier == sbn4::plan::mul_tier::pq16 && sbn4::core::pq16_supported(routed,an,bn);
        const bool tried_linear = linear && team_shape(routed);
        if (tried_linear && fresh_pq16(v,routed,c.width,false,mode,attempts)) {
            team_record(c,routed,mode,"route_team","none",true);
            execution.attempts = attempts;
            return;
        }
        const bool refused_linear = tried_linear && mode != 0;
        bool numerical_candidate = false, execution_refused = false;
        for (size_t i = 0; i < ct16_substitute_count; ++i) {
            const auto selected = ct16_substitutes[i];
            if (!sbn4::core::pq16_supported(selected,an,bn)) continue;
            numerical_candidate = true;
            // Only a same-call LINEAR attempt can be reused here. A cyclic
            // fold query at the same N has a different contract and is not skipped.
            if (tried_linear && same_shape(selected,routed)) {
                execution_refused |= refused_linear;
                continue;
            }
            if (fresh_pq16(v,selected,c.width,false,mode,attempts)) {
                team_record(c,selected,mode,"forced_pq16_substitute",
                            linear ? "service_shape_has_no_team_split" : "service_route_is_not_linear_team_pq16",true);
                execution.attempts = attempts;
                return;
            }
            execution_refused |= mode != 0;
        }
        service_call(v);
        service_record("service_w1_fallback",!numerical_candidate ? "no_admitted_linear_ct16b" :
                       execution_refused ? "ct16b_team_execution_refused" : "no_ct16b_team_mode",c.width);
        execution.attempts = attempts;
    }
    static void team_batch(void *p, size_t calls) {
        auto &c = *static_cast<TeamCandidate *>(p);
        for (size_t i = 0; i < calls; ++i) c.self->team_call(c,c.self->next_input());
    }
    // plan::mul with the team in its exec (the library's width rule and quote; docs/design/team-api.md §9).
    void plan_team_call(const PlanCandidate &c, ProductValue &v) {
        auto *tm = process_team();
        if (!tm || sbn4::team_width(tm) < c.width) fail("plan team not prepared for requested width",c.width,sbn4::team_width(tm));
        const uint64_t before = sbn4::team_regions(tm);
        // Exactly one library fresh operation. Public-route diagnostics below
        // were reconstructed outside timing; they do not drive this execution.
        const auto status = sbn4::mul(sbn4::exec{reg.stack(),sbn4::team_view{tm,0,c.width}},v.out.words(),
                                       v.a.words(),an,square ? v.a.words() : v.b.words(),bn);
        const uint64_t after = sbn4::team_regions(tm);
        if (!status.ok()) fail("plan team execution refused",status.needed,status.limit);
        if (after < before) fail("plan team epoch wrapped during one call");
        service_record("library_plan_team",after != before ? "none" : "no_team_regions",c.width);
        execution.library_plan = true;
        execution.route_splits = c.route_splits;
        execution.substituted = c.substituted;
        execution.replacement = c.replacement;
        execution.route = c.selected_route;
        execution.shape = c.selected_shape;
        execution.epoch_before = before;
        execution.epoch_after = after;
        execution.regions = after-before;
        execution.actual_width = execution.regions ? c.width : 1;
    }
    static void plan_team_batch(void *p, size_t calls) {
        auto &c = *static_cast<PlanCandidate *>(p);
        for (size_t i = 0; i < calls; ++i) c.self->plan_team_call(c,c.self->next_input());
    }

    template <Impl I> void one(ProductValue &v) {
        execution.valid = false;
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
            service_call(v);
            service_record("service_w1","none");
        } else if constexpr (I == Impl::service_alt) {
            // on v4.mul's exec (its region and team) when the request has one: the same call, the other table
            (void)sbn4::mul(api_exec ? *api_exec : reg.exec(), v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(),
                            bn, *alt_tuning());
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
        sbn4::plan::ntt48_query_candidate(an, bn, square, c.plan.np, c.plan.flat, p, c.width);
        const sbn4::team_view team{c.width > 1 ? process_team() : nullptr, 0, c.width};
        if (c.width > 1) {
            if (!team.t || sbn4::team_width(team.t) < c.width) fail("ntt48 team not prepared for requested width",c.width,sbn4::team_width(team.t));
            sbn4::team_wake(team);   // as the service: parked workers come up while the frame is taken
        }
        sbn4::frame f(ntt_tables.data, ntt_tables.bytes);
        const void *h = sbn4::plan::ntt48_prepare(p, f, team);
        sbn4::plan::ntt48_execute(p, h, v.out.words(), v.a.words(), square ? nullptr : v.b.words(), ntt_work, team);
    }
    void fold_call(const fold_candidate &f, ProductValue &v) {
        sbn4::plan::mul_ntt48_fold(reg.exec(), v.out.words(), v.a.words(), an, square ? v.a.words() : v.b.words(), bn,
                                   square, f.np);
    }
    static void fold_batch(void *p, size_t calls) {
        auto &f = *static_cast<fold_candidate *>(p);
        f.self->execution.valid = false;
        for (size_t i = 0; i < calls; ++i) f.self->fold_call(f, f.self->next_input());
    }
    static void candidate_batch(void *p, size_t calls) {
        auto &c = *static_cast<candidate *>(p);
        c.self->execution.valid = false;
        for (size_t i = 0; i < calls; ++i) c.self->candidate_call(c,c.self->next_input());
    }
    // v4.mul: the product API, sbn4::sqr for a square and sbn4::mul otherwise, on the region's value stack and the
    // process team's first `workers` ranks (none at W1), the exec made once before timing: one library call per
    // timed operation and nothing else in the loop (v4.service's per-call bookkeeping cost the 1-4 limb products
    // up to 30 %, bench/runs/2026-10-24_api).
    std::optional<sbn4::exec> api_exec;
    static void api_batch(void *p, size_t calls) {
        auto &c = *static_cast<Product *>(p);
        c.execution.valid = false;
        const sbn4::exec &e = *c.api_exec;
        const size_t an = c.an, bn = c.bn;
        if (c.square)
            for (size_t i = 0; i < calls; ++i) {
                ProductValue &v = c.next_input();
                const sbn4::status s = sbn4::sqr(e, v.out.words(), v.a.words(), an);
                if (!s.ok()) fail("v4.mul refused", s.needed, s.limit);
            }
        else
            for (size_t i = 0; i < calls; ++i) {
                ProductValue &v = c.next_input();
                const sbn4::status s = sbn4::mul(e, v.out.words(), v.a.words(), an, v.b.words(), bn);
                if (!s.ok()) fail("v4.mul refused", s.needed, s.limit);
            }
    }
    template <Impl I> static void batch(void *p, size_t calls) {
        auto &c = *static_cast<Product *>(p);
        for (size_t i = 0; i < calls; ++i) c.one<I>(c.next_input());
    }

    explicit Product(const Request &r)
        : Case(r), an(r.n), bn(r.operation == "sqr" ? r.n : r.nn), square(r.operation == "sqr") {
        team_candidates.reserve(r.selections.size()); // Job contexts must remain stable
        plan_candidates.reserve(r.selections.size());
        service_route = sbn4::plan::route_mul(an,bn,square,sbn4::plan::default_tuning(),&service_shape);
        service_actual_route = service_route;
        service_actual_shape = service_shape;
        uint64_t fold_lo = 0, fold_hi = 0;
        if ((service_route == sbn4::plan::mul_tier::pq16 && !sbn4::core::pq16_supported(service_shape,an,bn)) ||
            (service_route == sbn4::plan::mul_tier::pq16_fold &&
             (!sbn4::core::pq16_fold_range(service_shape,fold_lo,fold_hi) || an+bn < fold_lo || an+bn > fold_hi))) {
            service_actual_route = sbn4::plan::mul_tier::ntt48;
            service_actual_shape = {};
        }
        for (const auto &sel : r.selections) {
            Job j;
            j.selection = sel;
            j.context = this;
            auto &a = j.admission;
            a.implementation = sel.name;
            if (sel.name.rfind("v4.service.plan_team.w",0) == 0) {
                PlanCandidate c;
                c.self = this;
                const bool syntax = decimal_unsigned(sel.name.substr(22),c.width);
                if (!syntax || (c.width != 2 && c.width != 4 && c.width != 8 && c.width != 16 && c.width != 32) ||
                    c.width > r.workers) {
                    a.status = "unsupported";
                    a.reason = "plan_team requires width 2/4/8/16/32 within request capacity";
                } else {
                    // The library's own query (outside timing; the timed call queries again): the width its
                    // rule takes, the route and shape (a team substitute included) and the frame quote.
                    sbn4::plan::mul_plan p;
                    const auto qs = sbn4::plan::mul_query(an,bn,square,{0,c.width},p);
                    if (!qs.ok()) fail("plan team query refused",qs.needed,qs.limit);
                    c.selected_route = sbn4::plan::mul_tier(p.tier);
                    c.selected_shape = sbn4::plan::plan_shape(p);
                    c.route_splits = sbn4::core::pq16_team_splits(service_shape,c.width);
                    c.substituted = c.selected_route == sbn4::plan::mul_tier::pq16 && !same_shape(c.selected_shape,service_shape);
                    if (c.substituted) c.replacement = c.selected_shape;
                    c.plan_width = p.width;
                    c.plan_frame_bytes = p.frame_bytes;
                    a.storage = 0;   // as for v4.service: the region's value stack
                    a.geometry = "{\"fresh\":true,\"policy\":\"library_plan_mul_team\",\"requested_width\":" +
                                 std::to_string(c.width) + ",\"team_capacity\":" + std::to_string(r.workers) +
                                 ",\"service_route\":" + quote(route_name(service_route)) +
                                 ",\"service_shape\":" + shape_json(service_shape) +
                                 ",\"route_splits\":" + (c.route_splits ? "true" : "false") +
                                 ",\"replacement_shape\":" + shape_json(c.replacement) +
                                 ",\"substituted\":" + (c.substituted ? "true" : "false") +
                                 ",\"plan_width\":" + std::to_string(c.plan_width) +
                                 ",\"plan_frame_bytes\":" + std::to_string(c.plan_frame_bytes) +
                                 ",\"route_source\":\"mul_query\"}";
                }
                a.recipe = 203;
                plan_candidates.push_back(c);
                j.context = &plan_candidates.back();
                j.batch = plan_team_batch;
            } else
            if (sel.name.rfind("v4.pq16.m1.N",0) == 0 || sel.name.rfind("v4.service.team.w",0) == 0) {
                TeamCandidate c;
                c.self = this;
                c.forced = sel.name.rfind("v4.pq16.m1.N",0) == 0;
                bool syntax = false;
                if (c.forced) {
                    const size_t split = sel.name.find(".w",12);
                    syntax = split != std::string::npos && decimal_unsigned(sel.name.substr(12,split-12),c.n) &&
                             decimal_unsigned(sel.name.substr(split+2),c.width) && c.n >= 4096 && c.n <= 131072 && !(c.n & (c.n-1));
                } else {
                    syntax = decimal_unsigned(sel.name.substr(17),c.width) && c.width != 1;
                }
                const bool width_ok = (c.width == 1 || c.width == 2 || c.width == 4 || c.width == 8) && c.width <= r.workers;
                const auto forced_shape = c.forced ? forced_m1(c.n) : sbn4::core::pq16_shape{};
                a.recipe = c.forced ? 201 : 202;
                if (!syntax || !width_ok) {
                    a.status = "unsupported";
                    a.reason = "expected M1 N4096..131072 and width 1/2/4/8 within request capacity (service.team uses 2/4/8)";
                } else if (c.forced && !sbn4::core::pq16_supported(forced_shape,an,bn)) {
                    a.status = "unsupported";
                    a.reason = "forced ct-balanced16 M1 outside admitted linear lengths (equal operands require n<=N/4-1)";
                }
                if (a.status == "ok") {
                    a.storage = fresh_quote(forced_shape,an,bn,c.width);
                    if (!c.forced && team_shape(service_shape)) {
                        if (service_route == sbn4::plan::mul_tier::pq16 && sbn4::core::pq16_supported(service_shape,an,bn))
                            a.storage = std::max(a.storage,fresh_quote(service_shape,an,bn,c.width));
                        if (service_route == sbn4::plan::mul_tier::pq16_fold)
                            a.storage = std::max(a.storage,fold_quote(service_shape,an,bn,c.width));
                    }
                    if (!c.forced)
                        for (const auto &s : ct16_substitutes)
                            if (sbn4::core::pq16_supported(s,an,bn)) a.storage = std::max(a.storage,fresh_quote(s,an,bn,c.width));
                    a.geometry = "{\"fresh\":true,\"policy\":" + quote(c.forced ? "forced_m1" : "default_fold_or_linear_team_then_minimum_ct16b_then_w1") +
                                 ",\"requested_width\":" + std::to_string(c.width) + ",\"team_capacity\":" + std::to_string(r.workers) +
                                 ",\"substitute_candidates\":" + std::to_string(c.forced ? 0 : ct16_substitute_count) +
                                 ",\"runtime_mode_query\":" + (c.width > 1 ? "true" : "false") + ",\"capability_cache\":false" +
                                 ",\"forced_shape\":" + shape_json(forced_shape) + ",\"service_route\":" + quote(route_name(service_route)) +
                                 ",\"service_shape\":" + shape_json(service_shape) + "}";
                }
                team_candidates.push_back(c);
                j.context = &team_candidates.back();
                j.batch = team_batch;
            } else if (sel.name == "v4.basecase") {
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
            } else if (sel.name == "v4.mul") {
                // The plan the timed call makes (sbn4::mul / sqr: the query's first step with the region's room and
                // the request's team width), for the facts and the storage.
                j.batch = api_batch;
                a.recipe = 11;
                sbn4::mul_plan p;
                const sbn4::status qs = sbn4::mul_query(an, bn, square, {api_region_bytes, r.workers}, p);
                if (!qs.ok()) {
                    a.status = "unsupported";
                    a.reason = "mul_query refused within the driver's region";
                } else {
                    a.storage = p.frame_bytes;
                    a.geometry = api_geometry(p);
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
            } else if (sel.name.rfind("v4.ntt48.fold.np", 0) == 0) {
                const unsigned np = unsigned(std::atoi(sel.name.c_str() + 16));
                if (fold_count == sizeof folds / sizeof folds[0]) fail("too many fold candidates in one request");
                auto &f = folds[fold_count++];
                f.self = this;
                f.np = np;
                j.batch = fold_batch;
                j.context = &f;
                sbn4::plan::ntt48_plan p;
                if (!sbn4::plan::ntt48_query_fold(an, bn, square, np, p).ok()) {
                    a.status = "unsupported";
                    a.reason = "no fold ring below the total";
                } else {
                    a.recipe = 5;
                    a.storage = 0;   // as for v4.service: the region's value stack
                    a.geometry = "{\"tier\":\"L\",\"fold\":1,\"np\":" + std::to_string(p.np) + ",\"T\":" +
                                 std::to_string(p.trunk_bits) + ",\"M2\":" + std::to_string(1u << p.row_log) +
                                 ",\"ring\":" + std::to_string(sbn4::plan::ntt48_ring_limbs(p)) + "}";
                }
            } else if (sel.name.rfind("v4.ntt48.np", 0) == 0) {
                // v4.ntt48.np<k>.flat | v4.ntt48.np<k>.bailey | v4.ntt48.np<k>.{bailey,flat}.w<W> (on W team ranks)
                const unsigned np = unsigned(std::atoi(sel.name.c_str() + 11));
                const bool flat = sel.name.find(".flat") != std::string::npos;
                const size_t wat = sel.name.find(flat ? ".flat.w" : ".bailey.w");
                unsigned width = 1;
                const bool width_syntax = wat == std::string::npos || decimal_unsigned(sel.name.substr(wat + (flat ? 7 : 9)), width);
                auto &c = candidates[candidate_count++];
                c.self = this;
                c.width = width;
                j.batch = candidate_batch;
                j.context = &c;
                if (!width_syntax || width < 1 || width > r.workers) {
                    a.status = "unsupported";
                    a.reason = "Bailey team width within request capacity";
                } else if (!sbn4::plan::ntt48_query_candidate(an, bn, square, np, flat, c.plan, width).ok() ||
                           (width > 1 && c.plan.width != width)) {
                    a.status = "unsupported";
                    a.reason = "candidate geometry not available at this size (or not a team plan)";
                } else {
                    a.recipe = 4;
                    a.storage = c.plan.work_bytes + c.plan.table_bytes;
                    ntt_work_bytes = std::max<size_t>(ntt_work_bytes, c.plan.work_bytes);
                    ntt_table_bytes = std::max<size_t>(ntt_table_bytes, c.plan.table_bytes);
                    ntt_alignment = std::max<size_t>(ntt_alignment, c.plan.work_alignment);
                    a.geometry = "{\"tier\":\"L\",\"np\":" + std::to_string(c.plan.np) + ",\"T\":" + std::to_string(c.plan.trunk_bits) +
                                 ",\"flat\":" + std::to_string(c.plan.flat) + ",\"fused\":" + std::to_string(c.plan.fused) +
                                 ",\"C\":" + std::to_string(1u << c.plan.column_log) + ",\"M2\":" + std::to_string(1u << c.plan.row_log) +
                                 ",\"width\":" + std::to_string(c.plan.width) + "}";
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
            const bool api = j.selection.name == "v4.mul" || (j.selection.name == "v4.service.alt" && request.workers > 1);
            if (api && !reg.stack().bytes()) {
                sbn4::region_options o;
                o.bytes = api_region_bytes;
                if (!reg.create(o).ok()) fail("v4.mul region");
            }
            if (api && !api_exec) {
                sbn4::team *tm = request.workers > 1 ? process_team() : nullptr;
                if (request.workers > 1 && (!tm || sbn4::team_width(tm) < request.workers))
                    fail("v4.mul team not prepared for the request's width", request.workers, tm ? sbn4::team_width(tm) : 0);
                api_exec.emplace(sbn4::exec{reg.stack(), sbn4::team_view{tm, 0, tm ? request.workers : 1u}});
            }
            if ((j.selection.name == "v4.service" || j.selection.name == "v4.service.alt" ||
                 j.selection.name.rfind("v4.service.team.w",0) == 0 || j.selection.name.rfind("v4.service.plan_team.w",0) == 0 ||
                 j.selection.name.rfind("v4.pq16.m1.N",0) == 0 || j.selection.name.rfind("v4.ntt48.fold.np",0) == 0) &&
                !reg.stack().bytes()) {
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
                // Huge pages as the service's region has them (2 MiB aligned, MADV_HUGEPAGE): forced candidates
                // and the routed product must run on the same pages, or the rule compares 4K-page Flat/Bailey
                // with 2M-page fold and service (bench/runs/2026-10-23_ntt48audit).
                const size_t huge = std::max<size_t>(ntt_alignment, size_t(2) << 20);
                const size_t span = (ntt_work_bytes + huge - 1) / huge * huge;
                ntt_work = std::aligned_alloc(huge, span);
                if (ntt_work) madvise(ntt_work, span, MADV_HUGEPAGE);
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
            const Residues ra = residues(v.a.words(), an);
            v.want = product_residues(ra, square ? ra : residues(v.b.words(), bn));
            v.ah = hash(v.a.data, v.a.bytes);
            v.bh = hash(v.b.data, v.b.bytes);
        }
    }
    void poison() override {
        for (auto &v : values) memset(v.out.data, 0xa5, v.out.bytes);
    }
    bool verify() override {
        for (auto &v : values)
            if (!(residues(v.out.words(), an + bn) == v.want) || hash(v.a.data, v.a.bytes) != v.ah ||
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
    std::string result_metadata() const override {
        if (!execution.valid) return "{}";
        const auto &e = execution;
        const char *mode = e.library_plan && e.regions ? "plan_regions" :
                           e.mode == 1 ? "quarters" : e.mode == 2 ? "shared" : e.mode == 3 ? "rows" : "serial";
        const char *source = e.library_plan ? "plan_team" : e.driver_fold ? "driver_fold" :
                             !std::strcmp(e.path,"service_w1_fallback") ? "service_fallback" :
                             !std::strncmp(e.path,"forced_m1",9) ? "forced_m1" :
                             !std::strncmp(e.path,"forced_pq16",11) ? "forced_pq16" : "default";
        std::string out = "{\"execution\":{\"fresh\":true,\"cached_tables\":false,\"path\":" + quote(e.path) +
               ",\"requested_width\":" + std::to_string(e.requested_width) +
               ",\"team_capacity\":" + std::to_string(request.workers) +
               ",\"actual_workers\":" + std::to_string(e.actual_width) + ",\"mode\":" +
               (e.library_plan && e.regions ? "null" : std::to_string(e.mode)) +
               ",\"mode_name\":" + quote(mode) + ",\"route\":" + quote(route_name(e.route)) + ",\"shape\":" + shape_json(e.shape) +
               ",\"service_route\":" + quote(route_name(e.service_route)) + ",\"service_shape\":" + shape_json(e.service_shape) +
               ",\"source\":" + quote(source) + ",\"fallback_reason\":" + quote(e.fallback_reason) +
               ",\"capability_source\":" + quote(e.library_plan ? "public_route_and_team_shape" :
                                                    e.attempts.mode_queries ? "timed_pq16_team_mode" :
                                                    e.requested_width > 1 ? "runtime_admission_and_shape_filter" : "not_used") +
               ",\"mode_source\":" + quote(e.library_plan && e.regions ? "unobserved_inside_plan" :
                                              e.mode ? "timed_pq16_team_mode" : "serial") +
               ",\"mode_queries\":" + std::to_string(e.attempts.mode_queries) +
               ",\"fold_mode_zero_attempted\":" + (e.attempts.fold_mode_zero ? "true" : "false");
        if (e.driver_fold)
            out += ",\"composition\":\"driver_side\",\"ring_workers\":" + std::to_string(e.actual_width) +
                   ",\"mullo_workers\":1,\"ring\":" + std::to_string(e.ring) + ",\"k\":" + std::to_string(e.low);
        if (e.library_plan)
            out += ",\"composition\":\"library_plan\",\"route_tier\":" + std::to_string(unsigned(e.service_route)) +
                   ",\"route_splits\":" + (e.route_splits ? "true" : "false") +
                   ",\"replacement_shape\":" + shape_json(e.replacement) +
                   ",\"substituted\":" + (e.substituted ? "true" : "false") +
                   ",\"regions\":" + std::to_string(e.regions) + ",\"region_epoch_delta\":" + std::to_string(e.regions) +
                   ",\"epoch_before\":" + std::to_string(e.epoch_before) + ",\"epoch_after\":" + std::to_string(e.epoch_after) +
                   ",\"region_scope\":\"all_plan_recursion\"" +
                   ",\"route_source\":\"public_route_and_team_shape\",\"shape_source\":\"public_top_level_route_reconstruction\"";
        return out + "}}";
    }
};

std::unique_ptr<Case> make_case(const Request &r) {
    return r.operation == "mul" || r.operation == "sqr" ? std::make_unique<Product>(r) : nullptr;
}

const char *registry() {
    static const std::string value = [] {
        std::string out = "{\"adapter\":\"product-v4\",\"operations\":[\"mul\",\"sqr\"],\"protocols\":[\"fresh_operation\"],"
                          "\"implementations\":[\"v4.basecase\",\"v4.u52\",\"v3.u52\",\"v4.pq16\",\"v3.pq16\",\"v4.ntt48\",\"v4.ntt48p\",\"v4.service\",\"v4.service.alt\"";
        for (unsigned n : {4096u,8192u,16384u,32768u,65536u,131072u})
            for (unsigned width : {1u,2u,4u,8u}) out += "," + quote("v4.pq16.m1.N" + std::to_string(n) + ".w" + std::to_string(width));
        for (unsigned width : {2u,4u,8u}) out += "," + quote("v4.service.team.w" + std::to_string(width));
        for (unsigned width : {2u,4u,8u}) out += "," + quote("v4.service.plan_team.w" + std::to_string(width));
        return out + "]}";
    }();
    return value.c_str();
}

}  // namespace perf
