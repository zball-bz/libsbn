// SPDX-License-Identifier: LGPL-3.0-or-later
// NTT48 query, prepare and execute over the prime-count instances.
//
// Rule (contract 05): inside the measured range of an+bn (2^15 .. 2^24), the threshold table
// measured on bh (src/gen/znver5/ntt48_rule.hpp: the fastest of primes 4..10 x Flat/Bailey per 1/16
// octave) names the first candidate. The others (primes 4..8) follow by transform volume, primes
// times live slots, an analytic score with ties to fewer primes; outside the measured range that
// ranking alone decides. Each candidate's geometry comes from the v3 rules (widest legal trunk;
// Flat up to 2^19 limbs per operand, Bailey above, unless the table names the layout). Budget
// ladder (contract 02): the ranked candidates in order, the first whose quote fits the memory
// limit; none fits: insufficient with the smallest quote of them. With a thread limit of 2 or more
// the team rule (src/gen/znver5/ntt48_team_rule.hpp: the fastest of Bailey and Flat by whole primes, primes
// 5..10 on 2..32 ranks, and the serial tier, per thread class and 1/16 octave) names the first
// candidate instead; when it names the serial tier the whole ladder is the one-thread one.
#include "plan/ntt48.hpp"
#include "common/query_count.hpp"
#include "gen/znver5/ntt48_rule.hpp"
#include "gen/znver5/ntt48_loaded_rule.hpp"
#include "gen/znver5/ntt48_team_rule.hpp"
#include "core/ntt48/instances.hpp"
#include "common/algo.hpp"
namespace sbn4::plan {

namespace {

struct instance {
    bool (*query)(size_t, size_t, bool, ntt48_plan &, uint32_t *, int, unsigned);
    double (*volume)(const ntt48_plan &);
    const void *(*prepare)(const ntt48_plan &, frame &, team_view);
    void (*execute)(const ntt48_plan &, const void *, core::limb *, const core::limb *, const core::limb *, void *, team_view,
                    const void *);
    size_t (*middle_spectrum_bytes)(const ntt48_plan &);
    void (*middle_forward)(const ntt48_plan &, const void *, void *const *, const core::limb *const *, unsigned, void *,
                           team_view);
    void (*mac)(const ntt48_plan &, const void *, core::limb *, const core::limb *, const void *, const core::limb *,
                const void *, void *, team_view);
    void (*forward_mac)(const ntt48_plan &, const void *, void *const *, const core::limb *const *, unsigned,
                        core::limb *, const core::limb *, unsigned, const core::limb *, unsigned, void *, team_view);
};
#define SBN4_NTT48_ENTRY(N)                                                                                            \
    {ntt48::p48_np##N::query, ntt48::p48_np##N::volume, ntt48::p48_np##N::prepare, ntt48::p48_np##N::execute,           \
     ntt48::p48_np##N::middle_spectrum_bytes, ntt48::p48_np##N::middle_forward, ntt48::p48_np##N::mac,                 \
     ntt48::p48_np##N::forward_mac}
constexpr instance instances[] = {SBN4_NTT48_ENTRY(4), SBN4_NTT48_ENTRY(5), SBN4_NTT48_ENTRY(6), SBN4_NTT48_ENTRY(7),
                                  SBN4_NTT48_ENTRY(8), SBN4_NTT48_ENTRY(9), SBN4_NTT48_ENTRY(10)};
#undef SBN4_NTT48_ENTRY
const instance &of(unsigned np) { return instances[np - 4]; }

}  // namespace

status ntt48_query(size_t an, size_t bn, bool square, const ntt48_limits &limits, ntt48_plan &out) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, an, bn, square, limits.memory_bytes, limits.threads, limits.frame_takes);
    if (limits.threads < 1) {
        status s;
        s.c = code::unsupported;
        s.about = subject::size_limit;
        s.value = ntt48_limit_threads;
        return s;
    }
    ntt48_plan ranked[6];
    double score[6];
    unsigned count = 0;
    uint32_t limit = 0;
    const uint64_t total = an + (square ? an : bn);
    unsigned threads = limits.threads;
    // With a team, the team rule's winner first (measured per thread class, gen/ntt48_team_rule.hpp): Bailey on its
    // width, or the one-thread rule below (threads 1 then, the fallbacks too).
    if (threads >= 2 && total >= gen::ntt48_team_rule_first_total) {
        unsigned c = 0;
        while (c + 1 < gen::ntt48_team_classes && threads >= gen::ntt48_team_class_threads[c + 1]) ++c;
        unsigned lo = gen::ntt48_team_rule_start[c], hi = gen::ntt48_team_rule_start[c + 1] - 1;
        // Above the measured totals: cap SMT classes at the last run's width (W32 never beat W16 on 16C),
        // while physical non-power-of-two thread counts (e.g. 6, 10, 12, 24) keep their full width.
        if (total > gen::ntt48_team_rule_last_total) {
            if (c + 1 == gen::ntt48_team_classes) threads = gen::ntt48_team_rule[hi].width;
            else threads = sbn4::algo::min(threads, ntt48_max_width);
            lo = hi + 1;
        }
        while (lo < hi) {   // the last run starting at or below total (the first run starts at the first total)
            const unsigned mid = (lo + hi + 1) / 2;
            if (gen::ntt48_team_rule[mid].first_total <= total) lo = mid;
            else hi = mid - 1;
        }
        if (lo <= hi) {
            const auto &w = gen::ntt48_team_rule[lo];
            unsigned use_np = w.np, use_w = w.width;
            bool use_flat = w.flat;
            if (use_w >= 2) {
                if (!use_flat) {
                    // Bailey scales across arbitrary physical thread counts; keep SMT class capped.
                    if (c + 1 < gen::ntt48_team_classes && threads > use_w && use_w >= gen::ntt48_team_class_threads[c])
                        use_w = sbn4::algo::min(threads, ntt48_max_width);
                } else {
                    // Flat: match prime count to non-po2 single-CCD widths (3, 5, 6, 7), use Dual-Flat (2 ranks/prime)
                    // on W12..15 where it beats 1-CCD Flat and Bailey, and promote W10..15 to Bailey where Bailey takes over.
                    // W16 stays 1-CCD Flat W8 below the Bailey crossover (325546), where Bailey W16 already takes over.
                    if (threads == 3) {
                        if (total <= 800000) use_np = 6, use_w = 3;
                    } else if (threads >= 5 && threads <= 7) {
                        use_np = threads, use_w = threads;
                    } else if (threads >= 10 && threads < 16) {
                        const unsigned dnp = threads / 2;
                        if (threads < 12) {
                            if (total >= 262144) use_flat = false, use_w = threads;
                        } else if (!square) {
                            if (total >= 65536) use_np = dnp, use_w = 2 * dnp;
                        } else {
                            if (total >= 325546) use_flat = false, use_w = threads;
                            else if (total >= 65536) use_np = dnp, use_w = 2 * dnp;
                        }
                    }
                }
                if (of(use_np).query(an, bn, square, ranked[0], &limit, use_flat ? 1 : 0, use_w) ||
                    of(w.np).query(an, bn, square, ranked[0], &limit, w.flat ? 1 : 0, w.width)) {
                    score[0] = -1;
                    count = 1;
                } else threads = 1;
            } else threads = 1;
        }
    }
    // The measured one-thread winner first, if this total is inside its table.
    if (!count && total >= gen::ntt48_rule[0].first_total && total <= gen::ntt48_rule_last_total) {
        unsigned lo = 0, hi = gen::ntt48_rule_runs - 1;   // last run starting at or below total
        while (lo < hi) {
            const unsigned mid = (lo + hi + 1) / 2;
            if (gen::ntt48_rule[mid].first_total <= total) lo = mid;
            else hi = mid - 1;
        }
        const auto &w = gen::ntt48_rule[lo];
        if (of(w.np).query(an, bn, square, ranked[0], &limit, w.flat ? 1 : 0, threads)) {
            score[0] = -1;
            count = 1;
        }
    }
    for (unsigned np = 4; np <= 8; ++np) {
        ntt48_plan p;
        if (!of(np).query(an, bn, square, p, &limit, -1, threads)) continue;
        if (count && score[0] < 0 && p.np == ranked[0].np && p.flat == ranked[0].flat) continue;
        const double v = of(np).volume(p);
        unsigned at = count++;
        while (at && score[at - 1] > v) { ranked[at] = ranked[at - 1]; score[at] = score[at - 1]; --at; }
        ranked[at] = p;
        score[at] = v;
    }
    if (!count) {
        status s;
        s.c = code::unsupported;
        s.about = subject::size_limit;
        s.value = limit;
        return s;
    }
    uint64_t smallest = UINT64_MAX;
    auto need_of = [&](const ntt48_plan &q) {
        return limits.frame_takes ? ntt48_frame_takes(q) : q.work_bytes + q.table_bytes;
    };
    for (unsigned k = 0; k < count; ++k) {
        const uint64_t need = need_of(ranked[k]);
        if (!limits.memory_bytes || need <= limits.memory_bytes) {
            out = ranked[k];
            out.ladder_step = uint8_t(k);
            return ok_status();
        }
        smallest = need < smallest ? need : smallest;
    }
    // The lean steps (2026-11-07): the ranked candidates' primes as linear Bailey products in prime groups of 4, 2, 1
    // (np + group planes instead of 2 np; each group re-reads both operands), the first that fits
    if (!square)
        for (unsigned group : {4u, 2u, 1u})
            for (unsigned k = 0; k < count; ++k) {
                ntt48_plan q;
                if (group >= ranked[k].np || !ntt48_query_lean(an, bn, ranked[k].np, group, q, ranked[k].width).ok())
                    continue;
                const uint64_t need = need_of(q);
                if (need <= limits.memory_bytes) {
                    out = q;
                    out.ladder_step = uint8_t(count + k);
                    return ok_status();
                }
                smallest = need < smallest ? need : smallest;
            }
    status s;
    s.c = code::insufficient;
    s.about = subject::memory_bytes;
    s.needed = smallest;
    s.limit = limits.memory_bytes;
    return s;
}

status ntt48_query_candidate(size_t an, size_t bn, bool square, unsigned np, bool flat, ntt48_plan &out,
                             unsigned width) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 1, an, bn, square, np, flat, width);
    uint32_t limit = 0;
    if (np < 4 || np > 10 || !of(np).query(an, bn, square, out, &limit, flat ? 1 : 0, width)) {
        status s;
        s.c = code::unsupported;
        s.about = subject::size_limit;
        s.value = limit;
        return s;
    }
    return ok_status();
}

status ntt48_query_lean(size_t an, size_t bn, unsigned np, unsigned group, ntt48_plan &out, unsigned width) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 8, an, bn, np, group, width);
    SBN4_REQUIRE(np >= 4 && np <= 10 && group >= 1 && group < np, "ntt48_query_lean: 1 <= group < np, 4 <= np <= 10");
    uint32_t limit = 0;
    if (!of(np).query(an, bn, false, out, &limit, 128 + int(group), width)) {
        status s;
        s.c = code::unsupported;
        s.about = subject::size_limit;
        s.value = limit;
        return s;
    }
    return ok_status();
}

status ntt48_query_fold(size_t an, size_t bn, bool square, unsigned np, ntt48_plan &out) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 2, an, bn, square, np);
    uint32_t limit = ntt48_limit_root_order;
    if (np >= 4 && np <= 10) {
        const size_t t = an + (square ? an : bn), longer = sbn4::algo::max(an, square ? an : bn);
        for (int l = 26; l >= 4; --l) {
            ntt48_plan p;
            if (!of(np).query(an, bn, square, p, &limit, 64 + l, 1)) {
                // T <= 232 bits: c <= 29 * 2^l; below the longer operand no smaller ring fits either
                if (limit == ntt48_limit_crt || (size_t(29) << l) < longer) break;
                continue;   // too large a ring (beyond the Flat length): the next
            }
            const size_t c = ntt48_ring_limbs(p);
            if (c >= t) continue;
            if (t - c >= longer) break;
            out = p;
            return ok_status();
        }
    }
    status s;
    s.c = code::unsupported;
    s.about = subject::size_limit;
    s.value = limit;
    return s;
}

status ntt48_query_ring(size_t an, size_t bn, size_t min_ring, unsigned np, ntt48_plan &out, unsigned width,
                        bool square) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 3, an, bn, min_ring, np, width, square);
    uint32_t limit = ntt48_limit_root_order;
    if (np >= 4 && np <= 10 && min_ring >= an && min_ring >= bn) {
        int l = 4;   // T <= 232 bits: a ring of 2^l slots holds at most 29 * 2^l limbs
        while (l < 26 && (size_t(29) << l) < min_ring) ++l;
        for (; l <= 26; ++l) {
            ntt48_plan p;
            if (!of(np).query(an, bn, square, p, &limit, 64 + l, width < 1 ? 1 : width)) {
                if (limit == ntt48_limit_crt) break;
                continue;   // the ring is below an operand (the next one doubles), or beyond the Flat length
            }
            if (ntt48_ring_limbs(p) < min_ring) continue;
            out = p;
            return ok_status();
        }
    }
    status s;
    s.c = code::unsupported;
    s.about = subject::size_limit;
    s.value = limit;
    return s;
}

status ntt48_query_ring_at(size_t an, size_t bn, unsigned np, unsigned row_log, ntt48_plan &out, unsigned width,
                           bool square) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 4, an, bn, np, row_log, width, square);
    uint32_t limit = ntt48_limit_root_order;
    ntt48_plan p;
    if (np >= 4 && np <= 10 && row_log >= 4 && row_log <= 26 &&
        of(np).query(an, bn, square, p, &limit, 64 + int(row_log), width < 1 ? 1 : width) &&
        ntt48_ring_limbs(p) >= sbn4::algo::max(an, bn)) {
        out = p;
        return ok_status();
    }
    status s;
    s.c = code::unsupported;
    s.about = subject::size_limit;
    s.value = limit;
    return s;
}

status ntt48_query_middle(size_t an, size_t bn, unsigned np, ntt48_plan &out, unsigned width, bool bailey) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 5, an, bn, np, width, bailey);
    uint32_t limit = ntt48_limit_root_order;
    if (np >= 4 && np <= 10 && an >= bn && bn >= 1 && of(np).query(an, bn, false, out, &limit, bailey ? 33 : 32, width < 1 ? 1 : width))
        return ok_status();
    status s;
    s.c = code::unsupported;
    s.about = subject::size_limit;
    s.value = limit;
    return s;
}

status ntt48_query_mac(size_t an, size_t bn, unsigned np, ntt48_plan &out, unsigned width) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 6, an, bn, np, width);
    uint32_t limit = ntt48_limit_root_order;
    if (np >= 4 && np <= 10 && an >= 1 && bn >= 1 && of(np).query(an, bn, false, out, &limit, 34, width ? width : 1))
        return ok_status();
    status s;
    s.c = code::unsupported;
    s.about = subject::size_limit;
    s.value = limit;
    return s;
}

status ntt48_query_mac_ring(size_t an, size_t bn, size_t min_ring, unsigned np, ntt48_plan &out, unsigned width) noexcept {
    SBN4_COUNT_QUERY_KEY(ntt48, 7, an, bn, min_ring, np, width);
    uint32_t limit = ntt48_limit_root_order;
    if (np >= 4 && np <= 10 && an >= 1 && bn >= 1 && min_ring >= an && min_ring >= bn) {
        int l = 4;   // T <= 232 bits: a ring of 2^l slots holds at most 29 * 2^l limbs
        while (l < 26 && (size_t(29) << l) < min_ring) ++l;
        for (; l <= 26; ++l) {
            ntt48_plan p;
            if (!of(np).query(an, bn, false, p, &limit, 96 + l, width ? width : 1)) {
                if (limit == ntt48_limit_crt) break;
                continue;   // the ring is below an operand (the next one doubles), or beyond the Flat length
            }
            if (ntt48_ring_limbs(p) < min_ring) continue;
            out = p;
            return ok_status();
        }
    }
    status s;
    s.c = code::unsupported;
    s.about = subject::size_limit;
    s.value = limit;
    return s;
}

bool ntt48_loaded_candidate(uint64_t total, unsigned threads, unsigned &np, bool &flat, unsigned &width) noexcept {
    unsigned c = 0;
    while (c + 1 < gen::ntt48_loaded_classes && threads >= gen::ntt48_loaded_class_threads[c + 1]) ++c;
    unsigned lo = gen::ntt48_loaded_start[c], hi = gen::ntt48_loaded_start[c + 1];
    if (lo == hi || total < gen::ntt48_loaded_rule[lo].first_total) return false;
    --hi;
    while (lo < hi) {   // the last run starting at or below total (past the measured totals the last run holds)
        const unsigned mid = (lo + hi + 1) / 2;
        if (gen::ntt48_loaded_rule[mid].first_total <= total) lo = mid;
        else hi = mid - 1;
    }
    const auto &r = gen::ntt48_loaded_rule[lo];
    if (!r.np) return false;
    np = r.np, flat = r.flat, width = r.width;
    return true;
}

uint64_t ntt48_team_handover(unsigned threads, bool square) noexcept {
    if (threads < 2) return UINT64_MAX;
    unsigned c = 0;
    while (c + 1 < gen::ntt48_team_classes && threads >= gen::ntt48_team_class_threads[c + 1]) ++c;
    const uint64_t t = gen::ntt48_team_handover[c][square ? 1 : 0];
    return t < gen::ntt48_team_rule_first_total ? gen::ntt48_team_rule_first_total : t;
}

const void *ntt48_prepare(const ntt48_plan &p, frame &tables, team_view team) noexcept {
    return of(p.np).prepare(p, tables, team);
}

void ntt48_execute(const ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a, const core::limb *b,
                   void *work, team_view team) noexcept {
    SBN4_REQUIRE((uintptr_t(r) & 7) == 0, "ntt48 output limb aligned");
    of(p.np).execute(p, tables, r, a, b, work, team, nullptr);
}

uint64_t ntt48_spectrum_bytes(const ntt48_plan &p) noexcept { return of(p.np).middle_spectrum_bytes(p); }

void ntt48_forward(const ntt48_plan &p, const void *tables, void *storage, const core::limb *b, void *work,
                   team_view team) noexcept {
    SBN4_REQUIRE(!p.rows_stored || (!p.middle && !p.flat), "ntt48 stored rows: a linear Bailey product");
    of(p.np).middle_forward(p, tables, &storage, &b, 1, work, team);
}

void ntt48_forward_n(const ntt48_plan &p, const void *tables, void *const *storage, const core::limb *const *b,
                     unsigned count, void *work, team_view team) noexcept {
    SBN4_REQUIRE(count >= 1 && count <= ntt48_forward_max, "ntt48_forward_n: 1 .. ntt48_forward_max sides");
    SBN4_REQUIRE(!p.rows_stored || (!p.middle && !p.flat), "ntt48 stored rows: a linear Bailey product");
    of(p.np).middle_forward(p, tables, storage, b, count, work, team);
}

void ntt48_apply(const ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a, const void *storage,
                 void *work, team_view team) noexcept {
    SBN4_REQUIRE(p.middle || (ntt48_spectrum_bytes(p) && (!p.flat || (uintptr_t(r) & 63) == 0)),
                 "ntt48 stored spectrum: a middle plan, a linear Bailey product, or a linear Flat product into 64-byte "
                 "aligned r");
    SBN4_REQUIRE(!p.rows_stored || (!p.middle && !p.flat), "ntt48 stored rows: a linear Bailey product");
    of(p.np).execute(p, tables, r, a, nullptr, work, team, storage);
}

void ntt48_mac(const ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a0, const void *s0,
               const core::limb *a1, const void *s1, void *work, team_view team) noexcept {
    SBN4_REQUIRE(p.mac && (uintptr_t(r) & 63) == 0, "ntt48_mac: a two-term plan, r 64-byte aligned");
    of(p.np).mac(p, tables, r, a0, s0, a1, s1, work, team);
}

void ntt48_forward_mac(const ntt48_plan &p, const void *tables, void *const *storage, const core::limb *const *b,
                       unsigned count, core::limb *r, const core::limb *a0, unsigned j0, const core::limb *a1,
                       unsigned j1, void *work, team_view team) noexcept {
    SBN4_REQUIRE(count >= 1 && count <= ntt48_forward_max && j0 < count && j1 < count,
                 "ntt48_forward_mac: 1 .. ntt48_forward_max sides, the dot's among them");
    SBN4_REQUIRE(p.mac && (uintptr_t(r) & 63) == 0, "ntt48_forward_mac: a two-term plan, r 64-byte aligned");
    of(p.np).forward_mac(p, tables, storage, b, count, r, a0, j0, a1, j1, work, team);
}

}  // namespace sbn4::plan
