// SPDX-License-Identifier: LGPL-3.0-or-later
// NTT48 query, prepare and execute over the prime-count instances.
//
// Rule (contract 05): inside the measured range of an+bn (2^15 .. 2^24), the threshold table
// measured on bh (src/gen/ntt48_rule.hpp: the fastest of primes 4..10 x Flat/Bailey per 1/16
// octave) names the first candidate. The others (primes 4..8) follow by transform volume, primes
// times live slots, an analytic score with ties to fewer primes; outside the measured range that
// ranking alone decides. Each candidate's geometry comes from the v3 rules (widest legal trunk;
// Flat up to 2^19 limbs per operand, Bailey above, unless the table names the layout). Budget
// ladder (contract 02): the ranked candidates in order, the first whose quote fits the memory
// limit; none fits: insufficient with the smallest quote of them. With a thread limit of 2 or more
// the team rule (src/gen/ntt48_team_rule.hpp: the fastest of Bailey and Flat by whole primes, primes
// 5..10 on 2..32 ranks, and the serial tier, per thread class and 1/16 octave) names the first
// candidate instead; when it names the serial tier the whole ladder is the one-thread one.
#include "plan/ntt48.hpp"
#include "gen/ntt48_rule.hpp"
#include "gen/ntt48_team_rule.hpp"
#include "plan/ntt48/instances.hpp"
#include <algorithm>

namespace sbn4::plan {

namespace {

struct instance {
    bool (*query)(size_t, size_t, bool, ntt48_plan &, uint32_t *, int, unsigned);
    double (*volume)(const ntt48_plan &);
    const void *(*prepare)(const ntt48_plan &, frame &, team_view);
    void (*execute)(const ntt48_plan &, const void *, core::limb *, const core::limb *, const core::limb *, void *, team_view);
};
#define SBN4_NTT48_ENTRY(N) {ntt48::p48_np##N::query, ntt48::p48_np##N::volume, ntt48::p48_np##N::prepare, ntt48::p48_np##N::execute}
constexpr instance instances[] = {SBN4_NTT48_ENTRY(4), SBN4_NTT48_ENTRY(5), SBN4_NTT48_ENTRY(6), SBN4_NTT48_ENTRY(7),
                                  SBN4_NTT48_ENTRY(8), SBN4_NTT48_ENTRY(9), SBN4_NTT48_ENTRY(10)};
#undef SBN4_NTT48_ENTRY
const instance &of(unsigned np) { return instances[np - 4]; }

// The team rule's run at this total for a call with `threads` (>= 2), null outside it (and for threads < 2). Above the
// measured totals: threads becomes the width of the class's last run (W32 never beat W16: the SMT pairs add no
// bandwidth) and null (primes and layout by the one-thread ranking).
const gen::ntt48_team_run *team_entry(uint64_t total, unsigned &threads) {
    if (threads < 2 || total < gen::ntt48_team_rule_first_total) return nullptr;
    unsigned c = 0;
    while (c + 1 < gen::ntt48_team_classes && threads >= gen::ntt48_team_class_threads[c + 1]) ++c;
    unsigned lo = gen::ntt48_team_rule_start[c], hi = gen::ntt48_team_rule_start[c + 1] - 1;
    if (total > gen::ntt48_team_rule_last_total) {
        threads = gen::ntt48_team_rule[hi].width;
        return nullptr;
    }
    while (lo < hi) {   // the last run starting at or below total (the first run starts at the first total)
        const unsigned mid = (lo + hi + 1) / 2;
        if (gen::ntt48_team_rule[mid].first_total <= total) lo = mid;
        else hi = mid - 1;
    }
    return lo <= hi ? &gen::ntt48_team_rule[lo] : nullptr;
}

}  // namespace

status ntt48_query(size_t an, size_t bn, bool square, const ntt48_limits &limits, ntt48_plan &out) noexcept {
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
    // With a team, the team rule's winner first (measured per thread class, gen/ntt48_team_rule.hpp): Bailey or Flat
    // on its width (a ring entry: its linear Flat here, the ring is ntt48_team_fold's), or the one-thread rule below
    // (threads 1 then, the fallbacks too).
    if (const gen::ntt48_team_run *w = team_entry(total, threads)) {
        if (w->width >= 2 && of(w->np).query(an, bn, square, ranked[0], &limit, w->flat ? 1 : 0, w->width)) {
            score[0] = -1;
            count = 1;
        } else threads = 1;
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
    for (unsigned k = 0; k < count; ++k) {
        const uint64_t need = ranked[k].work_bytes + ranked[k].table_bytes;
        if (!limits.memory_bytes || need <= limits.memory_bytes) {
            out = ranked[k];
            out.ladder_step = uint8_t(k);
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

status ntt48_query_fold(size_t an, size_t bn, bool square, unsigned np, ntt48_plan &out, unsigned width) noexcept {
    uint32_t limit = ntt48_limit_root_order;
    if (np >= 4 && np <= 10) {
        const size_t t = an + (square ? an : bn), longer = std::max(an, square ? an : bn);
        for (int l = 26; l >= 4; --l) {
            ntt48_plan p;
            if (!of(np).query(an, bn, square, p, &limit, 64 + l, width)) {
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

bool ntt48_team_fold(uint64_t total, unsigned threads, unsigned &np, unsigned &width) noexcept {
    const gen::ntt48_team_run *w = team_entry(total, threads);
    if (!w || !w->ring || w->width < 2) return false;
    np = w->np;
    width = w->width;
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
    SBN4_REQUIRE((uintptr_t(r) & 63) == 0, "ntt48 output 64-byte aligned");
    of(p.np).execute(p, tables, r, a, b, work, team);
}

}  // namespace sbn4::plan
