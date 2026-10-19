// SPDX-License-Identifier: LGPL-3.0-or-later
// NTT48 query, prepare and execute over the prime-count instances.
//
// Rule (contract 05): the candidates are the instances with 4..8 primes (v3's one-worker set);
// each gives its geometry by the v3 rules (widest legal trunk, Flat up to 2^19 limbs per
// operand, Bailey above). They are ranked by transform volume, primes times live slots, an
// analytic score; ties go to fewer primes. Budget ladder (contract 02): the ranked candidates
// in order, the first whose quote fits the memory limit; none fits: insufficient with the
// smallest quote of them.
#include "plan/ntt48.hpp"
#include "plan/ntt48/instances.hpp"

namespace sbn4::plan {

namespace {

struct instance {
    bool (*query)(size_t, size_t, bool, ntt48_plan &, uint32_t *);
    double (*volume)(const ntt48_plan &);
    const void *(*prepare)(const ntt48_plan &, frame &);
    void (*execute)(const ntt48_plan &, const void *, core::limb *, const core::limb *, const core::limb *, void *);
};
#define SBN4_NTT48_ENTRY(N) {ntt48::p48_np##N::query, ntt48::p48_np##N::volume, ntt48::p48_np##N::prepare, ntt48::p48_np##N::execute}
constexpr instance instances[] = {SBN4_NTT48_ENTRY(4), SBN4_NTT48_ENTRY(5), SBN4_NTT48_ENTRY(6), SBN4_NTT48_ENTRY(7),
                                  SBN4_NTT48_ENTRY(8), SBN4_NTT48_ENTRY(9), SBN4_NTT48_ENTRY(10)};
#undef SBN4_NTT48_ENTRY
const instance &of(unsigned np) { return instances[np - 4]; }

}  // namespace

status ntt48_query(size_t an, size_t bn, bool square, const ntt48_limits &limits, ntt48_plan &out) noexcept {
    if (limits.threads < 1) {
        status s;
        s.c = code::unsupported;
        s.about = subject::size_limit;
        s.value = ntt48_limit_threads;
        return s;
    }
    ntt48_plan ranked[5];
    double score[5];
    unsigned count = 0;
    uint32_t limit = 0;
    for (unsigned np = 4; np <= 8; ++np) {
        ntt48_plan p;
        if (!of(np).query(an, bn, square, p, &limit)) continue;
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

const void *ntt48_prepare(const ntt48_plan &p, frame &tables) noexcept { return of(p.np).prepare(p, tables); }

void ntt48_execute(const ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a, const core::limb *b,
                   void *work) noexcept {
    SBN4_REQUIRE((uintptr_t(r) & 63) == 0, "ntt48 output 64-byte aligned");
    of(p.np).execute(p, tables, r, a, b, work);
}

}  // namespace sbn4::plan
