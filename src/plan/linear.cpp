// SPDX-License-Identifier: LGPL-3.0-or-later
// Linear passes on a team (plan/linear.hpp).
#include "plan/linear.hpp"
#include "common/algo.hpp"
namespace sbn4::plan {
namespace {

struct lin_job {
    limb *r;
    const limb *b;
    size_t n, part;
    unsigned op;     // 0: r += b, 1: r -= b, 2: r = ~b, 3: r = b - r, 4: r = b << bits
    unsigned bits;
    limb out[exec_copy_width];
};
void lin_part(void *p, unsigned rank, unsigned) {
    auto &j = *static_cast<lin_job *>(p);
    const size_t lo = sbn4::algo::min(j.n, rank * j.part), hi = sbn4::algo::min(j.n, lo + j.part);
    limb c = 0;
    switch (j.op) {
        case 0: c = core::add_n(j.r + lo, j.r + lo, j.b + lo, hi - lo); break;
        case 1: c = core::sub_n(j.r + lo, j.r + lo, j.b + lo, hi - lo); break;
        case 2:
            for (size_t i = lo; i < hi; ++i) j.r[i] = ~j.b[i];
            break;
        case 3: c = core::sub_n(j.r + lo, j.b + lo, j.r + lo, hi - lo); break;
        default:   // each output limb from its source limb and the one below (the part's first from the previous part's)
            for (size_t i = lo; i < hi; ++i) j.r[i] = j.b[i] << j.bits | (i ? j.b[i - 1] >> (64 - j.bits) : 0);
            break;
    }
    j.out[rank] = c;
}
// The parts on the team; false (nothing done) below its length or without one.
bool lin_run(const exec &e, lin_job &j) noexcept {
    const unsigned w = e.team.t ? sbn4::algo::min(e.team.width, exec_copy_width) : 1u;
    if (j.n < exec_copy_min || w < 2) return false;
    j.part = ((j.n + w - 1) / w + 7) & ~size_t(7);
    team_run(team_part(e.team, 0, w), lin_part, &j);
    return true;
}

}  // namespace

limb exec_add_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept {
    lin_job j{r, b, bn, 0, 0, 0, {}};
    limb cy = 0;
    if (!lin_run(e, j)) {
        cy = bn ? core::add_n(r, r, b, bn) : 0;
    } else
        for (size_t k = 0, lo = 0; lo < bn; ++k, lo += j.part)
            cy = j.out[k] + (cy ? core::add_1(r + lo, sbn4::algo::min(j.part, bn - lo), cy) : 0);
    return cy && rn > bn ? core::add_1(r + bn, rn - bn, cy) : cy;
}

limb exec_sub_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept {
    lin_job j{r, b, bn, 0, 1, 0, {}};
    limb bw = 0;
    if (!lin_run(e, j)) {
        bw = bn ? core::sub_n(r, r, b, bn) : 0;
    } else
        for (size_t k = 0, lo = 0; lo < bn; ++k, lo += j.part)
            bw = j.out[k] + (bw ? core::sub_1(r + lo, sbn4::algo::min(j.part, bn - lo), bw) : 0);
    return bw && rn > bn ? core::sub_1(r + bn, rn - bn, bw) : bw;
}

limb exec_rsub_on(const exec &e, limb *r, const limb *b, size_t n) noexcept {
    lin_job j{r, b, n, 0, 3, 0, {}};
    if (!lin_run(e, j)) return n ? core::sub_n(r, b, r, n) : 0;
    limb bw = 0;
    for (size_t k = 0, lo = 0; lo < n; ++k, lo += j.part)
        bw = j.out[k] + (bw ? core::sub_1(r + lo, sbn4::algo::min(j.part, n - lo), bw) : 0);
    return bw;
}

void exec_complement_on(const exec &e, limb *d, const limb *s, size_t n) noexcept {
    lin_job j{d, s, n, 0, 2, 0, {}};
    if (!lin_run(e, j))
        for (size_t i = 0; i < n; ++i) d[i] = ~s[i];
}

limb exec_lshift_on(const exec &e, limb *r, const limb *a, size_t n, unsigned bits) noexcept {
    if (!n) return 0;
    const limb out = a[n - 1] >> (64 - bits);
    lin_job j{r, a, n, 0, 4, bits, {}};
    if (!lin_run(e, j))
        for (size_t i = n; i-- > 0;) r[i] = a[i] << bits | (i ? a[i - 1] >> (64 - bits) : 0);
    return out;
}

}  // namespace sbn4::plan
