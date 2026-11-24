// SPDX-License-Identifier: LGPL-3.0-or-later
// Linear passes on a team (plan/linear.hpp).
#include "plan/linear.hpp"
#include "common/algo.hpp"
#include "common/machine.hpp"
namespace sbn4::plan {
namespace {

struct lin_job {
    limb *r;
    const limb *b;
    size_t n, part;
    unsigned op;     // 0: r += b, 1: r -= b, 2: r = ~b, 3: r = b - r, 4: r = b << bits, 5: r <<= bits (in place), 6: r += b << bits
    unsigned bits;
    limb out[exec_copy_width];
    limb edge[exec_copy_width];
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
        case 4:   // each output limb from its source limb and the one below (the part's first from the previous part's)
            for (size_t i = lo; i < hi; ++i) j.r[i] = j.b[i] << j.bits | (i ? j.b[i - 1] >> (64 - j.bits) : 0);
            break;
        case 5: {   // in-place left shift: top-down within the part, using the saved boundary limb at lo
            if (lo < hi) {
                const unsigned rb = 64 - j.bits;
                for (size_t i = hi; i-- > lo + 1;) j.r[i] = j.r[i] << j.bits | j.r[i - 1] >> rb;
                j.r[lo] = j.r[lo] << j.bits | j.edge[rank];
            }
            break;
        }
        default: {   // r[lo..hi) += (b << bits)[lo..hi) in L1 chunks (b read-only, disjoint from r)
            constexpr size_t chunk = 256;
            limb buf[chunk];
            const unsigned sb = j.bits, rb = 64 - sb;
            for (size_t i = lo; i < hi; i += chunk) {
                const size_t m = sbn4::algo::min(chunk, hi - i);
                buf[0] = j.b[i] << sb | (i ? j.b[i - 1] >> rb : 0);
                for (size_t k = 1; k < m; ++k) buf[k] = j.b[i + k] << sb | j.b[i + k - 1] >> rb;
                c = core::add_n(j.r + i, j.r + i, buf, m, c);
            }
            break;
        }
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
    lin_job j{r, b, bn, 0, 0, 0, {}, {}};
    limb cy = 0;
    if (!lin_run(e, j)) {
        cy = bn ? core::add_n(r, r, b, bn) : 0;
    } else
        for (size_t k = 0, lo = 0; lo < bn; ++k, lo += j.part)
            cy = j.out[k] + (cy ? core::add_1(r + lo, sbn4::algo::min(j.part, bn - lo), cy) : 0);
    return cy && rn > bn ? core::add_1(r + bn, rn - bn, cy) : cy;
}

limb exec_sub_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn) noexcept {
    lin_job j{r, b, bn, 0, 1, 0, {}, {}};
    limb bw = 0;
    if (!lin_run(e, j)) {
        bw = bn ? core::sub_n(r, r, b, bn) : 0;
    } else
        for (size_t k = 0, lo = 0; lo < bn; ++k, lo += j.part)
            bw = j.out[k] + (bw ? core::sub_1(r + lo, sbn4::algo::min(j.part, bn - lo), bw) : 0);
    return bw && rn > bn ? core::sub_1(r + bn, rn - bn, bw) : bw;
}

limb exec_rsub_on(const exec &e, limb *r, const limb *b, size_t n) noexcept {
    lin_job j{r, b, n, 0, 3, 0, {}, {}};
    if (!lin_run(e, j)) return n ? core::sub_n(r, b, r, n) : 0;
    limb bw = 0;
    for (size_t k = 0, lo = 0; lo < n; ++k, lo += j.part)
        bw = j.out[k] + (bw ? core::sub_1(r + lo, sbn4::algo::min(j.part, n - lo), bw) : 0);
    return bw;
}

void exec_complement_on(const exec &e, limb *d, const limb *s, size_t n) noexcept {
    lin_job j{d, s, n, 0, 2, 0, {}, {}};
    if (!lin_run(e, j))
        for (size_t i = 0; i < n; ++i) d[i] = ~s[i];
}

limb exec_lshift_on(const exec &e, limb *r, const limb *a, size_t n, unsigned bits) noexcept {
    if (!n) return 0;
    const limb out = a[n - 1] >> (64 - bits);
    lin_job j{r, a, n, 0, 4, bits, {}, {}};
    if (!lin_run(e, j))
        for (size_t i = n; i-- > 0;) r[i] = a[i] << bits | (i ? a[i - 1] >> (64 - bits) : 0);
    return out;
}

limb exec_lshift_inplace_on(const exec &e, limb *r, size_t n, unsigned bits) noexcept {
    if (!n) return 0;
    const unsigned rb = 64 - bits;
    const limb out = r[n - 1] >> rb;
    const unsigned w = e.team.t ? sbn4::algo::min(e.team.width, exec_copy_width) : 1u;
    if (n < exec_copy_min || w < 2) {
        for (size_t i = n; i-- > 0;) r[i] = r[i] << bits | (i ? r[i - 1] >> rb : 0);
        return out;
    }
    lin_job j{r, nullptr, n, ((n + w - 1) / w + 7) & ~size_t(7), 5, bits, {}, {}};
    for (unsigned k = 1; k < w; ++k) {
        const size_t lo = k * j.part;
        if (lo < n) j.edge[k] = r[lo - 1] >> rb;
    }
    team_run(team_part(e.team, 0, w), lin_part, &j);
    return out;
}

limb exec_add_lshift_on(const exec &e, limb *r, size_t rn, const limb *b, size_t bn, unsigned bits) noexcept {
    if (!bn) return 0;
    const unsigned rb = 64 - bits;
    const limb hi = b[bn - 1] >> rb;
    lin_job j{r, b, bn, 0, 6, bits, {}, {}};
    limb cy = 0;
    if (!lin_run(e, j)) {
        constexpr size_t chunk = 256;
        limb buf[chunk];
        for (size_t i = 0; i < bn; i += chunk) {
            const size_t m = sbn4::algo::min(chunk, bn - i);
            buf[0] = b[i] << bits | (i ? b[i - 1] >> rb : 0);
            for (size_t k = 1; k < m; ++k) buf[k] = b[i + k] << bits | b[i + k - 1] >> rb;
            cy = core::add_n(r + i, r + i, buf, m, cy);
        }
    } else {
        for (size_t k = 0, lo = 0; lo < bn; ++k, lo += j.part)
            cy = j.out[k] + (cy ? core::add_1(r + lo, sbn4::algo::min(j.part, bn - lo), cy) : 0);
    }
    // add hi + cy at r[bn], propagate into r[bn + 1 .. rn)
    const unsigned char c1 = machine::addc(0, r[bn], hi, r[bn]);
    const unsigned char c2 = machine::addc(0, r[bn], cy, r[bn]);
    const limb out = limb(c1) + limb(c2);
    return out && rn > bn + 1 ? core::add_1(r + bn + 1, rn - bn - 1, out) : out;
}

}  // namespace sbn4::plan
