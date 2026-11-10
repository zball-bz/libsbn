// SPDX-License-Identifier: LGPL-3.0-or-later
// Part of plan/mul.cpp's translation unit (the integer product above the S tier: its routes, quotes and runs;
// plan/mul.hpp), included there at its place inside the file's anonymous namespace (not a header of its own: it uses
// the route types and the parts before it). The blocked products (docs/design/unbalanced.md 5-7): the chunks' setup by
// the entry, what they take, their run on one rank and on a team. Before it: the route types in plan/mul.cpp; after it:
// the rule's route, the linear PQ16 run and the entries in plan/mul.cpp.

// The blocked route of an x bn (an >= 2 bn) by its entry; false where the kernel cannot run it (an entry tuning_check
// refuses; the route by the total then). u52: chunks of at most m bn and u52_max_limbs. pq16: chunks of at most the ring
// of the route's transform at the total (m' + 1) bn less bn for m' up to m, each on a direct shape (below).
// The machine stack a chunk may take on a team worker: the team's worker stacks are team_options' 256 KiB by default
// and every other kernel stays within it (PQ16 64 KiB, NTT48 Flat 160 KiB); u52's grows with its operands (16 KiB +
// u52_scratch_bytes: 262 KiB at 2048 x 1448 overflowed a worker in the tuner, 2026-10-26).
constexpr size_t blocked_worker_stack = size_t(192) << 10;
constexpr size_t u52_chunk_stack(size_t c, size_t bn) noexcept { return 16384 + 4096 + core::u52_scratch_bytes(c, bn); }

// The route's first direct PQ16 shape at a total of at least `total` (its ring holds it), past the folds' intervals
// (at most four): the blocked chunks' transform (a fold admits only wrapped products). false: none.
bool route_direct(uint64_t total, const tuning &tu, unsigned width, core::pq16_shape &s) noexcept {
    for (unsigned k = 0; k < 4; ++k) {
        const tune_route &r = tune_route_for(tu, false, width, total);
        if (total < r.first_total) return false;
        const tune_entry &e = tune_lookup(r, total);
        if (tune_tier(e.tier) == tune_tier::pq16) {
            s = tune_shape(e);
            return core::pq16_ring_limbs(s) >= total;
        }
        const uint32_t end = r.total.key[&e - r.total.data];
        if (tune_tier(e.tier) != tune_tier::pq16_fold || end == UINT32_MAX) return false;
        total = uint64_t(end) + 1;
    }
    return false;
}

// w: the route's team width; the entry's team mode product asks the kernel's plans for it (PQ16 where the shape splits,
// NTT48 Flat: whole primes per rank), whose width then pw is.
bool blocked_setup(size_t an, size_t bn, const unbal_entry &u, const tuning &tu, unsigned w, blocked_route &br) noexcept {
    const unbal_kernel k = unbal_kernel(u.kernel);
    const size_t m = size_t(u.m ? u.m : 1) * bn;
    const unsigned pw = w > 1 && unbal_team(u.team) == unbal_team::product ? w : 1;
    const unsigned pw16 = std::min(pw, 8u);   // PQ16's team split: 2, 4, 8 ranks
    br.pw = 1;
    br.caller_only = false;
    auto even = [&](size_t cmax) {   // q chunks of c or c - 1 limbs
        br.q = (an + cmax - 1) / cmax;
        br.c = (an + br.q - 1) / br.q;
        br.d = br.q * br.c - an;
    };
    br.kernel = k;
    br.sp = spectrum_plan{};
    br.ntt = ntt48_plan{};
    if (k == unbal_kernel::ntt48) {   // chunks of at least bn (m >= 2 and an >= 2 bn), the L tier's prime count for one
        if (!u.m) {   // the cost planner's choice (route_mul): ratio16 >> 8 chunks
            br.q = u.ratio16 >> 8;
            if (br.q < 2 || an < br.q) return false;
            br.c = (an + br.q - 1) / br.q;
            br.d = br.q * br.c - an;
        } else {
            if (u.m < 2) return false;
            even(m);
        }
        ntt48_plan q;
        if (!ntt48_query(br.c, bn, false, ntt48_limits{}, q).ok()) return false;
        if (!ntt48_query_candidate(br.c, bn, false, q.np, true, br.ntt, pw).ok() || !ntt48_spectrum_bytes(br.ntt)) return false;
        br.pw = br.ntt.width > 1 ? br.ntt.width : 1;
        return true;
    }
    if (k == unbal_kernel::u52) {
        if (bn > core::u52_max_limbs) return false;
        size_t cmax = std::min(m, core::u52_max_limbs);
        if (w > 1) {   // chunks per rank: as long as a worker's stack holds, else on the caller
            // and at least one per rank of 8 at most, each at least bn (2026-10-28: chunks of m bn left an <= 2048 at bn
            // 45-75 in one, the product on one rank or by the total on the team, 1.3-1.6x what a 2-chunk team took past
            // 2048; on the 16 class more ranks only where the chunks of m bn are more: filled to 16 at an 16384, bn 45-128
            // took 1.6-1.9x the 8-12 ranks of those)
            const size_t fill = std::min(w, 8u);
            cmax = std::min(cmax, std::max<size_t>(bn, (an + fill - 1) / fill));
            size_t c = cmax;
            while (c > 1 && u52_chunk_stack(c, bn) > blocked_worker_stack) c -= c / 8 + 1;
            if (u52_chunk_stack(c, bn) <= blocked_worker_stack) cmax = c;
            else br.caller_only = true;
        }
        even(cmax);
        return true;
    }
    if (k != unbal_kernel::pq16) return false;
    if (!u.m) {   // the cost planner's choice (route_mul): the envelope's shape ratio16 & 255 in ratio16 >> 8 chunks
        const unsigned i = u.ratio16 & 255;
        if (i >= gen::pq16_envelope_count || (u.ratio16 >> 8) < 2) return false;
        br.q = u.ratio16 >> 8;
        br.c = (an + br.q - 1) / br.q;
        br.d = br.q * br.c - an;
        const spectrum_use uses[2] = {{br.c, bn, spectrum_mode::linear}, {br.c - 1, bn, spectrum_mode::linear}};
        if (!spectrum_query_on(envelope_shape(i), uses, br.c > 1 ? 2u : 1u, br.sp, tu, 1).ok()) return false;
        br.pw = 1;   // (on a team whole chunks per rank)
        return true;
    }
    // Per chunk multiple m' (the entry's m, then halved down to 2): the chunks as long as the ring of the route's
    // transform at (m' + 1) bn holds with b (a fold's ring there, its shape running them unwrapped), evened out, on the
    // route's first direct shape at their own total or above (route_direct) where its ring is shorter (2026-10-27: past
    // a step of q the chunks filled 2/3 of the ring; bn 215 at an 1876-2432 took 1.12-1.28x the route by the total;
    // route_direct's shape past a fold, also when longer, put bn 76-91 on rings of 800 for 640, 1.2-1.4x slower); a
    // shape that does not run them: spectrum_query's for their total.
    // The entry's m where it makes at least four chunks or its ring exceeds 8192 limbs (the tuner measured it at the
    // largest ratio); else (a step of q costs a third or a quarter of a small ring) among the m' of at least two chunks
    // the cheapest by core::pq16's cost model: b's forward and each chunk's forward and inverse, (2q + 1) / 3 of a
    // chunk's product, and q / 6 more for the sums and each application's setup (bench/runs/2026-10-27_blocked: within
    // 0.4 % of the fastest m at bn 128-2048, ratios 2-32). At larger rings the model (v3's fit) took smaller ones 1.1-1.2x
    // slower on bh: 20-bit rings of 20480 limbs for 16-bit ones of 32768 (77936 x 3444, 524288 x 3756). No search of
    // the envelope per m' (spectrum_query took 150-480 ns a call).
    core::pq16_shape ps{};
    size_t pq = 0;
    double pcost = 0;
    for (unsigned mm = std::max<unsigned>(u.m, 1); mm; mm = mm / 2 >= 2 ? mm / 2 : 0) {
        core::pq16_shape s{};
        const mul_tier t0 = route_total(size_t(mm) * bn, bn, false, tu, &s, pw16, false);   // on the team: that width's
        if (t0 != mul_tier::pq16 && t0 != mul_tier::pq16_fold) continue;
        const uint64_t ring0 = core::pq16_ring_limbs(s);
        if (ring0 <= bn) continue;
        const size_t q = (an + ring0 - bn - 1) / (ring0 - bn);
        if (q < 2) continue;
        const size_t c = (an + q - 1) / q;
        // the shape at (m' + 1) bn (its ring holds the chunk; a fold's ring unwrapped) and, where shorter,
        // route_direct's: both priced (a shorter odd-radix ring priced above m' 4 put 77936 x 3444 on 6 chunks of 20480
        // for 3 of 32768, 1.15x slower)
        core::pq16_shape cs{};   // else the shape at (m' + 1) bn: its ring holds the chunk (a fold's ring unwrapped)
        if (route_direct(c + bn, tu, pw16, cs) && core::pq16_ring_limbs(cs) < ring0) s = cs;
        const double cost = core::pq16::native_cost_of(s, c, bn) * double(5 * q + 2);
        if (!pq || cost < pcost) ps = s, pq = q, pcost = cost;
        if (mm == std::max<unsigned>(u.m, 1) && (q >= 4 || ring0 > 8192)) break;
    }
    if (!pq) return false;
    br.q = pq;
    br.c = (an + pq - 1) / pq;
    br.d = pq * br.c - an;
    const spectrum_use uses[2] = {{br.c, bn, spectrum_mode::linear}, {br.c - 1, bn, spectrum_mode::linear}};
    const unsigned nu = br.c > 1 ? 2u : 1u;
    if (!spectrum_query_on(ps, uses, nu, br.sp, tu, pw16).ok() && !spectrum_query(br.c + bn, uses, nu, br.sp, tu).ok())
        return false;
    br.pw = br.sp.width > 1 ? br.sp.width : 1;
    return true;
}

// What a blocked product takes: the chunks' product after the first (the first is written into r), pq16 the tables,
// b's spectrum and the larger of the forward's and an application's scratch; ntt48 the plan's tables and work, b's
// spectrum, every chunk's product (its output aligned) and a padded chunk.
// On a team (width > 1): the tables and b's spectrum, then each rank's slice (blocked_slice: its chunk's product, the
// kernel's scratch), the chunks' top bn limbs (H) for the caller's sums; the workers' stacks the kernel's.
uint64_t blocked_slice(size_t bn, const blocked_route &br) noexcept {
    const uint64_t t = take_bytes(uint64_t(br.c + bn) * sizeof(limb));
    switch (br.kernel) {
    case unbal_kernel::pq16: return t + br.sp.apply_bytes;
    case unbal_kernel::ntt48:
        return t + br.ntt.work_bytes + (br.ntt.work_alignment > 64 ? br.ntt.work_alignment : 64) - 1 +
               (br.d ? take_bytes(uint64_t(br.c) * sizeof(limb)) : 0);
    default: return t;
    }
}
mul_need blocked_need(size_t bn, const blocked_route &br) noexcept {
    if (br.width > 1) {
        const uint64_t shared = br.kernel == unbal_kernel::pq16    ? br.sp.table_bytes + take_bytes(br.sp.spectrum_bytes)
                                : br.kernel == unbal_kernel::ntt48 ? br.ntt.table_bytes + 63 + take_bytes(ntt48_spectrum_bytes(br.ntt))
                                                                   : 0;
        const uint64_t stack = br.kernel == unbal_kernel::u52     ? u52_chunk_stack(br.c, bn)
                               : br.kernel == unbal_kernel::ntt48 ? br.ntt.stack_bytes + 4096
                                                                  : 0;
        return {shared + take_bytes(uint64_t(br.q) * bn * sizeof(limb)) + take_bytes(br.width * blocked_slice(bn, br)),
                br.width, std::max<uint64_t>(mul_worker_stack_bytes, stack)};
    }
    // On the caller (each chunk's product on pw ranks): u52 and PQ16 write each chunk into r, the previous chunk's top
    // bn limbs set aside (S) and added back; NTT48 into an aligned T.
    if (br.kernel == unbal_kernel::ntt48)
        return {ntt48_frame_takes(br.ntt) + take_bytes(ntt48_spectrum_bytes(br.ntt)) +
                    take_bytes(uint64_t(br.c + bn) * sizeof(limb)) + (br.d ? take_bytes(uint64_t(br.c) * sizeof(limb)) : 0),
                br.pw, br.pw > 1 ? std::max<uint64_t>(mul_worker_stack_bytes, br.ntt.stack_bytes + 4096) : 0};
    const uint64_t t = br.q > 1 ? take_bytes(uint64_t(bn) * sizeof(limb)) : 0;
    if (br.kernel == unbal_kernel::u52) return {t, 1};
    const spectrum_plan &sp = br.sp;
    return {sp.table_bytes + take_bytes(sp.spectrum_bytes) + t + std::max(sp.apply_bytes, sp.forward_bytes), br.pw,
            br.pw > 1 ? mul_worker_stack_bytes : 0};
}

// r[0 .. an + bn) = a b by the blocked route (an >= 2 bn): chunk i's product into r (the first) or T, T added over the
// previous chunk's top bn limbs and copied above them.
// A rank's chunks on a team (blocked_run's width > 1): every width-th from its rank, each product into the rank's slice,
// its low limbs into r and its top bn limbs into H.
struct blocked_team {
    const blocked_route *br;
    const limb *a, *b;
    limb *r, *H;
    size_t bn;
    const void *tables, *spec;
    uint8_t *slices;
    uint64_t slice;
    const tuning *tu;
};
size_t chunk_at(const blocked_route &br, size_t i) noexcept {   // chunks q - d .. q - 1 are one limb shorter
    return i * br.c - (i > br.q - br.d ? i - (br.q - br.d) : 0);
}
void blocked_rank(void *ctx, unsigned rank, unsigned width) {
    const blocked_team &j = *static_cast<const blocked_team *>(ctx);
    const blocked_route &br = *j.br;
    const size_t bn = j.bn;
    frame f(j.slices + rank * j.slice, j.slice);
    for (size_t i = rank; i < br.q; i += width) {
        frame_scope scope(f);
        const size_t at = chunk_at(br, i), len = i < br.q - br.d ? br.c : br.c - 1;
        auto *T = static_cast<limb *>(f.take((br.c + bn) * sizeof(limb), 64));
        switch (br.kernel) {
        case unbal_kernel::u52:
            core::mul_u52(T, j.a + at, len, j.b, bn);
            break;
        case unbal_kernel::pq16:
            spectrum_apply(br.sp, j.tables, exec{f}, T, j.a + at, len, j.spec, j.b, bn, spectrum_mode::linear, *j.tu);
            break;
        default: {
            void *work = f.take(br.ntt.work_bytes, br.ntt.work_alignment < 64 ? 64 : br.ntt.work_alignment);
            const limb *x = j.a + at;
            if (len < br.c) {
                auto *P = static_cast<limb *>(f.take(br.c * sizeof(limb), 64));
                std::memcpy(P, x, len * sizeof(limb));
                P[len] = 0;
                x = P;
            }
            ntt48_apply(br.ntt, j.tables, T, x, j.spec, work);
            break;
        }
        }
        std::memcpy(j.r + at, T, len * sizeof(limb));
        std::memcpy(j.H + i * bn, T + len, bn * sizeof(limb));
    }
    SBN4_FRAME_RETIRED(f);
}

void blocked_run(const exec &e, limb *r, const limb *a, size_t an, const limb *b, size_t bn, const blocked_route &br,
                 const tuning &tu) noexcept {
    frame_scope scope(e.stack);
    if (br.width > 1) {   // whole chunks per rank, then the tops added in order by the caller
        const team_view v = team_part(e.team, 0, br.width);
        team_wake(v);
        blocked_team j{&br, a, b, r, nullptr, bn, nullptr, nullptr, nullptr, blocked_slice(bn, br), &tu};
        if (br.kernel == unbal_kernel::pq16) {
            j.tables = spectrum_tables(br.sp, e.stack);
            j.spec = e.stack.take(size_t(br.sp.spectrum_bytes), 64);
        } else if (br.kernel == unbal_kernel::ntt48) {
            frame tables(e.stack.take(br.ntt.table_bytes, 64), br.ntt.table_bytes);
            j.tables = ntt48_prepare(br.ntt, tables);
            SBN4_FRAME_RETIRED(tables);
            j.spec = e.stack.take(size_t(ntt48_spectrum_bytes(br.ntt)), 64);
        }
        j.H = e.stack.take<limb>(br.q * bn);
        j.slices = static_cast<uint8_t *>(e.stack.take(br.width * j.slice, 64));
        if (br.kernel == unbal_kernel::pq16) {
            spectrum_forward(br.sp, j.tables, e, const_cast<void *>(j.spec), b, bn);
        } else if (br.kernel == unbal_kernel::ntt48) {   // on rank 0's slice's work
            frame f(j.slices, j.slice);
            f.take((br.c + bn) * sizeof(limb), 64);
            ntt48_forward(br.ntt, j.tables, const_cast<void *>(j.spec), b,
                          f.take(br.ntt.work_bytes, br.ntt.work_alignment < 64 ? 64 : br.ntt.work_alignment));
            SBN4_FRAME_RETIRED(f);
        }
        team_run(v, blocked_rank, &j);
        std::memset(r + an, 0, bn * sizeof(limb));
        for (size_t i = 0; i < br.q; ++i) {
            const size_t at = chunk_at(br, i + 1) , n = an + bn - at;   // chunk i's top, above its low limbs
            const limb cy = core::add_n(r + at, r + at, j.H + i * bn, bn);
            const limb top = cy && n > bn ? core::add_1(r + at + bn, n - bn, cy) : cy;
            SBN4_CHECKED_INVARIANT(!top, "a blocked product within an + bn limbs");
            (void)top;
        }
        return;
    }
    if (br.pw > 1) team_wake(team_part(e.team, 0, br.pw));   // each chunk's product on the team
    if (br.kernel == unbal_kernel::ntt48) {
        const ntt48_plan &p = br.ntt;
        const team_view v = team_part(e.team, 0, p.width > 1 ? p.width : 1);
        frame tables(e.stack.take(p.table_bytes, 64), p.table_bytes);
        const void *h = ntt48_prepare(p, tables, v);
        SBN4_FRAME_RETIRED(tables);
        void *work = e.stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
        void *spec = e.stack.take(size_t(ntt48_spectrum_bytes(p)), 64);
        ntt48_forward(p, h, spec, b, work, v);
        auto *T = static_cast<limb *>(e.stack.take((br.c + bn) * sizeof(limb), 64));
        auto *P = br.d ? static_cast<limb *>(e.stack.take(br.c * sizeof(limb), 64)) : nullptr;
        size_t at = 0;
        for (size_t i = 0; i < br.q; ++i) {
            const size_t len = i < br.q - br.d ? br.c : br.c - 1;
            const limb *x = a + at;
            if (len < br.c) {   // zero-padded to the plan's length: the product's top limb zero
                std::memcpy(P, x, len * sizeof(limb));
                P[len] = 0;
                x = P;
            }
            ntt48_apply(p, h, T, x, spec, work, v);
            if (!i) {
                std::memcpy(r, T, (len + bn) * sizeof(limb));
            } else {
                const limb cy = core::add_n(r + at, r + at, T, bn);
                std::memcpy(r + at + bn, T + bn, len * sizeof(limb));
                const limb top = cy ? core::add_1(r + at + bn, len, cy) : 0;
                SBN4_CHECKED_INVARIANT(!top, "a blocked product within an + bn limbs");
                (void)top;
            }
            at += len;
        }
        return;
    }
    const void *tab = nullptr;
    void *spec = nullptr;
    if (br.kernel == unbal_kernel::pq16) {
        tab = spectrum_tables(br.sp, e.stack, e.team);
        spec = e.stack.take(size_t(br.sp.spectrum_bytes), 64);
        spectrum_forward(br.sp, tab, e, spec, b, bn);
    }
    // each chunk's product straight into r over the previous chunk's top bn limbs, set aside in S and added back
    limb *S = br.q > 1 ? e.stack.take<limb>(bn) : nullptr;
    size_t at = 0;
    for (size_t i = 0; i < br.q; ++i) {
        const size_t len = i < br.q - br.d ? br.c : br.c - 1;
        if (i) std::memcpy(S, r + at, bn * sizeof(limb));
        if (br.kernel == unbal_kernel::u52) core::mul_u52(r + at, a + at, len, b, bn);
        else spectrum_apply(br.sp, tab, e, r + at, a + at, len, spec, b, bn, spectrum_mode::linear, tu);
        if (i) {
            const limb cy = core::add_n(r + at, r + at, S, bn);
            const limb top = cy ? core::add_1(r + at + bn, len, cy) : 0;
            SBN4_CHECKED_INVARIANT(!top, "a blocked product within an + bn limbs");
            (void)top;
        }
        at += len;
    }
}

bool blocked_on(size_t an, size_t bn, core::pq16_shape s, size_t q, const tuning &tu, blocked_route &br) noexcept {
    if (q < 2 || an < q) return false;
    br = blocked_route{};
    br.kernel = unbal_kernel::pq16;
    br.q = q;
    br.c = (an + q - 1) / q;
    br.d = q * br.c - an;
    br.width = br.pw = 1;
    const spectrum_use uses[2] = {{br.c, bn, spectrum_mode::linear}, {br.c - 1, bn, spectrum_mode::linear}};
    return spectrum_query_on(s, uses, br.c > 1 ? 2u : 1u, br.sp, tu, 1).ok();
}
