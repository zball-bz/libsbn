/* hgcd.c, hgcd_appr.c, hgcd_reduce.c, hgcd_matrix.c, hgcd_step.c, gcd_subdiv_step.c, gcd.c

   THE FUNCTIONS IN THESE FILES ARE INTERNAL WITH MUTABLE INTERFACES.  IT IS
   ONLY SAFE TO REACH THEM THROUGH DOCUMENTED INTERFACES.  IN FACT, IT IS
   ALMOST GUARANTEED THAT THEY'LL CHANGE OR DISAPPEAR IN A FUTURE GNU MP
   RELEASE.

Copyright 1991, 1993-1998, 2000-2005, 2008, 2010-2012, 2019 Free Software
Foundation, Inc.

This file is part of the GNU MP Library.

The GNU MP Library is free software; you can redistribute it and/or modify
it under the terms of either:

  * the GNU Lesser General Public License as published by the Free
    Software Foundation; either version 3 of the License, or (at your
    option) any later version.

or

  * the GNU General Public License as published by the Free Software
    Foundation; either version 2 of the License, or (at your option) any
    later version.

or both in parallel, as here.

The GNU MP Library is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
for more details.

You should have received copies of the GNU General Public License and the
GNU Lesser General Public License along with the GNU MP Library.  If not,
see https://www.gnu.org/licenses/.  */

// Part of plan/gcd.cpp's translation unit (the GCD on the products: GNU MP's mpn_hgcd family through libsbn v3;
// plan/gcd.hpp, docs/design/gcd.md section 4), included there at its place inside the file's anonymous namespace. The
// engine: the HGCD recursion's quotes, its matrices' products, the division step, the HGCD and the approximate HGCD
// (struct engine). Before it: plan/gcd_recursion.inc; after it: the GCD's loop and entries in plan/gcd.cpp.

struct engine {
    const exec &e;
    mul_rule rule;
    mutable plan_memo<spectrum_plan> spec_memo;   // dot_plan, apply_plan
    mutable plan_memo<ntt48_plan> mac_memo;       // mac_plan, apply_mac_plan
    size_t leaf;
    size_t dot_min, reduce_min;
    unsigned depths = 0;
    level lv[max_depth];

    // A child level's room above half its parent's size: a second half absorbs its first half's shortfall, about a
    // limb per approximate level below (hgcd: 2 n - 2 s - 1 limbs where the shortfall leaves n above 3n / 4).
    static size_t slack(size_t c) noexcept {
        size_t levels = 0;
        while (c > (gcd_leaf << levels)) ++levels;
        return levels ? 2 * (levels + 2) : 0;
    }

    // levels false: no HGCD (the small methods' division steps and products alone). reduce_min 0: never.
    engine(const exec &ex, const mul_rule &r, size_t leaf_, size_t top, bool levels = true,
           size_t dot_min_ = gcd_dot_min, size_t reduce_min_ = gcd_reduce_min) noexcept
        : e(ex), rule(r), leaf(leaf_), dot_min(dot_min_), reduce_min(reduce_min_ ? reduce_min_ : SIZE_MAX) {
        if (!levels) return;
        size_t n = top;
        for (;;) {
            SBN4_INVARIANT(depths < max_depth, "gcd: the recursion's depth");
            level &L = lv[depths++];
            const size_t s = n / 2 + 1, c = n - n / 2 + slack(n - n / 2);
            const bool pair = depths == 1;   // level 0: the outer loop's first step alone
            L.n = n;
            // The pair's adjustment by products and its first half by the HGCD: its dots and the ring on the whole pair
            // would set the quote (16384-65536 limbs: 141-155 B/limb against 183-258) for 2-2.5 % (2026-10-31).
            L.adj1 = pair ? slot_of(n / 2, matrix_limbs(c), rule) : adjust_slot(n / 2, matrix_limbs(c));
            L.adj2 = adjust_slot(s > 2 ? s - 2 : 1, matrix_limbs(c));
            L.upd = slot_of(n > s ? n - s : 1, matrix_limbs(n), rule);
            L.mul = slot_of(matrix_limbs(n), matrix_limbs(c), rule);
            L.mul.dot = dot_room(sbn4::algo::min(matrix_limbs(n), matrix_limbs(c) + matrix_limbs(c) / 16), matrix_limbs(c), true);
            L.apply = 0;
            L.apply48 = false;
            // Level 0 too where no PQ16 ring holds the pair (its outer steps were the HGCD's exact chains with the
            // adjustment by products; NTT48's ring there 0.95 of their time from 262144 limbs, the quote about 1.7x;
            // 2026-10-31); a PQ16 ring there stays out (2-2.5 % for 1.7x the quote at 16384-65536 limbs).
            if (n > leaf && n >= reduce_min) {
                spectrum_plan q{};
                const bool pq16 = apply_plan(n + 1, n, matrix_limbs(c), q);
                if (pq16 && !pair) L.apply = apply_bytes(q, matrix_limbs(c));
                else if (!pq16 && apply_mac_room(n, matrix_limbs(c), L.apply)) L.apply48 = true;
            }
            if (n <= leaf) break;
            if (rule.beyond && !rule.beyond->ok()) break;   // a query that refuses (its products past the L tier)
            n = c;
        }
        for (unsigned k = depths; k-- > 0;) {
            level &L = lv[k];
            if (L.n <= leaf || k + 1 >= depths) {
                L.node = L.appr = L.first = step_bytes(k);
                continue;
            }
            const level &C = lv[k + 1];
            const uint64_t child = matrix_bytes(matrix_limbs(C.n));
            uint64_t first = sbn4::algo::max(C.node, adjust_bytes(L.adj1));
            if (L.apply) first = sbn4::algo::max({first, 2 * limbs_bytes(C.n + 1) + C.appr, L.apply});
            L.first = first;
            L.node = sbn4::algo::max({first, step_bytes(k), child + sbn4::algo::max({C.node, adjust_bytes(L.adj2), compose_bytes(L)})});
            L.appr = sbn4::algo::max({first, step_bytes(k), child + sbn4::algo::max(C.appr, compose_bytes(L))});
        }
    }

    // ---- quotes, mirroring the execution below ----

    static uint64_t result_bytes(const slot &s) noexcept { return limbs_bytes(s.an + s.bn + 1); }
    // A division of at most n limbs by at least... (the schoolbook's; plan::fdiv_residue only within the room).
    static uint64_t divide_bytes(size_t n) noexcept {
        return limbs_bytes(n + 2) + limbs_bytes(n) + limbs_bytes(core::div_school_work(n));
    }
    uint64_t step_bytes(unsigned k) const noexcept {
        const size_t n = lv[k].n;
        const uint64_t update = result_bytes(lv[k].upd) + slot_bytes(lv[k].upd);
        return sbn4::algo::max(divide_bytes(n), limbs_bytes(n + 2) + update);
    }
    static uint64_t u52_batch_bytes(const slot &s, unsigned ways) noexcept {
        if (sbn4::algo::min(s.an, s.bn) < 24 || sbn4::algo::max(s.an, s.bn) > 768) return 0;
        return uint64_t(ways) * limbs_bytes((s.an + s.bn + 7) & ~size_t(7));
    }
    uint64_t adjust_bytes(const slot &s) const noexcept {
        const uint64_t par = rule.threads > 1 ? u52_batch_bytes(s, 4) : 0;
        return sbn4::algo::max({2 * result_bytes(s) + slot_bytes(s), s.dot, par});
    }
    uint64_t mul_bytes(const slot &s) const noexcept {
        const uint64_t par = rule.threads > 1 ? u52_batch_bytes(s, 8) : 0;
        return sbn4::algo::max({3 * result_bytes(s) + slot_bytes(s), s.dot, par});
    }
    // The ranks a dot's tasks take (1: the caller alone), whether a dot of p runs as tasks, their scratch.
    unsigned dot_ranks() const noexcept { return rule.threads > 1 ? sbn4::algo::min(rule.threads, gcd_team_ranks) : 1u; }
    bool team_dot(const spectrum_plan &p) const noexcept { return dot_ranks() > 1 && p.nfull >= gcd_team_dot_nfull; }
    uint64_t tails_bytes(const spectrum_plan &p) const noexcept { return limbs_bytes(1) + dot_ranks() * spectrum_dot_tail_bytes(p); }
    void run_tasks(dot_tasks &j) const noexcept {
        const unsigned cap = (j.fused_tail && j.cols == 1 && j.nf == 6) ? sbn4::algo::min(dot_ranks(), 6u) : dot_ranks();
        j.v = team_part(e.team, 0, sbn4::algo::min(cap, e.team.t ? e.team.width : 1u));
        team_run(j.v, dot_tasks_run, &j);
    }
    // The composition by dots: the tables, M1's four spectra and a row's two, then a dot's scratch (the first copies);
    // as tasks: M's and M1's four spectra each, the tails' scratch.
    uint64_t compose_dot_bytes(const spectrum_plan &p) const noexcept {
        if (team_dot(p)) return take_bytes(p.table_bytes, 128) + 8 * take_bytes(p.spectrum_bytes) + tails_bytes(p);
        return take_bytes(p.table_bytes, 128) + 6 * take_bytes(p.spectrum_bytes) +
               sbn4::algo::max(spectrum_dot_bytes(p), take_bytes(p.forward_bytes));
    }
    // The adjustment of an x bn by dots: the tables, four spectra, the two sums, a complement, a copy of a's low part,
    // then a forward's or a consuming dot's scratch; as tasks: six spectra, the sums, two complements, the copy, the
    // tails' scratch.
    uint64_t adjust_dot_bytes(const spectrum_plan &p, size_t an, size_t bn) const noexcept {
        if (team_dot(p))
            return take_bytes(p.table_bytes, 128) + 6 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(an + bn + 1) +
                   2 * limbs_bytes(bn) + limbs_bytes(an) + tails_bytes(p);
        return take_bytes(p.table_bytes, 128) + 4 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(an + bn + 1) +
               limbs_bytes(bn) + limbs_bytes(an) + sbn4::algo::max(spectrum_dot_bytes(p, true), take_bytes(p.forward_bytes));
    }
    // The dots' plan for an x bn: one rank, both sides from dot_min, the ring at most gcd_dot_ring.
    bool dot_plan(size_t an, size_t bn, spectrum_plan &p) const noexcept {
        return sbn4::algo::min(an, bn) >= dot_min && an + bn < gcd_dot_ring &&
               spec_memo.get(1, an, bn, 0, p, [&](spectrum_plan &q) { return spectrum_query_dot(an, bn, q, *rule.tu).ok(); }) &&
               p.ring <= gcd_dot_ring;
    }
    // The NTT48 dots' plan for an (each dot's operands) x bn (the stored side) beyond the PQ16 dots' ring: of every
    // prime count's plan on the dots' ranks the least ntt48_flat_cost there, the fewer primes on a tie. (The product's
    // one-rank primes, else one more, took 5 primes on 2^14 slots where 6 held 2^13, twice the work. Where 9-10 primes
    // hold the fewest slots, 5-6 on twice as many cost 0.88 by the model on 8 ranks (one round, not two) and take 1.3x
    // the bytes: against the plans within 1/16 of the fewest bytes 0.995-0.996 on one rank and on 8 at 512K-1M limbs,
    // 0.998 on 8 at 2M-4M, the quote the same at 256K-10M limbs on 1, 4 and 8 ranks: these rooms never set it.
    // 2026-11-01.)
    bool mac_plan(size_t an, size_t bn, ntt48_plan &p) const noexcept {
        if (an + bn < gcd_dot_ring || sbn4::algo::min(an, bn) < dot_min) return false;
        return mac_memo.get(1, an, bn, 0, p, [&](ntt48_plan &q) { return mac_plan_query(an, bn, q); });
    }
    bool mac_plan_query(size_t an, size_t bn, ntt48_plan &p) const noexcept {
        const unsigned w = mac_width(an + bn, gcd_ntt_dual_ccd_mac);
        if (w >= 2 && an + bn >= (w <= 8 ? size_t(900000) : size_t(1300000))) {
            uint64_t best = UINT64_MAX, best_bytes = UINT64_MAX;
            for (unsigned np = 4; np <= 10; ++np) {
                ntt48_plan q{};
                if (!ntt48_query_mac(an, bn, np, q, w, true).ok()) continue;
                const unsigned lgM = q.column_log + q.row_log;
                const uint64_t cost = (uint64_t(np) * lgM) << lgM;
                if (cost < best || (cost == best && q.work_bytes < best_bytes)) best = cost, best_bytes = q.work_bytes, p = q;
            }
            if (best != UINT64_MAX) return true;
        }
        uint64_t best = UINT64_MAX;
        for (unsigned np = 4; np <= 10; ++np) {
            ntt48_plan q{};
            if (!ntt48_query_mac(an, bn, np, q, w).ok()) continue;
            // Batched 2*np tasks (mac_mat: 2 rows x np primes; forward_mac2: 2 dots x np primes) across w ranks.
            const uint64_t rounds = w > 1 ? (2 * np + w - 1) / w : np;
            const uint64_t cost = (uint64_t(q.row_log) * ntt48_flat_unit[np] * rounds) << q.row_log;
            if (cost < best) best = cost, p = q;
        }
        return best != UINT64_MAX;
    }
    // Batched NTT48 dots (mac_mat / forward_mac2): stay on one CCD (8 ranks) below the cross-CCD crossover,
    // scale across both CCDs (up to gcd_ntt_ranks = 16) above it.
    unsigned mac_width(size_t span, size_t dual_min) const noexcept {
        if (rule.threads <= 1) return 1u;
        const unsigned cap = span >= dual_min ? gcd_ntt_ranks : gcd_team_ranks;
        return sbn4::algo::min(rule.threads, cap);
    }
    team_view mac_team(const ntt48_plan &p) const noexcept {
        return team_part(e.team, 0, sbn4::algo::min<unsigned>(p.width > 1 ? p.width : 1, e.team.t ? e.team.width : 1));
    }
    static uint64_t mac_common_bytes(const ntt48_plan &q, unsigned spectra, uint64_t work_bytes) noexcept {
        return take_bytes(q.table_bytes) + spectra * take_bytes(ntt48_spectrum_bytes(q)) +
               take_bytes(work_bytes, sbn4::algo::max<uint64_t>(q.work_alignment, 64));
    }
    // The composition by batched NTT48 dots (ntt48_mac_mat): tables, M1's four spectra, batched work, four results.
    static uint64_t compose_mac_bytes(const ntt48_plan &p) noexcept {
        return mac_common_bytes(p, 4, ntt48_mac_mat_work_bytes(p)) + 4 * limbs_bytes(p.an + p.bn);
    }
    // The adjustment by batched NTT48 dots (ntt48_forward_mac2): tables, two spectra, batched work, two sums,
    // two complements, copy of a's low part.
    static uint64_t adjust_mac_bytes(const ntt48_plan &q) noexcept {
        return mac_common_bytes(q, 2, ntt48_mac_pair_work_bytes(q)) + 2 * limbs_bytes(q.an + q.bn) +
               2 * limbs_bytes(q.an) + limbs_bytes(q.bn);
    }
    // A site's dots' room for products of at most an x bn (0: none): above the PQ16 dots' ring NTT48's, and PQ16's at
    // the shape scaled down to that ring. The execution runs the dots of its actual shape only when their bytes fit it.
    uint64_t dot_room(size_t an, size_t bn, bool compose) const noexcept {
        uint64_t room = 0;
        if (an + bn + 1 > gcd_dot_ring) {
            ntt48_plan q{};
            if (compose ? mac_plan(an, bn + 1, q) : mac_plan(bn + 1, an, q))
                room = compose ? compose_mac_bytes(q) : adjust_mac_bytes(q);
            const size_t b2 = size_t((gcd_dot_ring - 1) * uint64_t(bn) / (an + bn));
            an = size_t(gcd_dot_ring - 1) - b2, bn = b2;
        }
        spectrum_plan p{};
        if (dot_plan(an, bn, p)) room = sbn4::algo::max(room, compose ? compose_dot_bytes(p) : adjust_dot_bytes(p, an, bn));
        return room;
    }
    slot adjust_slot(size_t an, size_t bn) const noexcept {
        slot s = slot_of(an, bn, rule);
        s.dot = dot_room(an, bn, false);
        return s;
    }
    uint64_t compose_bytes(const level &L) const noexcept { return mul_bytes(L.mul); }
    // The application of a matrix of m limbs on the minus ring of p: the tables, four spectra, the two sums, a
    // complement, then a forward's or a consuming dot's scratch; as tasks: six spectra, the sums, two complements, the
    // tails' scratch.
    uint64_t apply_bytes(const spectrum_plan &p, size_t m) const noexcept {
        if (team_dot(p))
            return take_bytes(p.table_bytes, 128) + 6 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(p.ring) +
                   2 * limbs_bytes(m) + tails_bytes(p);
        return take_bytes(p.table_bytes, 128) + 4 * take_bytes(p.spectrum_bytes) + 2 * limbs_bytes(p.ring) +
               limbs_bytes(m) + sbn4::algo::max(spectrum_dot_bytes(p, true), take_bytes(p.forward_bytes));
    }
    uint64_t apply_two_win_bytes(const spectrum_plan &p, size_t m) const noexcept {
        if (team_dot(p))
            return take_bytes(p.table_bytes, 128) + 8 * take_bytes(p.spectrum_bytes) + 4 * limbs_bytes(p.ring) +
                   2 * limbs_bytes(m) + tails_bytes(p);
        return take_bytes(p.table_bytes, 128) + 6 * take_bytes(p.spectrum_bytes) + 4 * limbs_bytes(p.ring) +
               limbs_bytes(m) + sbn4::algo::max(spectrum_dot_bytes(p, false), take_bytes(p.forward_bytes));
    }
    // The application's ring dot: a ring of at least min_ring limbs for the pair of n limbs (folded) by m.
    bool apply_plan(size_t min_ring, size_t n, size_t m, spectrum_plan &p) const noexcept {
        return spec_memo.get(2, min_ring, n, m, p,
                             [&](spectrum_plan &q) { return spectrum_query_dot_ring(min_ring, n, m, q, *rule.tu).ok(); });
    }
    // The same by NTT48 ring dots (one rank): the pair folded to L = min(n, c) limbs as the stored side (the plan's bn,
    // so the query repeats until the ring's c gives the L it was asked for), the entries (m limbs) as each dot's
    // operands; the primes of the product's plan at that shape, else one more.
    bool apply_mac_plan(size_t min_ring, size_t n, size_t m, ntt48_plan &p) const noexcept {
        return mac_memo.get(2, min_ring, n, m, p, [&](ntt48_plan &q) { return apply_mac_plan_query(min_ring, n, m, q); });
    }
    bool apply_mac_plan_query(size_t min_ring, size_t n, size_t m, ntt48_plan &p) const noexcept {
        size_t L = sbn4::algo::min(n, min_ring);
        const unsigned w = mac_width(min_ring, gcd_ntt_dual_ccd_ring);
        const bool bailey = w >= 2 && min_ring >= (w <= 8 ? 780000 : 1000000);
        for (unsigned i = 0; i < 4; ++i) {
            // The ring's slots are a power of two, its limbs 2^l T / 8: of all prime counts the least primes x slots
            // (about the same per limb for every count, so the ring nearest above min_ring); on a team of w ranks
            // (each taking whole primes, a work span of a prime's plane each) the least ceil(primes / w) x slots, the
            // fewer bytes on a tie (W8: 4 primes on 2^16 slots took 1.7x the work of 8 on 2^15, half the ranks idle).
            bool ok = false;
            uint64_t best = UINT64_MAX, best_bytes = UINT64_MAX;
            auto search = [&](bool use_b) {
                for (unsigned np = 4; np <= 10; ++np) {
                    ntt48_plan q{};
                    if (!ntt48_query_mac_ring(m, L, sbn4::algo::max({min_ring, m, L}), np, q, w, use_b).ok()) continue;
                    const uint64_t cost = use_b
                                              ? (uint64_t(np) * (q.column_log + q.row_log)) << (q.column_log + q.row_log)
                                              : uint64_t(w > 1 ? (2 * np + w - 1) / w : np) << q.row_log;
                    const uint64_t bytes = apply_mac_bytes(q);
                    if (cost < best || (cost == best && bytes < best_bytes)) best = cost, best_bytes = bytes, p = q, ok = true;
                }
            };
            if (bailey) search(true);
            if (!ok) search(false);
            if (!ok) return false;
            const size_t c = ntt48_ring_limbs(p);
            if (sbn4::algo::min(n, c) == L) return true;
            L = sbn4::algo::min(n, c);
        }
        return false;
    }
    // The application by batched NTT48 ring dots (ntt48_forward_mac2): tables, pair's two spectra, batched work,
    // two sums, two complements.
    static uint64_t apply_mac_bytes(const ntt48_plan &q) noexcept {
        return mac_common_bytes(q, 2, ntt48_mac_pair_work_bytes(q)) + 2 * limbs_bytes(ntt48_ring_limbs(q)) +
               2 * limbs_bytes(q.an);
    }
    // The same by pieces of the pair (q: a piece's plan, its stored side the piece): a piece's dots as above with one
    // ring sum at a time, and the whole pair's two sums (n + m + 2 limbs each).
    static uint64_t apply_pieces_bytes(const ntt48_plan &q, size_t n, size_t m) noexcept {
        return mac_common_bytes(q, 2, q.work_bytes) + limbs_bytes(ntt48_ring_limbs(q)) + 2 * limbs_bytes(q.an) +
               2 * limbs_bytes(n + m + 2);
    }
    // The pieces of a pair of n limbs: P of h limbs, the last r (0 < r <= h).
    static void pieces_of(size_t n, size_t P, size_t &h, size_t &r) noexcept {
        h = (n + P - 1) / P;
        r = n - (P - 1) * h;
    }
    // The reduced pair the room of a level's NTT48 applications is for (n limbs, entries of at most m): the approximate
    // HGCD of the top half gives entries of about n / 4 limbs (0.75 n + 15 at 1048576, 2026-11-01). The room: that
    // pair's ring, and pieces of a quarter for the longest entries; an application whose ring would not fit (a matrix
    // of little reduction) runs by pieces (the room of every nn <= n: 1.6-1.7x the quote at 262144-1048576 limbs).
    static size_t apply_usual(size_t n) noexcept { return n - n / 4 + n / 64; }
    bool apply_mac_room(size_t n, size_t m, uint64_t &room) const noexcept {
        ntt48_plan q{}, ph{}, pr{};
        size_t h, r;
        pieces_of(n, 4, h, r);
        if (!apply_mac_plan(apply_usual(n) + 1, n, m, q) || !apply_mac_plan(h + m + 2, h, m, ph) ||
            !apply_mac_plan(r + m + 2, r, m, pr))
            return false;
        room = sbn4::algo::max({apply_mac_bytes(q), apply_pieces_bytes(ph, n, m), apply_pieces_bytes(pr, n, m)});
        return true;
    }
    // What a node at depth k takes above its pair (the HGCD's, the approximate HGCD's; from the leaves up).
    uint64_t node_bytes(unsigned k) const noexcept { return lv[k].node; }

    // The outer loops' steps (GMP mpn_gcd's mpn_hgcd_reduce): level 0 is the pair's, and a step on n limbs whose top
    // n - p reduce runs as reduce at the deepest level whose nodes hold n limbs and children n - p, so its products
    // take slots of about its own shape and its first half the approximate HGCD where that level has the ring. (Each
    // step at the first's depth took the first step's slots: later steps' products padded to the first's shape, and no
    // approximate HGCD at the top; 2026-10-31.)
    unsigned outer_depth(size_t n, size_t p) const noexcept {
        SBN4_INVARIANT(depths >= 2 && n <= lv[0].n && n - p <= lv[1].n, "gcd: an outer step within the pair's level");
        unsigned k = 0;
        while (k + 2 < depths && lv[k + 1].n >= n && lv[k + 2].n >= n - p) ++k;
        return k;
    }
    // An outer step at level k: its matrix and its reduce; the most of every level's.
    uint64_t outer_bytes(unsigned k) const noexcept { return matrix_bytes(matrix_limbs(lv[k + 1].n)) + lv[k].first; }
    uint64_t outer_max() const noexcept {
        uint64_t b = 0;
        for (unsigned k = 0; k + 1 < depths; ++k) b = sbn4::algo::max(b, outer_bytes(k));
        return b;
    }
    uint64_t stack_need() const noexcept {
        uint64_t s = 0;
        for (unsigned k = 0; k < depths; ++k)
            s = sbn4::algo::max({s, lv[k].adj1.need.stack, lv[k].adj2.need.stack, lv[k].upd.need.stack, lv[k].mul.need.stack});
        return s;
    }

    // ---- the matrices ----

    // The leaf's queue while a leaf runs on two ranks (with_leaf_rank), else null.
    mutable leaf_ring *ring = nullptr;

    // M = M H (a Lehmer head from the right): each row (x, y) <- (x h00 + y h10, x h01 + y h11); a leaf's matrix on a
    // team through its queue.
    void mul_1(matrix &M, const word_matrix &H) const noexcept {
        if (ring && ring->M == &M) return ring->push(H);
        mul_1_now(M, H);
    }
    static void mul_1_now(matrix &M, const word_matrix &H) noexcept {
        SBN4_INVARIANT(M.n + 1 <= M.cap, "gcd: a head's composition within the matrix");
        const size_t n = M.n + 1;
        for (unsigned i = 0; i < 2; ++i)
            core::gcd::rows_compose(M.u[i][0], M.u[i][1], n, H, core::gcd::leaf_split(n));
        if (M.u[0][0][M.n] | M.u[0][1][M.n] | M.u[1][0][M.n] | M.u[1][1][M.n]) ++M.n;
    }

    // Column col += q column (1 - col) (GMP hgcd_matrix_update_q).
    void update_q(matrix &M, const limb *q, size_t qn, unsigned col, const slot &s) const noexcept {
        if (ring && ring->M == &M) ring->drain();
        if (qn == 1) {
            const limb c0 = core::addmul_1(M.u[0][col], M.u[0][1 - col], M.n, q[0]);
            const limb c1 = core::addmul_1(M.u[1][col], M.u[1][1 - col], M.n, q[0]);
            M.u[0][col][M.n] = c0;
            M.u[1][col][M.n] = c1;
            M.n += (c0 | c1) != 0;
            SBN4_INVARIANT(M.n < M.cap, "gcd: a quotient's update within the matrix");
            return;
        }
        size_t n = M.n;
        for (; n + qn > M.n; --n)
            if (M.u[0][1 - col][n - 1] | M.u[1][1 - col][n - 1]) break;
        SBN4_INVARIANT(n + qn + 1 <= M.cap, "gcd: a long quotient's update within the matrix");
        frame_scope scope(e.stack);
        limb *t = e.stack.take<limb>(s.an + s.bn + 1);
        limb c[2];
        for (unsigned row = 0; row < 2; ++row) {
            slot_product(ring ? exec{e.stack, team_view{}} : e, t, q, qn, M.u[row][1 - col], n, s, rule);
            c[row] = add(M.u[row][col], t, n + qn, M.u[row][col], M.n);
        }
        n += qn;
        if (c[0] | c[1]) {
            M.u[0][col][n] = c[0];
            M.u[1][col][n] = c[1];
            ++n;
        } else {
            n -= (M.u[0][col][n - 1] | M.u[1][col][n - 1]) == 0;
        }
        M.n = n;
        SBN4_INVARIANT(M.n < M.cap, "gcd: a long quotient's update within the matrix");
    }

    // M = M M1 (GMP hgcd_matrix_mul, eight products).
    void mul(matrix &M, const matrix &M1, const slot &s) const noexcept {
        const size_t k = M.n + M1.n;
        SBN4_INVARIANT(k + 1 < M.cap, "gcd: a composed matrix within its room");
        frame_scope scope(e.stack);
        if (rule.threads >= 2 && e.team.t && e.team.width >= 2 && sbn4::algo::min(M.n, M1.n) >= 24 &&
            sbn4::algo::max(M.n, M1.n) <= 768) {
            const size_t stride = (k + 7) & ~size_t(7);
            if (8 * limbs_bytes(stride) <= e.stack.room(64)) {
                limb *t = e.stack.take<limb>(8 * stride);
                struct job {
                    limb *out;
                    const matrix *M, *M1;
                    size_t stride;
                } j{t, &M, &M1, stride};
                const unsigned w = sbn4::algo::min(8u, sbn4::algo::min(rule.threads, e.team.width));
                team_run(team_part(e.team, 0, w), [](void *p, unsigned r, unsigned width) {
                    const auto &jb = *static_cast<const job *>(p);
                    const size_t an = jb.M->n, bn = jb.M1->n;
                    for (unsigned idx = r; idx < 8; idx += width) {
                        const unsigned i = idx >> 2, c = (idx >> 1) & 1u, t_idx = idx & 1u;
                        core::mul_u52(jb.out + size_t(idx) * jb.stride, jb.M->u[i][t_idx], an, jb.M1->u[t_idx][c], bn);
                    }
                }, &j);
                for (unsigned i = 0; i < 2; ++i)
                    for (unsigned c = 0; c < 2; ++c) {
                        const size_t base = (4 * i + 2 * c) * stride;
                        M.u[i][c][k] = core::add_n(M.u[i][c], t + base, t + base + stride, k);
                    }
                size_t n = k;
                for (unsigned i = 0; i < 3 && n; ++i)
                    if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
                M.n = n + 1;
                return;
            }
        }
        const size_t room = s.an + s.bn + 1;
        limb *t0 = e.stack.take<limb>(room), *t1 = e.stack.take<limb>(room), *t2 = e.stack.take<limb>(room);
        for (unsigned i = 0; i < 2; ++i) {
            slot_product(e, t0, M.u[i][0], M.n, M1.u[0][0], M1.n, s, rule);
            slot_product(e, t2, M.u[i][0], M.n, M1.u[0][1], M1.n, s, rule);
            slot_product(e, t1, M.u[i][1], M.n, M1.u[1][0], M1.n, s, rule);
            M.u[i][0][k] = core::add_n(M.u[i][0], t0, t1, k);
            slot_product(e, t1, M.u[i][1], M.n, M1.u[1][1], M1.n, s, rule);
            M.u[i][1][k] = core::add_n(M.u[i][1], t2, t1, k);
        }
        size_t n = k;
        for (unsigned j = 0; j < 3 && n; ++j)
            if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
        M.n = n + 1;
    }

    // M = M M1 by dots (spectrum_dot) on the plan for the entries' lengths, when it fits the room (else false: the
    // products): M1's entries' spectra stored, each row's two forwarded, the row's two new entries the dots of that row
    // with M1's columns (written over the row: its spectra hold it). Each spectrum's last dot consumes it: the first
    // row's second dot its own, the second row's dots M1's.
    bool mul_dot(matrix &M, const matrix &M1, uint64_t room) const noexcept {
        spectrum_plan p{};
        if (!room || !dot_plan(M.n, M1.n, p) || compose_dot_bytes(p) > room) return false;
        const size_t k = M.n + M1.n;
        SBN4_INVARIANT(k + 1 < M.cap && k + 1 <= p.ring, "gcd: a composed matrix within its room and the dot's ring");
        frame_scope scope(e.stack);
        const void *tables = spectrum_tables(p, e.stack);
        if (team_dot(p)) {   // as tasks: eight forwards, the two rows' pointwise, four tails
            dot_tasks j;
            j.p = &p, j.tables = tables, j.nf = 8, j.nr = 2, j.cols = 2, j.nt = 4;
            for (unsigned t = 0; t < 8; ++t) {
                const matrix &X = t < 4 ? M1 : M;
                j.spec[t] = e.stack.take(p.spectrum_bytes, 64);
                j.src[t] = X.u[(t / 2) % 2][t % 2], j.srcn[t] = X.n;
            }
            for (unsigned i = 0; i < 2; ++i)
                for (unsigned c = 0; c < 2; ++c) {
                    j.b[i][c] = j.spec[2 * i + c], j.a[i][c] = j.spec[4 + 2 * i + c];
                    j.r[2 * i + c] = M.u[i][c], j.ta[2 * i + c] = j.spec[4 + 2 * i + c];
                }
            j.rn = k + 1, j.terms = sbn4::algo::min(M.n, M1.n);
            j.scratch_bytes = spectrum_dot_tail_bytes(p);
            j.scratch = static_cast<uint8_t *>(e.stack.take(dot_ranks() * j.scratch_bytes, 64));
            run_tasks(j);
            size_t n = k;
            for (unsigned t = 0; t < 3 && n; ++t)
                if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
            M.n = n + 1;
            return true;
        }
        void *s1[4], *sa[2];
        for (auto &x : s1) x = e.stack.take(p.spectrum_bytes, 64);
        for (auto &x : sa) x = e.stack.take(p.spectrum_bytes, 64);
        for (unsigned j = 0; j < 4; ++j) spectrum_forward(p, tables, e, s1[j], M1.u[j / 2][j % 2], M1.n);
        const size_t terms = sbn4::algo::min(M.n, M1.n);
        spectrum_forward(p, tables, e, sa[0], M.u[0][0], M.n);
        spectrum_forward(p, tables, e, sa[1], M.u[0][1], M.n);
        spectrum_dot(p, tables, e, M.u[0][0], k + 1, sa[0], s1[0], sa[1], s1[2], terms);
        spectrum_dot(p, tables, e, M.u[0][1], k + 1, sa[0], s1[1], sa[1], s1[3], terms, true);
        spectrum_forward(p, tables, e, sa[0], M.u[1][0], M.n);
        spectrum_forward(p, tables, e, sa[1], M.u[1][1], M.n);
        spectrum_dot(p, tables, e, M.u[1][0], k + 1, s1[0], sa[0], s1[2], sa[1], terms, true);
        spectrum_dot(p, tables, e, M.u[1][1], k + 1, s1[1], sa[0], s1[3], sa[1], terms, true);
        size_t n = k;
        for (unsigned j = 0; j < 3 && n; ++j)
            if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
        M.n = n + 1;
        return true;
    }

    // M = M M1 by batched NTT48 dots (ntt48_mac_mat): M1's four entries forwarded once, each row of M forwarded once
    // (fused two-column pointwise), all four results emitted in one team region across up to 16 ranks.
    bool mul_mac(matrix &M, const matrix &M1, uint64_t room) const noexcept {
        ntt48_plan p{};
        const size_t k = M.n + M1.n;
        if (!room || !mac_plan(M.n, M1.n + 1, p) || compose_mac_bytes(p) > room) return false;
        SBN4_INVARIANT(k + 1 < M.cap && M1.n + 1 < M1.cap, "gcd: a composed matrix within its room");
        frame_scope scope(e.stack);
        frame tf(e.stack.take(p.table_bytes), p.table_bytes);
        const team_view tv = mac_team(p);
        const void *tables = ntt48_prepare(p, tf, tv);
        void *s1[4];
        for (auto &x : s1) x = e.stack.take(ntt48_spectrum_bytes(p));
        void *work = e.stack.take(ntt48_mac_mat_work_bytes(p), sbn4::algo::max<uint64_t>(p.work_alignment, 64));
        limb *r[4];
        for (auto &x : r) x = e.stack.take<limb>(k + 1);
        const limb *const in_b[4] = {M1.u[0][0], M1.u[0][1], M1.u[1][0], M1.u[1][1]};
        const limb *const in_a[4] = {M.u[0][0], M.u[0][1], M.u[1][0], M.u[1][1]};
        ntt48_mac_mat(p, tables, s1, in_b, in_a, r, work, tv);
        for (unsigned i = 0; i < 4; ++i) exec_copy(e, M.u[i / 2][i % 2], r[i], k + 1);
        size_t n = k;
        for (unsigned j = 0; j < 3 && n; ++j)
            if (!(M.u[0][0][n] | M.u[0][1][n] | M.u[1][0][n] | M.u[1][1][n])) --n;
        M.n = n + 1;
        return true;
    }

    // The adjustment below by dots, when the plan of p x M.n fits the room (else false): with m = M.n and the
    // complements u01' = B^m - 1 - u01, u10' (m limbs), the unsigned dots X = u11 a_lo + u01' b_lo (= u11 a_lo -
    // u01 b_lo + b_lo (B^m - 1)) and Y = u00 b_lo + u10' a_lo; a becomes its top B^p + X + b_lo - b_lo B^m, b its top
    // B^p + Y + a_lo - a_lo B^m. a_lo's and b_lo's spectra stored, each entry's consumed by its dot. ah, bh: the
    // carries above n limbs.
    bool adjust_dot(const matrix &M, size_t n, limb *a, limb *b, size_t p, uint64_t room, limb &ah,
                    limb &bh) const noexcept {
        const size_t m = M.n;
        spectrum_plan q{};
        if (!room || !dot_plan(p, m, q) || adjust_dot_bytes(q, p, m) > room) return false;
        frame_scope scope(e.stack);
        const void *tables = spectrum_tables(q, e.stack);
        void *sa = e.stack.take(q.spectrum_bytes, 64), *sb = e.stack.take(q.spectrum_bytes, 64);
        void *s0 = e.stack.take(q.spectrum_bytes, 64), *s1 = e.stack.take(q.spectrum_bytes, 64);
        limb *X = e.stack.take<limb>(p + m + 1), *Y = e.stack.take<limb>(p + m + 1);
        limb *c = e.stack.take<limb>(m), *alo = e.stack.take<limb>(p);
        const size_t terms = sbn4::algo::min(p, m);
        if (team_dot(q)) {   // as tasks: six forwards, the rows of X, Y, two tails
            void *s2 = e.stack.take(q.spectrum_bytes, 64), *s3 = e.stack.take(q.spectrum_bytes, 64);
            limb *c2 = e.stack.take<limb>(m);
            dot_tasks j;
            j.p = &q, j.tables = tables, j.nf = 6, j.nr = 2, j.cols = 1, j.nt = 2;
            j.fused_tail = q.nfull <= 2048;
            void *const sp[6] = {sa, sb, s0, s1, s2, s3};
            const limb *const src[6] = {a, b, M.u[1][1], M.u[0][1], M.u[1][0], M.u[0][0]};
            for (unsigned t = 0; t < 6; ++t) j.spec[t] = sp[t], j.src[t] = src[t], j.srcn[t] = t < 2 ? p : m;
            j.comp[3] = c, j.comp[4] = c2;
            j.a[0][0] = s0, j.a[0][1] = s1, j.a[1][0] = s2, j.a[1][1] = s3, j.b[0][0] = sa, j.b[1][0] = sb;
            j.r[0] = X, j.r[1] = Y, j.ta[0] = s0, j.ta[1] = s2, j.rn = p + m + 1, j.terms = terms;
            j.scratch_bytes = spectrum_dot_tail_bytes(q);
            j.scratch = static_cast<uint8_t *>(e.stack.take(dot_ranks() * j.scratch_bytes, 64));
            run_tasks(j);
        } else {
            spectrum_forward(q, tables, e, sa, a, p);
            spectrum_forward(q, tables, e, sb, b, p);
            spectrum_forward(q, tables, e, s0, M.u[1][1], m);
            for (size_t i = 0; i < m; ++i) c[i] = ~M.u[0][1][i];
            spectrum_forward(q, tables, e, s1, c, m);
            spectrum_dot(q, tables, e, X, p + m + 1, s0, sa, s1, sb, terms, true);
            spectrum_forward(q, tables, e, s0, M.u[0][0], m);
            for (size_t i = 0; i < m; ++i) c[i] = ~M.u[1][0][i];
            spectrum_forward(q, tables, e, s1, c, m);
            spectrum_dot(q, tables, e, Y, p + m + 1, s0, sb, s1, sa, terms, true);
        }
        adjust_finish(X, Y, alo, n, a, b, p, m, ah, bh);
        return true;
    }

    // The adjustments' end: a <- a_top B^p + X + b_lo - b_lo B^m, b <- b_top B^p + Y + a_lo - a_lo B^m (X, Y of p + m + 1
    // limbs; alo: room for a_lo), the carries above n limbs in ah, bh; on the team as the dots.
    void adjust_finish(const limb *X, const limb *Y, limb *alo, size_t n, limb *a, limb *b, size_t p, size_t m, limb &ah,
                       limb &bh) const noexcept {
        exec_copy(e, alo, a, p);
        exec_copy(e, a, X, p);
        ah = add_on(e, a + p, n - p, X + p, m + 1);
        ah += add_on(e, a, n, b, p);
        limb cy = sub_on(e, a + m, n - m, b, p);
        SBN4_INVARIANT(cy <= ah, "gcd: an adjusted a stays nonnegative");
        ah -= cy;
        exec_copy(e, b, Y, p);
        bh = add_on(e, b + p, n - p, Y + p, m + 1);
        bh += add_on(e, b, n, alo, p);
        cy = sub_on(e, b + m, n - m, alo, p);
        SBN4_INVARIANT(cy <= bh, "gcd: an adjusted b stays nonnegative");
        bh -= cy;
    }

    // The same by NTT48 dots (beyond the PQ16 dots' ring): a_lo's and b_lo's spectra stored, each dot's operands the
    // entry and the complement with a zero limb above (m + 1 limbs: the sum's carry stays inside the dot's limbs).
    bool adjust_mac(const matrix &M, size_t n, limb *a, limb *b, size_t p, uint64_t room, limb &ah,
                    limb &bh) const noexcept {
        const size_t m = M.n;
        ntt48_plan q{};
        if (!room || !mac_plan(m + 1, p, q) || adjust_mac_bytes(q) > room) return false;
        SBN4_INVARIANT(m < M.cap, "gcd: an entry's zero limb above its length");
        frame_scope scope(e.stack);
        frame tf(e.stack.take(q.table_bytes), q.table_bytes);
        const team_view tv = mac_team(q);
        const void *tables = ntt48_prepare(q, tf, tv);
        void *sa = e.stack.take(ntt48_spectrum_bytes(q)), *sb = e.stack.take(ntt48_spectrum_bytes(q));
        void *work = e.stack.take(ntt48_mac_pair_work_bytes(q), sbn4::algo::max<uint64_t>(q.work_alignment, 64));
        limb *X = e.stack.take<limb>(p + m + 1), *Y = e.stack.take<limb>(p + m + 1);
        limb *c01 = e.stack.take<limb>(m + 1), *c10 = e.stack.take<limb>(m + 1), *alo = e.stack.take<limb>(p);
        complement_on(e, c01, M.u[0][1], m);
        complement_on(e, c10, M.u[1][0], m);
        c01[m] = c10[m] = 0;
        void *const sp[2] = {sa, sb};
        const limb *const in_b[2] = {a, b};
        ntt48_forward_mac2(q, tables, sp, in_b, X, M.u[1][1], 0, c01, 1, Y, M.u[0][0], 1, c10, 0, work, tv);
        adjust_finish(X, Y, alo, n, a, b, p, m, ah, bh);
        return true;
    }

    // (a; b) <- M^-1 (a; b) on n limbs whose top n - p are already reduced (GMP hgcd_matrix_adjust): the low p limbs
    // become u11 a - u01 b, u00 b - u10 a. The new length (a[n], b[n] written when it grows).
    size_t adjust(const matrix &M, size_t n, limb *a, limb *b, size_t p, const slot &s) const noexcept {
        SBN4_INVARIANT(p + M.n < n, "gcd: an adjustment's low part below the reduced top");
        limb ah, bh;
        if (!adjust_dot(M, n, a, b, p, s.dot, ah, bh) && !adjust_mac(M, n, a, b, p, s.dot, ah, bh)) {
            frame_scope scope(e.stack);
            const size_t k = p + M.n;
            const size_t stride = (k + 7) & ~size_t(7);
            if (rule.threads >= 2 && e.team.t && e.team.width >= 2 && sbn4::algo::min(p, M.n) >= 24 &&
                sbn4::algo::max(p, M.n) <= 768 && 4 * limbs_bytes(stride) <= e.stack.room(64)) {
                limb *t = e.stack.take<limb>(4 * stride);
                struct job {
                    limb *out;
                    const limb *in[2], *u[4];
                    size_t p, m, stride;
                } j{t, {a, b}, {M.u[1][1], M.u[1][0], M.u[0][1], M.u[0][0]}, p, M.n, stride};
                const unsigned w = sbn4::algo::min(4u, sbn4::algo::min(rule.threads, e.team.width));
                team_run(team_part(e.team, 0, w), [](void *ptr, unsigned r, unsigned width) {
                    const auto &jb = *static_cast<const job *>(ptr);
                    for (unsigned idx = r; idx < 4; idx += width)
                        core::mul_u52(jb.out + size_t(idx) * jb.stride, jb.in[idx >> 1], jb.p, jb.u[idx], jb.m);
                }, &j);
                const limb *t0 = t, *t1 = t + stride, *t2 = t + 2 * stride, *t3 = t + 3 * stride;
                std::memcpy(a, t0, p * sizeof(limb));
                ah = add(a + p, a + p, n - p, t0 + p, M.n);
                limb cy = sub(a, a, n, t2, k);
                SBN4_INVARIANT(cy <= ah, "gcd: an adjusted a stays nonnegative");
                ah -= cy;
                std::memcpy(b, t3, p * sizeof(limb));
                bh = add(b + p, b + p, n - p, t3 + p, M.n);
                cy = sub(b, b, n, t1, k);
                SBN4_INVARIANT(cy <= bh, "gcd: an adjusted b stays nonnegative");
                bh -= cy;
            } else {
                const size_t room = s.an + s.bn + 1;
                limb *t0 = e.stack.take<limb>(room), *t1 = e.stack.take<limb>(room);
                slot_product(e, t0, a, p, M.u[1][1], M.n, s, rule);
                slot_product(e, t1, a, p, M.u[1][0], M.n, s, rule);
                std::memcpy(a, t0, p * sizeof(limb));
                ah = add(a + p, a + p, n - p, t0 + p, M.n);
                slot_product(e, t0, b, p, M.u[0][1], M.n, s, rule);
                limb cy = sub(a, a, n, t0, p + M.n);
                SBN4_INVARIANT(cy <= ah, "gcd: an adjusted a stays nonnegative");
                ah -= cy;
                slot_product(e, t0, b, p, M.u[0][0], M.n, s, rule);
                std::memcpy(b, t0, p * sizeof(limb));
                bh = add(b + p, b + p, n - p, t0 + p, M.n);
                cy = sub(b, b, n, t1, p + M.n);
                SBN4_INVARIANT(cy <= bh, "gcd: an adjusted b stays nonnegative");
                bh -= cy;
            }
        }
        if (ah | bh) {
            a[n] = ah;
            b[n] = bh;
            ++n;
        } else if (!(a[n - 1] | b[n - 1])) {
            --n;
        }
        SBN4_INVARIANT(a[n - 1] | b[n - 1], "gcd: an adjustment loses at most one limb");
        return n;
    }

    // ---- division ----

    // q = floor(b / a) (room for bn - an + 2 limbs; with a of one or two limbs q takes bn limbs, the top ones zero),
    // r[0 .. an) = b mod a (a[an - 1] != 0, bn >= an): a short divisor by core::div_short; plan::fdiv_residue for a long
    // quotient where the frame's room holds its plan; else the schoolbook.
    void divide(limb *q, limb *r, const limb *b, size_t bn, const limb *a, size_t an) const noexcept {
        if (an <= 2) {
            std::memset(r, 0, an * sizeof(limb));
            core::div_short(q, r, b, bn, 0, a, an);
            return;
        }
        const size_t qn = bn - an + 1;
        if (qn > 32 && an > 32 &&
            fdiv_residue(ring ? exec{e.stack, team_view{}} : e, q, r, b, bn, a, an, residue_want::remainder, *rule.tu).ok())
            return;
        frame_scope scope(e.stack);
        limb *work = e.stack.take<limb>(core::div_school_work(an));
        // R = b's top an - 1 limbs (below a), N = the rest.
        std::memcpy(r, b + qn, (an - 1) * sizeof(limb));
        r[an - 1] = 0;
        core::div_school(q, r, b, qn, a, an, work);
    }

    // One reduction of a, b (n limbs, the top limb of one nonzero), GMP gcd_subdiv_step: a subtraction, then a division
    // of the larger by the smaller, each quotient to the hook (hook.quotient(q, qn, d): b -= q a for d = 0, a -= q b for
    // d = 1; q may have top zeros, even be zero). s > 0: both stay above s limbs, 0 when no reduction is possible.
    // s = 0: 0 when the GCD is found (hook.found(g, gn, d, q, qn): d = -1 when a = b at the start; q the last
    // quotient or null).
    template <class Hook>
    size_t subdiv(limb *ap, limb *bp, size_t n, size_t s, Hook &hook) const noexcept {
        size_t an = norm(ap, n), bn = norm(bp, n);
        unsigned swapped = 0;
        if (an == bn) {
            const int c = compare(ap, bp, an);
            if (!c) {
                if (!s) hook.found(ap, an, -1, nullptr, 0);
                return 0;
            }
            if (c > 0) std::swap(ap, bp), swapped ^= 1;
        } else if (an > bn) {
            std::swap(ap, bp), std::swap(an, bn), swapped ^= 1;
        }
        if (an <= s) {
            if (!s) hook.found(bp, bn, int(swapped ^ 1), nullptr, 0);
            return 0;
        }
        SBN4_INVARIANT(!sub(bp, bp, bn, ap, an), "gcd: the larger minus the smaller");
        bn = norm(bp, bn);
        if (bn <= s) {   // undo
            const limb cy = add(bp, ap, an, bp, bn);
            if (cy) bp[an] = cy;
            return 0;
        }
        const limb one = 1;
        if (an == bn) {
            const int c = compare(ap, bp, an);
            if (!c) {
                if (s) {
                    hook.quotient(&one, 1, swapped);
                    return an;
                }
                hook.found(bp, bn, int(swapped), nullptr, 0);
                return 0;
            }
            hook.quotient(&one, 1, swapped);
            if (c > 0) std::swap(ap, bp), swapped ^= 1;
        } else {
            hook.quotient(&one, 1, swapped);
            if (an > bn) std::swap(ap, bp), std::swap(an, bn), swapped ^= 1;
        }
        frame_scope scope(e.stack);
        const size_t qn = bn - an + 1;
        limb *q = e.stack.take<limb>(qn + 2);
        {
            frame_scope work(e.stack);
            limb *r = e.stack.take<limb>(an);
            divide(q, r, bp, bn, ap, an);
            std::memcpy(bp, r, an * sizeof(limb));
        }
        bn = norm(bp, an);
        if (bn <= s) {
            if (!s) {
                hook.found(ap, an, int(swapped), q, qn);
                return 0;
            }
            // The quotient is one too large: add a back.
            if (bn) {
                const limb cy = add(bp, ap, an, bp, bn);
                if (cy) bp[an++] = cy;
            } else {
                std::memcpy(bp, ap, an * sizeof(limb));
            }
            SBN4_INVARIANT(!core::sub_1(q, qn, 1), "gcd: a decremented quotient");
        }
        hook.quotient(q, qn, swapped);
        return an;
    }

    // ---- the HGCD ----

    template <class Obs>
    struct hgcd_hook {
        const engine &E;
        matrix &M;
        unsigned k;
        Obs obs;
        void quotient(const limb *q, size_t qn, unsigned d) const noexcept {
            qn = norm(q, qn);
            if (!qn) return;
            obs(d, q[0]);
            E.update_q(M, q, qn, d, E.lv[k].upd);
        }
        void found(const limb *, size_t, int, const limb *, size_t) const noexcept {}
    };

    // body() (a leaf's steps on M) on the caller with M's compositions on the team's second rank, where there is one
    // (and no leaf is running yet); else body() alone.
    template <class F>
    void with_leaf_rank(matrix &M, F &&body) const noexcept {
        if (ring || rule.threads < 2 || !e.team.t || e.team.width < 2) return body();
        leaf_ring r;
        r.M = &M;
        struct ctx {
            leaf_ring *r;
            F *body;
        } c{&r, &body};
        ring = &r;
        team_fork(team_part(e.team, 0, 2), 1, [](void *p, unsigned part, team_view) {
            auto &x = *static_cast<ctx *>(p);
            if (part == 0) {
                (*x.body)();
                x.r->stop.store(1, std::memory_order_release);
                return;
            }
            uint64_t t = 0;
            for (;;) {
                auto &s = x.r->slots[t % leaf_ring::cap];
                if (s.seq.load(std::memory_order_acquire) != t + 1) {
                    if (x.r->stop.load(std::memory_order_acquire) &&
                        x.r->slots[t % leaf_ring::cap].seq.load(std::memory_order_acquire) != t + 1)
                        break;
                    machine::pause();
                    continue;
                }
                mul_1_now(*x.r->M, s.H);
                ++t;
                x.r->tail.store(t, std::memory_order_release);
            }
        }, &c);
        ring = nullptr;
    }

    [[gnu::always_inline]] static inline void extract_head(const limb *a, const limb *b, size_t n, limb &ah, limb &al,
                                                           limb &bh, limb &bl) noexcept {
        const limb mask = a[n - 1] | b[n - 1];
        SBN4_INVARIANT(mask, "gcd: a step's top limb");
        if (mask >> 63) {
            ah = a[n - 1], al = a[n - 2], bh = b[n - 1], bl = b[n - 2];
        } else {
            const unsigned sh = unsigned(__builtin_clzll(mask));
            ah = (a[n - 1] << sh) | (a[n - 2] >> (64 - sh));
            al = (a[n - 2] << sh) | (a[n - 3] >> (64 - sh));
            bh = (b[n - 1] << sh) | (b[n - 2] >> (64 - sh));
            bl = (b[n - 2] << sh) | (b[n - 3] >> (64 - sh));
        }
    }

    // Batched B=12, K=13 stripe-parallel leaf: rank 0 computes up to 12 Lehmer heads on top >= 32 limbs, rank 1
    // composes M via leaf_ring, ranks 2..1+P reduce disjoint cache-line-aligned low stripes independently and stitch
    // deferred signed carries at batch end before falling through cleanly to rank-0+1 leaf_ring execution.
    template <bool Appr, class Obs>
    [[gnu::noinline]] bool with_stripe_leaf(limb *a, limb *b, size_t &n_inout, size_t s, matrix &M, unsigned k,
                                            Obs obs) const noexcept {
        const unsigned w_ccd0 = sbn4::algo::min(e.team.width, sbn4::algo::min(rule.threads, 8u));
        const unsigned P = sbn4::algo::min(gcd_leaf_stripe_stripes, w_ccd0 - 2u);
        leaf_ring r_ring;
        r_ring.M = &M;
        leaf_stripe_batch batch;
        batch.stripes = P;
        bool success = false;
        size_t final_n = n_inout;
        struct stripe_ctx {
            const engine *E;
            leaf_ring *r;
            leaf_stripe_batch *b;
            matrix *M;
            limb *a, *b_ptr;
            size_t n, s;
            unsigned k, P;
            Obs obs;
            bool *success;
            size_t *final_n;
        } ctx{this, &r_ring, &batch, &M, a, b, n_inout, s, k, P, obs, &success, &final_n};
        ring = &r_ring;
        team_run(team_part(e.team, 0, 2u + P), [](void *ptr, unsigned rank, unsigned) {
            auto &c = *static_cast<stripe_ctx *>(ptr);
            auto &r_ring = *c.r;
            auto &batch = *c.b;
            if (rank == 1) {
                uint64_t t = 0;
                for (;;) {
                    auto &sl = r_ring.slots[t % leaf_ring::cap];
                    if (sl.seq.load(std::memory_order_acquire) != t + 1) {
                        if (r_ring.stop.load(std::memory_order_acquire) &&
                            r_ring.slots[t % leaf_ring::cap].seq.load(std::memory_order_acquire) != t + 1)
                            break;
                        machine::pause();
                        continue;
                    }
                    mul_1_now(*r_ring.M, sl.H);
                    ++t;
                    r_ring.tail.store(t, std::memory_order_release);
                }
                return;
            }
            if (rank >= 2) {
                const unsigned idx = rank - 2u;
                uint64_t next_gen = 1;
                for (;;) {
                    uint64_t g;
                    while ((g = batch.batch_gen.load(std::memory_order_acquire)) < next_gen) {
                        if (batch.stop.load(std::memory_order_acquire)) return;
                        machine::pause();
                    }
                    const size_t lo = batch.stripe_lo[idx], hi = batch.stripe_hi[idx];
                    limb ea[13]{}, eb[13]{};
                    uint32_t r = 0;
                    for (;;) {
                        const uint32_t avail = batch.step_count.load(std::memory_order_acquire);
                        while (r < avail) {
                            const word_matrix &Hr = batch.H[r];
                            int64_t ca = 0, cb = 0;
                            if (lo < hi) {
                                core::gcd::rows_reduce_stripe(batch.batch_a + lo, batch.batch_b + lo, hi - lo, Hr, ca,
                                                              cb);
                                update_signed_carry(ea, eb, Hr, ca, cb);
                            }
                            ++r;
                        }
                        if (r >= leaf_stripe_batch::batch_cap ||
                            (batch.batch_done.load(std::memory_order_acquire) &&
                             r == batch.step_count.load(std::memory_order_acquire)))
                            break;
                        machine::pause();
                    }
                    std::memcpy(batch.worker[idx].ea, ea, sizeof(ea));
                    std::memcpy(batch.worker[idx].eb, eb, sizeof(eb));
                    batch.worker[idx].done_gen.store(g, std::memory_order_release);
                    next_gen = g + 1;
                }
            }
            limb *ap = c.a, *bp = c.b_ptr;
            size_t nc = c.n, sc = c.s;
            unsigned extra_bits = 0;
            uint64_t gen = 0;
            bool done_steps = false;
            auto maybe_drop = [&]() noexcept {
                if constexpr (Appr) {
                    if (nc > 2 && 64 * (nc + 1) + 2 * extra_bits <= 128 * sc) {
                        const size_t p_drop = (64 * (2 * sc - nc) - 2 * extra_bits) / 64;
                        if (!extra_bits) {
                            if (nc <= sc + 1 || zero(ap + sc + 1, nc - sc - 1) || zero(bp + sc + 1, nc - sc - 1))
                                return;
                            extra_bits = 63;
                            ++sc;
                        } else {
                            --extra_bits;
                        }
                        ap += p_drop, bp += p_drop, nc -= p_drop, sc -= p_drop;
                    }
                }
            };
            while (nc >= gcd_leaf_stripe_min && nc > sc + 1) {
                const size_t p = (nc - 32) & ~size_t(7);
                const size_t n_before = nc;
                size_t m_cur = n_before - p;
                word_matrix H0;
                limb ah, al, bh, bl;
                extract_head(ap + p, bp + p, m_cur, ah, al, bh, bl);
                const bool h0_ok = core::gcd::head_matrix<33>(ah, al, bh, bl, &H0, c.obs);
                if (!h0_ok) {
                    const size_t nn = c.E->step(nc, ap, bp, sc, *c.M, c.k, c.obs);
                    if (!nn) {
                        done_steps = true;
                        break;
                    }
                    nc = nn;
                    *c.success = true;
                    maybe_drop();
                    continue;
                }
                batch.batch_a = ap;
                batch.batch_b = bp;
                const size_t chunk = ((p / c.P) + 7) & ~size_t(7);
                for (unsigned i = 0; i < c.P; ++i) {
                    batch.stripe_lo[i] = sbn4::algo::min(p, size_t(i) * chunk);
                    batch.stripe_hi[i] = (i + 1 == c.P) ? p : sbn4::algo::min(p, size_t(i + 1) * chunk);
                }
                batch.H[0] = H0;
                batch.step_count.store(1, std::memory_order_relaxed);
                batch.batch_done.store(0, std::memory_order_relaxed);
                batch.batch_gen.store(++gen, std::memory_order_release);
                c.E->mul_1(*c.M, H0);
                limb *const ahi = ap + p, *const bhi = bp + p;
                m_cur = core::gcd::rows_reduce(ahi, bhi, m_cur, H0, core::gcd::leaf_split(m_cur));
                nc = p + m_cur;
                *c.success = true;
                bool early = false;
                for (unsigned r = 1; r < leaf_stripe_batch::batch_cap; ++r) {
                    if (nc <= sc + 1 || m_cur < size_t(r) + 5) {
                        early = true;
                        break;
                    }
                    bool guard_ok = false;
                    for (size_t g = r; g + 5 <= m_cur; ++g) {
                        if ((ahi[g] + 1) > 1 && (bhi[g] + 1) > 1) {
                            guard_ok = true;
                            break;
                        }
                    }
                    if (!guard_ok) {
                        early = true;
                        break;
                    }
                    limb ah, al, bh, bl;
                    extract_head(ahi, bhi, m_cur, ah, al, bh, bl);
                    word_matrix Hr;
                    if (!core::gcd::head_matrix<33>(ah, al, bh, bl, &Hr, c.obs)) {
                        early = true;
                        break;
                    }
                    batch.H[r] = Hr;
                    batch.step_count.store(r + 1, std::memory_order_release);
                    c.E->mul_1(*c.M, Hr);
                    m_cur = core::gcd::rows_reduce(ahi, bhi, m_cur, Hr, core::gcd::leaf_split(m_cur));
                    nc = p + m_cur;
                }
                batch.batch_done.store(1, std::memory_order_release);
                for (unsigned i = 0; i < c.P; ++i) {
                    while (batch.worker[i].done_gen.load(std::memory_order_acquire) != gen) machine::pause();
                }
                int64_t cy_a = 0, cy_b = 0;
                for (unsigned i = 0; i < c.P; ++i) {
                    if (batch.stripe_lo[i] < batch.stripe_hi[i]) {
                        cy_a += stitch_signed_carry(ap, batch.stripe_hi[i], n_before, batch.worker[i].ea);
                        cy_b += stitch_signed_carry(bp, batch.stripe_hi[i], n_before, batch.worker[i].eb);
                    }
                }
                SBN4_INVARIANT(cy_a == 0 && cy_b == 0, "gcd leaf stripe: zero carry overflow");
                nc = n_before;
                while (nc && !(ap[nc - 1] | bp[nc - 1])) --nc;
                maybe_drop();
                if (early && (!Appr || nc > 2)) {
                    const size_t nn = c.E->step(nc, ap, bp, sc, *c.M, c.k, c.obs);
                    if (!nn) {
                        done_steps = true;
                        break;
                    }
                    nc = nn;
                    maybe_drop();
                }
            }
            batch.stop.store(1, std::memory_order_release);
            if (!done_steps) {
                while (!Appr || nc > 2) {
                    const size_t nn = c.E->step(nc, ap, bp, sc, *c.M, c.k, c.obs);
                    if (!nn) break;
                    nc = nn;
                    *c.success = true;
                    maybe_drop();
                }
            }
            if constexpr (Appr) {
                if (extra_bits) {
                    --ap, --bp;
                    ap[0] = shift_down(ap + 1, nc, 64 - extra_bits);
                    bp[0] = shift_down(bp + 1, nc, 64 - extra_bits);
                    nc += (ap[nc] | bp[nc]) != 0;
                    while (nc > 2) {
                        const size_t nn = c.E->step(nc, ap, bp, sc, *c.M, c.k, c.obs);
                        if (!nn) {
                            r_ring.stop.store(1, std::memory_order_release);
                            return;
                        }
                        nc = nn;
                    }
                }
                if (nc == 2) {
                    word_matrix H;
                    if (core::gcd::head_matrix<33>(ap[1], ap[0], bp[1], bp[0], &H, c.obs)) {
                        c.E->mul_1(*c.M, H);
                        *c.success = true;
                    }
                }
            } else {
                *c.final_n = nc;
            }
            r_ring.stop.store(1, std::memory_order_release);
        }, &ctx);
        ring = nullptr;
        n_inout = final_n;
        return success;
    }

    // One step of the HGCD at depth k (GMP hgcd_step): a Lehmer head on the top two limbs, else subdiv.
    template <class Obs>
    size_t step(size_t n, limb *a, limb *b, size_t s, matrix &M, unsigned k, Obs obs) const noexcept {
        const limb mask = a[n - 1] | b[n - 1];
        SBN4_INVARIANT(mask, "gcd: a step's top limb");
        limb ah, al, bh, bl;
        if (n == s + 1) {
            if (mask < 4) goto subtract;
            ah = a[n - 1], al = a[n - 2], bh = b[n - 1], bl = b[n - 2];
        } else {
            extract_head(a, b, n, ah, al, bh, bl);
        }
        {
            word_matrix H;
            if (core::gcd::head_matrix<33>(ah, al, bh, bl, &H, obs)) {
                mul_1(M, H);
                return core::gcd::rows_reduce(a, b, n, H, core::gcd::leaf_split(n));
            }
        }
    subtract:
        hgcd_hook<Obs> hook{*this, M, k, obs};
        return subdiv(a, b, n, s, hook);
    }

    // Reduce a, b (n limbs at depth k, in place) while both keep more than s = n / 2 + 1 limbs (GMP hgcd: until their
    // difference fits s); M (the caller's, room for an n-limb HGCD) accumulates the reduction from the right, obs sees
    // every quotient in order. The new length, 0 when no reduction was possible.
    template <class Obs>
    size_t hgcd(limb *a, limb *b, size_t n, matrix &M, unsigned k, Obs obs) const noexcept {
        const size_t s = n / 2 + 1;
        if (n <= s) return 0;
        bool success = false;
        size_t nn;
        if (n > leaf && k + 1 < depths) {
            const size_t n2 = (3 * n) / 4 + 1, p = n / 2;
            nn = reduce(a, b, n, p, M, k, obs);
            if (nn) {
                n = nn;
                success = true;
            }
            // GMP steps down to n2 here; only as far as the second half's top part (2 n - 2 s - 1 limbs) needs to fit
            // the child level: the second half absorbs the rest (its formula holds for any n), where each step is a
            // pass over the whole node and an approximate first half falls short by about a limb per level below it
            // (libsbn v3 src/gcd/middle.cpp: compensate instead of propagating; 2026-10-31).
            while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {
                nn = step(n, a, b, s, M, k, obs);
                if (!nn) return success ? n : 0;
                n = nn;
                success = true;
            }
            if (n > s + 2) {
                const size_t p2 = 2 * s - n + 1;
                frame_scope scope(e.stack);
                matrix M1 = new_matrix(e, matrix_limbs(lv[k + 1].n));
                nn = hgcd(a + p2, b + p2, n - p2, M1, k + 1, obs);
                if (nn) {
                    n = adjust(M1, p2 + nn, a, b, p2, lv[k].adj2);
                    if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                    success = true;
                }
            }
        }
        if (n <= leaf) {   // a leaf (its matrix on the team's second rank, with stripe workers from gcd_leaf_stripe_min)
            if (!ring && rule.threads >= 4 && e.team.t && e.team.width >= 4 && n >= gcd_leaf_stripe_min)
                return (with_stripe_leaf<false>(a, b, n, s, M, k, obs) || success) ? n : 0;
            with_leaf_rank(M, [&] {
                for (;;) {
                    nn = step(n, a, b, s, M, k, obs);
                    if (!nn) break;
                    n = nn;
                    success = true;
                }
            });
            return success ? n : 0;
        }
        for (;;) {
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success ? n : 0;
            n = nn;
            success = true;
        }
    }

    // ---- the approximate HGCD (GMP mpn_hgcd_reduce, mpn_hgcd_appr, hgcd_matrix_apply; 2026-10-31) ----

    // GMP mpn_hgcd_reduce at depth k: M (identity) from the top n - p limbs of a, b (n limbs), then (a; b) <- M^-1
    // (a; b); the new length, 0 when none. From reduce_min limbs where the level has the application's room: the
    // approximate HGCD of a copy of the top and the matrix applied to the whole pair; else the top's HGCD in place and
    // the adjustment.
    template <class Obs>
    size_t reduce(limb *a, limb *b, size_t n, size_t p, matrix &M, unsigned k, Obs obs) const noexcept {
        const level &L = lv[k];
        if (!L.apply || n < reduce_min) {
            const size_t nn = hgcd(a + p, b + p, n - p, M, k + 1, obs);
            return nn ? adjust(M, p + nn, a, b, p, L.adj1) : 0;
        }
        {
            frame_scope scope(e.stack);
            const size_t c = n - p;
            limb *A = e.stack.take<limb>(c + 1), *B = e.stack.take<limb>(c + 1);
            exec_copy(e, A, a + p, c);
            exec_copy(e, B, b + p, c);
            A[c] = B[c] = 0;
            if (!appr(A, B, c, M, k + 1, obs)) return 0;
        }
        return apply(M, a, b, n, k);
    }

    // GMP mpn_hgcd_appr at depth k: M (the caller's) accumulates a reduction of a, b (n limbs, destroyed) as the HGCD's
    // but the reduced pair is not computed: the first half by reduce, the second matrix-only, the leaf on truncated
    // operands (each dropped limb costs a bit of the target, so the matrix may reduce a little less). Every quotient
    // is one of the pair's (obs sees them). True when some reduction was found.
    template <class Obs>
    bool appr(limb *a, limb *b, size_t n, matrix &M, unsigned k, Obs obs) const noexcept {
        if (n <= 2) return false;
        size_t s = n / 2 + 1;
        bool success = false;
        if (n <= leaf || k + 1 >= depths) {
            if (n <= leaf && !ring && rule.threads >= 4 && e.team.t && e.team.width >= 4 && n >= gcd_leaf_stripe_min)
                return with_stripe_leaf<true>(a, b, n, s, M, k, obs);
            if (n <= leaf && !ring && rule.threads >= 2 && e.team.t && e.team.width >= 2) {
                with_leaf_rank(M, [&] { success = appr(a, b, n, M, k, obs); });
                return success;
            }
            // Aim at 64 s - extra_bits bits; the low p limbs go when n <= 2 s - p (one bit for the truncation).
            unsigned extra_bits = 0;
            while (n > 2) {
                const size_t nn = step(n, a, b, s, M, k, obs);
                if (!nn) break;
                n = nn;
                success = true;
                if (64 * (n + 1) + 2 * extra_bits <= 128 * s) {
                    const size_t p = (64 * (2 * s - n) - 2 * extra_bits) / 64;
                    if (!extra_bits) {
                        // Crossing a limb boundary bumps s: not when min(a, b) would fall below 64 s bits.
                        if (s + 1 == n || zero(a + s + 1, n - s - 1) || zero(b + s + 1, n - s - 1)) continue;
                        extra_bits = 63;
                        ++s;
                    } else {
                        --extra_bits;
                    }
                    a += p, b += p, n -= p, s -= p;
                }
            }
            if (extra_bits) {
                // A limb was dropped: the one below takes the extra bits (a shifted left by them).
                --a, --b;
                a[0] = shift_down(a + 1, n, 64 - extra_bits);
                b[0] = shift_down(b + 1, n, 64 - extra_bits);
                n += (a[n] | b[n]) != 0;
                while (n > 2) {
                    const size_t nn = step(n, a, b, s, M, k, obs);
                    if (!nn) return true;
                    n = nn;
                }
            }
            if (n == 2) {
                word_matrix H;
                if (core::gcd::head_matrix<33>(a[1], a[0], b[1], b[0], &H, obs)) {
                    mul_1(M, H);
                    success = true;
                }
            }
            return success;
        }
        const size_t n2 = (3 * n) / 4 + 1;
        size_t nn = 0;
        if (lv[k].apply && n >= reduce_min && n >= 2048) {
            const size_t p1 = n / 2;
            bool top_ok = false;
            {
                frame_scope scope_top(e.stack);
                const size_t c = n - p1;
                limb *A = e.stack.take<limb>(c + 1), *B = e.stack.take<limb>(c + 1);
                exec_copy(e, A, a + p1, c);
                exec_copy(e, B, b + p1, c);
                A[c] = B[c] = 0;
                top_ok = appr(A, B, c, M, k + 1, obs);
            }
            if (top_ok) {
                {
                    frame_scope scope_m1(e.stack);
                    matrix M1 = new_matrix(e, matrix_limbs(lv[k + 1].n));
                    limb *A2 = nullptr, *B2 = nullptr;
                    size_t W = 0, nn_ex = 0, p2 = 0, d = 0;
                    bool win_ok = false;
                    {
                        frame_scope scope_w(e.stack);
                        if (apply_two_win(M, a, b, n, s, n2, k, A2, B2, W, nn_ex, p2, d)) {
                            if (appr(A2 + d, B2 + d, nn_ex - p2, M1, k + 1, obs)) win_ok = true;
                        }
                    }
                    if (win_ok) {
                        if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                        return true;
                    }
                }
                nn = apply(M, a, b, n, k);
                n = nn;
                success = true;
            }
        } else {
            nn = reduce(a, b, n, n / 2, M, k, obs);
            if (nn) n = nn, success = true;
        }
        while (n > n2 && 2 * n - 2 * s - 1 > lv[k + 1].n) {   // as hgcd's: the second half absorbs the rest
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success;
            n = nn;
            success = true;
        }
        if (n > s + 2) {
            const size_t p = 2 * s - n + 1;
            frame_scope scope(e.stack);
            matrix M1 = new_matrix(e, matrix_limbs(lv[k + 1].n));
            if (appr(a + p, b + p, n - p, M1, k + 1, obs)) {
                if (!mul_dot(M, M1, lv[k].mul.dot) && !mul_mac(M, M1, lv[k].mul.dot)) mul(M, M1, lv[k].mul);
                return true;
            }
        }
        for (;;) {
            nn = step(n, a, b, s, M, k, obs);
            if (!nn) return success;
            n = nn;
            success = true;
        }
    }

    // GMP hgcd_matrix_apply at depth k: (a; b) <- M^-1 (a; b) on all n limbs (M from the approximate HGCD of their top);
    // the new length. A = m00 alpha + m01 beta bounds alpha by A / m00 (and B / m10), so the reduced pair fits nn
    // limbs and its value mod B^c - 1 (c >= nn + 1) is the value: the pair folded to c limbs, then as adjust's dots on
    // the ring with the complements u01' = B^m - 1 - u01, u10' (m = M.n): alpha = u11 a + u01' b - b (B^m - 1),
    // beta = u00 b + u10' a - a (B^m - 1), the last terms a rotation by m and an addition. The ring of the actual nn
    // where its bytes fit the level's room, else the room's (the node's worst, nn <= n).
    static size_t applied_bound(const matrix &M, const limb *a, const limb *b, size_t n) noexcept {
        const size_t m = M.n, an = norm(a, n), bn = norm(b, n);
        size_t un = SIZE_MAX, vn = SIZE_MAX;
        auto bound = [&](size_t &x, unsigned i, unsigned j) {
            const size_t l = norm(M.u[i][j], m), v = i ? bn : an;
            if (l) x = sbn4::algo::min(x, (v >= l ? v - l : 0) + 1);
        };
        bound(un, 0, 0), bound(un, 1, 0), bound(vn, 0, 1), bound(vn, 1, 1);
        return sbn4::algo::min(sbn4::algo::max(un, vn), n);
    }

    // dst <- (dst + v - v B^m) mod (B^c - 1) and canonicalize all-ones to 0.
    static void ring_corr(limb *dst, const limb *v, size_t l, size_t c, size_t m) noexcept {
        limb cy = l ? core::add_n(dst, dst, v, l) : 0;
        if (cy && c > l) cy = core::add_1(dst + l, c - l, cy);
        while (cy) cy = core::add_1(dst, c, cy);
        const size_t rot = m % c, h = sbn4::algo::min(l, c - rot);
        auto sub_rot = [&](size_t off, const limb *src, size_t sn) {
            if (!sn) return;
            limb bw = core::sub_n(dst + off, dst + off, src, sn);
            if (bw && c - off > sn) bw = core::sub_1(dst + off + sn, c - off - sn, bw);
            while (bw) bw = core::sub_1(dst, c, bw);
        };
        sub_rot(rot, v, h);
        sub_rot(0, v + h, l - h);
        if (sbn4::algo::all_of(dst, dst + c, [](limb w) { return w == ~limb(0); })) std::memset(dst, 0, c * sizeof(limb));
    }

    // 2-window cyclic middle-product application for appr(): leaves (a, b) intact and computes exact reduced slice
    // alpha[p2 .. nn_ex), beta[p2 .. nn_ex) needed by appr()'s second half on a half-size PQ16 ring.
    bool apply_two_win(const matrix &M, const limb *a, const limb *b, size_t n, size_t s, size_t n2, unsigned k,
                       limb *&A2_out, limb *&B2_out, size_t &W_out, size_t &nn_ex, size_t &p2_out,
                       size_t &d_out) const noexcept {
        const size_t m = M.n, nn = applied_bound(M, a, b, n);
        if (nn <= s + 2 || (nn > n2 && 2 * nn - 2 * s - 1 > lv[k + 1].n) || 2 * s + 1 < nn) return false;
        const size_t p0 = 2 * s - nn + 1;
        if (p0 < 2 || nn < p0 + 64) return false;
        const size_t W = nn - p0, mid = p0 + W / 2, w0 = mid - p0, w1 = nn - mid;
        const size_t L0 = p0 > m + 2 ? p0 - m - 2 : 0, l0 = mid - L0;
        const size_t L1 = mid > m + 2 ? mid - m - 2 : 0, l1 = nn - L1;
        const size_t lmax = sbn4::algo::max(l0, l1);
        const size_t min_ring = sbn4::algo::max({lmax, w0 + m + 2, w1 + m + 2, m + 1});
        spectrum_plan q{};
        if (!apply_plan(min_ring, lmax, m, q)) return false;
        if (!lv[k].apply48) {
            spectrum_plan q_std{};
            if (!apply_plan(nn + 1, n, m, q_std)) return false;
            const bool benefit = team_dot(q) ? (q.ring < q_std.ring) : (uint64_t(q.ring) * 10 <= uint64_t(q_std.ring) * 6);
            if (!benefit) return false;
        } else if (apply_two_win_bytes(q, m) > lv[k].apply) {
            return false;
        }
        const uint64_t need_room =
            2 * limbs_bytes(W + 2) + sbn4::algo::max(apply_two_win_bytes(q, m) + 256, lv[k + 1].appr) + 512;
        if (need_room > e.stack.room(128)) return false;
        const size_t c = q.ring, g0 = p0 - L0 - 1, g1 = mid - L1 - 1;
        limb *A2 = e.stack.take<limb>(W + 2), *B2 = e.stack.take<limb>(W + 2);
        A2[W] = A2[W + 1] = B2[W] = B2[W + 1] = 0;
        {
            frame_scope scope_dot(e.stack);
            const void *tables = spectrum_tables(q, e.stack);
            void *s0 = e.stack.take(q.spectrum_bytes, 64), *s1 = e.stack.take(q.spectrum_bytes, 64);
            void *sa0 = e.stack.take(q.spectrum_bytes, 64), *sb0 = e.stack.take(q.spectrum_bytes, 64);
            void *sa1 = e.stack.take(q.spectrum_bytes, 64), *sb1 = e.stack.take(q.spectrum_bytes, 64);
            limb *X0 = e.stack.take<limb>(c), *X1 = e.stack.take<limb>(c);
            limb *Y0 = e.stack.take<limb>(c), *Y1 = e.stack.take<limb>(c);
            limb *t0 = e.stack.take<limb>(m);
            const size_t terms = sbn4::algo::min(lmax, m);
            if (team_dot(q)) {
                void *s2 = e.stack.take(q.spectrum_bytes, 64), *s3 = e.stack.take(q.spectrum_bytes, 64);
                limb *t1 = e.stack.take<limb>(m);
                dot_tasks j;
                j.p = &q, j.tables = tables, j.nf = 8, j.nr = 2, j.cols = 2, j.nt = 4;
                void *const sp[8] = {sa0, sb0, sa1, sb1, s0, s1, s2, s3};
                const limb *const src[8] = {a + L0, b + L0, a + L1, b + L1, M.u[1][1], M.u[0][1], M.u[1][0], M.u[0][0]};
                const size_t sn[8] = {l0, l0, l1, l1, m, m, m, m};
                for (unsigned i = 0; i < 8; ++i) j.spec[i] = sp[i], j.src[i] = src[i], j.srcn[i] = sn[i];
                j.comp[5] = t0, j.comp[6] = t1;
                j.a[0][0] = s0, j.a[0][1] = s1, j.a[1][0] = s2, j.a[1][1] = s3;
                j.b[0][0] = sa0, j.b[1][0] = sb0, j.b[0][1] = sa1, j.b[1][1] = sb1;
                j.r[0] = X0, j.r[1] = X1, j.r[2] = Y0, j.r[3] = Y1;
                j.ta[0] = s0, j.ta[1] = s1, j.ta[2] = s2, j.ta[3] = s3;
                j.rn = c, j.terms = terms, j.ring = true;
                j.scratch_bytes = spectrum_dot_tail_bytes(q);
                j.scratch = static_cast<uint8_t *>(e.stack.take(dot_ranks() * j.scratch_bytes, 64));
                run_tasks(j);
            } else {
                spectrum_forward(q, tables, e, sa0, a + L0, l0);
                spectrum_forward(q, tables, e, sb0, b + L0, l0);
                spectrum_forward(q, tables, e, sa1, a + L1, l1);
                spectrum_forward(q, tables, e, sb1, b + L1, l1);
                spectrum_forward(q, tables, e, s0, M.u[1][1], m);
                for (size_t i = 0; i < m; ++i) t0[i] = ~M.u[0][1][i];
                spectrum_forward(q, tables, e, s1, t0, m);
                spectrum_dot(q, tables, e, X0, c, s0, sa0, s1, sb0, terms, false, true);
                spectrum_dot(q, tables, e, X1, c, s0, sa1, s1, sb1, terms, true, true);
                spectrum_forward(q, tables, e, s1, M.u[0][0], m);
                for (size_t i = 0; i < m; ++i) t0[i] = ~M.u[1][0][i];
                spectrum_forward(q, tables, e, s0, t0, m);
                spectrum_dot(q, tables, e, Y0, c, s0, sa0, s1, sb0, terms, false, true);
                spectrum_dot(q, tables, e, Y1, c, s0, sa1, s1, sb1, terms, true, true);
            }
            if (team_dot(q) && c >= 512 && e.team.t && rule.threads >= 2 && e.team.width >= 2) {
                const unsigned w = sbn4::algo::min(4u, sbn4::algo::min(rule.threads, e.team.width));
                struct corr_ctx {
                    limb *dst[4];
                    const limb *src[4];
                    size_t len[4], c, m;
                } ctx{{X0, X1, Y0, Y1}, {b + L0, b + L1, a + L0, a + L1}, {l0, l1, l0, l1}, c, m};
                team_run(team_part(e.team, 0, w), [](void *p, unsigned r, unsigned width) {
                    const auto &x = *static_cast<const corr_ctx *>(p);
                    for (unsigned idx = r; idx < 4; idx += width) ring_corr(x.dst[idx], x.src[idx], x.len[idx], x.c, x.m);
                }, &ctx);
            } else {
                ring_corr(X0, b + L0, l0, c, m);
                ring_corr(X1, b + L1, l1, c, m);
                ring_corr(Y0, a + L0, l0, c, m);
                ring_corr(Y1, a + L1, l1, c, m);
            }
            auto guard_ok = [](limb g) { return g != 0 && g != ~limb(0); };
            if (!guard_ok(X0[g0]) || !guard_ok(Y0[g0]) || !guard_ok(X1[g1]) || !guard_ok(Y1[g1])) return false;
            std::memcpy(A2, X0 + (p0 - L0), w0 * sizeof(limb));
            std::memcpy(A2 + w0, X1 + (mid - L1), w1 * sizeof(limb));
            std::memcpy(B2, Y0 + (p0 - L0), w0 * sizeof(limb));
            std::memcpy(B2 + w0, Y1 + (mid - L1), w1 * sizeof(limb));
        }
        size_t d = 0;
        while (d < W && !(A2[W - 1 - d] | B2[W - 1 - d])) ++d;
        const size_t nx = nn - d;
        if (nx <= s + 2) return false;
        A2_out = A2, B2_out = B2, W_out = W, nn_ex = nx, p2_out = p0 + d, d_out = d;
        SBN4_INVARIANT(nx - (p0 + d) == W - 2 * d && (A2[W - 1 - d] | B2[W - 1 - d]),
                       "gcd: two-window slice within bounds");
        return true;
    }

    size_t apply(const matrix &M, limb *a, limb *b, size_t n, unsigned k) const noexcept {
        const size_t m = M.n, nn = applied_bound(M, a, b, n);
        if (lv[k].apply48) return apply_mac(M, a, b, n, k, nn);
        spectrum_plan q{};
        if (!apply_plan(nn + 1, n, m, q) || apply_bytes(q, m) > lv[k].apply) {
            const bool ok = apply_plan(lv[k].n + 1, lv[k].n, matrix_limbs(lv[k + 1].n), q);
            SBN4_INVARIANT(ok && apply_bytes(q, m) <= lv[k].apply, "gcd: an application within its level's room");
        }
        const size_t c = q.ring;
        frame_scope scope(e.stack);
        const void *tables = spectrum_tables(q, e.stack);
        void *sa = e.stack.take(q.spectrum_bytes, 64), *sb = e.stack.take(q.spectrum_bytes, 64);
        void *s0 = e.stack.take(q.spectrum_bytes, 64), *s1 = e.stack.take(q.spectrum_bytes, 64);
        limb *X = e.stack.take<limb>(c), *Y = e.stack.take<limb>(c);
        limb *t = e.stack.take<limb>(m);
        const size_t la = ring_fold(e, a, n, c), lb = ring_fold(e, b, n, c), terms = sbn4::algo::min(sbn4::algo::max(la, lb), m);
        if (team_dot(q)) {   // as tasks: six forwards, the rows of X, Y, two tails
            void *s2 = e.stack.take(q.spectrum_bytes, 64), *s3 = e.stack.take(q.spectrum_bytes, 64);
            limb *t2 = e.stack.take<limb>(m);
            dot_tasks j;
            j.p = &q, j.tables = tables, j.nf = 6, j.nr = 2, j.cols = 1, j.nt = 2;
            j.fused_tail = q.nfull <= 2048;
            void *const sp[6] = {sa, sb, s0, s1, s2, s3};
            const limb *const src[6] = {a, b, M.u[1][1], M.u[0][1], M.u[1][0], M.u[0][0]};
            const size_t sn[6] = {la, lb, m, m, m, m};
            for (unsigned i = 0; i < 6; ++i) j.spec[i] = sp[i], j.src[i] = src[i], j.srcn[i] = sn[i];
            j.comp[3] = t, j.comp[4] = t2;
            j.a[0][0] = s0, j.a[0][1] = s1, j.a[1][0] = s2, j.a[1][1] = s3, j.b[0][0] = sa, j.b[1][0] = sb;
            j.r[0] = X, j.r[1] = Y, j.ta[0] = s0, j.ta[1] = s2, j.rn = c, j.terms = terms, j.ring = true;
            j.scratch_bytes = spectrum_dot_tail_bytes(q);
            j.scratch = static_cast<uint8_t *>(e.stack.take(dot_ranks() * j.scratch_bytes, 64));
            run_tasks(j);
            return apply_finish(X, Y, a, b, la, lb, c, m, nn);
        }
        spectrum_forward(q, tables, e, sa, a, la);
        spectrum_forward(q, tables, e, sb, b, lb);
        spectrum_forward(q, tables, e, s0, M.u[1][1], m);
        for (size_t i = 0; i < m; ++i) t[i] = ~M.u[0][1][i];
        spectrum_forward(q, tables, e, s1, t, m);
        spectrum_dot(q, tables, e, X, c, s0, sa, s1, sb, terms, true, true);
        spectrum_forward(q, tables, e, s0, M.u[0][0], m);
        for (size_t i = 0; i < m; ++i) t[i] = ~M.u[1][0][i];
        spectrum_forward(q, tables, e, s1, t, m);
        spectrum_dot(q, tables, e, Y, c, s0, sb, s1, sa, terms, true, true);
        return apply_finish(X, Y, a, b, la, lb, c, m, nn);
    }

    // The application's end: X = u11 a + u01' b, Y = u00 b + u10' a mod B^c - 1 (a, b folded to la, lb limbs) become
    // alpha = X - b (B^m - 1), beta = Y - a (B^m - 1), canonical, written over a, b (nn limbs); the new length.
    size_t apply_finish(limb *X, limb *Y, limb *a, limb *b, size_t la, size_t lb, size_t c, size_t m,
                        size_t nn) const noexcept {
        if (c >= exec_copy_min && e.team.t && rule.threads >= 2 && e.team.width >= 2) {
            const unsigned w = sbn4::algo::min(e.team.width, sbn4::algo::min(rule.threads, 8u));
            if (w >= 2) {
                const team_view tv = team_part(e.team, 0, w);
                const size_t part = ((c + w - 1) / w + 7) & ~size_t(7);
                const size_t nn_part = ((nn + w - 1) / w + 7) & ~size_t(7);
                struct fused_ctx {
                    team_view tv;
                    limb *X, *Y, *a, *b;
                    size_t la, lb, c, m, nn, part, nn_part;
                    unsigned w;
                    int64_t cx[16], cy[16];
                } ctx{tv, X, Y, a, b, la, lb, c, m, nn, part, nn_part, w, {}, {}};
                team_run(tv, [](void *ptr, unsigned r, unsigned) {
                    auto &x = *static_cast<fused_ctx *>(ptr);
                    const size_t lo = sbn4::algo::min(x.c, r * x.part), hi = sbn4::algo::min(x.c, lo + x.part);
                    auto chunk_corr = [&](limb *dst, const limb *src, size_t l) -> int64_t {
                        if (lo >= hi) return 0;
                        const size_t rot = x.m % x.c, h = sbn4::algo::min(l, x.c - rot), wrap_end = l - h;
                        limb ca = 0, cb = 0;
                        for (size_t j = lo; j < hi; j += 1024) {
                            const size_t je = sbn4::algo::min(hi, j + 1024);
                            const size_t a_end = sbn4::algo::min(je, l);
                            if (j < a_end) ca = core::add_n(dst + j, dst + j, src + j, a_end - j, ca);
                            if (a_end < je && ca) ca = core::add_1(dst + (j < a_end ? a_end : j), je - (j < a_end ? a_end : j), ca);
                            size_t p = j;
                            if (p < wrap_end) {
                                const size_t s_end = sbn4::algo::min(je, wrap_end);
                                cb = core::sub_n(dst + p, dst + p, src + p + h, s_end - p, cb);
                                p = s_end;
                            }
                            if (p < je && p < rot) {
                                const size_t z_end = sbn4::algo::min(je, rot);
                                if (cb) cb = core::sub_1(dst + p, z_end - p, cb);
                                p = z_end;
                            }
                            if (p < je && p < rot + h) {
                                const size_t r_end = sbn4::algo::min(je, rot + h);
                                cb = core::sub_n(dst + p, dst + p, src + (p - rot), r_end - p, cb);
                                p = r_end;
                            }
                            if (p < je && cb) cb = core::sub_1(dst + p, je - p, cb);
                        }
                        return int64_t(ca) - int64_t(cb);
                    };
                    x.cx[r] = chunk_corr(x.X, x.b, x.lb);
                    x.cy[r] = chunk_corr(x.Y, x.a, x.la);
                    team_barrier(x.tv, r);
                    if (r == 0) {
                        auto propagate = [&](limb *dst, const int64_t *deltas) {
                            int64_t cy = 0;
                            for (unsigned k = 0; k < x.w; ++k) {
                                const size_t clo = sbn4::algo::min(x.c, k * x.part), chi = sbn4::algo::min(x.c, clo + x.part);
                                const size_t len = chi - clo;
                                if (cy > 0 && len) cy = deltas[k] + int64_t(core::add_1(dst + clo, len, limb(cy)));
                                else if (cy < 0 && len) cy = deltas[k] - int64_t(core::sub_1(dst + clo, len, limb(-cy)));
                                else cy += deltas[k];
                            }
                            while (cy > 0) cy = int64_t(core::add_1(dst, x.c, limb(cy)));
                            while (cy < 0) cy = -int64_t(core::sub_1(dst, x.c, limb(-cy)));
                            if (dst[0] == ~limb(0) && sbn4::algo::all_of(dst, dst + x.c, [](limb v) { return v == ~limb(0); }))
                                std::memset(dst, 0, x.c * sizeof(limb));
                        };
                        propagate(x.X, x.cx);
                        propagate(x.Y, x.cy);
                        SBN4_INVARIANT(x.nn < x.c && norm(x.X, x.c) <= x.nn && norm(x.Y, x.c) <= x.nn,
                                       "gcd: an applied pair within its bound");
                    }
                    team_barrier(x.tv, r);
                    const size_t n0 = sbn4::algo::min(x.nn, r * x.nn_part), n1 = sbn4::algo::min(x.nn, n0 + x.nn_part);
                    if (n0 < n1) {
                        std::memcpy(x.a + n0, x.X + n0, (n1 - n0) * sizeof(limb));
                        std::memcpy(x.b + n0, x.Y + n0, (n1 - n0) * sizeof(limb));
                    }
                }, &ctx);
                while (nn && !(a[nn - 1] | b[nn - 1])) --nn;
                SBN4_INVARIANT(nn, "gcd: an applied pair nonzero");
                return nn;
            }
        }
        if (c >= 1024 && c < exec_copy_min && e.team.t && rule.threads >= 2 && e.team.width >= 2) {
            const team_view tv = team_part(e.team, 0, 2);
            struct ctx_t {
                team_view tv;
                limb *X, *Y, *a, *b;
                size_t la, lb, c, m, nn;
            } ctx{tv, X, Y, a, b, la, lb, c, m, nn};
            team_run(tv, [](void *p, unsigned r, unsigned) {
                const auto &x = *static_cast<const ctx_t *>(p);
                if (r == 0) ring_corr(x.X, x.b, x.lb, x.c, x.m);
                else ring_corr(x.Y, x.a, x.la, x.c, x.m);
                team_barrier(x.tv, r);
                SBN4_INVARIANT(x.nn < x.c && norm(r == 0 ? x.X : x.Y, x.c) <= x.nn,
                               "gcd: an applied pair within its bound");
                if (r == 0) std::memcpy(x.a, x.X, x.nn * sizeof(limb));
                else std::memcpy(x.b, x.Y, x.nn * sizeof(limb));
            }, &ctx);
            while (nn && !(a[nn - 1] | b[nn - 1])) --nn;
            SBN4_INVARIANT(nn, "gcd: an applied pair nonzero");
            return nn;
        }
        // x <- x + v - v B^m (mod B^c - 1), v of l limbs: v B^m is v rotated by m, v[0 .. h) at r, the rest at 0.
        auto correct = [&](limb *x, const limb *v, size_t l) {
            ring_add(e, x, v, l, c);
            const size_t r = m % c, h = sbn4::algo::min(l, c - r);
            ring_sub_at(e, x, c, r, v, h);
            ring_sub_at(e, x, c, 0, v + h, l - h);
            if (sbn4::algo::all_of(x, x + c, [](limb w) { return w == ~limb(0); })) std::memset(x, 0, c * sizeof(limb));
        };
        correct(X, b, lb);
        correct(Y, a, la);
        SBN4_INVARIANT(nn < c && norm(X, c) <= nn && norm(Y, c) <= nn, "gcd: an applied pair within its bound");
        exec_copy(e, a, X, nn);
        exec_copy(e, b, Y, nn);
        while (nn && !(a[nn - 1] | b[nn - 1])) --nn;
        SBN4_INVARIANT(nn, "gcd: an applied pair nonzero");
        return nn;
    }

    // The application by NTT48 ring dots (a level without a PQ16 ring for it): a, b folded and stored, the entries and
    // complements as each dot's operands (zero above m); by pieces where the actual nn's ring does not fit the room.
    size_t apply_mac(const matrix &M, limb *a, limb *b, size_t n, unsigned k, size_t nn) const noexcept {
        const size_t m = M.n;
        ntt48_plan q{};
        if (!apply_mac_plan(nn + 1, n, m, q) || apply_mac_bytes(q) > lv[k].apply) return apply_mac_pieces(M, a, b, n, k, nn);
        SBN4_INVARIANT(m <= q.an && q.an <= M.cap, "gcd: an application's entries within its plan");
        const size_t c = ntt48_ring_limbs(q);
        frame_scope scope(e.stack);
        frame tf(e.stack.take(q.table_bytes), q.table_bytes);
        const team_view tv = mac_team(q);
        const void *tables = ntt48_prepare(q, tf, tv);
        void *sa = e.stack.take(ntt48_spectrum_bytes(q)), *sb = e.stack.take(ntt48_spectrum_bytes(q));
        void *work = e.stack.take(ntt48_mac_pair_work_bytes(q), sbn4::algo::max<uint64_t>(q.work_alignment, 64));
        limb *X = e.stack.take<limb>(c), *Y = e.stack.take<limb>(c);
        limb *t0 = e.stack.take<limb>(q.an), *t1 = e.stack.take<limb>(q.an);
        const size_t la = ring_fold(e, a, n, c), lb = ring_fold(e, b, n, c);
        SBN4_INVARIANT(la == lb && la == q.bn, "gcd: a folded pair the dot's stored side");
        complement_on(e, t0, M.u[0][1], m);
        complement_on(e, t1, M.u[1][0], m);
        std::memset(t0 + m, 0, (q.an - m) * sizeof(limb));
        std::memset(t1 + m, 0, (q.an - m) * sizeof(limb));
        void *const sp[2] = {sa, sb};
        const limb *const in_b[2] = {a, b};
        ntt48_forward_mac2(q, tables, sp, in_b, X, M.u[1][1], 0, t0, 1, Y, M.u[0][0], 1, t1, 0, work, tv);
        return apply_finish(X, Y, a, b, la, lb, c, m, nn);
    }

    // The application by pieces (a matrix of little reduction: the actual nn's ring beyond the room): the pair in P
    // pieces (h limbs, the last r), each piece's dots X_i = u11 a_i + u01' b_i, Y_i = u00 b_i + u10' a_i on a ring above
    // their sums (exact: below 2 B^(l + m)), added into the whole sums X, Y at the piece's offset; then alpha = X + b -
    // b B^m, beta = Y + a - a B^m exactly (nn limbs), written over a, b. The fewest pieces whose plans fit the room.
    size_t apply_mac_pieces(const matrix &M, limb *a, limb *b, size_t n, unsigned k, size_t nn) const noexcept {
        const size_t m = M.n, w = n + m + 2;
        ntt48_plan qh{}, qr{};
        size_t h = 0, r = 0;
        for (size_t P : {2, 3, 4, 6, 8, 12, 16}) {
            pieces_of(n, P, h, r);
            if (apply_mac_plan(h + m + 2, h, m, qh) && apply_pieces_bytes(qh, n, m) <= lv[k].apply &&
                apply_mac_plan(r + m + 2, r, m, qr) && apply_pieces_bytes(qr, n, m) <= lv[k].apply)
                break;
            h = 0;
        }
        SBN4_INVARIANT(h && m <= qh.an && m <= qr.an && qh.an <= M.cap && qr.an <= M.cap,
                       "gcd: an application by pieces within its level's room");
        frame_scope scope(e.stack);
        limb *X = e.stack.take<limb>(w), *Y = e.stack.take<limb>(w);
        exec_zero(e, X, w);
        exec_zero(e, Y, w);
        // The pieces of one plan (the full ones, then the last): its tables once.
        auto run = [&](const ntt48_plan &q, size_t o0, size_t o1) {
            const size_t c = ntt48_ring_limbs(q), l = q.bn;
            frame_scope piece(e.stack);
            frame tf(e.stack.take(q.table_bytes), q.table_bytes);
            const team_view tv = mac_team(q);
            const void *tables = ntt48_prepare(q, tf, tv);
            void *sa = e.stack.take(ntt48_spectrum_bytes(q)), *sb = e.stack.take(ntt48_spectrum_bytes(q));
            void *work = e.stack.take(q.work_bytes, sbn4::algo::max<uint64_t>(q.work_alignment, 64));
            limb *T = e.stack.take<limb>(c);
            limb *t0 = e.stack.take<limb>(q.an), *t1 = e.stack.take<limb>(q.an);
            complement_on(e, t0, M.u[0][1], m);
            complement_on(e, t1, M.u[1][0], m);
            std::memset(t0 + m, 0, (q.an - m) * sizeof(limb));
            std::memset(t1 + m, 0, (q.an - m) * sizeof(limb));
            SBN4_INVARIANT(l + m + 2 <= c, "gcd: a piece's sums within its ring");
            for (size_t o = o0; o < o1; o += l) {
                forward_mac2(q, tables, sa, a + o, sb, b + o, T, M.u[1][1], t0, work, tv);
                SBN4_INVARIANT(zero(T + l + m + 1, c - l - m - 1), "gcd: a piece's sum exact");
                limb cy = add_on(e, X + o, w - o, T, l + m + 1);
                ntt48_mac(q, tables, T, M.u[0][0], sb, t1, sa, work, tv);
                SBN4_INVARIANT(zero(T + l + m + 1, c - l - m - 1), "gcd: a piece's sum exact");
                cy |= add_on(e, Y + o, w - o, T, l + m + 1);
                SBN4_INVARIANT(!cy, "gcd: the pieces' sums within the pair's");
            }
        };
        run(qh, 0, n - r);
        run(qr, n - r, n);
        // X + b - b B^m and Y + a - a B^m: nonnegative, the reduced pair (a, b read last here).
        limb cy = add_on(e, X, w, b, n);
        cy |= sub_on(e, X + m, w - m, b, n);
        cy |= add_on(e, Y, w, a, n);
        cy |= sub_on(e, Y + m, w - m, a, n);
        SBN4_INVARIANT(!cy && norm(X, w) <= nn && norm(Y, w) <= nn, "gcd: an applied pair within its bound");
        exec_copy(e, a, X, nn);
        exec_copy(e, b, Y, nn);
        while (nn && !(a[nn - 1] | b[nn - 1])) --nn;
        SBN4_INVARIANT(nn, "gcd: an applied pair nonzero");
        return nn;
    }
};
