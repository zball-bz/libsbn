// SPDX-License-Identifier: LGPL-3.0-or-later
// The measured tuning tables (contract 05, plan/tuning.hpp): the default was measured by this
// build's vocabulary (else re-run the tuner); it equals the committed blob it was generated
// from; a blob round-trips through serialize, check and install; the route's u32 key tables
// (groups of three) equal the linear reference at every total to 2^18 and at sampled totals to
// 2^40, and so does the u64 vector query on the same intervals (kept for larger paths); so do
// the short-product tables (k to 2^18); damaged, foreign, truncated, misaligned blobs, a too-small
// tables frame, a u52 low-kernel entry past its range and a Mulders beta outside 50..95 are refused. The width
// routes (tuning::mul_w / sqr_w) round-trip and query the same, start at team_min_total, end in NTT48, and route_mul
// at a width takes them from their first total (below it, and where a width has none, the serial route).
#include "core/u52.hpp"
#include "gen/tuning_default.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "support/gate.hpp"
#include <cstring>
#include <utility>
#include <vector>

namespace {

using sbn4::plan::tune_entry;
using sbn4::plan::tune_route;

bool same(const tune_entry &x, const tune_entry &y) { return !std::memcmp(&x, &y, sizeof x); }

// The middle product's routes: present alike, both short-side tables (version 11) the same at every longer side.
void check_mulmid(const char *what, const sbn4::plan::tuning &d, const sbn4::plan::tuning &x) {
    for (int i = 0; i < 5; ++i) {
        const auto &dm = i ? d.mulmid_w[i - 1] : d.mulmid, &xm = i ? x.mulmid_w[i - 1] : x.mulmid;
        CHECK_MSG(dm.key.count == xm.key.count, "%s: mulmid slot %d", what, i);
        if (!dm.key.count || !xm.key.count) continue;
        for (uint64_t L = 1; L <= (uint64_t(1) << 20); L += 1 + L / 61)
            CHECK_MSG(sbn4::plan::query(dm.short_side, L) == sbn4::plan::query(xm.short_side, L) &&
                          sbn4::plan::query(dm.short_window, L) == sbn4::plan::query(xm.short_window, L),
                      "%s: mulmid slot %d short sides at %llu", what, i, (unsigned long long)L);
    }
}

template <class K, class T, class Eq>
bool agree(const sbn4::plan::key_table<K, T> &d, const sbn4::plan::key_table<K, T> &x, uint64_t k, Eq eq) {
    const T &v = sbn4::plan::query(d, k);
    return eq(v, sbn4::plan::query_scalar(d, k)) && eq(v, sbn4::plan::query(x, k));
}

void check_route(const char *name, const tune_route &d, const tune_route &x) {
    CHECK_MSG(d.first_total == x.first_total && d.total.count == x.total.count && d.short_side.count == x.short_side.count,
              "%s header", name);
    auto eq_e = [](const tune_entry &a, const tune_entry &b) { return same(a, b); };
    auto eq_u = [](uint32_t a, uint32_t b) { return a == b; };
    for (uint64_t t = 8; t <= (uint64_t(1) << 18); ++t)
        if (!agree(d.total, x.total, t, eq_e) || !agree(d.short_side, x.short_side, t, eq_u)) {
            CHECK_MSG(false, "%s query at %llu", name, (unsigned long long)t);
            return;
        }
    for (uint64_t t = (uint64_t(1) << 18); t < (uint64_t(1) << 62); t += 1 + t / 61)
        if (!agree(d.total, x.total, t, eq_e) || !agree(d.short_side, x.short_side, t, eq_u)) {
            CHECK_MSG(false, "%s query at %llu", name, (unsigned long long)t);
            return;
        }
}

void check_low(const char *name, const sbn4::plan::mullo_table &d, const sbn4::plan::mullo_table &x) {
    CHECK_MSG(d.count == x.count && d.offset == x.offset, "%s header", name);
    auto eq = [](const sbn4::plan::mullo_entry &a, const sbn4::plan::mullo_entry &b) { return !std::memcmp(&a, &b, sizeof a); };
    for (uint64_t k = 1; k <= (uint64_t(1) << 18); ++k)
        if (!agree(d, x, k, eq)) {
            CHECK_MSG(false, "%s query at %llu", name, (unsigned long long)k);
            return;
        }
}

// The u64 vector query on the same intervals: keys widened, 7 pad keys, the same index.
bool vector_agrees(const sbn4::plan::key_table<uint32_t, tune_entry> &d) {
    std::vector<uint64_t> key;
    for (uint32_t i = 0; i < d.count; ++i) key.push_back(d.key[i] == UINT32_MAX ? UINT64_MAX : d.key[i]);
    key.resize(d.count + sbn4::plan::key_pad<uint64_t>, UINT64_MAX);
    const sbn4::plan::key_table<uint64_t, tune_entry> w{d.offset, d.len, d.count, 8, 8, d.prefix, key.data(), d.data};
    for (uint64_t t = 8; t <= (uint64_t(1) << 18); ++t)
        if (!same(sbn4::plan::query(w, t), sbn4::plan::query(d, t))) return false;
    for (uint64_t t = (uint64_t(1) << 18); t < (uint64_t(1) << 62); t += 1 + t / 61)
        if (!same(sbn4::plan::query(w, t), sbn4::plan::query(d, t))) return false;
    return true;
}

}  // namespace

unsigned widths_present;

int main() {
    const double t0 = gate::seconds();
    const auto &def = sbn4::plan::default_tuning();
    CHECK_MSG(def.vocabulary == sbn4::plan::tuning_vocabulary(),
              "default tuning measured with another vocabulary (%016llx, build %016llx): re-run the tuner",
              (unsigned long long)def.vocabulary, (unsigned long long)sbn4::plan::tuning_vocabulary());
    CHECK_MSG(vector_agrees(def.mul.total) && vector_agrees(def.sqr.total), "u64 vector query differs");
    // Round trip: serialize, check, install; the lookups agree everywhere.
    const size_t n = sbn4::plan::tuning_serialize(def, "tuning_gate", nullptr, 0);
    std::vector<uint64_t> blob((n + 7) / 8), mem(1 << 16);   // 512 KiB of tables frame
    CHECK(sbn4::plan::tuning_serialize(def, "tuning_gate", blob.data(), n) == n);
    size_t need = 0;
    const sbn4::status cs = sbn4::plan::tuning_check(blob.data(), n, need);
    CHECK_MSG(cs.ok(), "default blob refused (code %u)", unsigned(cs.c));
    sbn4::frame tables(mem.data(), mem.size() * 8);
    const sbn4::plan::tuning *t = nullptr;
    CHECK(sbn4::plan::tuning_install(tables, blob.data(), n, t).ok() && t);
    if (t) {
        check_route("mul", def.mul, t->mul);
        check_route("sqr", def.sqr, t->sqr);
        check_low("mullo", def.mullo, t->mullo);
        check_low("sqrlo", def.sqrlo, t->sqrlo);
        check_mulmid("mulmid", def, *t);
        for (int i = 0; i < 3; ++i) {
            CHECK(def.mul_w[i].total.count == t->mul_w[i].total.count && def.sqr_w[i].total.count == t->sqr_w[i].total.count);
            if (def.mul_w[i].total.count && t->mul_w[i].total.count) check_route("mul_w", def.mul_w[i], t->mul_w[i]);
            if (def.sqr_w[i].total.count && t->sqr_w[i].total.count) check_route("sqr_w", def.sqr_w[i], t->sqr_w[i]);
        }
    }
    // Width routes: from team_min_total, the open end NTT48; route_mul at a width follows them from there.
    for (unsigned w : sbn4::plan::tune_widths) {
        const int i = sbn4::plan::tune_width_index(w);
        for (const auto *r : {&def.mul_w[i], &def.sqr_w[i]}) {
            if (!r->total.count) continue;
            ++widths_present;
            const bool sq = r == &def.sqr_w[i];
            CHECK(r->first_total == sbn4::plan::team_min_total && r->total.key[r->total.count - 1] == UINT32_MAX &&
                  sbn4::plan::tune_tier(r->total.data[r->total.count - 1].tier) == sbn4::plan::tune_tier::ntt48);
            for (uint64_t total = 512; total <= 140000; total += 1 + total / 37) {
                const size_t an = total - total / 2, bn = sq ? an : total / 2;
                const auto &route = total >= r->first_total ? *r : (sq ? def.sqr : def.mul);
                sbn4::core::pq16_shape s{}, ref{};
                const auto got = sbn4::plan::route_mul(an, bn, sq, def, &s, w);
                const auto &e = sbn4::plan::query(route.total, an + bn);
                const auto want = sbn4::plan::route_mul(an, bn, sq, def, &ref, 1);
                if (total < r->first_total) CHECK(got == want && !std::memcmp(&s, &ref, sizeof s));
                else if (an + bn >= route.first_total && bn > sbn4::plan::tune_short(route, an) &&
                         sbn4::plan::tune_tier(e.tier) == sbn4::plan::tune_tier::pq16)
                    CHECK_MSG(got == sbn4::plan::mul_tier::pq16 && s.nfull == e.nfull, "w%u %zu", w, total);
            }
        }
    }
    // The committed blob the default was generated from loads and gives the same tables.
    if (*sbn4::gen::tuning_source) {
        sbn4::frame tables2(mem.data(), mem.size() * 8);
        std::vector<uint64_t> scratch_mem(1 << 17);
        sbn4::frame scratch(scratch_mem.data(), scratch_mem.size() * 8);
        const sbn4::plan::tuning *c = nullptr;
        const sbn4::status ls = sbn4::plan::tuning_load(tables2, scratch, sbn4::gen::tuning_source, c);
        CHECK_MSG(ls.ok() && c, "%s: load refused (code %u)", sbn4::gen::tuning_source, unsigned(ls.c));
        if (c) {
            check_route("mul (committed blob)", def.mul, c->mul);
            check_route("sqr (committed blob)", def.sqr, c->sqr);
            check_low("mullo (committed blob)", def.mullo, c->mullo);
            check_low("sqrlo (committed blob)", def.sqrlo, c->sqrlo);
            check_mulmid("mulmid (committed blob)", def, *c);
            for (int i = 0; i < 3; ++i) {
                CHECK(def.mul_w[i].total.count == c->mul_w[i].total.count);
                if (def.mul_w[i].total.count) check_route("mul_w (committed blob)", def.mul_w[i], c->mul_w[i]);
                if (def.sqr_w[i].total.count) check_route("sqr_w (committed blob)", def.sqr_w[i], c->sqr_w[i]);
            }
        }
    }
    // Refusals.
    std::vector<uint64_t> bad(blob);
    uint8_t *b = reinterpret_cast<uint8_t *>(bad.data());
    for (size_t at : {size_t(0), size_t(9), size_t(40), size_t(134), size_t(140), n / 2, n - 1}) {
        b[at] ^= 0x10;
        CHECK_MSG(sbn4::plan::tuning_check(bad.data(), n, need).c == sbn4::code::integrity, "flip at %zu", at);
        b[at] ^= 0x10;
    }
    CHECK(sbn4::plan::tuning_check(bad.data(), n - 8, need).c == sbn4::code::integrity);
    CHECK(sbn4::plan::tuning_check(b + 1, n, need).c == sbn4::code::integrity);
    {   // another build's vocabulary: unsupported (the checksum made valid again)
        sbn4::plan::tuning other = def;
        other.vocabulary ^= 1;
        std::vector<uint64_t> ob((n + 7) / 8);
        sbn4::plan::tuning_serialize(other, "other", ob.data(), n);
        CHECK(sbn4::plan::tuning_check(ob.data(), n, need).c == sbn4::code::unsupported);
    }
    {   // the u52 low kernel up to the open end, a Mulders beta of 99: refused (integrity)
        const uint16_t prefix[1] = {0};
        const uint32_t key[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
        const sbn4::plan::mullo_entry u52_open[1] = {{uint8_t(sbn4::plan::mullo_method::u52), 0, {0, 0}}};
        const sbn4::plan::mullo_entry beta99[1] = {{uint8_t(sbn4::plan::mullo_method::mulders), 99, {0, 0}}};
        for (const auto *e : {u52_open, beta99}) {
            sbn4::plan::tuning bad_lo = def;
            (e == u52_open ? bad_lo.mullo : bad_lo.sqrlo) = {24, 1, 1, 4, 4, prefix, key, e};
            const size_t m = sbn4::plan::tuning_serialize(bad_lo, "bad", nullptr, 0);
            std::vector<uint64_t> bb((m + 7) / 8);
            sbn4::plan::tuning_serialize(bad_lo, "bad", bb.data(), m);
            CHECK(sbn4::plan::tuning_check(bb.data(), m, need).c == sbn4::code::integrity);
        }
    }
    {   // middle-product entry widths (version 9): an NTT48 entry may run on a narrower class width, nothing else may
        using sbn4::plan::mulmid_tune_tier;
        auto verdict = [&](unsigned slot, bool ntt, uint16_t width) {
            sbn4::plan::tuning m = def;
            sbn4::plan::mulmid_route &r = m.mulmid_w[slot];
            if (!r.key.count) return -1;
            std::vector<sbn4::plan::mulmid_entry> data(r.key.data, r.key.data + r.key.count);
            size_t at = data.size();
            for (size_t i = 0; i < data.size() && at == data.size(); ++i) {
                const auto t = mulmid_tune_tier(data[i].tier);
                const bool is_ntt = t == mulmid_tune_tier::ntt48_ring || t == mulmid_tune_tier::ntt48_middle ||
                                    t == mulmid_tune_tier::ntt48_middle_bailey;
                if (is_ntt == ntt && t != mulmid_tune_tier::small) at = i;
            }
            if (at == data.size()) return -1;
            data[at].width = width;
            r.key.data = data.data();
            const size_t k = sbn4::plan::tuning_serialize(m, "widths", nullptr, 0);
            std::vector<uint64_t> wb((k + 7) / 8);
            sbn4::plan::tuning_serialize(m, "widths", wb.data(), k);
            return int(sbn4::plan::tuning_check(wb.data(), k, need).c);
        };
        const int ok = int(sbn4::code::ok), integrity = int(sbn4::code::integrity);
        int v = verdict(3, true, 8);   // W16 class, NTT48 on 8: runs
        CHECK_MSG(v == -1 || v == ok, "W16 NTT48 entry on 8 ranks refused (%d)", v);
        v = verdict(3, true, 16);      // its own width named: refused
        CHECK_MSG(v == -1 || v == integrity, "W16 NTT48 entry on 16 accepted (%d)", v);
        v = verdict(3, true, 3);       // not a class width
        CHECK_MSG(v == -1 || v == integrity, "W16 NTT48 entry on 3 accepted (%d)", v);
        v = verdict(2, true, 8);       // W8 class, width 8: refused
        CHECK_MSG(v == -1 || v == integrity, "W8 NTT48 entry on 8 accepted (%d)", v);
        v = verdict(3, false, 8);      // a PQ16 or full entry with a width: refused
        CHECK_MSG(v == -1 || v == integrity, "W16 non-NTT48 entry with a width accepted (%d)", v);
    }
    {   // the unbalanced routes (versions 12, 13): a table round-trips in every slot, its further ratio bands too; bad
        // entries are refused; a version 12 blob reads as rows of one band
        using sbn4::plan::unbal_entry;
        using sbn4::plan::unbal_kernel;
        static const uint16_t prefix[1] = {0};
        static const uint32_t key[5] = {300, 5000, UINT32_MAX, UINT32_MAX, UINT32_MAX};
        static unbal_entry good[3] = {{64, uint8_t(unbal_kernel::u52), 8, 0, 0}, {48, uint8_t(unbal_kernel::pq16), 4, 1, 2},
                                      {UINT32_MAX, uint8_t(unbal_kernel::none), 1, 0, 0}};
        static const uint16_t more_at[3] = {0, 0, 2};
        static unbal_entry more[2] = {{96, uint8_t(unbal_kernel::none), 1, 0, 0}, {160, uint8_t(unbal_kernel::pq16), 8, 1, 0}};
        // key_class(8) holds every key here: one prefix class, three intervals
        auto with = [&](const unbal_entry *e, unsigned slot, const unbal_entry *x, uint32_t nx) {
            sbn4::plan::tuning m = def;
            const sbn4::plan::unbal_table t{{uint16_t(sbn4::plan::key_class(8)), 1, 3, 4, 8, prefix, key, e}, more_at, x, nx};
            (slot ? m.unbal_w[slot - 1] : m.unbal) = t;
            return m;
        };
        auto bytes_of = [&](const sbn4::plan::tuning &m) {
            const size_t k = sbn4::plan::tuning_serialize(m, "unbal", nullptr, 0);
            std::vector<uint64_t> ub((k + 7) / 8);
            sbn4::plan::tuning_serialize(m, "unbal", ub.data(), k);
            return std::make_pair(ub, k);
        };
        // an older version of a blob: its last `drop` bytes and `routes` routes gone, version, size, checksum patched
        auto as_version = [](std::vector<uint64_t> &b, size_t &k, uint32_t version, size_t drop, uint32_t less) {
            uint8_t *p = reinterpret_cast<uint8_t *>(b.data());
            uint32_t routes = 0;
            k -= drop;
            std::memcpy(p + 8, &version, 4);
            std::memcpy(p + 12, &k, 4);
            std::memcpy(&routes, p + 96, 4);
            routes -= less;
            std::memcpy(p + 96, &routes, 4);
            uint64_t h = 0xcbf29ce484222325ull;
            for (size_t i = 0; i < k; ++i) h = (h ^ (i >= 24 && i < 32 ? 0 : p[i])) * 0x100000001b3ull;   // FNV-1a, checksum 0
            std::memcpy(p + 24, &h, 8);
        };
        auto same_routes = [&](const sbn4::plan::unbal_table &x, const sbn4::plan::unbal_table &y) {
            for (uint64_t bn : {3u, 300u, 301u, 4000u, 5000u, 5001u, 1000000u})
                for (uint64_t an : {2 * bn, 3 * bn, 6 * bn - 1, 6 * bn, 9 * bn, 10 * bn, 11 * bn, 1000 * bn}) {
                    const unbal_entry *p = sbn4::plan::unbal_band(x, an, bn), *q = sbn4::plan::unbal_band(y, an, bn);
                    if (!p != !q || (p && std::memcmp(p, q, sizeof *p))) return false;
                }
            return true;
        };
        {   // the bands as written: 4000 x 300 .. 5000: in chunks of 4 bn from 3, by the total from 6, chunks of 8 bn from 10
            const sbn4::plan::tuning m = with(good, 0, more, 2);
            const unbal_entry *b3 = sbn4::plan::unbal_band(m.unbal, 3 * 4000, 4000), *b6 = sbn4::plan::unbal_band(m.unbal, 6 * 4000, 4000),
                              *b10 = sbn4::plan::unbal_band(m.unbal, 10 * 4000, 4000), *b2 = sbn4::plan::unbal_band(m.unbal, 2 * 4000, 4000);
            CHECK(!b2 && b3 && b3->m == 4 && !b6 && b10 && b10->m == 8 && b10->team == 1);
            CHECK(!sbn4::plan::unbal_band(m.unbal, 1000000, 6000));
        }
        for (unsigned slot = 0; slot < 5; ++slot) {
            const sbn4::plan::tuning m = with(good, slot, more, 2);
            auto [ub, k] = bytes_of(m);
            std::vector<uint64_t> um(1 << 16);
            sbn4::frame tf(um.data(), um.size() * 8);
            const sbn4::plan::tuning *u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tf, ub.data(), k, u).ok() && u, "unbal slot %u refused", slot);
            if (!u) continue;
            const auto &tt = slot ? u->unbal_w[slot - 1] : u->unbal;
            CHECK_MSG(tt.nmore == 2 && same_routes(tt, slot ? m.unbal_w[slot - 1] : m.unbal), "unbal slot %u", slot);
        }
        {   // version 12 (no bands): the same blob with the version and checksum patched reads as one band per row
            static unbal_entry one_band[3];
            std::memcpy(one_band, good, sizeof good);
            one_band[1].more = 0;
            sbn4::plan::tuning m = with(one_band, 0, nullptr, 0);
            m.bcost = {};
            for (auto &w : m.bcost_w) w = {};
            auto [ub, k] = bytes_of(m);
            as_version(ub, k, 12, 5 * 16, 5);   // the five cost records (absent: 16 zero bytes each)
            std::vector<uint64_t> um(1 << 16);
            sbn4::frame tf(um.data(), um.size() * 8);
            const sbn4::plan::tuning *u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tf, ub.data(), k, u).ok() && u && u->unbal.nmore == 0 && same_routes(u->unbal, m.unbal),
                      "a version 12 unbalanced route");
        }
        if (def.bcost.nshape) {   // the cost planner's tables (version 14) round-trip; a bad index is refused
            auto [cb, k] = bytes_of(def);
            std::vector<uint64_t> um(1 << 17);
            sbn4::frame tf(um.data(), um.size() * 8);
            const sbn4::plan::tuning *u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tf, cb.data(), k, u).ok() && u && u->bcost.nshape == def.bcost.nshape &&
                          !std::memcmp(u->bcost.shape, def.bcost.shape, def.bcost.nshape * sizeof(*def.bcost.shape)) &&
                          u->bcost.total.count == def.bcost.total.count && u->bcost.frontier.count == def.bcost.frontier.count,
                      "the cost planner's tables");
            sbn4::plan::tuning m = def;
            static sbn4::plan::blocked_frontier fr[1024];
            std::memcpy(fr, def.bcost.frontier.data, def.bcost.frontier.count * sizeof(fr[0]));
            fr[0].shape[0] = 250;   // no such shape
            m.bcost.frontier.data = fr;
            auto [bb, kb] = bytes_of(m);
            CHECK(sbn4::plan::tuning_check(bb.data(), kb, need).c == sbn4::code::integrity);
        }
        if (def.bcost.nshape && def.bcost.fold) {   // the folded chunks (version 15) round-trip; a bad fold holder is refused
            const auto &d = def.bcost;
            auto [cb, k] = bytes_of(def);
            std::vector<uint64_t> um(1 << 17);
            sbn4::frame tf(um.data(), um.size() * 8);
            const sbn4::plan::tuning *u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tf, cb.data(), k, u).ok() && u && u->bcost.fold &&
                          !std::memcmp(u->bcost.fold, d.fold, d.nshape * sizeof(*d.fold)) &&
                          u->bcost.fold_holder.count == d.fold_holder.count && u->bcost.mullo.count == d.mullo.count &&
                          !std::memcmp(u->bcost.mullo.data, d.mullo.data, d.mullo.count * sizeof(*d.mullo.data)),
                      "the folded chunks' tables");
            unsigned unfolded = d.nshape;   // a shape without folds as a fold holder
            for (unsigned i = 0; i < d.nshape && unfolded == d.nshape; ++i)
                if (!d.fold[i].base_ns) unfolded = i;
            sbn4::plan::tuning m = def;
            static uint32_t gh[4096];
            std::memcpy(gh, d.fold_holder.data, d.fold_holder.count * sizeof(gh[0]));
            for (unsigned i = 0; i < d.fold_holder.count; ++i)
                if (gh[i] != 0xffffffffu) {
                    gh[i] = unfolded;
                    break;
                }
            m.bcost.fold_holder.data = gh;
            auto [bb, kb] = bytes_of(m);
            CHECK(unfolded < d.nshape && sbn4::plan::tuning_check(bb.data(), kb, need).c == sbn4::code::integrity);
            // version 14 (no folds): the blob of the tables without them, its fold and NTT48 records dropped from the end
            m = def;
            m.bcost.fold = nullptr;
            m.bcost.ntt = nullptr;
            for (auto &w : m.bcost_w) w = {};
            auto [vb, kv] = bytes_of(m);
            // the fold costs, three one-interval tables, the rows' record, the team records
            as_version(vb, kv, 14, 16 * size_t(d.nshape) + 2 * 40 + 8 + 40 + 4 * 16, 4);
            sbn4::frame tv(um.data(), um.size() * 8);
            u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tv, vb.data(), kv, u).ok() && u && !u->bcost.fold &&
                          u->bcost.nshape == d.nshape && !std::memcmp(u->bcost.shape, d.shape, d.nshape * sizeof(*d.shape)),
                      "a version 14 cost record");
        }
        if (def.bcost.nshape && def.bcost.ntt) {   // the NTT48 rows (version 16) round-trip; a bad row index is refused
            const auto &d = def.bcost;
            auto [cb, k] = bytes_of(def);
            std::vector<uint64_t> um(1 << 17);
            sbn4::frame tf(um.data(), um.size() * 8);
            const sbn4::plan::tuning *u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tf, cb.data(), k, u).ok() && u && u->bcost.ntt && u->bcost.nntt == d.nntt &&
                          !std::memcmp(u->bcost.ntt, d.ntt, d.nntt * sizeof(*d.ntt)) && u->bcost.ntt_row.count == d.ntt_row.count,
                      "the NTT48 rows");
            sbn4::plan::tuning m = def;
            static uint32_t rr[256];
            std::memcpy(rr, d.ntt_row.data, d.ntt_row.count * sizeof(rr[0]));
            rr[d.ntt_row.count - 1] = d.nntt;   // past the rows
            m.bcost.ntt_row.data = rr;
            auto [bb, kb] = bytes_of(m);
            CHECK(sbn4::plan::tuning_check(bb.data(), kb, need).c == sbn4::code::integrity);
            // version 15 (no rows): the rows' record and table dropped from the end
            m = def;
            m.bcost.ntt = nullptr;
            for (auto &w : m.bcost_w) w = {};
            auto [vb, kv] = bytes_of(m);
            as_version(vb, kv, 15, 8 + 40 + 4 * 16, 4);
            sbn4::frame tv(um.data(), um.size() * 8);
            u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tv, vb.data(), kv, u).ok() && u && !u->bcost.ntt && u->bcost.fold,
                      "a version 15 cost record");
            // version 16 (no team costs)
            m = def;
            for (auto &w : m.bcost_w) w = {};
            auto [wb, kw] = bytes_of(m);
            as_version(wb, kw, 16, 4 * 16, 4);
            sbn4::frame tw(um.data(), um.size() * 8);
            u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tw, wb.data(), kw, u).ok() && u && u->bcost.ntt && !u->bcost_w[0].shape,
                      "a version 16 cost record");
        }
        for (unsigned w = 0; w < 4; ++w) {   // the team widths' costs (version 17) round-trip; a bad holder is refused
            const auto &t = def.bcost_w[w];
            if (!t.shape) continue;
            auto [cb, k] = bytes_of(def);
            std::vector<uint64_t> um(1 << 17);
            sbn4::frame tf(um.data(), um.size() * 8);
            const sbn4::plan::tuning *u = nullptr;
            CHECK_MSG(sbn4::plan::tuning_install(tf, cb.data(), k, u).ok() && u && u->bcost_w[w].shape &&
                          u->bcost_w[w].width == t.width &&
                          !std::memcmp(u->bcost_w[w].shape, t.shape, def.bcost.nshape * sizeof(*t.shape)) &&
                          u->bcost_w[w].total.count == t.total.count,
                      "the width %u costs", t.width);
            unsigned unsplit = def.bcost.nshape;   // a shape not measured split, as a split holder
            for (unsigned i = 0; i < def.bcost.nshape && unsplit == def.bcost.nshape; ++i)
                if (!t.shape[i].split_ns) unsplit = i;
            static uint32_t sh[4096];
            std::memcpy(sh, t.split_holder.data, t.split_holder.count * sizeof(sh[0]));
            for (unsigned i = 0; i < t.split_holder.count; ++i)
                if (sh[i] != 0xffffffffu) {
                    sh[i] = unsplit;
                    break;
                }
            sbn4::plan::tuning m = def;
            m.bcost_w[w].split_holder.data = sh;
            auto [bb, kb] = bytes_of(m);
            CHECK(unsplit < def.bcost.nshape && sbn4::plan::tuning_check(bb.data(), kb, need).c == sbn4::code::integrity);
        }
        static unbal_entry bad[4][3];
        for (auto &b : bad) std::memcpy(b, good, sizeof good);
        bad[0][0].ratio16 = 31;                              // a ratio below 2
        bad[1][1].kernel = 9;                                // no such kernel
        bad[2][0].kernel = uint8_t(unbal_kernel::ntt48);    // NTT48 with m 8 fine; m 1 is not:
        bad[2][0].m = 1;
        bad[3][1].team = 2;                                  // no such team mode
        auto refused = [&](const sbn4::plan::tuning &m) {
            auto [bb, k] = bytes_of(m);
            return sbn4::plan::tuning_check(bb.data(), k, need).c == sbn4::code::integrity;
        };
        for (auto &b : bad) CHECK(refused(with(b, 0, more, 2)));
        {   // u52 past its range: the interval's last bn 5000 > 2048
            static unbal_entry u52_long[3];
            std::memcpy(u52_long, good, sizeof good);
            u52_long[1].kernel = uint8_t(unbal_kernel::u52);
            CHECK(refused(with(u52_long, 0, more, 2)));
        }
        {   // bad further bands: not ascending, a ratio at the first band's, a band count past the array, a band's own count
            static unbal_entry x[4][2];
            for (auto &b : x) std::memcpy(b, more, sizeof more);
            x[0][1].ratio16 = 96;
            x[1][0].ratio16 = 48;
            x[2][1].more = 1;
            x[3][1].kernel = 9;
            for (auto &b : x) CHECK(refused(with(good, 0, b, 2)));
            static unbal_entry long_row[3];
            std::memcpy(long_row, good, sizeof good);
            long_row[1].more = 3;
            CHECK(refused(with(long_row, 0, more, 2)));
            static unbal_entry first_none[3];   // a first band of the route by the total
            std::memcpy(first_none, good, sizeof good);
            first_none[1].kernel = uint8_t(unbal_kernel::none);
            CHECK(refused(with(first_none, 0, more, 2)));
        }
    }
    {   // a frame too small: insufficient with the needed bytes
        uint64_t little[8];
        sbn4::frame small(little, sizeof little);
        const sbn4::plan::tuning *u = nullptr;
        const sbn4::status s = sbn4::plan::tuning_install(small, blob.data(), n, u);
        CHECK(s.c == sbn4::code::insufficient && s.needed == need && !u);
    }
    std::printf("tuning_gate: %u + %u intervals, %u width routes, blob %zu bytes, %.2f s\n", unsigned(def.mul.total.count),
                unsigned(def.sqr.total.count), widths_present, n, gate::seconds() - t0);
    return gate::finish("tuning_gate");
}
