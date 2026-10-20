// SPDX-License-Identifier: LGPL-3.0-or-later
// The measured tuning tables (contract 05, plan/tuning.hpp): the default was measured by this
// build's vocabulary (else re-run the tuner); it equals the committed blob it was generated
// from; a blob round-trips through serialize, check and install; the route's u32 key tables
// (groups of three) equal the linear reference at every total to 2^18 and at sampled totals to
// 2^40, and so does the u64 vector query on the same intervals (kept for larger paths); so do
// the short-product tables (k to 2^18); damaged, foreign, truncated, misaligned blobs, a too-small
// tables frame, a u52 low-kernel entry past its range and a Mulders beta outside 50..95 are refused.
#include "core/u52.hpp"
#include "gen/tuning_default.hpp"
#include "plan/mul.hpp"
#include "plan/tuning.hpp"
#include "support/gate.hpp"
#include <cstring>
#include <vector>

namespace {

using sbn4::plan::tune_entry;
using sbn4::plan::tune_route;

bool same(const tune_entry &x, const tune_entry &y) { return !std::memcmp(&x, &y, sizeof x); }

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
    {   // a frame too small: insufficient with the needed bytes
        uint64_t little[8];
        sbn4::frame small(little, sizeof little);
        const sbn4::plan::tuning *u = nullptr;
        const sbn4::status s = sbn4::plan::tuning_install(small, blob.data(), n, u);
        CHECK(s.c == sbn4::code::insufficient && s.needed == need && !u);
    }
    std::printf("tuning_gate: %u + %u intervals, blob %zu bytes, %.2f s\n", unsigned(def.mul.total.count),
                unsigned(def.sqr.total.count), n, gate::seconds() - t0);
    return gate::finish("tuning_gate");
}
