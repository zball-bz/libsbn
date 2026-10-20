// SPDX-License-Identifier: LGPL-3.0-or-later
// The measured tuning tables (contract 05, plan/tuning.hpp): the default was measured by this
// build's vocabulary (else re-run the tuner); it equals the committed blob it was generated
// from; a blob round-trips through serialize, check and install; the two-level lookup equals a
// linear search at every total; every PQ16 entry runs every split of its interval; damaged,
// foreign, truncated, misaligned blobs and a too-small tables frame are refused.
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

const tune_entry &linear(const tune_route &r, uint64_t t) {
    uint32_t i = 0;
    while (r.last[i] < t) ++i;
    return r.entry[i];
}

void check_route(const char *name, const tune_route &d, const tune_route &x) {
    CHECK_MSG(d.first_total == x.first_total && d.count == x.count && d.short_count == x.short_count, "%s header", name);
    for (uint64_t t = d.first_total; t <= (uint64_t(1) << 18); ++t) {
        const tune_entry &e = sbn4::plan::tune_lookup(d, t);
        if (!same(e, linear(d, t)) || !same(e, sbn4::plan::tune_lookup(x, t))) {
            CHECK_MSG(false, "%s lookup at total %llu", name, (unsigned long long)t);
            return;
        }
    }
    for (unsigned k = 18; k < 40; ++k) {   // past the classes: the last interval
        const uint64_t t = (uint64_t(1) << k) + 12345;
        CHECK_MSG(same(sbn4::plan::tune_lookup(d, t), linear(d, t)), "%s lookup at 2^%u", name, k);
    }
    for (uint64_t a = 128; a < (uint64_t(1) << 30); a += 1 + a / 7)
        CHECK(sbn4::plan::tune_short(d, a) == sbn4::plan::tune_short(x, a));
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    const auto &def = sbn4::plan::default_tuning();
    CHECK_MSG(def.vocabulary == sbn4::plan::tuning_vocabulary(),
              "default tuning measured with another vocabulary (%016llx, build %016llx): re-run the tuner",
              (unsigned long long)def.vocabulary, (unsigned long long)sbn4::plan::tuning_vocabulary());
    // Round trip: serialize, check, install; the lookups agree everywhere.
    const size_t n = sbn4::plan::tuning_serialize(def, "tuning_gate", nullptr, 0);
    std::vector<uint64_t> blob((n + 7) / 8), mem(1 << 16);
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
        }
    }
    // Refusals.
    std::vector<uint64_t> bad(blob);
    uint8_t *b = reinterpret_cast<uint8_t *>(bad.data());
    for (size_t at : {size_t(0), size_t(9), size_t(40), size_t(130), n / 2, n - 1}) {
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
    {   // a frame too small: insufficient with the needed bytes
        uint64_t little[8];
        sbn4::frame small(little, sizeof little);
        const sbn4::plan::tuning *u = nullptr;
        const sbn4::status s = sbn4::plan::tuning_install(small, blob.data(), n, u);
        CHECK(s.c == sbn4::code::insufficient && s.needed == need && !u);
    }
    std::printf("tuning_gate: %u + %u intervals, blob %zu bytes, %.2f s\n", def.mul.count, def.sqr.count, n,
                gate::seconds() - t0);
    return gate::finish("tuning_gate");
}
