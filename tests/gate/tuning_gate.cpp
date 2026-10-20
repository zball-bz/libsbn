// SPDX-License-Identifier: LGPL-3.0-or-later
// The measured tuning tables (contract 05, plan/tuning.hpp): the default was measured by this
// build's vocabulary (else re-run the tuner); it equals the committed blob it was generated
// from; a blob round-trips through serialize, check and install; the key tables' vector query
// equals the scalar reference at every total to 2^18 and at sampled totals to 2^40 (and every
// longer side for the short bounds); damaged, foreign, truncated, misaligned blobs and a
// too-small tables frame are refused.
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

template <class T, class Eq> bool agree(const sbn4::plan::key_table<T> &d, const sbn4::plan::key_table<T> &x, uint64_t k, Eq eq) {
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
    for (uint64_t t = (uint64_t(1) << 18); t < (uint64_t(1) << 40); t += 1 + t / 61)
        if (!agree(d.total, x.total, t, eq_e) || !agree(d.short_side, x.short_side, t, eq_u)) {
            CHECK_MSG(false, "%s query at %llu", name, (unsigned long long)t);
            return;
        }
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
