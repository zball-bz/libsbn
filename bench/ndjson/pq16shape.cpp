// SPDX-License-Identifier: LGPL-3.0-or-later
// NDJSON timer of every PQ16 candidate shape, for the measured shape rule (contract 05,
// tools/gen_pq16_rule.py). At each measured total an+bn (balanced split; squares n x n with
// n = ceil(total/2)) every shape any family gives there (supported and admitted) is timed as
// the service runs it: tables prepared into the stack, then mul_pq16. NTT48 (query, prepare,
// execute) is a candidate from total 8192, core::mul_u52 up to total 1536.
//   pq16shape run <lo> <hi>    time the measured totals in [lo, hi]
//   pq16shape segments [max]   per family, the runs of totals with the same shape (no timing)
//   pq16shape totals [max]     the measured totals (no timing)
//   pq16shape codec <lo> <hi>  the codec curves: mul n x n for n on the 1/16-octave grid 128..57344
//                              within [lo, hi]; per digit width 16..20, unsigned and balanced, per radix
//                              and recipe the smallest shape the code supports (admitted or not)
// Measured totals: the 1/16-octave grid from 256, and both ends of every family's run of one
// shape (so the rule's interpolation has a measured point at each end of every run).
// Mode hot: per total and op, every candidate is checked against the first candidate's output,
// calibrated to about 20 us per sample (at least one call), then 7 rounds over all candidates
// in rotated order; ns = median ns per call. Only libsbn4.a is linked.
#include "core/pq16.hpp"
#include "core/u52.hpp"
#include "plan/ntt48.hpp"
#include "region/region.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::core::pq16_family;
using sbn4::core::pq16_shape;
using sbn4::core::pq16::Recipe;

constexpr uint64_t first_total = 256, default_max = 114688;   // bal16 CT M7 229376 holds 114688
constexpr uint64_t ntt48_from = 8192, u52_to = 1536;

double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return 1e9 * double(t.tv_sec) + double(t.tv_nsec);
}

uint64_t state = 0x9e3779b97f4a7c15ull;
uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

// The candidate families of v3's search (tests/gate/pq16_envelope.cpp candidates()).
std::vector<pq16_family> families() {
    std::vector<pq16_family> f{pq16_family{true, 16, 0, 0}};
    for (uint8_t b = 16; b <= 20; ++b)
        for (uint8_t m : {1, 3, 5, 7})
            for (uint8_t v = 0; v <= 5; ++v) f.push_back(pq16_family{false, b, m, v});
    for (uint8_t m : {3, 5, 7}) {
        f.push_back(pq16_family{false, 16, m, 6});
        f.push_back(pq16_family{false, 16, m, 7});
    }
    return f;
}

std::string family_name(pq16_family f) {
    if (f.classic) return "classic";
    char s[32];
    std::snprintf(s, sizeof s, "%u.%u.%u", f.bits, f.radix, f.variant);
    return s;
}

std::string shape_name(pq16_shape s) {
    const char *r = s.recipe == Recipe::PfaPQ ? "pfa" : s.recipe == Recipe::CooleyTukeyPQ ? "ct" : "rac";
    char out[64];
    std::snprintf(out, sizeof out, "%s-%u%c-M%u-%u", r, s.bits, s.balanced ? 'b' : 'u', s.radix, s.nfull);
    return out;
}

using key = std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned, bool>;
key key_of(pq16_shape s) { return {s.nfull, s.radix, unsigned(s.recipe), s.bits, s.branch, s.balanced}; }

bool usable(pq16_shape s, size_t an, size_t bn) { return s.nfull && sbn4::core::pq16_supported(s, an, bn); }

// The measured totals up to max: the grid and both ends of every family's runs.
std::vector<uint64_t> totals(uint64_t max) {
    std::set<uint64_t> t;
    for (unsigned j = 0;; ++j) {
        const uint64_t x = uint64_t(std::llround(double(first_total) * std::exp2(j / 16.0)));
        if (x > max) break;
        t.insert(x);
    }
    t.insert(max);
    const auto fams = families();
    std::vector<key> prev(fams.size());
    for (uint64_t x = first_total; x <= max; ++x)
        for (size_t i = 0; i < fams.size(); ++i) {
            const pq16_shape s = sbn4::core::pq16_shape_of(fams[i], x - x / 2, x / 2);
            const key k = usable(s, x - x / 2, x / 2) ? key_of(s) : key{};
            if (k == prev[i]) continue;
            if (std::get<0>(k)) t.insert(x);
            if (std::get<0>(prev[i])) t.insert(x - 1);
            prev[i] = k;
        }
    return {t.begin(), t.end()};
}

void segments(uint64_t max) {
    const auto fams = families();
    for (const auto &f : fams) {
        std::string cur;
        uint64_t lo = 0;
        auto flush = [&](uint64_t hi) {
            if (!cur.empty())
                std::printf("{\"family\":\"%s\",\"lo\":%llu,\"hi\":%llu,\"shape\":\"%s\"}\n", family_name(f).c_str(),
                            (unsigned long long)lo, (unsigned long long)hi, cur.c_str());
        };
        for (uint64_t x = first_total; x <= max; ++x) {
            const pq16_shape s = sbn4::core::pq16_shape_of(f, x - x / 2, x / 2);
            const std::string n = usable(s, x - x / 2, x / 2) ? shape_name(s) : "";
            if (n == cur) continue;
            flush(x - 1);
            cur = n;
            lo = x;
        }
        flush(max);
    }
}

sbn4::region reg;
limb *A, *B, *R;   // 64-byte aligned (the NTT48 tier writes aligned output)
std::vector<limb> R0;

struct candidate {
    enum kind_t { pq16, ntt48, u52 };
    std::string name;
    kind_t kind;
    pq16_shape shape{};
    size_t k = 1;
    std::vector<double> reps;
    candidate(std::string n, kind_t c, pq16_shape s = {}) : name(std::move(n)), kind(c), shape(s) {}
};

void call(const candidate &c, size_t an, size_t bn, bool square) {
    const limb *a = A, *b = square ? A : B;
    sbn4::frame &stack = reg.stack();
    sbn4::frame_scope scope(stack);
    if (c.kind == candidate::u52) return sbn4::core::mul_u52(R, a, an, b, bn);
    if (c.kind == candidate::ntt48) {
        sbn4::plan::ntt48_limits limits;
        const size_t room = stack.room(64), slack = (size_t(2) << 20) + 64;
        limits.memory_bytes = room > slack ? room - slack : 1;
        sbn4::plan::ntt48_plan p;
        if (!sbn4::plan::ntt48_query(an, bn, square, limits, p).ok()) std::abort();
        sbn4::frame tables(stack.take(p.table_bytes, 64), p.table_bytes);
        const void *h = sbn4::plan::ntt48_prepare(p, tables);
        void *work = stack.take(p.work_bytes, p.work_alignment < 64 ? 64 : p.work_alignment);
        sbn4::plan::ntt48_execute(p, h, R, a, square ? nullptr : b, work);
        return;
    }
    const size_t tb = sbn4::core::pq16_table_bytes(c.shape);
    sbn4::frame tables(stack.take(tb, 128), tb);
    const auto *t = sbn4::core::pq16_prepare(tables, c.shape);
    const size_t sb = sbn4::core::pq16_scratch_bytes(c.shape, an, bn);
    sbn4::core::mul_pq16(R, a, an, b, bn, *t, stack.take(sb, 64), sb);
}

std::vector<candidate> candidates(size_t an, size_t bn) {
    std::vector<candidate> out;
    std::set<key> seen;
    for (const auto &f : families()) {
        const pq16_shape s = sbn4::core::pq16_shape_of(f, an, bn);
        if (!usable(s, an, bn) || !seen.insert(key_of(s)).second) continue;
        out.emplace_back(shape_name(s), candidate::pq16, s);
    }
    if (an + bn >= ntt48_from) out.emplace_back("ntt48", candidate::ntt48);
    if (an + bn <= u52_to && an <= sbn4::core::u52_max_limbs) out.emplace_back("u52", candidate::u52);
    return out;
}

bool point(uint64_t total, bool square) {
    const size_t an = square ? (total + 1) / 2 : total - total / 2, bn = square ? an : total / 2;
    auto cs = candidates(an, bn);
    if (cs.empty()) return true;
    // Every candidate's product equals the first one's.
    for (size_t i = 0; i < cs.size(); ++i) {
        std::fill(R, R + an + bn, limb(0x5555));
        call(cs[i], an, bn, square);
        if (i == 0) R0.assign(R, R + an + bn);
        else if (std::memcmp(R0.data(), R, (an + bn) * 8)) {
            std::fprintf(stderr, "pq16shape: %s differs from %s at %zu x %zu%s\n", cs[i].name.c_str(), cs[0].name.c_str(), an, bn,
                         square ? " (square)" : "");
            return false;
        }
    }
    for (auto &c : cs) {   // calls per sample for about 20 us
        const double t0 = now_ns();
        call(c, an, bn, square);
        const double one = now_ns() - t0;
        c.k = std::max<size_t>(1, size_t(2e4 / std::max(one, 1.0)));
    }
    for (int round = 0; round < 7; ++round)
        for (size_t j = 0; j < cs.size(); ++j) {
            auto &c = cs[(j + size_t(round) * 5) % cs.size()];
            const double s = now_ns();
            for (size_t i = 0; i < c.k; ++i) call(c, an, bn, square);
            c.reps.push_back((now_ns() - s) / double(c.k));
        }
    for (auto &c : cs) {
        std::vector<double> s = c.reps;
        std::sort(s.begin(), s.end());
        std::printf("{\"t\":\"m\",\"s\":\"%s.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"%s\",\"lib\":\"libsbn/diag\",\"ver\":\"%s\"},"
                    "\"x\":[%llu],\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[",
                    square ? "pq16sqr" : "pq16mul", c.name.c_str(), square ? "pq16sqr" : "pq16mul", c.name.c_str(),
                    (unsigned long long)(an + bn), s[3], c.k);
        for (size_t i = 0; i < c.reps.size(); ++i) std::printf("%s%.4f", i ? "," : "", c.reps[i]);
        std::printf("]}\n");
    }
    std::fflush(stdout);
    return true;
}

// Per digit width and codec, radix and recipe: the smallest shape the code supports for n x n
// (tests/gate/pq16_envelope.cpp codec_shapes(), the same enumeration).
std::vector<pq16_shape> codec_shapes(size_t n) {
    std::vector<pq16_shape> out;
    for (unsigned bits = 16; bits <= 20; ++bits)
        for (bool bal : {false, true})
            for (unsigned m : {1u, 3u, 5u, 7u})
                for (Recipe r : {Recipe::PfaPQ, Recipe::CooleyTukeyPQ, Recipe::RightAngle})
                    for (unsigned b = 64; b <= (1u << 18); b *= 2) {
                        const pq16_shape s{m * b, b, m, false, r, bits, bal};
                        if (sbn4::core::pq16_code_supported(s, n, n)) { out.push_back(s); break; }
                    }
    return out;
}

std::vector<size_t> codec_grid() {
    std::set<size_t> g;
    for (unsigned j = 0;; ++j) {
        const size_t n = size_t(std::llround(128 * std::exp2(j / 16.0)));
        if (n > default_max / 2) break;
        g.insert(n);
    }
    g.insert(default_max / 2);
    return {g.begin(), g.end()};
}

bool codec_point(size_t n) {
    std::vector<candidate> cs;
    for (const auto &s : codec_shapes(n)) cs.emplace_back(shape_name(s), candidate::pq16, s);
    if (cs.empty()) return true;
    for (size_t i = 0; i < cs.size(); ++i) {
        std::fill(R, R + 2 * n, limb(0x5555));
        call(cs[i], n, n, false);
        if (i == 0) R0.assign(R, R + 2 * n);
        else if (std::memcmp(R0.data(), R, 2 * n * 8)) {
            std::fprintf(stderr, "pq16shape codec: %s differs from %s at n %zu\n", cs[i].name.c_str(), cs[0].name.c_str(), n);
            return false;
        }
    }
    for (auto &c : cs) {
        const double t0 = now_ns();
        call(c, n, n, false);
        c.k = std::max<size_t>(1, size_t(2e4 / std::max(now_ns() - t0, 1.0)));
    }
    for (int round = 0; round < 7; ++round)
        for (size_t j = 0; j < cs.size(); ++j) {
            auto &c = cs[(j + size_t(round) * 5) % cs.size()];
            const double s = now_ns();
            for (size_t i = 0; i < c.k; ++i) call(c, n, n, false);
            c.reps.push_back((now_ns() - s) / double(c.k));
        }
    for (auto &c : cs) {
        std::vector<double> s = c.reps;
        std::sort(s.begin(), s.end());
        std::printf("{\"t\":\"m\",\"s\":\"pq16codec.%s\",\"mode\":\"hot\",\"a\":{\"op\":\"pq16codec\",\"lib\":\"libsbn/diag\","
                    "\"ver\":\"%s\"},\"x\":[%zu],\"ns\":%.4f,\"clk\":\"wall\",\"k\":%zu,\"reps\":[",
                    c.name.c_str(), c.name.c_str(), n, s[3], c.k);
        for (size_t i = 0; i < c.reps.size(); ++i) std::printf("%s%.4f", i ? "," : "", c.reps[i]);
        std::printf("]}\n");
    }
    std::fflush(stdout);
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    const char *mode = argc >= 2 ? argv[1] : "";
    if (!std::strcmp(mode, "segments") || !std::strcmp(mode, "totals")) {
        const uint64_t max = argc >= 3 ? std::strtoull(argv[2], nullptr, 10) : default_max;
        if (mode[0] == 's') segments(max);
        else for (uint64_t t : totals(max)) std::printf("%llu\n", (unsigned long long)t);
        return 0;
    }
    const bool codec = !std::strcmp(mode, "codec");
    if ((std::strcmp(mode, "run") && !codec) || argc < 4) {
        std::fprintf(stderr, "usage: pq16shape run <lo> <hi> | codec <lo> <hi> | segments [max] | totals [max]\n");
        return 2;
    }
    const uint64_t lo = std::strtoull(argv[2], nullptr, 10), hi = std::strtoull(argv[3], nullptr, 10);
    if (lo > hi || hi > default_max) return 2;
    sbn4::region_options opt;
    opt.bytes = uint64_t(1) << 30;
    if (!reg.create(opt).ok()) return 2;
    const size_t words = (hi + 72) / 8 * 8;
    A = static_cast<limb *>(std::aligned_alloc(64, words * 8));
    B = static_cast<limb *>(std::aligned_alloc(64, words * 8));
    R = static_cast<limb *>(std::aligned_alloc(64, 2 * words * 8));
    for (size_t i = 0; i < words; ++i) A[i] = next(), B[i] = next();
    if (codec) {
        std::printf("{\"t\":\"run\",\"bench\":\"pq16codec\",\"harness\":\"v4-pq16codec-1\",\"dims\":[\"n\"],\"units\":{},"
                    "\"modes\":{\"hot\":\"mul n x n, tables prepared then mul_pq16 per call, one operand set; per n every "
                    "codec shape in 7 rotated rounds of about 20 us; median ns per call\"}}\n");
        for (size_t n : codec_grid())
            if (n >= lo && n <= hi && !codec_point(n)) return 1;
        std::printf("{\"t\":\"end\"}\n");
        return 0;
    }
    std::printf("{\"t\":\"run\",\"bench\":\"pq16shape\",\"harness\":\"v4-pq16shape-1\",\"dims\":[\"total\"],\"units\":{},"
                "\"modes\":{\"hot\":\"tables prepared then mul_pq16 per call (NTT48: query, prepare, execute), one "
                "operand set; per total every candidate in 7 rotated rounds of about 20 us; median ns per call\"}}\n");
    for (uint64_t t : totals(default_max)) {
        if (t < lo || t > hi) continue;
        if (!point(t, false) || !point(t, true)) return 1;
    }
    std::printf("{\"t\":\"end\"}\n");
    return 0;
}
