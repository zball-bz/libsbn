// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 04 "常数" (gate and extended layer): the constants against known results, two independent ways.
// - Digests: the decimal digits of every catalogued constant (pi, e, log 2, zeta(3), Catalan, gamma; the independent
//   formulas pi_machin, log2_machin, zeta3_az against the same digits) and of log n for n = 3, 10, 1009 and the prime
//   2^61 - 1 (the log n generator, series/logn.hpp): SHA-256 of "<integer>.<the first D fraction digits>" against MPFR's
//   (tests/support/constant_digests.hpp, written by tools/refs/constant_digests.py). The run asks for D + 30 digits
//   (the proven count may stop short of a digit boundary) and takes the first D.
// - BBP tails: the binary digits of pi's and log 2's fp values (both formulas each) a few limbs above their bound,
//   against digit extraction at that position (tests/support/bbp.hpp), which needs no stored digits: it reaches past
//   the digests. Each compares 24 bits at four positions where the extraction's error cannot change them; one flipped
//   bit in the value must fail the comparison.
// The gate: 10^5 digits on one rank, BBP at 2^19 bits; `extended` (config/extended.json): 10^6 digits alone and on a
// team of 4, BBP at 2^24 bits.
#include "series/constant.hpp"
#include "series/logn.hpp"
#include "support/bbp.hpp"
#include "support/constant_digests.hpp"
#include "support/gate.hpp"
#include "support/sha256.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <sched.h>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::series;
using sbn4::core::limb;

namespace {

bool extended = false;
team *crew = nullptr;
unsigned width = 1;

constant_id id_of(const std::string &s) {
    static const std::pair<const char *, constant_id> names[] = {
        {"pi", constant_id::pi},           {"e", constant_id::e},
        {"log2", constant_id::log2},       {"zeta3", constant_id::zeta3},
        {"catalan", constant_id::catalan}, {"gamma", constant_id::gamma},
        {"pi_machin", constant_id::pi_machin}, {"log2_machin", constant_id::log2_machin},
        {"zeta3_az", constant_id::zeta3_az}};
    for (auto &[n, id] : names)
        if (s == n) return id;
    CHECK_MSG(false, "unknown constant %s", s.c_str());
    return constant_id::pi;
}

// "<integer>.<the first D fraction digits>" of the constant (source: "id:<name>" or "log:<n>") on w ranks
std::string digits_text(const std::string &source, uint64_t D, unsigned w, uint64_t &proven) {
    series_limits lim;
    lim.threads = w;
    auto p = std::make_unique<digits_plan>();
    status s;
    if (source.rfind("log:", 0) == 0) {
        log_formula a, b;
        CHECK(log_formula_query(std::stoull(source.substr(4)), a, b).ok());
        s = constant_digits_query(log_constant(a), D + 30, lim, {}, *p);
    } else {
        s = constant_digits_query(id_of(source.substr(3)), D + 30, lim, {}, *p);
    }
    if (!s.ok()) {
        CHECK_MSG(false, "%s: the digits query (%llu digits) failed: code %u", source.c_str(), (unsigned long long)D, unsigned(s.c));
        return {};
    }
    std::vector<uint8_t> room(p->frame_bytes + 64), out(p->layout.bytes);
    frame f(room.data(), room.size());
    const plan::format_result r =
        gate::watched([&] { return constant_digits(*p, exec{f, w > 1 ? team_view{crew, 0, w} : team_view{}}, out.data()); }, source.c_str());
    proven = r.fraction_digits;
    std::string all(out.begin(), out.begin() + long(p->layout.integer_digits));
    const size_t first = all.find_first_not_of(std::string("0\0", 2));
    std::string text = first == std::string::npos ? "0" : all.substr(first);
    text += '.';
    text.append(out.begin() + long(p->layout.integer_digits), out.begin() + long(p->layout.integer_digits + std::min(D, proven)));
    return text;
}

unsigned digests_checked = 0;
void digests(uint64_t D, unsigned w) {
    for (const auto &d : constant_refs::digests) {
        if (d.digits != D) continue;
        std::vector<std::string> sources{d.source};
        if (!std::strcmp(d.name, "pi")) sources.push_back("id:pi_machin");
        if (!std::strcmp(d.name, "log2")) sources.push_back("id:log2_machin");
        if (!std::strcmp(d.name, "zeta3")) sources.push_back("id:zeta3_az");
        for (const std::string &src : sources) {
            uint64_t proven = 0;
            const std::string text = digits_text(src, D, w, proven);
            const std::string h = sha256::of(text.data(), text.size());
            const bool ok = proven >= D && text.substr(0, text.find('.')) == d.integer && h == d.sha256;
            CHECK_MSG(ok, "%s (%s) at %llu digits on %u: proven %llu, integer %s, digits ending %s (MPFR's %s)", d.name, src.c_str(),
                      (unsigned long long)D, w, (unsigned long long)proven, text.substr(0, text.find('.')).c_str(),
                      text.size() >= 20 ? text.substr(text.size() - 20).c_str() : "", d.tail);
            ++digests_checked;
        }
    }
}

// floor(frac(2^p x) 2^64) of an fp value (z, r): the bits of weights 2^-(p+1) .. 2^-(p+64)
uint64_t frac_window(const limb *z, const fp::fxr &r, uint64_t p) {
    const int64_t n = fp::len(r.ns), top = -int64_t(p) - 1 - 64 * (r.e - n);   // the bit index in z of weight 2^-(p+1)
    uint64_t v = 0;
    for (int i = 0; i < 64; ++i) {
        const int64_t b = top - i;
        const uint64_t bit = b >= 0 && b < 64 * n ? (z[b / 64] >> (b % 64)) & 1 : 0;
        v |= bit << (63 - i);
    }
    return v;
}

unsigned windows_checked = 0, unstable = 0;
void tails(constant_id id, bool is_pi, uint64_t limbs, unsigned w) {
    const int64_t P = 64 * int64_t(limbs);
    series_limits lim;
    lim.threads = w;
    auto plan = std::make_unique<constant_plan>();
    CHECK(constant_query(id, -P, lim, {}, *plan).ok());
    std::vector<uint8_t> room(plan->frame_bytes + 64);
    std::vector<limb> z(limbs + 16);
    frame f(room.data(), room.size());
    const fp::fxr r = constant_execute(*plan, exec{f, w > 1 ? team_view{crew, 0, w} : team_view{}}, z.data());
    unsigned compared = 0;
    for (unsigned t = 0; t < 8 && compared < 4; ++t) {
        const uint64_t p = uint64_t(P) - 256 - 4 * 37 * t;   // (a multiple of 4: pi's hex positions)
        const bbp::window bw = is_pi ? bbp::pi(p / 4) : bbp::log2(p);
        uint64_t want;
        if (!bbp::stable({bw.v, bw.err + 2}, 24, want)) {   // (+2: the value's own error, 2^(P - p) below a unit)
            ++unstable;
            continue;
        }
        const uint64_t got = frac_window(z.data(), r, p) >> 40;
        CHECK_MSG(got == want, "%s at %lld bits on %u: bits %llu.. are %06llx, BBP %06llx", constant_name(id), (long long)P, w,
                  (unsigned long long)p + 1, (unsigned long long)got, (unsigned long long)want);
        // one flipped bit in the window fails the comparison
        const int64_t n = fp::len(r.ns), b = -int64_t(p) - 1 - 64 * (r.e - n) - 7;
        z[size_t(b / 64)] ^= limb(1) << (b % 64);
        CHECK_MSG((frac_window(z.data(), r, p) >> 40) != want, "%s: a flipped bit passed", constant_name(id));
        z[size_t(b / 64)] ^= limb(1) << (b % 64);
        ++compared, ++windows_checked;
    }
    CHECK_MSG(compared >= 2, "%s at %lld bits: %u stable windows", constant_name(id), (long long)P, compared);
}

}  // namespace

int main(int argc, char **argv) {
    const double t0 = gate::seconds();
    extended = argc > 1 && !std::strcmp(argv[1], "extended");
    const bool slow = gate::asan || gate::tsan;
    std::vector<uint8_t> ts;
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (extended && cpus.size() >= 2) {
            cpu_set_t self;   // the caller leads from the team's first CPU
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            CHECK(sched_setaffinity(0, sizeof self, &self) == 0);
            team_options o;
            o.cpus = cpus.data();
            o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            CHECK(team_prepare(&crew, o, ts.data(), ts.size()).ok());
            width = o.width;
        }
    }
    if (!extended) {
        digests(100000, 1);
        const uint64_t limbs = slow ? 2048 : 8192;   // 2^17 / 2^19 bits
        for (auto [id, is_pi] : {std::pair{constant_id::pi, true}, {constant_id::pi_machin, true}, {constant_id::log2, false},
                                 {constant_id::log2_machin, false}})
            tails(id, is_pi, limbs, 1);
    } else {
        digests(1000000, 1);
        if (crew) digests(1000000, width);
        for (auto [id, is_pi] : {std::pair{constant_id::pi, true}, {constant_id::log2, false}}) tails(id, is_pi, 1u << 18, crew ? width : 1);
        tails(constant_id::pi_machin, true, 1u << 16, 1);
        tails(constant_id::log2_machin, false, 1u << 16, 1);
    }
    if (crew) team_destroy(crew);
    std::printf("constant_digest_gate: %u digests against MPFR's, %u BBP windows (%u unstable skipped), %.2f s\n", digests_checked,
                windows_checked, unstable, gate::seconds() - t0);
    CHECK(digests_checked >= 13 && windows_checked >= 8);
    return gate::finish("constant_digest_gate");
}
