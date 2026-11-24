// SPDX-License-Identifier: LGPL-3.0-or-later
// Euler's constant (series/constant.hpp, docs/design/gamma.md): its decimal digits against y-cruncher's check digits
// (Binaries/Digits/Euler's Constant.txt: the ten digits ending at fraction digit 50, 100 and 10,000), alone and on a team
// of up to 4 ranks (the same digits; its forks cut at equal speeds and by the ranks' measured ones; the blocks as a chain
// and as a tree over the team; C and E normalized by D and by M, the lcm); its fp value against gamma to 8448 bits (mpmath, below) at ~900 precisions to the bound (a third
// with the lcm), on frames of exactly the quotes and without allocation; and the harmonic sums A, B (series/harmonic.hpp)
// of the chain of truncated blocks against the exact tree (one block) to their relative bound, alone and on the team, for
// n = 2^m and n = c 2^m (U's odd powers), normalized by D and by M (the lcm's exact tree too), the team's and the lcm's
// exact tree with the shared spectra's pairs; the digits again with
// Brent-McMillan's n forced to 7 2^9 and 13 2^8 (ln n by two and four series).
#include "api/fp.hpp"
#include "series/constant.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sched.h>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::series;

namespace {
// floor(gamma 2^8448), hex (mpmath 1.3, prec 9000)
const char *gamma_hex =
    "93c467e37db0c7a4d1be3f810152cb56a1cecc3af65cc0190c03df34709affbd8e4b59fa03a9f0eed0649ccb621057d1"
    "1056ae9132135a08e43b4673d74bafea58deb878cc86d733dbe7bf38154b36cf8a96d1567899aaae0c09d4c8b6b7b86f"
    "d2a1ea1de62ff8643ec7c271827977225e6ac2f0bd61c746961542a3ce3bea5db54fe70e63e6d09f8fc28658e80567a4"
    "7cfde60ee741e5d85a7bd46931ced8220365594964b839896fcaabccc9b31959c083f22ad3ee591c32fab2c7448f2a05"
    "7db2db49ee52e0182741e53865f004cc8e704b7c5c40bf304c4d8c4f13edf6047c555302d2238d8ce11df2424f1b66c2"
    "c5d238d0744db679af2890487031f9c0aea1c4bb6fe9554ee528fdf1b05e5b256223b2f09215f3719f9c7ccc69ddf172"
    "d0d6234217fcc0037f18b93ef5389130b7a661e5c26e54214068bbcafea32a67818bd3075ad1f5c7e9cc3d1737fb2817"
    "1baf84dbb6612b7881c1a48e439cd03a92bf52225a2b38e6542e9f722bce15a381b5753ea842763381ccae83512b3051"
    "1b32e5e8d80362149ad030aaba5f3a5798bb22aa7ec1b6d0f17903f4e1f3a06731072b10e04218380c3f5be7d44c6937"
    "b6e79cf67655f07230456f98340336e1166330fbef5f3cdbe29b7929c3bfbcf4298c94ecfa77dbb06ab26c11890ea9e6"
    "3440b10921fb25361b34c7b9342a13e3fb6a91c35f67b95163a91f916aa7b253cc82ee520ec006866584424e7cdce3c3"
    "dd186ce34a330da9ee7b7082ea72531701cc5965f761e1ceadaf207f9827b4505add7b66ebb244716840db4b294b8d99"
    "d0ca6d322da7905c98033652dc225eb36b89901c13c9c15380ccb048b15be0a613d075ec0fbc158250e9bd629d799c0e"
    "15a205caeead2c1a2aa22b0e2c64fa51a68ed7f17d46555745acbd84a03cbaf369df9900a8755a7b92ab850232acb764"
    "1db7b5c77161f3c043d2d05cbf9ea7b79fb513153cdfe5aa6f2b5f81b3fb9dbf4381b493981ce589f4ca5a7305592647"
    "909dfd95feeeb0fcbe2adfbd5e3efe4997aee382c6bac9124b87d32ec33e16eeb45be4ee4f90ab666fbdbcf99671af23"
    "dc68b6ae362b362a64b2ae8549ca937b743a8758575b0bdedd6a46a78962ef8b4e1369ca581fa022577752f2c2ece38d"
    "34a71698e114d7dea29660ac422c5959744adc8b56aac32c422ff6c41c4a60c1825e4ad88dd5cdac37a8e22aed95e82c"
    "b52cd4e753ae38e1880bc1e8c174ca7b8b9cd9556e6553c4dc59812942ca1a60fb1f30f8ac1b0d1212ec32bb8e1351c2"
    "9ae3872d9035d70f65cf9b0ce2e7917c79cea3d8fe9eab290c504ebdeec14cac9419838543547083c37eddcaaf790438"
    "21d8b08c5ef1d180e7239f5061704d51fed0ab5fbc2402ee3f91e011a17155f9e4c0c0d5a797dea26198df2127915f3a"
    "71883c116e1169ec775d7f36778fb170521ccde7887b82873a318dbac628ebd3715902aa0d19ddee5afbcd16b78ec3eb";

struct digits_out {
    std::string integer, fraction;
    uint64_t proven = 0;
};
digits_out run_digits(uint64_t digits, team_view tv, bool &frame_ok, uint64_t n = 0, bool balance = false,
                      uint32_t lcm = 0, uint8_t tree = 2) {
    series_limits lim;
    lim.threads = tv.t ? tv.width : 1;
    digits_plan d;
    series_switches sw;
    sw.tables = 0;   // Brent-McMillan itself (the table to 2445 digits: series_constant_gate)
    sw.gamma_n = n;
    sw.harmonic_tree = tree;   // the blocks' tree over the team (gamma.md 14)
    sw.harmonic_balance = balance;   // the forks cut by the ranks' measured speeds (gamma.md 13.4 item 3)
    sw.harmonic_lcm = lcm;           // C and E normalized by M (13.4 item 5)
    CHECK(constant_digits_query(constant_id::gamma, digits, lim, sw, d).ok() && (!n || d.value.bm_n == n));
    std::vector<uint8_t> room(d.frame_bytes), out(d.layout.bytes);
    frame f(room.data(), room.size());
    allocation_watch_start();
    const plan::format_result r = constant_digits(d, exec{f, tv}, out.data());
    frame_ok = frame_ok && allocation_watch_stop() == 0 && f.peak() <= d.frame_bytes;
    digits_out o;
    std::string all(out.begin(), out.begin() + long(d.layout.integer_digits));
    const size_t first = all.find_first_not_of("0\x00", 0, 2);
    o.integer = first == std::string::npos ? "0" : all.substr(first);
    o.fraction.assign(out.begin() + long(d.layout.integer_digits), out.begin() + long(d.layout.integer_digits + r.fraction_digits));
    o.proven = r.fraction_digits;
    return o;
}

// the bit above |x|'s top (x nonzero): |x| < 2^top_bit(x)
int64_t top_bit(const fp::fx &x) {
    const int64_t n = fp::len(x.ns);
    return 64 * (x.e - 1) + (64 - __builtin_clzll(x.d[n - 1]));
}

// a series value as fp on its own limbs (its room one more limb): aligned to a limb exponent
fp::fx as_fx(value &v) {
    const int64_t s = ((v.e2 % 64) + 64) % 64, q = (v.e2 - s) / 64;
    if (s) {
        const fp::limb top = v.p[v.n - 1] >> (64 - s);
        for (uint64_t i = v.n - 1; i > 0; --i) v.p[i] = v.p[i] << s | v.p[i - 1] >> (64 - s);
        v.p[0] <<= s;
        if (top) v.p[v.n++] = top;
        v.e2 -= s;
    }
    return fp::fx{v.p, q + int64_t(v.n), v.n};
}

// A and B of a harmonic run each to 2^-rel of its top (the gate's own arithmetic, on a large frame)
struct ab {
    std::vector<fp::limb> a, b;
    fp::fxr ra{}, rb{};
};
ab ratios(harmonic_value &hv, int64_t rel, bool lcm) {
    static std::vector<uint8_t> room(size_t(64) << 20);   // (one room for all calls: the slow builds' memsets)
    frame f(room.data(), room.size());
    const exec e{f};
    const fp::fx D = as_fx(hv.d), T = as_fx(hv.t), E = as_fx(hv.e);
    const fp::fx Mn = lcm ? as_fx(hv.m) : D;   // A = E / (M D^2) with the lcm
    const int64_t exact = -(int64_t(1) << 60);
    std::vector<fp::limb> d2(size_t(fp::mul_need(D, D, exact))), d3(size_t(fp::len(Mn.ns) + d2.size()));
    fp::fxr r2{}, r3{}, rt{};
    CHECK(fp::mul(e, r2, d2.data(), D, D, exact).ok());
    const fp::fx D2{d2.data(), r2.e, r2.ns};
    CHECK(fp::mul(e, r3, d3.data(), D2, Mn, exact).ok());
    const fp::fx D3{d3.data(), r3.e, r3.ns};
    ab o;
    // B = 1 + T / D^2, A = E / D^3: each quotient within 2^(its top - rel - 8)
    const int64_t lb = top_bit(T) - top_bit(D2) + 1 - rel - 8, la = top_bit(E) - top_bit(D3) + 1 - rel - 8;
    std::vector<fp::limb> t(size_t(fp::div_need(T, D2, lb)));
    CHECK(fp::div(e, rt, t.data(), T, D2, lb).ok());
    const fp::limb one = 1;
    const fp::fx tq{t.data(), rt.e, rt.ns}, onex{&one, 1, 1};
    o.b.resize(size_t(fp::addsub_need(tq, onex, lb)));
    o.rb = core::fp::add(o.b.data(), tq, onex, lb);
    o.a.resize(size_t(fp::div_need(E, D3, la)));
    CHECK(fp::div(e, o.ra, o.a.data(), E, D3, la).ok());
    return o;
}
// |x - y| < 2^bound
bool within(const std::vector<fp::limb> &x, fp::fxr rx, const std::vector<fp::limb> &y, fp::fxr ry, int64_t bound) {
    const fp::fx a{x.data(), rx.e, rx.ns}, b{y.data(), ry.e, ry.ns};
    std::vector<fp::limb> dz(size_t(fp::addsub_need(a, b, bound - 64)));
    const fp::fxr d = core::fp::sub(dz.data(), a, b, bound - 64);
    return !fp::len(d.ns) || top_bit(fp::fx{dz.data(), d.e, d.ns}) <= bound;
}
// |x - y| < 2^-bits y (relative), rounding of both 2^-(bits + 8)
bool near(const std::vector<fp::limb> &x, fp::fxr rx, const std::vector<fp::limb> &y, fp::fxr ry, double bits) {
    const int64_t ty = top_bit(fp::fx{y.data(), ry.e, ry.ns});
    return within(x, rx, y, ry, ty - 1 - int64_t(std::floor(bits)) + 1);
}
// one harmonic run of n, N, bits (exact: one block)
bool harmonic_run(uint64_t n, uint64_t terms, double bits, bool exact, team_view tv, harmonic_plan &p,
                  std::vector<fp::limb> (&rooms)[4], harmonic_value &hv, uint32_t lcm, bool shared = false, uint8_t tree = 0) {
    series_limits lim;
    lim.threads = tv.t ? tv.width : 1;
    series_switches sw;
    sw.block_min_limbs = exact ? uint64_t(1) << 40 : 1;   // one block, or blocks down to the kept limbs
    sw.harmonic_lcm = lcm;
    sw.harmonic_tree = tree;
    sw.harmonic_shared = shared;   // pairs on one operand's spectrum (13.4 item 4): the same values
    CHECK(harmonic_query(n, terms, bits, lim, sw, p).ok());
    for (unsigned x = 0; x < 4; ++x) rooms[x].assign(size_t(p.room[x] + 1), 0);
    hv = harmonic_value{{rooms[0].data(), 0, 0, 0, 0}, {rooms[1].data(), 0, 0, 0, 0}, {rooms[2].data(), 0, 0, 0, 0},
                        {rooms[3].data(), 0, 0, 0, 0}};
    std::vector<uint8_t> room(p.frame_bytes);
    frame f(room.data(), room.size());
    allocation_watch_start();
    harmonic_execute(p, exec{f, tv}, hv);
    return allocation_watch_stop() == 0 && f.peak() <= p.frame_bytes;
}
}  // namespace

int main() {
    const double t0 = gate::seconds();
    const bool slow = gate::asan || gate::tsan;
    team *tm = nullptr;
    std::vector<uint8_t> ts;
    unsigned width = 1;
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int c = 0; c < CPU_SETSIZE && cpus.size() < 4; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (cpus.size() >= 2) {
            cpu_set_t self;
            CPU_ZERO(&self);
            CPU_SET(cpus[0], &self);
            sched_setaffinity(0, sizeof self, &self);
            team_options o;
            o.cpus = cpus.data();
            o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            CHECK(team_prepare(&tm, o, ts.data(), ts.size()).ok());
            width = o.width;
        }
    }
    bool digits_ok = true, frame_ok = true, team_ok = true;
    // y-cruncher v0.8.7 Binaries/Digits/Euler's Constant.txt
    for (uint64_t n : {uint64_t(1), uint64_t(20), uint64_t(120), uint64_t(slow ? 2000 : 10010)}) {
        const digits_out o = run_digits(n, team_view{}, frame_ok);
        bool good = o.integer == "0" && o.proven >= n && o.fraction.substr(0, std::min<uint64_t>(n, 20)) ==
                    std::string("57721566490153286060").substr(0, std::min<uint64_t>(n, 20));
        if (n >= 100) good = good && o.fraction.substr(40, 10) == "5933593992" && o.fraction.substr(90, 10) == "2917467495";
        if (n > 10000) good = good && o.fraction.substr(9990, 10) == "4679858165";
        if (!good)
            std::fprintf(stderr, "gamma: %llu digits: integer %s, proven %llu, %s\n", (unsigned long long)n,
                         o.integer.c_str(), (unsigned long long)o.proven, o.fraction.substr(0, 100).c_str());
        digits_ok = digits_ok && good;
        if (tm && n > 1000)
            for (bool balance : {false, true})
                for (uint8_t tree : {uint8_t(0), uint8_t(1)}) {   // the chain and the blocks' tree
                    const digits_out t = run_digits(n, team_view{tm, 0, width}, frame_ok, 0, balance, 0, tree);
                    team_ok = team_ok && t.fraction == o.fraction && t.integer == o.integer;
                }
        if (n > 100)   // the lcm's normalization: the same digits (alone; on the team at the largest)
            for (uint32_t lcm : {uint32_t(1423), uint32_t(65535)}) {
                const digits_out x = run_digits(n, team_view{}, frame_ok, 0, false, lcm);
                const bool same = x.fraction == o.fraction && x.integer == o.integer;
                if (!same) std::fprintf(stderr, "gamma: %llu digits with the lcm to %u differ\n", (unsigned long long)n, lcm);
                digits_ok = digits_ok && same;
                if (tm && n > 1000) {
                    const digits_out t = run_digits(n, team_view{tm, 0, width}, frame_ok, 0, lcm == 1423, lcm);
                    team_ok = team_ok && t.fraction == o.fraction && t.integer == o.integer;
                }
            }
        // Brent-McMillan's n forced odd (gamma.md 8: U's odd powers; ln n by two and four series): the same digits
        if (n > 1000)
            for (uint64_t forced : {uint64_t(7) << (slow ? 7 : 9), uint64_t(13) << (slow ? 6 : 8)}) {
                const digits_out x = run_digits(n, team_view{}, frame_ok, forced);
                const bool same = x.fraction == o.fraction && x.integer == o.integer;
                if (!same) std::fprintf(stderr, "gamma: %llu digits with n %llu differ\n", (unsigned long long)n, (unsigned long long)forced);
                digits_ok = digits_ok && same;
                if (tm) {   // (the tree with U's odd powers)
                    const digits_out t = run_digits(n, team_view{tm, 0, width}, frame_ok, forced, forced % 2 == 1, 0, 1);
                    team_ok = team_ok && t.fraction == o.fraction && t.integer == o.integer;
                }
            }
    }
    // fp values against floor(gamma 2^8448) = g: |z - g| < 2^leps on g's grid gives |z - gamma| < 2^leps
    std::vector<fp::limb> g(132, 0);
    for (unsigned i = 0; i < 2112; ++i) {
        const char c = gamma_hex[2111 - i];
        g[i / 16] |= fp::limb(c <= '9' ? c - '0' : c - 'a' + 10) << (4 * (i % 16));
    }
    const fp::fxr rg{0, 132};   // gamma < 1: e = 0, 132 limbs at grid -132
    bool value_ok = true;
    unsigned values = 0;
    for (int64_t leps = -64; leps >= -8192; leps -= leps > -400 ? 1 : 13) {
        constant_plan p;
        series_switches sw;
        sw.tables = 0;   // (the series, not the table)
        sw.harmonic_lcm = leps % 3 ? 0 : leps % 2 ? 1423 : 65535;   // a third with the lcm (the terminal's A = E / (M Y))
        sw.harmonic_shared = leps % 2 == 0;                           // half with the shared pairs
        CHECK(constant_query(constant_id::gamma, leps, series_limits{}, sw, p).ok());
        std::vector<uint8_t> room(p.frame_bytes);
        frame f(room.data(), room.size());
        std::vector<fp::limb> z(size_t(p.limbs), 0);
        allocation_watch_start();
        const fp::fxr r = constant_execute(p, exec{f}, z.data());
        frame_ok = frame_ok && allocation_watch_stop() == 0 && f.peak() <= p.frame_bytes;
        const bool good = within(z, r, g, rg, leps - 1) || within(z, r, g, rg, leps);   // (leps: the bound itself)
        if (!good) std::fprintf(stderr, "gamma at leps %lld: off its bound\n", (long long)leps);
        value_ok = value_ok && good;
        ++values;
    }
    // the chain against the exact tree: A and B within relative 2^-bits (y >= 2^(top - 1): |x - y| < 2^(top - 1 - bits)
    // plus the gate's roundings 2^(top - bits - 8) each, below 2^(top - bits))
    bool harmonic_ok = true;
    unsigned chains = 0, blocks = 0;
    const std::pair<uint64_t, double> runs[] = {{16, 300},    {64, 500},    {256, 3000},   {1024, 1000},  {1024, 12000},
                                                {4096, 3000}, {4096, 48000}, {16384, 2000}, {32768, 4000},
                                                {48, 600},    {112, 2000},  {1536, 4000},  {3840, 9000},  {15360, 3000}};
    for (const auto &[n, bits] : runs) {
        if (slow && n > 4096) continue;
        const uint64_t terms = harmonic_terms(n, bits);
        harmonic_plan px, pc;
        std::vector<fp::limb> rx[4], rc[4];
        harmonic_value hx, hc;
        frame_ok = harmonic_run(n, terms, bits, true, team_view{}, px, rx, hx, 0) && frame_ok;
        const ab x = ratios(hx, int64_t(bits) + 8, false);
        // the lcm's normalization (13.4 item 5) with every odd prime and with the primes to 31 only (the rest as in D):
        // its exact tree and its chains against the D-normalized exact tree
        const uint32_t P0 = (n / 16) % 2 ? 31 : 65535;
        {
            harmonic_plan py;
            std::vector<fp::limb> ry[4];
            harmonic_value hy;
            frame_ok = harmonic_run(n, terms, bits, true, team_view{}, py, ry, hy, P0, true) && frame_ok;
            const ab y = ratios(hy, int64_t(bits) + 8, true);
            const bool good = py.blocks == 1 && near(y.a, y.ra, x.a, x.ra, bits) && near(y.b, y.rb, x.b, x.rb, bits);
            if (!good) std::fprintf(stderr, "harmonic n %llu bits %.0f lcm %u: the exact trees differ\n", (unsigned long long)n, bits, P0);
            harmonic_ok = harmonic_ok && good;
        }
        for (unsigned mode = 0; mode < 5; ++mode) {   // alone, team; D, then M normalized; the team's blocks' tree
            const bool on_team = mode & 1 || mode == 4;
            const uint32_t lcm = mode & 2 ? P0 : 0;
            if (on_team && !tm) continue;
            frame_ok = harmonic_run(n, terms, bits, false, on_team ? team_view{tm, 0, width} : team_view{}, pc, rc, hc, lcm,
                                    on_team, mode == 4 ? 1 : 0) &&
                       frame_ok;
            const ab c = ratios(hc, int64_t(bits) + 8, lcm != 0);
            const bool good = px.blocks == 1 && near(c.a, c.ra, x.a, x.ra, bits) && near(c.b, c.rb, x.b, x.rb, bits);
            if (!good) std::fprintf(stderr, "harmonic n %llu bits %.0f (%u blocks%s, lcm %u): off the exact tree\n",
                                    (unsigned long long)n, bits, pc.blocks, on_team ? ", team" : "", lcm);
            harmonic_ok = harmonic_ok && good;
            ++chains, blocks += pc.blocks;
        }
    }
    CHECK(digits_ok);
    CHECK(value_ok && values > 800);
    CHECK(harmonic_ok && blocks > chains);
    CHECK(frame_ok);
    CHECK(team_ok);
    if (tm) team_destroy(tm);
    std::printf("series_gamma_gate: gamma against y-cruncher's check digits to %u digits and to its bound at %u "
                "precisions, %u harmonic chains (%u blocks) against the exact tree, team %u; %.2f s\n",
                slow ? 2000u : 10010u, values, chains, blocks, width, gate::seconds() - t0);
    return gate::finish("series_gamma_gate");
}
