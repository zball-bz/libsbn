// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n)'s formulas (series/logn.hpp): for every n to 3000, random n of every bit length to 64, powers, primes near
// 2^31, 2^63 and 2^64 and the largest n, both formulas are identities: prod (u / v)^a = n^d, checked modulo two primes
// near 2^61 (no factoring: independent of the generator's), the pairs coprime, distinct, acoth only where u - v <= 2,
// the secondary sharing none with the primary, at most 16 terms, the queries without allocation; n = 0 and 1
// refused. Digits: the primary's first 100 fraction digits of log n for sixteen n (six of 33 to 64 bits) against
// mpmath (140 digits, truncated), and the primary's and the secondary's 1500 digits equal (two disjoint sets of series)
// for those and twelve random n, on a team of up to 4 ranks.
#include "series/logn.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <sched.h>
#include <string>
#include <vector>

using namespace sbn4;
using namespace sbn4::series;

namespace {

using u128 = unsigned __int128;
constexpr uint64_t mods[2] = {2305843009213693951ull, 2305843009213693921ull};   // 2^61 - 1, a prime below it

uint64_t pow_mod(uint64_t b, uint64_t e, uint64_t m) {
    uint64_t r = 1 % m;
    for (b %= m; e; e >>= 1, b = uint64_t(u128(b) * b % m))
        if (e & 1) r = uint64_t(u128(r) * b % m);
    return r;
}
// prod (u / v)^a = n^d modulo both primes
bool identity(const log_formula &f, uint64_t n) {
    for (uint64_t m : mods) {
        uint64_t num = 1, den = 1;
        for (unsigned i = 0; i < f.count; ++i) {
            const log_term &t = f.term[i];
            const uint64_t e = uint64_t(t.a < 0 ? -t.a : t.a);
            uint64_t u = pow_mod(t.u, e, m), v = pow_mod(t.v, e, m);
            if (t.a < 0) std::swap(u, v);
            num = uint64_t(u128(num) * u % m), den = uint64_t(u128(den) * v % m);
        }
        if (num != uint64_t(u128(pow_mod(n, uint64_t(f.d), m)) * den % m)) return false;
    }
    return true;
}
uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b) a %= b, std::swap(a, b);
    return a;
}
bool well_formed(const log_formula &f, uint64_t n) {
    if (f.n != n || !f.count || f.count > constant_max_components || f.d < 1) return false;
    for (unsigned i = 0; i < f.count; ++i) {
        const log_term &t = f.term[i];
        if (!t.a || t.u <= t.v || !t.v || gcd64(t.u, t.v) != 1 || t.kind > 1 || (t.kind == 1 && t.u - t.v > 2)) return false;
        for (unsigned j = 0; j < i; ++j)
            if (f.term[j].u == t.u && f.term[j].v == t.v) return false;
    }
    return identity(f, n);
}
bool disjoint(const log_formula &a, const log_formula &b) {
    for (unsigned i = 0; i < a.count; ++i)
        for (unsigned j = 0; j < b.count; ++j)
            if (a.term[i].u == b.term[j].u && a.term[i].v == b.term[j].v) return false;
    return true;
}

unsigned queried = 0;
bool query(uint64_t n) {
    log_formula p, s;
    allocation_watch_start();
    const bool ok = log_formula_query(n, p, s).ok();
    const bool clean = allocation_watch_stop() == 0;
    ++queried;
    return ok && clean && well_formed(p, n) && well_formed(s, n) && disjoint(p, s);
}

// the integer part and the proven fraction digits of a formula's value
struct digits_out {
    std::string integer, fraction;
};
digits_out run_digits(const constant_formula &f, uint64_t digits, team_view tv) {
    series_limits lim;
    lim.threads = tv.t ? tv.width : 1;
    digits_plan d;
    CHECK(constant_digits_query(f, digits, lim, series_switches{}, d).ok());
    std::vector<uint8_t> room(d.frame_bytes), out(d.layout.bytes);
    frame fr(room.data(), room.size());
    const plan::format_result r = constant_digits(d, exec{fr, tv}, out.data());
    digits_out o;
    std::string all(out.begin(), out.begin() + long(d.layout.integer_digits));
    const size_t first = all.find_first_not_of("0\x00", 0, 2);
    o.integer = first == std::string::npos ? "0" : all.substr(first);
    o.fraction.assign(out.begin() + long(d.layout.integer_digits),
                      out.begin() + long(d.layout.integer_digits + r.fraction_digits));
    return o;
}

struct reference {
    uint64_t n;
    const char *integer, *fraction;
};
// mpmath 1.3.0, 140 digits: floor((log n - floor(log n)) 10^100)
const reference refs[] = {
    {2, "0", "6931471805599453094172321214581765680755001343602552541206800094933936219696947156058633269964186875"},
    {3, "1", "0986122886681096913952452369225257046474905578227494517346943336374942932186089668736157548137320887"},
    {7, "1", "9459101490553133051053527434431797296370847295818611884593901499375798627520692677876584985878715269"},
    {10, "2", "3025850929940456840179914546843642076011014886287729760333279009675726096773524802359972050895982983"},
    {11, "2", "3978952727983705440619435779651292998217068539374171752185677091305736239132367130750547080026347914"},
    {97, "4", "5747109785033828221167216217039617138089149026587813559762343687601772917781871253422827450342745499"},
    {65537, "11", "0903701476317733130731197006559599780278848122441994624945773911511996219414592182662711632767811688"},
    {1000003, "13", "8155135579597741131079284781547851241069213595239436146226339504810926701380534718442290324363881132"},
    {999999937, "20", "7232657739464091716618397431553396279614260786383725200884002082338829564108066402948310361813241109"},
    {2147483647, "21", "4875625968926433045180362901087651016385741045374163550307015734044001575018268861810865769124037896"},
    {4294967311u, "22", "1807097814107095500608351142239339939089189519765111243046135318621836265131676591033090527724444280"},
    {1099511627791u, "27", "7258872224114547972157857240768769397000149243196003708922791769262600179095474945773342790997498266"},
    {9223372036854775783u, "43", "6682723752765544905751182206513627000644566162015782619982028312123959397930888602227471496699405839"},
    {12345678901234567891u, "43", "9598377892025205574678393502205438332905361095869715935016862493982841406575428697770134112234633108"},
    {18446744073709551557u, "44", "3614195558364997995044593644910622713951530424745296850622469419398314008262860447009339471027268402"},
    {18446744073709551615u, "44", "3614195558364998026486456646990251351301665910743113187672175213419595838872853451072234543642339193"},
};

}  // namespace

int main() {
    const double t0 = gate::seconds();
    gate::rng g(0x10'6e'2026);
    // formulas: every n to 3000, random n of 12 .. 64 bits, powers, primes near 2^31, 2^63 and 2^64, the largest n
    bool ok = true;
    for (uint64_t n = 2; n <= 3000; ++n) ok = ok && query(n);
    for (unsigned b = 12; b <= 64; ++b)
        for (int i = 0; i < 10; ++i) {
            const uint64_t top = uint64_t(1) << (b - 1);
            ok = ok && query(top | (g() & (top - 1)));
        }
    for (uint64_t p = 2; p <= 7; ++p)
        for (uint64_t x = p; x <= log_n_max / p; x *= p) ok = ok && query(x * p);
    for (uint64_t n : {2147483647ull, 2147483629ull, 2147483587ull, 1073741789ull, 999999937ull, 1000003ull, 65537ull,
                       2147483646ull, 2147483645ull, 2147483600ull, 1999999973ull, 9223372036854775783ull,
                       9223372036854775807ull, 18446744073709551557ull, 18446744073709551556ull, 18446744073709551615ull})
        ok = ok && query(n);
    CHECK(ok);
    {
        log_formula p, s;
        CHECK(!log_formula_query(0, p, s).ok() && !log_formula_query(1, p, s).ok());
    }
    // digits: against mpmath, and the two formulas against each other, alone and on a team of up to 4 ranks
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
            team_options o;
            o.cpus = cpus.data(), o.width = unsigned(cpus.size());
            ts.resize(team_storage_bytes(o));
            if (team_prepare(&tm, o, ts.data(), ts.size()).ok()) width = o.width;
        }
    }
    const team_view alone{}, team_all = tm ? team_view{tm, 0, width} : team_view{};
    std::vector<uint64_t> ns;
    for (const reference &r : refs) {
        log_formula p, s;
        CHECK(log_formula_query(r.n, p, s).ok());
        const digits_out d = run_digits(log_constant(p), 100, alone);
        CHECK(d.integer == r.integer && d.fraction.size() >= 100 && d.fraction.compare(0, 100, r.fraction) == 0);
        ns.push_back(r.n);
    }
    for (int i = 0; i < 12; ++i) ns.push_back(2 + g() % (log_n_max - 1) / (i & 1 ? 1 : uint64_t(1) << 33));
    unsigned compared = 0;
    for (size_t i = 0; i < ns.size(); ++i) {
        log_formula p, s;
        CHECK(log_formula_query(ns[i], p, s).ok() && s.count);
        const digits_out a = run_digits(log_constant(p), 1500, i & 1 ? team_all : alone);
        const digits_out b = run_digits(log_constant(s), 1500, i & 1 ? alone : team_all);
        const size_t k = std::min(a.fraction.size(), b.fraction.size());
        CHECK(k >= 1490 && a.integer == b.integer && a.fraction.compare(0, k, b.fraction, 0, k) == 0);
        ++compared;
    }
    if (tm) team_destroy(tm);
    std::printf("series_logn_gate: %u formula pairs (n to 3000, random to 2^64, powers, primes near 2^31, 2^63, 2^64), "
                "digits of %zu n against mpmath and %u n primary = secondary to 1500 digits (team of %u); %.2f s\n",
                queried, std::size(refs), compared, width, gate::seconds() - t0);
    return gate::finish("series_logn_gate");
}
