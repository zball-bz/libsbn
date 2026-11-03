// SPDX-License-Identifier: LGPL-3.0-or-later
// log(n)'s formulas (series/logn.hpp): for every n to 3000, random n of every bit length to 31, powers, primes near
// 2^31 and the largest n, both formulas are identities: prod ((x + 1) / (x - 1))^a (2^a for Zuniga's x = 0) = n^d,
// checked modulo two primes near 2^61 (no factoring: independent of the generator's), the x distinct, the secondary
// sharing none with the primary, at most 16 terms, the queries without allocation; n = 0, 1 and 2^31 refused. Digits:
// the primary's first 100 fraction digits of log n for ten n against mpmath (130 digits, truncated), and the primary's
// and the secondary's 1500 digits equal (two disjoint sets of series) for those and twelve random n, on a team of up
// to 4 ranks.
#include "series/logn.hpp"
#include "support/gate.hpp"
#include "team/team.hpp"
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
// prod ((x + 1) / (x - 1))^a = n^d modulo both primes
bool identity(const log_formula &f, uint64_t n) {
    for (uint64_t m : mods) {
        uint64_t num = 1, den = 1;
        for (unsigned i = 0; i < f.count; ++i) {
            const log_term &t = f.term[i];
            const uint64_t e = uint64_t(t.a < 0 ? -t.a : t.a);
            uint64_t u = t.x ? pow_mod(t.x + 1, e, m) : pow_mod(2, e, m), v = t.x ? pow_mod(t.x - 1, e, m) : 1;
            if (t.a < 0) std::swap(u, v);
            num = uint64_t(u128(num) * u % m), den = uint64_t(u128(den) * v % m);
        }
        if (num != uint64_t(u128(pow_mod(n, uint64_t(f.d), m)) * den % m)) return false;
    }
    return true;
}
bool well_formed(const log_formula &f, uint64_t n) {
    if (f.n != n || !f.count || f.count > constant_max_components || f.d < 1) return false;
    for (unsigned i = 0; i < f.count; ++i) {
        if (!f.term[i].a || f.term[i].x == 1 || f.term[i].x >= (uint64_t(1) << 32)) return false;
        for (unsigned j = 0; j < i; ++j)
            if (f.term[j].x == f.term[i].x) return false;
    }
    return identity(f, n);
}
bool disjoint(const log_formula &a, const log_formula &b) {
    for (unsigned i = 0; i < a.count; ++i)
        for (unsigned j = 0; j < b.count; ++j)
            if (a.term[i].x == b.term[j].x) return false;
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
};

}  // namespace

int main() {
    const double t0 = gate::seconds();
    gate::rng g(0x10'6e'2026);
    // formulas: every n to 1000, random n of 12 .. 31 bits, powers, primes near 2^31, the largest n
    bool ok = true;
    for (uint64_t n = 2; n <= 3000; ++n) ok = ok && query(n);
    for (unsigned b = 12; b <= 31; ++b)
        for (int i = 0; i < 48; ++i) {
            const uint64_t top = uint64_t(1) << (b - 1);
            ok = ok && query(top | (g() & (top - 1)));
        }
    for (uint64_t p = 2; p <= 7; ++p)
        for (uint64_t x = p; x <= log_n_max; x *= p) ok = ok && query(x);
    for (uint64_t n : {2147483647ull, 2147483629ull, 2147483587ull, 1073741789ull, 999999937ull, 1000003ull, 65537ull,
                       2147483646ull, 2147483645ull, 2147483600ull, 1999999973ull})
        ok = ok && query(n);
    CHECK(ok);
    {
        log_formula p, s;
        CHECK(!log_formula_query(0, p, s).ok() && !log_formula_query(1, p, s).ok() &&
              !log_formula_query(log_n_max + 1, p, s).ok());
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
    for (int i = 0; i < 12; ++i) ns.push_back(2 + g() % (log_n_max - 1));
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
    std::printf("series_logn_gate: %u formula pairs (n to 3000, random to 2^31, powers, primes near 2^31), digits of %zu "
                "n against mpmath and %u n primary = secondary to 1500 digits (team of %u); %.2f s\n",
                queried, std::size(refs), compared, width, gate::seconds() - t0);
    return gate::finish("series_logn_gate");
}
