// scratch probe: the polynomial value sieve per term (W1), its prepare, and two references on the same terms:
// a smallest-prime-factor table over the values (when it fits) and trial division by the primes up to isqrt.
// args: N [K0]  env: FORMS=chud|quad|lin  ROUNDS  REF=1  FULL=1  SBN_PERF_CPUS (a team, the caller on the first)
#include "sieve/poly_sieve.hpp"
#include "sieve/prime_sieve.hpp"
#include "sieve/word.hpp"
#include "team/team.hpp"
#include <sched.h>
#include <sstream>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
using namespace sbn4; using namespace sbn4::sieve;
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
struct sum_t { struct alignas(64) slot { uint64_t s = 0, n = 0; } r[64]; };   // a line per rank
static bool getenv_full = false;   // FULL=1: the visitor reads every prime too
static void fn(void *ctx, unsigned rank, const poly_chunk &ch) {
    auto &S = *static_cast<sum_t *>(ctx);
    for (uint32_t j = 0; j < ch.terms; ++j)
        for (uint32_t i = 0; i < ch.forms; ++i) {
            uint64_t h = poly_cofactor(ch, j, i) + poly_count(ch, j, i);
            if (getenv_full)
                for (unsigned s = 0; s < poly_count(ch, j, i); ++s) h += uint64_t(poly_prime(ch, j, i, s)) * poly_exponent(ch, j, i, s);
            S.r[rank].s += h, ++S.r[rank].n;
        }
}
static uint64_t value(const poly_form &f, uint64_t k) { __int128 v = 0; for (int i = int(f.degree); i >= 0; --i) v = v * __int128(k) + f.c[i]; return uint64_t(v); }
int main(int argc, char **argv) {
    const uint64_t N = uint64_t(strtod(argv[1], 0)), K0 = argc > 2 ? uint64_t(strtod(argv[2], 0)) : 1;
    const char *fs = getenv("FORMS") ? getenv("FORMS") : "chud";
    std::vector<int> cpus;
    { std::istringstream in(getenv("SBN_PERF_CPUS") ? getenv("SBN_PERF_CPUS") : "3"); std::string it; while (std::getline(in, it, ',')) cpus.push_back(atoi(it.c_str())); }
    const unsigned W = unsigned(cpus.size());
    team *tm = nullptr;
    std::vector<uint8_t> ts;
    if (W > 1) {
        cpu_set_t first; CPU_ZERO(&first); CPU_SET(cpus[0], &first);
        sched_setaffinity(0, sizeof first, &first);
        team_options o; o.cpus = cpus.data(); o.width = W; ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) return 1;
    }
    const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 3;
    getenv_full = getenv("FULL") != nullptr;
    std::vector<poly_form> forms;
    if (!strcmp(fs, "chud")) forms = {linear_form(1, 0), linear_form(6, -5), linear_form(2, -1), linear_form(6, -1)};
    else if (!strcmp(fs, "quad")) forms = {poly_form{{1, 0, 1, 0, 0}, 2, 0}};
    else forms = {linear_form(1, 0)};
    const poly_sieve_spec s{forms.data(), unsigned(forms.size()), K0, K0 + N, 0};
    poly_sieve_plan p{};
    if (!poly_sieve_query(s, {0, W}, p).ok()) { printf("query refused\n"); return 1; }
    std::vector<uint8_t> table(p.table_bytes + 64), prep(p.prepare_bytes + 64), run(p.frame_bytes + 64);
    auto al = [](std::vector<uint8_t> &v) { return reinterpret_cast<uint8_t *>((uintptr_t(v.data()) + 63) & ~uintptr_t(63)); };
    double tp = 1e9, tr = 1e9; sum_t S;
    poly_roots roots{};
    for (int r = 0; r < rounds; ++r) {
        frame f(al(prep), p.prepare_bytes);
        const team_view tv = tm ? team_view{tm, 0, W} : team_view{};
        double t0 = now(); roots = poly_sieve_prepare(p, exec{f, tv}, al(table)); tp = std::min(tp, now() - t0);
        frame g(al(run), p.frame_bytes);
        S = {};
        t0 = now(); poly_sieve_run(p, roots, exec{g, tv}, fn, &S); tr = std::min(tr, now() - t0);
    }
    uint64_t sum = 0; for (unsigned r = 0; r < 64; ++r) sum += S.r[r].s;
    printf("W%u %u ranks ", W, p.width);
    printf("%s [%.3g, %.3g) %zu forms: run %.2f ns/term (%.4f s), prepare %.4f s; P %llu primes %llu chunk %llu small %llu cap %u rec %u B, table %.1f KB cursor %.1f KB  sum %llx\n",
           fs, double(K0), double(K0 + N), forms.size(), 1e9 * tr / N, tr, tp, (unsigned long long)p.prime_bound,
           (unsigned long long)p.table_primes, (unsigned long long)p.chunk_terms, (unsigned long long)p.small_max, p.cap,
           p.record_bytes, p.table_bytes / 1e3, p.cursor_bytes / 1e3, (unsigned long long)sum);
    if (getenv("REF")) {
        // the smallest-prime-factor table over [0, largest] (uint32), when at most 1 GB
        uint64_t L = 0; for (unsigned i = 0; i < p.count; ++i) L = std::max(L, p.largest[i]);
        if (L < (uint64_t(1) << 28)) {
            double t0 = now();
            std::vector<uint32_t> spf(L + 1, 0);
            for (uint64_t i = 2; i <= L; ++i) if (!spf[i]) for (uint64_t j = i; j <= L; j += i) if (!spf[j]) spf[j] = uint32_t(i);
            const double tb = now() - t0;
            t0 = now(); uint64_t h = 0;
            for (uint64_t k = K0; k < K0 + N; ++k) for (auto &f : forms) { uint64_t v = value(f, k); while (v > 1) { const uint32_t q = spf[v]; unsigned e = 0; while (v % q == 0) v /= q, ++e; h += uint64_t(q) * e; } }
            const double tf = now() - t0;
            printf("    spf table: build %.3f s (%.1f MB), factor %.2f ns/term  (%llx)\n", tb, (L + 1) * 4 / 1e6, 1e9 * tf / N, (unsigned long long)h);
        }
        // trial division by the primes up to isqrt (from the table's primes), on the first min(N, 2e5) terms
        std::vector<uint32_t> pr; { std::vector<uint8_t> c(p.prime_bound + 1); for (uint64_t i = 2; i <= p.prime_bound; ++i) if (!c[i]) { pr.push_back(uint32_t(i)); for (uint64_t j = i * i; j <= p.prime_bound; j += i) c[j] = 1; } }
        const uint64_t M = std::min<uint64_t>(N, 200000);
        double t0 = now(); uint64_t h = 0;
        for (uint64_t k = K0; k < K0 + M; ++k) for (auto &f : forms) { uint64_t v = value(f, k); for (uint32_t q : pr) { if (uint64_t(q) * q > v) break; if (v % q == 0) { unsigned e = 0; while (v % q == 0) v /= q, ++e; h += uint64_t(q) * e; } } h += v; }
        printf("    trial division: %.2f ns/term (first %llu terms)  (%llx)\n", 1e9 * (now() - t0) / M, (unsigned long long)M, (unsigned long long)h);
    }
    if (tm) team_destroy(tm);
}
