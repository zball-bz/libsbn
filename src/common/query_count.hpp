// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 05 "一次规划": the test build counts the public queries (checked builds only; release builds have no counter
// and no state): one counter per operation's query, incremented once per call of its public query entry. A gate reads
// the counts around a fresh call (each operation queried once) and around a prepare or an execution (none).
#pragma once
#include <cstdint>
#include <type_traits>

#ifndef SBN4_CHECKED
#define SBN4_CHECKED 0
#endif
#ifndef SBN4_QUERY_TIMING
#define SBN4_QUERY_TIMING 0
#endif

namespace sbn4::detail {

enum class query_kind : unsigned {
    mul, mulmid, ntt48, spectrum, div, sqrt, gcd, gcdext, jacobi, format, parse,
    fp_mul, fp_inv, fp_div, fp_sqrt, fp_rsqrt, fp_cbrt, fp_exp, fp_log, fp_trig, fp_hyp, fp_root, fp_pow,
    series, constant, digits, harmonic, exp_basis, trig_basis, log_formula, prime_sieve, poly_sieve,
    count
};
inline constexpr const char *query_kind_name[unsigned(query_kind::count)] = {
    "mul", "mulmid", "ntt48", "spectrum", "div", "sqrt", "gcd", "gcdext", "jacobi", "format", "parse",
    "fp_mul", "fp_inv", "fp_div", "fp_sqrt", "fp_rsqrt", "fp_cbrt", "fp_exp", "fp_log", "fp_trig", "fp_hyp", "fp_root",
    "fp_pow", "series", "constant", "digits", "harmonic", "exp_basis", "trig_basis", "log_formula", "prime_sieve",
    "poly_sieve"};

#if SBN4_CHECKED || SBN4_QUERY_TIMING
// A query's key: the arguments that decide its plan (the sub-plan kinds' sites give them, field by field: no struct
// padding in a hash). 0: no key (the operations called once a call).
inline uint64_t key_mix(uint64_t h, uint64_t v) noexcept { return (h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2))) * 0xff51afd7ed558ccdull; }
template <class T> uint64_t key_word(T v) noexcept {
    if constexpr (std::is_pointer_v<T>) {
        return uint64_t(reinterpret_cast<uintptr_t>(v));
    } else if constexpr (std::is_floating_point_v<T>) {
        const double d = double(v);
        uint64_t u;
        __builtin_memcpy(&u, &d, 8);
        return u;
    } else {
        return uint64_t(v);
    }
}
template <class... T> uint64_t query_key(T... v) noexcept {
    uint64_t h = 0x243f6a8885a308d3ull;
    ((h = key_mix(h, key_word(v))), ...);
    return h | 1;   // (never 0)
}
// (relaxed atomic increments: the counts are a test's, read between calls; queries stay pure in what they return)
void count_query(query_kind, uint64_t key = 0) noexcept;
// the counts so far (out has query_kind::count entries)
void query_counts(uint64_t *out) noexcept;
// The keyed calls at nesting depth `depth` since query_mark(depth) whose key such a call had already used, per kind: a
// phase's direct sub-plans computed twice (an execution's at depth 0, a query's below its own at depth 1; what the
// sub-queries plan inside, their candidates, is theirs). The depth: a test's, one thread (gates in parallel ranks only
// blur it).
void query_mark(unsigned depth) noexcept;
void query_repeats(uint64_t *out) noexcept;
struct query_depth {
    query_depth() noexcept;
    ~query_depth();
};
#endif
#if SBN4_QUERY_TIMING
// The measurement build (tools/build.py --variant qtime, a probe's, single-threaded): each counted query is a scope;
// the outermost one's wall time adds to the total of its kind (nested queries are inside it).
struct query_scope {
    query_kind k;
    uint64_t t0;
    bool outer;
    explicit query_scope(query_kind) noexcept;
    ~query_scope();
};
void query_times(uint64_t *ns) noexcept;   // ns per kind (outermost scopes), query_kind::count entries
void query_reset() noexcept;
#endif

}  // namespace sbn4::detail

#if SBN4_QUERY_TIMING
#define SBN4_QUERY_SCOPE2(n) sbn4_query_scope_##n
#define SBN4_QUERY_SCOPE(n) SBN4_QUERY_SCOPE2(n)
#define SBN4_COUNT_QUERY(k) const ::sbn4::detail::query_scope SBN4_QUERY_SCOPE(__LINE__)(::sbn4::detail::query_kind::k)
#define SBN4_COUNT_QUERY_KEY(k, ...) SBN4_COUNT_QUERY(k)
#elif SBN4_CHECKED
#define SBN4_QUERY_SCOPE2(n) sbn4_query_depth_##n
#define SBN4_QUERY_SCOPE(n) SBN4_QUERY_SCOPE2(n)
#define SBN4_COUNT_QUERY(k)                                                     \
    ::sbn4::detail::count_query(::sbn4::detail::query_kind::k);                \
    const ::sbn4::detail::query_depth SBN4_QUERY_SCOPE(__LINE__)
#define SBN4_COUNT_QUERY_KEY(k, ...)                                                                          \
    ::sbn4::detail::count_query(::sbn4::detail::query_kind::k, ::sbn4::detail::query_key(__VA_ARGS__));     \
    const ::sbn4::detail::query_depth SBN4_QUERY_SCOPE(__LINE__)
#else
#define SBN4_COUNT_QUERY(k) ((void)0)
#define SBN4_COUNT_QUERY_KEY(k, ...) ((void)0)
#endif
// An operation's execution (its execute, or the run its one call and execute share; one a path): what it plans inside
// is one level below its caller's direct sub-plans (the repeat check of a phase: plan_once_gate).
#if SBN4_CHECKED && !SBN4_QUERY_TIMING
#define SBN4_EXECUTION_SCOPE() const ::sbn4::detail::query_depth sbn4_execution_depth_
#else
#define SBN4_EXECUTION_SCOPE() ((void)0)
#endif
