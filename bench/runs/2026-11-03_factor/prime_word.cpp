// SPDX-License-Identifier: LGPL-3.0-or-later
// nt::is_prime_word per call and nt::is_prime_words per word (blocks of 64; every rest mode) on random odd n and on primes of 32 .. 104
// bits; ns per word, the best of the repeats. Build against build/native/libsbn4.a; run on one pinned CPU.
#include "nt/factor.hpp"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace sbn4::nt;
using u128 = unsigned __int128;
static uint64_t st = 7;
static uint64_t rnd() { st += 0x9e3779b97f4a7c15ull; uint64_t z = st; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static u128 bits(unsigned b) { const u128 x = (u128(rnd()) << 64) | rnd(); return (x & ((u128(1) << (b - 1)) - 1)) | (u128(1) << (b - 1)); }
template <class F> double best(F f, size_t n) {
    double b = 1e30;
    for (int r = 0; r < 7; ++r) {
        auto t = std::chrono::steady_clock::now();
        f();
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t).count() / n;
        if (ns < b) b = ns;
    }
    return b;
}
static volatile unsigned sink;
int main() {
    std::printf("bits  input      is_prime_word  words(pairs)  words(scalar)  words(auto)  pairs/word  scalar/word  auto/word\n");
    for (unsigned b : {32u, 40u, 50u, 64u, 72u, 81u, 90u, 104u}) {
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<u128> v;
            const size_t want = kind ? 512 : 4096;
            while (v.size() < want) {
                const u128 x = bits(b) | 1;
                if (!kind || is_prime_word(x)) v.push_back(x);
            }
            std::vector<uint8_t> out(v.size());
            const double one = best([&] { unsigned c = 0; for (u128 x : v) c += is_prime_word(x); sink = c; }, v.size());
            const double pairs = best([&] { is_prime_words(v.data(), v.size(), out.data(), nullptr, words_rest::pairs); sink = out[0]; }, v.size());
            const double scal = best([&] { is_prime_words(v.data(), v.size(), out.data(), nullptr, words_rest::scalar); sink = out[0]; }, v.size());
            const double aut = best([&] { is_prime_words(v.data(), v.size(), out.data()); sink = out[0]; }, v.size());
            std::printf("%4u  %-9s  %13.1f  %12.1f  %13.1f  %11.1f  %10.2f  %11.2f  %9.2f\n", b, kind ? "primes" : "random odd", one, pairs, scal, aut, pairs / one, scal / one, aut / one);
        }
    }
}
