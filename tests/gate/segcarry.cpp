// SPDX-License-Identifier: LGPL-3.0-or-later
// Integer oracle for the carry transfer, independently rippling a multiword
// addition through every limb. The SIMD/codec oracle is pq16_segcarry.cpp.
#include "core/pq16/segcarry.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace sc = sbn4::core::pq16::segcarry;
using sc::wide;
using words = std::vector<uint64_t>;

namespace {
wide ripple(words &v, wide c) {
    for (auto &x : v) {
        const wide t = wide(x) + c;
        x = uint64_t(t);
        c = t >> 64;
    }
    return c;
}

void check(const words &u, wide h, wide c) {
    const auto s = sc::summarize(u.data(), u.size(), h);
    auto expected = u;
    const wide tail = h + ripple(expected, c);
    CHECK(sc::apply(s.carry, c) == tail);
    auto got = u;
    CHECK(sc::repair(got.data(), s, c) == tail);
    CHECK(got == expected);

    // A clipped callback observes no unowned stores and never reads output.
    // Canary slots make the segment boundaries explicit, including m=2.
    words clipped(u.size() + 2, 0xa703d2ee5b74fe19ull);
    const size_t lo = 1, hi = u.size() - 1;
    for (size_t i = lo; i < hi; ++i) clipped[i + 1] = u[i];
    size_t calls = 0;
    const wide clipped_tail = sc::repair(s, c, [&](size_t i, uint64_t value) {
        CHECK(i < u.size());
        ++calls;
        if (i >= lo && i < hi) clipped[i + 1] = value;
    });
    CHECK(clipped_tail == tail);
    CHECK(calls <= u.size());
    CHECK(!c || calls != 0);
    CHECK(clipped.front() == 0xa703d2ee5b74fe19ull);
    CHECK(clipped.back() == 0xa703d2ee5b74fe19ull);
    for (size_t i = 0; i < u.size(); ++i)
        CHECK(clipped[i + 1] == (i >= lo && i < hi ? expected[i] : 0xa703d2ee5b74fe19ull));

    sc::builder stream;
    stream.append(u[0]);
    stream.append(u.data() + 1, u.size() - 1);
    const auto streamed = stream.finish(h);
    CHECK(streamed.words == s.words && streamed.first_non_ff == s.first_non_ff &&
          streamed.non_ff_word == s.non_ff_word && streamed.low[0] == s.low[0] && streamed.low[1] == s.low[1]);
    CHECK(streamed.carry.base == s.carry.base && streamed.carry.threshold == s.carry.threshold);
}

void boundaries() {
    constexpr uint64_t vals[] = {0, 1, 2, UINT64_MAX - 2, UINT64_MAX - 1, UINT64_MAX};
    const wide highs[] = {0, 1, sc::radix - 1, sc::radix, sc::raw_high_limit};
    const wide carries[] = {0, 1, 2, sc::radix - 1, sc::radix, sc::radix + 1, sc::carry_limit};
    for (size_t n : {size_t(2), size_t(3), size_t(8), size_t(65)}) {
        for (uint64_t a : vals) for (uint64_t b : vals) {
            for (size_t stop : {size_t(2), n - 1, n}) {
                words u(n, UINT64_MAX); u[0] = a; u[1] = b;
                if (stop < n) u[stop] = UINT64_MAX - 1;
                for (wide h : highs) for (wide c : carries) check(u, h, c);
            }
        }
    }
    // Explicit low-128 wrap (129-bit true sum), thresholds 1, beta, H,
    // and the saturated 2*beta which must remain a constant function.
    for (wide threshold : {wide(1), sc::radix, sc::carry_limit, sc::never}) {
        const wide low = wide(0) - threshold;
        words u{uint64_t(low), uint64_t(low >> 64), UINT64_MAX, UINT64_MAX};
        const auto s = sc::summarize(u.data(), u.size(), 7);
        CHECK(s.carry.threshold == threshold);
        for (wide c : {wide(0), threshold - 1, std::min(threshold, sc::carry_limit), sc::carry_limit}) check(u, 7, c);
    }
    const words zero(3);
    CHECK(sc::summarize(zero.data(), zero.size(), 0).carry.threshold == sc::never);
    CHECK(sc::prefix(nullptr, 0, sc::carry_limit, nullptr) == sc::carry_limit);
}

sc::segment random_segment(gate::rng &r, words &u) {
    u.assign(2 + r.below(31), UINT64_MAX);
    // Frequent thresholds instead of almost-always-constant random words.
    const wide ts[] = {1, 2, sc::radix - 1, sc::radix, sc::radix + 1,
                       sc::carry_limit, sc::never};
    const wide threshold = ts[r.below(std::size(ts))];
    const wide low = wide(0) - threshold;
    u[0] = uint64_t(low); u[1] = uint64_t(low >> 64);
    if (r.below(3) == 0) for (auto &x : u) x = r();
    const wide highs[] = {0, 1, 2, sc::radix - 1, sc::radix, sc::raw_high_limit};
    return sc::summarize(u.data(), u.size(), highs[r.below(std::size(highs))]);
}

void composition_and_prefix() {
    gate::rng r(0x5e6ca229);
    for (unsigned run = 0; run < 2000; ++run) {
        std::array<words, 3> raw;
        std::array<sc::segment, 3> s;
        for (unsigned i = 0; i < 3; ++i) s[i] = random_segment(r, raw[i]);
        const auto ab = sc::compose(s[1].carry, s[0].carry);
        const auto lhs = sc::compose(s[2].carry, ab);
        const auto rhs = sc::compose(sc::compose(s[2].carry, s[1].carry), s[0].carry);
        std::array<wide, 10> inputs{0, 1, sc::radix - 1, sc::radix, sc::carry_limit,
                                   s[0].carry.threshold - 1,
                                   std::min(s[0].carry.threshold, sc::carry_limit),
                                   wide(r()), wide(r()) + sc::radix, 2};
        for (wide initial : inputs) {
            std::array<wide, 3> incoming;
            const wide out = sc::prefix(s.data(), s.size(), initial, incoming.data());
            CHECK(sc::apply(ab, initial) == sc::apply(s[1].carry, sc::apply(s[0].carry, initial)));
            CHECK(sc::apply(lhs, initial) == out && sc::apply(rhs, initial) == out);
            wide expected = initial;
            for (size_t i = 0; i < s.size(); ++i) {
                auto v = raw[i], got = raw[i];
                CHECK(incoming[i] == expected);
                expected = s[i].carry.base + ripple(v, expected);
                CHECK(sc::repair(got.data(), s[i], incoming[i]) == expected);
                CHECK(got == v);
            }
            CHECK(out == expected);
        }
    }
    // An explicit direction check: g(f(0)) = 8, f(g(0)) = 1.
    const sc::transfer f{1, sc::never}, g{7, 1};
    CHECK(sc::apply(sc::compose(g, f), 0) == 8);
    CHECK(sc::apply(sc::compose(f, g), 0) == 1);
    CHECK(sc::apply(sc::compose({sc::carry_limit, sc::never}, f), 0) == sc::carry_limit);
    CHECK(sc::apply(sc::compose(g, {sc::carry_limit, sc::never}), 0) == 8);
}
}

int main() {
    boundaries();
    composition_and_prefix();
    std::printf("segcarry metadata: segment=%zu transfer=%zu builder=%zu align=%zu\n",
                sizeof(sc::segment), sizeof(sc::transfer), sizeof(sc::builder), alignof(sc::segment));
    return gate::finish("segcarry");
}
