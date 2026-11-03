// SPDX-License-Identifier: LGPL-3.0-or-later
// Test-only segmented emit driver. Production pq16.cpp remains unchanged.
// Real cases construct a legal pre-emit spectrum using the existing transforms;
// the original vx_emit is the oracle. Full logical-limb buffers below are test
// witnesses, not a proposed production scratch layout. In particular we compare
// signed tail [size, tail_end), not the partly unwritten shadow [tail_base,size).
// Unsigned B16/B20 synthetic pack cases are reported separately: B20u has no
// admitted production shape, and B16u does not use the production vx driver.
#include "core/pq16/avx512/pq16.cpp"
#include "core/pq16/segcarry.hpp"
#include "gen/znver5/pq16_envelope.hpp"
#include "gen/znver5/pq16_fold.hpp"
#include "support/gate.hpp"
#include "support/guard.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

namespace {
using namespace sbn4::core::pq16;
namespace carry = sbn4::core::pq16::segcarry;
using word = uint64_t;
using wide = carry::wide;
using words = std::vector<word>;
gate::rng random(0x5345474341525259ull);

struct counts {
    size_t products = 0, squares = 0, emits = 0, codec_only = 0;
    size_t linear_shapes = 0, cyclic_shapes = 0, wrapped = 0;
    size_t repaired_payload = 0, repaired_tail = 0, repaired_omitted = 0;
    bool tail_next = false, tail_last = false;
    bool narrow16 = false, wide16 = false, generic16 = false, multi16 = false;
} done;

struct aligned_bytes {
    void *p;
    size_t size;
    explicit aligned_bytes(size_t bytes)
        : p(std::aligned_alloc(4096, ((bytes + 4095) / 4096) * 4096)), size(bytes) {
        if (!p) std::abort();
    }
    ~aligned_bytes() { std::free(p); }
};

struct prepared {
    aligned_bytes memory;
    sbn4::frame frame;
    Tables *tables;
    explicit prepared(Shape shape)
        : memory(table_bytes(shape)), frame(memory.p, memory.size), tables(prepare(frame, shape)) {
        CHECK(frame.used() <= memory.size);
        CHECK(tables->ct != nullptr);
    }
};

wide trailing(const q_chain &chain) {
    word high;
    std::memcpy(&high, reinterpret_cast<const char *>(&chain.prev_hi) + 56, sizeof high);
    return wide(high) + chain.cin;
}

word high_lane(const q_chain &chain) {
    word high;
    std::memcpy(&high, reinterpret_cast<const char *>(&chain.prev_hi) + 56, sizeof high);
    return high;
}

void fill(words &v, unsigned pattern, unsigned B) {
    std::fill(v.begin(), v.end(), 0);
    const size_t nd = 64 * v.size() / B;
    const word half = word(1) << (B - 1), max = (word(1) << B) - 1;
    auto digit = [&](size_t j, word d) {
        const size_t bit = j * B, k = bit / 64;
        const unsigned shift = unsigned(bit % 64);
        v[k] |= d << shift;
        if (shift + B > 64 && k + 1 < v.size()) v[k + 1] |= d >> (64 - shift);
    };
    switch (pattern % 12) {
    case 0: std::fill(v.begin(), v.end(), UINT64_MAX); break;
    case 1: for (auto &x : v) x = random(); break;
    case 2: for (size_t j = 0; j < v.size(); ++j) v[j] = j & 1 ? 0 : UINT64_MAX; break;
    case 3: v.front() = v.back() = UINT64_MAX; break;
    case 4: std::fill(v.begin(), v.begin() + v.size() / 2, UINT64_MAX); break;
    case 5: std::fill(v.begin(), v.end(), 0x8000800080008000ull); break;
    case 6: for (size_t j = 0; j < nd; ++j) digit(j, j & 1 ? half - 1 : half); break;
    case 7: for (size_t j = 0; j < nd; ++j) digit(j, half); break;
    case 8: for (size_t j = 0; j < nd; ++j) digit(j, half - 1); break;
    case 9: for (size_t j = 0; j < nd; ++j) digit(j, (j / 5) & 1 ? half - 1 : half); break;
    case 10: for (size_t j = 0; j < nd; ++j) digit(j, random() & 1 ? half - 1 : half); break;
    default: for (size_t j = 0; j < nd; ++j) digit(j, max); break;
    }
}

std::vector<unsigned> cuts(unsigned groups, unsigned kind) {
    std::vector<unsigned> out{0, groups};
    if (kind == 1) {
        const unsigned p = std::min(8u, groups);
        for (unsigned i = 1; i < p; ++i) out.push_back(i * groups / p);
    } else if (kind == 2) {
        for (unsigned v : {1u, 2u, groups / 2, groups / 2 + 1, groups - 1})
            if (v < groups) out.push_back(v);
        if (groups / 2) out.push_back(groups / 2 - 1);
        if (groups > 2) out.push_back(groups - 2);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

template<unsigned B, bool S>
bool close(vx_fronts<B,S> &fronts, q_chain *chains, unsigned nf, size_t limbs_front, bool cyclic) {
    if (cyclic) return q_chains_close_cyc(fronts.target.r, int64_t(fronts.target.size), chains, nf, limbs_front) != 0;
    return fronts.close(chains, nf, limbs_front);
}

template<unsigned B, bool S>
void scatter(const words &logical, const vx_fronts<B,S> &fronts) {
    const auto &t = fronts.target;
    std::memcpy(t.r, logical.data(), t.size * sizeof(word));
    if (t.tail)
        for (size_t i = t.size; i < t.tail_end; ++i) t.tail[i - t.tail_base] = logical[i];
}

// Values are the exact qcv vectors produced by the old last-transform stage,
// stored front-major. Both paths call the original codec; only integer carries
// across whole 64-digit (B-limb) blocks are split and repaired.
template<unsigned B, bool S>
void pack_test(const std::vector<qcv> &values, unsigned nf, unsigned len, size_t size,
               unsigned terms, bool cyclic, const word *oracle = nullptr,
               const word *oracle_tail = nullptr, bool oracle_ok = true) {
    const size_t limbs_front = size_t(len) * B / 32, total = nf * limbs_front;
    const size_t tail_words = S && !cyclic ? limbs_front + B + 24 : 0;
    CHECK(size && size <= total && len % 32 == 0);
    gate::guarded<word> baseline(size), baseline_tail(tail_words);
    vx_fronts<B,S> original(baseline.data(), size, tail_words ? baseline_tail.data() : nullptr,
                            nf, limbs_front, terms);
    if constexpr(B == 16) {
        done.narrow16 |= S && original.narrow;
        done.wide16 |= S && original.wide;
        done.generic16 |= !S || original.F + 1 < nf || (!original.narrow && !original.wide);
    }
    if constexpr(S) if (!cyclic) {
        done.tail_next |= original.F + 1 < nf;
        done.tail_last |= original.F + 1 == nf;
    }
    words serial(total, 0xccccccccccccccccull);
    auto full = original;
    full.target = {serial.data(), total, nullptr, 0, 0};
    std::array<q_chain,7> serial_chains{};
    if (!cyclic) full.init(serial_chains[0]);
    for (unsigned j = 0; j < len; j += vx_seg) {
        const unsigned points = std::min(vx_seg, len - j);
        for (unsigned f = 0; f < nf; ++f) {
            vx_pack_seg<B,S>(full, serial_chains[f], f, values.data() + size_t(f) * len / 8 + j / 8,
                             size_t(f) * len + j, points);
            if constexpr(B == 16) done.multi16 |= serial_chains[f].cin > 1;
        }
    }
    scatter(serial, original);
    const bool serial_ok = close(original, serial_chains.data(), nf, limbs_front, cyclic);
    if (oracle) {
        CHECK_MSG(serial_ok == oracle_ok, "vx_emit close B%u S%d nf%u len%u size%zu cyc%d", B, S, nf, len, size, cyclic);
        CHECK(std::memcmp(baseline.data(), oracle, size * sizeof(word)) == 0);
        if (tail_words)
            CHECK(std::memcmp(baseline_tail.data() + size - original.target.tail_base,
                              oracle_tail + size - original.target.tail_base,
                              (original.target.tail_end - size) * sizeof(word)) == 0);
    }
    for (unsigned kind = 0; kind < 3; ++kind) {
        const auto boundaries = cuts(len / 32, kind);
        const size_t ns = boundaries.size() - 1;
        gate::guarded<word> actual(size), tail(tail_words);
        vx_fronts<B,S> target(actual.data(), size, tail_words ? tail.data() : nullptr, nf, limbs_front, terms);
        words logical(total, 0xddddddddddddddddull);
        auto zero = target;
        zero.target = {logical.data(), total, nullptr, 0, 0};
        std::vector<carry::segment> summaries(nf * ns);
        std::vector<q_chain> last(nf * ns);
        // Reverse independent task order deliberately. Within a segment the
        // original codec/chain order is retained, with a zero incoming boundary.
        for (unsigned f = nf; f-- > 0;) for (size_t s = ns; s-- > 0;) {
            const size_t at = size_t(f) * ns + s;
            carry::builder builder;
            for (unsigned g = boundaries[s]; g < boundaries[s + 1]; ++g) {
                const unsigned j = 32 * g;
                vx_pack_seg<B,S>(zero, last[at], f, values.data() + size_t(f) * len / 8 + j / 8,
                                 size_t(f) * len + j, 32);
                builder.append(logical.data() + size_t(f) * limbs_front + size_t(g) * B, B);
                if constexpr(B == 16) done.multi16 |= last[at].cin > 1;
            }
            summaries[at] = builder.finish(trailing(last[at]));
            CHECK(summaries[at].words == size_t(boundaries[s + 1] - boundaries[s]) * B);
        }
        // Materialize only the producer's effective output/witness window
        // BEFORE repair. The callback below must update this clipped target;
        // scattering the repaired full buffer afterwards would hide mask bugs.
        // The unused shadow [tail_base,size) is deliberately not materialized.
        scatter(logical, target);
        std::array<q_chain,7> repaired_chains{};
        for (unsigned f = 0; f < nf; ++f) {
            std::vector<wide> incoming(ns);
            const wide initial = S && !cyclic && f == 0 ? wide(target.m) : 0;
            const auto *segments = summaries.data() + size_t(f) * ns;
            const wide result = carry::prefix(segments, ns, initial, incoming.data());
            auto transfer = segments[0].carry; // this transfer family has no identity element
            for (size_t s = 1; s < ns; ++s) transfer = carry::compose(segments[s].carry, transfer);
            CHECK(carry::apply(transfer, initial) == result);
            for (size_t s = 0; s < ns; ++s) {
                const size_t start = size_t(f) * limbs_front + size_t(boundaries[s]) * B;
                const wide out = carry::repair(segments[s], incoming[s], [&](size_t i, word value) {
                    CHECK(i < segments[s].words);
                    if (i >= segments[s].words) return;
                    const size_t position = start + i;
                    logical[position] = value;
                    const auto &t = target.target;
                    if (position < t.size) {
                        t.r[position] = value;
                        ++done.repaired_payload;
                    } else if (t.tail && position >= t.tail_base && position < t.tail_end) {
                        t.tail[position - t.tail_base] = value;
                        ++done.repaired_tail;
                    } else {
                        ++done.repaired_omitted;
                    }
                });
                CHECK(out == carry::apply(segments[s].carry, incoming[s]));
                CHECK(out == (s + 1 < ns ? incoming[s + 1] : result));
            }
            repaired_chains[f] = last[size_t(f) * ns + ns - 1];
            const wide hi = high_lane(repaired_chains[f]);
            CHECK(result >= hi && result - hi <= UINT_MAX);
            if (result >= hi && result - hi <= UINT_MAX) repaired_chains[f].cin = unsigned(result - hi);
            CHECK(result == trailing(serial_chains[f]));
            CHECK(repaired_chains[f].cin == serial_chains[f].cin);
            CHECK(std::memcmp(&repaired_chains[f].prev_hi, &serial_chains[f].prev_hi, sizeof(sb_vec)) == 0);
        }
        CHECK_MSG(logical == serial, "raw logical limbs B%u S%d nf%u len%u size%zu cuts%u cyc%d", B, S, nf, len, size, kind, cyclic);
        CHECK(std::memcmp(actual.data(), logical.data(), size * sizeof(word)) == 0);
        if (tail_words)
            CHECK(std::memcmp(tail.data() + size - target.target.tail_base, logical.data() + size,
                              (target.target.tail_end - size) * sizeof(word)) == 0);
        CHECK(close(target, repaired_chains.data(), nf, limbs_front, cyclic) == serial_ok);
        CHECK(std::memcmp(actual.data(), baseline.data(), size * sizeof(word)) == 0);
        if (tail_words)
            CHECK(std::memcmp(tail.data() + size - target.target.tail_base,
                              baseline_tail.data() + size - original.target.tail_base,
                              (target.target.tail_end - size) * sizeof(word)) == 0);
        CHECK(actual.intact() && tail.intact());
        ++done.emits;
    }
    CHECK(baseline.intact() && baseline_tail.intact());
}

template<unsigned B, bool S>
void product_case(const prepared &p, size_t an, size_t bn, unsigned pattern, bool square, bool cyclic) {
    const auto &t = *p.tables->ct;
    const Shape shape = t.shape;
    if (square) bn = an;
    CHECK(cyclic ? cyclic_supported(shape, an, bn) : supported(shape, an, bn, 1));
    words a(an), b(square ? 0 : bn);
    fill(a, pattern, B);
    if (!square) fill(b, pattern, B);
    const word *right = square ? a.data() : b.data();
    const auto keep_a = a, keep_b = b;
    aligned_bytes work(32 * size_t(shape.nfull) + PQ16_SPECTRA_SLACK);
    double *A, *D;
    pq16_spectra(work.p, shape.nfull, square, &A, &D);
    auto forward = [&](double *out, const word *in, size_t n) {
        switch (shape.radix) {
        case 1: vx_forward<1,B,S>(out, in, n, t); break;
        case 3: vx_forward<3,B,S>(out, in, n, t); break;
        case 5: vx_forward<5,B,S>(out, in, n, t); break;
        default: vx_forward<7,B,S>(out, in, n, t); break;
        }
    };
    if (!square) forward(D, right, bn);
    forward(A, a.data(), an);
    switch (shape.radix) {
    case 1: ct_pointwise<1>(A,D,t); break;
    case 3: ct_pointwise<3>(A,D,t); break;
    case 5: ct_pointwise<5>(A,D,t); break;
    default: ct_pointwise<7>(A,D,t); break;
    }
    for (unsigned f = 0; f < shape.radix; ++f) {
        auto *data = A + 2 * size_t(f) * shape.branch;
        if (shape.radix == 1) pq16_inv_r8_only(data, shape.branch, t.core);
        else pq16_odd_inv(data, shape.branch, t.core);
    }
    const unsigned nf = shape.radix == 1 ? 4 : shape.radix;
    const unsigned len = shape.radix == 1 ? shape.branch / 4 : shape.branch;
    const size_t size = cyclic ? cyclic_period(shape) : an + bn;
    const unsigned terms = cyclic ? unsigned(std::max<size_t>(shape.nfull, 64 * std::min(an,bn) / B + 1)) : shape.nfull;
    const size_t tail_words = S && !cyclic ? vx_tail_limbs(shape) : 0;
    gate::guarded<word> oracle(size), tail(tail_words);
    const bool ok = vx_emit<B,S>(oracle.data(), size, A, t, tail_words ? tail.data() : nullptr, terms, cyclic);
    CHECK_MSG(ok, "original vx_emit rejected N%u M%u B%u S%d %zux%zu cyc%d pattern%u", shape.nfull, shape.radix, B, S, an, bn, cyclic, pattern);
    std::vector<qcv> values(size_t(nf) * len / 8);
    alignas(64) qcv stage[7 * vx_seg / 8];
    for (unsigned j = 0; j < len; j += vx_seg) {
        const unsigned points = std::min(vx_seg, len - j);
        switch (shape.radix) {
        case 1: vx_r22_out(stage,A,j,points,shape.branch,*t.core); break;
        case 3: vx_radix_out<3>(stage,A,j,points,t); break;
        case 5: vx_radix_out<5>(stage,A,j,points,t); break;
        default: vx_radix_out<7>(stage,A,j,points,t); break;
        }
        for (unsigned f = 0; f < nf; ++f)
            std::memcpy(values.data() + size_t(f) * len / 8 + j / 8,
                        stage + size_t(f) * vx_seg / 8, points / 8 * sizeof(qcv));
    }
    pack_test<B,S>(values,nf,len,size,terms,cyclic,oracle.data(),tail_words ? tail.data() : nullptr,ok);
    CHECK(a == keep_a && b == keep_b && oracle.intact() && tail.intact());
    ++done.products;
    done.squares += square;
    done.wrapped += S && cyclic && (an == cyclic_period(shape) || bn == cyclic_period(shape));
}

void dispatch(const prepared &p, size_t an, size_t bn, unsigned pattern, bool square, bool cyclic) {
    const auto s = p.tables->shape;
#define CASE(B) case B: if(s.balanced)product_case<B,true>(p,an,bn,pattern,square,cyclic);else product_case<B,false>(p,an,bn,pattern,square,cyclic); break
    switch (s.bits) {
    case 16: product_case<16,true>(p,an,bn,pattern,square,cyclic); break;
    CASE(17); CASE(18); CASE(19);
    case 20: product_case<20,true>(p,an,bn,pattern,square,cyclic); break;
    default: CHECK(false); break;
    }
#undef CASE
}

bool vx_shape(unsigned recipe, unsigned bits, bool balanced) {
    return recipe == unsigned(Recipe::CooleyTukeyPQ) && (bits > 16 || balanced);
}

unsigned family(Shape s) {
    const unsigned m = s.radix == 1 ? 0 : s.radix == 3 ? 1 : s.radix == 5 ? 2 : 3;
    return (s.bits - 16) * 8 + (s.balanced ? 4 : 0) + m;
}

Shape shape_of(const sbn4::gen::pq16_admitted &r) {
    return {r.nfull,r.branch,r.radix,false,Recipe(r.recipe),r.bits,r.balanced};
}
Shape shape_of(const sbn4::gen::pq16_fold_admitted &r) {
    return {r.nfull,r.branch,r.radix,false,Recipe(r.recipe),r.bits,r.balanced};
}

void linear_cases() {
    std::array<const sbn4::gen::pq16_admitted *,40> representatives{};
    size_t expected = 0;
    for (const auto &r : sbn4::gen::pq16_envelope_worst) {
        if (!vx_shape(r.recipe,r.bits,r.balanced)) continue;
        const Shape s = shape_of(r);
        CHECK(sbn4::core::pq16_supported(s,r.an,r.bn));
        prepared p(s);
        dispatch(p,r.an,r.bn,r.pattern,false,false);
        ++expected;
        ++done.linear_shapes;
        auto &rep = representatives[family(s)];
        if (r.nfull <= 16384 && (!rep || r.nfull > rep->nfull)) rep = &r;
    }
    CHECK(expected == 148);
    size_t families = 0;
    for (const auto *r : representatives) if (r) {
        ++families;
        const Shape s = shape_of(*r);
        prepared p(s);
        const size_t total = r->an + r->bn;
        auto run_total = [&](size_t n, unsigned pattern) {
            const size_t an = n - n / 2, bn = n / 2;
            if (an && bn && supported(s,an,bn,1)) dispatch(p,an,bn,pattern,false,false);
        };
        const size_t sq = total / 2;
        if (supported(s,sq,sq,1)) dispatch(p,sq,sq,0,true,false);
        if (supported(s,total-1,1,1)) dispatch(p,total-1,1,2,false,false);
        for (int delta : {-1,0,1}) {
            const size_t bound = total - total % s.bits;
            if (bound > 1) run_total(size_t(ptrdiff_t(bound) + delta),1);
        }
        if (s.balanced) {
            const unsigned nf = s.radix == 1 ? 4 : s.radix;
            const size_t front_words = size_t(s.radix == 1 ? s.branch/4 : s.branch) * s.bits / 32;
            for (unsigned f = 1; f <= nf; ++f) for (int delta : {-1,0,1})
                run_total(size_t(ptrdiff_t(size_t(f)*front_words) + delta),delta ? 9 : 0);
        }
    }
    CHECK(families == 32);
}

void cyclic_cases() {
    std::array<const sbn4::gen::pq16_fold_admitted *,40> representatives{};
    size_t expected = 0;
    for (const auto &r : sbn4::gen::pq16_fold_worst) {
        if (!vx_shape(r.recipe,r.bits,r.balanced)) continue;
        const Shape s = shape_of(r);
        CHECK(r.an + r.bn >= r.lo && r.an + r.bn <= r.hi);
        prepared p(s);
        dispatch(p,r.an,r.bn,r.pattern,false,true);
        ++expected;
        ++done.cyclic_shapes;
        auto &rep = representatives[family(s)];
        if (r.nfull <= 16384 && (!rep || r.nfull > rep->nfull)) rep = &r;
    }
    CHECK(expected == 148);
    size_t families = 0;
    for (const auto *r : representatives) if (r) {
        ++families;
        const Shape s = shape_of(*r);
        prepared p(s);
        const size_t total = r->hi - (r->hi & 1);
        CHECK(total >= r->lo);
        dispatch(p,total/2,total/2,0,true,true);
        // The full-period high operand exercises wrapped signed input carry;
        // the total remains inside the independently admitted fold range.
        if (r->hi > r->ring && cyclic_supported(s,r->ring,r->hi-r->ring))
            dispatch(p,r->ring,r->hi-r->ring,0,false,true);
    }
    CHECK(families == 32);
}

template<unsigned B>
void synthetic_unsigned() {
    // Codec-only: exact integer coefficient vectors, no FFT/admission claim.
    // All maximal digits with one extra low unit create long FF repair runs;
    // the high-coefficient B16 case also enters vx_pair's multi-bit fallback.
    constexpr unsigned len = 256;
    for (unsigned nf : {4u,3u,5u,7u}) for (unsigned pattern = 0; pattern < 3; ++pattern) {
        std::vector<qcv> values(size_t(nf) * len / 8);
        const word coefficient = pattern == 2 ? (word(1)<<51)-1 : (word(1)<<B)-1;
        for (auto &v : values) v = {sb_set1_d(double(coefficient)),sb_set1_d(double(coefficient))};
        if (pattern != 2) {
            alignas(64) double lane[8];
            for (unsigned f = 0; f < nf; ++f) {
                auto &v = values[size_t(f) * len / 8];
                _mm512_store_pd(lane,v.re);
                lane[0] += 1;
                v.re = _mm512_load_pd(lane);
            }
        }
        const size_t full_size = size_t(nf)*len*B/32;
        // This truncated codec-only case is allowed to fail the old closure;
        // it tests discarded logical repair stores, not an admitted product.
        const size_t size = pattern == 0 ? full_size - B / 2 - 1 : full_size;
        pack_test<B,false>(values,nf,len,size,1024,pattern == 1);
        ++done.codec_only;
    }
}

} // namespace

int main(int argc, char **argv) {
    bool linear = true, cyclic = true, codec = true;
    if (argc == 2) {
        linear = std::strcmp(argv[1],"--linear") == 0;
        cyclic = std::strcmp(argv[1],"--cyclic") == 0;
        codec = std::strcmp(argv[1],"--codec") == 0;
        if (!linear && !cyclic && !codec) { std::fprintf(stderr,"expected --linear, --cyclic or --codec\n"); return 2; }
    } else if (argc != 1) return 2;
    if (linear) linear_cases();
    if (cyclic) cyclic_cases();
    if (codec) {
        synthetic_unsigned<16>(); synthetic_unsigned<20>();
        CHECK(done.multi16 && done.repaired_payload && done.repaired_omitted);
    }
    if (linear) CHECK(done.narrow16 && done.wide16 && done.generic16 && done.tail_next && done.tail_last);
    if (cyclic) CHECK(done.wrapped != 0);
    CHECK(done.products != 0 || done.codec_only != 0);
    std::printf("pq16_segcarry: admitted linear_shapes=%zu cyclic_shapes=%zu products=%zu squares=%zu wrapped=%zu segmented_emits=%zu codec_only=%zu; B16 narrow/wide/generic/multibit=%d/%d/%d/%d; tail next/last=%d/%d\n",
                done.linear_shapes,done.cyclic_shapes,done.products,done.squares,done.wrapped,done.emits,done.codec_only,
                done.narrow16,done.wide16,done.generic16,done.multi16,done.tail_next,done.tail_last);
    std::printf("pq16_segcarry: clipped repair stores payload=%zu effective_tail=%zu omitted_logical=%zu\n",
                done.repaired_payload,done.repaired_tail,done.repaired_omitted);
    return gate::finish("pq16_segcarry");
}
