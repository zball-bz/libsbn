// SPDX-License-Identifier: LGPL-3.0-or-later
// The binary-splitting library's operation interface (docs/design/bsplit.md section 3.9): the staged part of a
// computation (the block-tail chain now; the staged nodes above resident subtrees and the terminals later) written as
// operations on value handles, run by a backend that owns their storage. The generic code sees handles and sizes,
// never limbs, and asks for rooms from the analysis' bounds only, so the same code runs on the engine's resident
// backend (frame storage, its account of the frame included), on the gate's test backend (every value in separately
// allocated pieces) and later on an out-of-core one. Exact operations give bit-identical results on every backend.
#pragma once
#include "series/facts.hpp"
#include "series/merge.hpp"
#include <cstdint>

namespace sbn4::series {

struct series_handle {
    uint32_t id;
};
// What the generic code may read of a value: its length, exponent of two, sign and top (the position past its top
// bit; 0 for zero). A backend's account (no data) reports the bounds it was given.
struct series_meta {
    uint64_t n;
    int64_t e2;
    uint32_t neg;
    uint32_t reserved;
    int64_t top;
};

struct series_backend {
    void *ctx;
    // a value of at most room limbs (zero); handles are released in the reverse order of their making
    series_handle (*make)(void *ctx, uint64_t room);
    void (*release)(void *ctx, series_handle);
    series_meta (*meta)(void *ctx, series_handle);
    // the exact node [a, b) (the parts in need) by the backend's resident engine (a resident subtree)
    void (*node)(void *ctx, uint64_t a, uint64_t b, unsigned need, series_handle t, series_handle d, series_handle u);
    // r = x y, x and y of at most xb and yb limbs (the site's shape bound: the backend's product plan and quote; r's
    // room at least xb + yb + 1); r = x + y aligned by the exponents (room: the larger operand's limbs + 2 once both
    // lie within 64 bits of a common window); v's exponent += e; v without its limbs wholly below bit cut; v's top
    // keep limbs
    void (*mul)(void *ctx, series_handle r, series_handle x, series_handle y, uint64_t xb, uint64_t yb);
    void (*add)(void *ctx, series_handle r, series_handle x, series_handle y);
    void (*scale)(void *ctx, series_handle v, int64_t e);
    void (*window)(void *ctx, series_handle v, int64_t cut);
    void (*truncate)(void *ctx, series_handle v, uint64_t keep);
    // r = v's top keep limbs (a copy, the exponent adjusted; r's room at least keep; r and v distinct)
    void (*assign)(void *ctx, series_handle r, series_handle v, uint64_t keep);
    // v (the last handle made) keeps its top keep limbs and its room shrinks to keep: the storage past it is free
    void (*compact)(void *ctx, series_handle v, uint64_t keep);
    // v into caller storage (out.p with room)
    void (*read)(void *ctx, series_handle v, value &out);
};

// The block-tail chain on a backend (bsplit.md 3.4, 3.5): blocks [cut[i], cut[i + 1]), i < m, each exact (the backend's
// node), merged from the tail by the recipe's program with the products cut to a common window and N and D truncated
// to series_kept_words(bits, cut[i], m) words. One N and one D, the results' handles n and d (rooms of
// series_chain_room limbs): a merge's products that read the tail's D first, then D its truncated new value (the old
// one dead), then the products that read the tail's N, then N the sum.
uint64_t series_chain_room(const series_facts &, const uint64_t *cut, unsigned m, double bits,
                           bounds_memo * = nullptr) noexcept;
void series_chain(const series_facts &, const series_backend &, const uint64_t *cut, unsigned m, double bits,
                  series_handle n, series_handle d, bounds_memo * = nullptr) noexcept;

}  // namespace sbn4::series
