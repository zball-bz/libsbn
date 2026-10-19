// SPDX-License-Identifier: LGPL-3.0-or-later
// Reference arm for kernel parity: libsbn v3's own PQ16 linear product for a given shape,
// with its tables prepared once into a caller span and a caller scratch span per call.
// Compiled against the v3 tree's headers only and linked with the v3 archive.
#include "backend/pq16/kernels.hpp"
#include "runtime/scratch.hpp"

namespace {
sbn::v3::pq16::Shape shape_of(const unsigned *f) {
    sbn::v3::pq16::Shape s{f[0], f[1], f[2], f[3] != 0};
    s.recipe = sbn::v3::pq16::Recipe(f[4]);
    s.bits = f[5];
    s.balanced = f[6] != 0;
    return s;
}
}  // namespace

// f = {nfull, branch, radix, centered, recipe, bits, balanced}
extern "C" size_t v3_pq16_table_bytes(const unsigned *f) { return sbn::v3::pq16::table_bytes(shape_of(f)) + 4096; }
extern "C" size_t v3_pq16_scratch_bytes(const unsigned *f, size_t an, size_t bn) {
    return sbn::v3::pq16::scratch_bytes(shape_of(f), an, bn, 1, false) + 256;
}
extern "C" const void *v3_pq16_prepare(const unsigned *f, void *tables, size_t bytes) {
    auto frame = sbn::v3::Frame::external(tables, bytes);
    return sbn::v3::pq16::prepare(frame, shape_of(f));
}
extern "C" void v3_pq16_multiply(uint64_t *r, const uint64_t *a, size_t an, const uint64_t *b, size_t bn, const void *t,
                                 void *scratch, size_t bytes) {
    auto frame = sbn::v3::Frame::external(scratch, bytes);
    sbn::v3::pq16::multiply(r, a, an, b, bn, *static_cast<const sbn::v3::pq16::Tables *>(t), frame);
}
