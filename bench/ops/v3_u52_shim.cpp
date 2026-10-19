// SPDX-License-Identifier: LGPL-3.0-or-later
// Reference arm for kernel parity: libsbn v3's own u52 product, called through its internal
// entry with a caller-owned scratch span. Compiled against the v3 tree's headers only and
// linked with the v3 archive (config/bench.json records which one).
#include "backend/u52/kernels.hpp"
#include "runtime/scratch.hpp"

extern "C" size_t v3_u52_scratch_bytes(size_t an, size_t bn) { return sbn::v3::u52::scratch_bytes(an, bn); }

extern "C" void v3_u52_multiply(uint64_t *out, const uint64_t *a, size_t an, const uint64_t *b, size_t bn,
                                void *scratch, size_t bytes) {
    auto f = sbn::v3::Frame::external(scratch, bytes);
    sbn::v3::u52::multiply(out, a, an, b, bn, f);
}
