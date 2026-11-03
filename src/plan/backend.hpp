// SPDX-License-Identifier: LGPL-3.0-or-later
// The planning layer's kernels a target provides (docs/design/layout.md 2.2), in namespace sbn4::plan::kernel:
//   count_below8(keys, k): how many of keys[0 .. 8) are below k (the route tables' key search, plan/tuning.hpp).
#pragma once
#if defined(__AVX512F__)
#include "plan/avx512/route_lookup.hpp"
#else
#error "plan: no kernel backend for this target (docs/design/layout.md 2.2)"
#endif
