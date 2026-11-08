// SPDX-License-Identifier: LGPL-3.0-or-later
// The cube root's rare paths, forced: fp_cbrt_gate.cpp's checks with cbrt.cpp built with CBRT_FORCE (config/tests.json
// links that object ahead of the library archive). See FP_CBRT_FORCED there.
#define FP_CBRT_FORCED 1
#include "gate/fp_cbrt_gate.cpp"
