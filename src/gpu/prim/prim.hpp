// SPDX-License-Identifier: LGPL-3.0-or-later
// Auto-dispatching Level-1 per-GPU primitive selector.
#pragma once
#if defined(__CUDA_ARCH__)
    #include "gpu/prim/ptx_sm89.hpp"
#elif defined(__HIP_DEVICE_COMPILE__)
    #include "gpu/prim/gcn_gfx1151.hpp"
#else
    #include "gpu/prim/generic.hpp"
#endif
