/* SPDX-License-Identifier: LGPL-3.0-or-later
 * Ported from libsbn v3 src/backend/u52/mparam.hpp: namespace, include paths and checks only. */
/* Imported from libsbn/include/sbn/detail/u52/mparam.h; arithmetic preserved, private namespace and prepared Frame adapter. */
#pragma once
namespace sbn4::core::u52 {
/* Native v3 thresholds in u52 digits of the smaller operand.
 * 2026-09-07: 112/704 versus donor 96/618 and 112/618; same-process,
 * same-buffer, rotating-order probe, 212 fine-grid shapes at ratios
 * 1, 3/2, 2, 8. The combined change modestly improves all ratio means.
 * Evidence: results/small_alg_2026-09-07/u52-thresholds-interleaved/.
 * Forced build definitions remain available for bounded experiments.
 * v4 2026-10-19: T33 704 -> 896 after the one-pass Karatsuba recomposition (mulspeed F1)
 * made the Karatsuba glue cheaper; bh session mul-v4_kara trials 1.2 (896) and 1.3 (1152),
 * core::mul_u52 at 572..2048 limbs: 0.926 / 0.925 (896) against 0.928 / 0.934 (1152) of base. */
#ifndef MUL_U52_T22_THRESHOLD
#define MUL_U52_T22_THRESHOLD 112
#endif
#ifndef MUL_U52_T33_THRESHOLD
#define MUL_U52_T33_THRESHOLD 896
#endif
#ifndef MUL_U52_T32_OK_THRESHOLD
#define MUL_U52_T32_OK_THRESHOLD 108
#endif
#ifndef MUL_U52_T42_OK_THRESHOLD
#define MUL_U52_T42_OK_THRESHOLD 132
#endif
/* v4 2026-10-27: long shapes (an >= 3 bn) stay in the block basecase below this short side. The ToomX2 band's
 * strip-mined toom42 (2bn x bn blocks and seams) cost 1.19 / 1.08 / 1.03 of the blocks at bn = 112 / 128 / 152 digits
 * and crosses at 160..164 (hot probe, an 480..2560 digits); on bh (W1 fresh, kladder probe small2d-p3) the u52 cost
 * per limb product rose 18 % from bn 87 to 91 limbs and came back only at 128. */
#ifndef MUL_U52_STRIP_THRESHOLD
#define MUL_U52_STRIP_THRESHOLD 160
#endif

} // namespace
