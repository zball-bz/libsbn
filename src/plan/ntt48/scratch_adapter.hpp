/* SPDX-License-Identifier: LGPL-3.0-or-later
 * The NTT48 kernels' scratch type: the v4 frame (replaces v3's Frame adapter). */
#pragma once
#ifndef SBN4_P48_NS
#define SBN4_P48_NS p48_np6
#endif
#include "common/frame.hpp"
namespace sbn4::ntt48::SBN4_P48_NS {
using scratch = ::sbn4::frame;
}
#define SALLOC(s, T, n) ((s)->template take<T>(n))
#define SALLOC0(s, T, n) ((s)->template take_zero<T>(n))
