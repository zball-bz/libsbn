/* SPDX-License-Identifier: LGPL-3.0-or-later
 * Ported from libsbn v3 src/backend/ntt_p48/root_bank.hpp: namespace, include paths, checks and the frame adapter. */
#pragma once
#include <stddef.h>
#include <stdint.h>
// Published, prefix-stable integer roots. Independent of NP, codec, source
// length and scale; no first-use initialization or operation-owned cache.
namespace sbn4::ntt48::root_bank {
inline constexpr unsigned prime_count=10,tower_log=14,factor_log=13;
inline constexpr size_t even_count=size_t(1)<<(tower_log-1),factor_stride=256;
inline constexpr unsigned root_log=36;   // 2-adicity of every prime (a*2^36+1)
inline constexpr uint64_t primes[prime_count]={280238026129409ULL,279825709268993ULL,277351808106497ULL,273984553746433ULL,272129127874561ULL,271304494153729ULL,271167055200257ULL,270548579909633ULL,270136263049217ULL,269242909851649ULL};
const uint64_t *tower(unsigned prime,unsigned log) noexcept;
const uint64_t *zero_image(unsigned prime) noexcept;
const uint64_t *factors(unsigned prime,unsigned direction,size_t columns,unsigned log_rows) noexcept;
size_t bytes() noexcept;
}
