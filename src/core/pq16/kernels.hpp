/* SPDX-License-Identifier: LGPL-3.0-or-later
 * The PQ16 shape vocabulary, from libsbn v3 src/backend/pq16/kernels.hpp (linear products
 * only; the team, cyclic, plus-ring and matrix declarations are not ported). */
#pragma once
#include <cstddef>
#include <cstdint>
namespace sbn4::core::pq16 {
enum class Recipe : uint8_t {PfaPQ=0,CooleyTukeyPQ=1,RightAngle=2};
// balanced: locally signed digits (wide codec only)
struct Shape {uint32_t nfull,branch,radix;bool centered;Recipe recipe=Recipe::PfaPQ;unsigned bits=16;bool balanced=false;};
// Geometry remains separate from the supported execution recipe. 16-bit odd
// radix at W1 up to N=20480 runs the right-angle recipe (v3 2026-09-08 public
// scan: -4.1% at those 21 lengths; M3 24576 / M7 28672 stayed 1-3% faster
// on PFA and keep it). pow2 keeps the fused PQ pipeline, wider teams and the
// centered band keep PFA. CT/PQ remains the wide-codec recipe.
constexpr Shape execution_shape(Shape s,unsigned workers) noexcept {
    if(workers==1&&!s.centered&&s.bits==16&&s.radix!=1&&s.nfull<=20480)s.recipe=Recipe::RightAngle;
    else s.recipe=workers==1&&!s.centered&&s.nfull>=2048&&s.nfull<=32768&&
        (s.radix==5||(s.radix==7&&s.branch<=2048))?
        Recipe::CooleyTukeyPQ:Recipe::PfaPQ;
    return s;
}
constexpr size_t cyclic_period(Shape s) noexcept {return size_t(s.nfull)*s.bits/32;}
// A candidate construction of the v3 search (see shape_of in pq16.cpp): the classic 16-bit plan,
// or a digit width, radix and variant. Rules store families; the family gives N for a size.
struct Family {bool classic;uint8_t bits,radix,variant;};
constexpr bool operator==(Family a,Family b) noexcept {return a.classic==b.classic&&(a.classic||(a.bits==b.bits&&a.radix==b.radix&&a.variant==b.variant));}
struct Tables;
}
