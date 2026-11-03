// SPDX-License-Identifier: LGPL-3.0-or-later
// The per-prime-count NTT48 instances (np4.cpp .. np10.cpp), for the dispatcher.
#pragma once
#include "core/ntt48/plan.hpp"
#include "common/frame.hpp"
#include "core/word.hpp"
#include "team/team.hpp"

#define SBN4_NTT48_DECLARE(N)                                                                    \
    namespace sbn4::ntt48::p48_np##N {                                                           \
    bool query(size_t an, size_t bn, bool square, plan::ntt48_plan &p, uint32_t *limit, int layout,          \
               unsigned width);                                                                  \
    double volume(const plan::ntt48_plan &p);                                                    \
    const void *prepare(const plan::ntt48_plan &p, frame &storage, team_view team);              \
    void execute(const plan::ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a, \
                 const core::limb *b, void *work, team_view team, const void *cached);           \
    size_t middle_spectrum_bytes(const plan::ntt48_plan &p);                                     \
    void middle_forward(const plan::ntt48_plan &p, const void *tables, void *const *storage,     \
                        const core::limb *const *b, unsigned count, void *work, team_view team); \
    void mac(const plan::ntt48_plan &p, const void *tables, core::limb *r, const core::limb *a0, const void *s0, \
             const core::limb *a1, const void *s1, void *work, team_view team);                  \
    void forward_mac(const plan::ntt48_plan &p, const void *tables, void *const *storage,        \
                     const core::limb *const *b, unsigned count, core::limb *r, const core::limb *a0, \
                     unsigned j0, const core::limb *a1, unsigned j1, void *work, team_view team); \
    }
SBN4_NTT48_DECLARE(4)
SBN4_NTT48_DECLARE(5)
SBN4_NTT48_DECLARE(6)
SBN4_NTT48_DECLARE(7)
SBN4_NTT48_DECLARE(8)
SBN4_NTT48_DECLARE(9)
SBN4_NTT48_DECLARE(10)
#undef SBN4_NTT48_DECLARE
