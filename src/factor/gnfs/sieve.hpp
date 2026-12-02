// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS 2D special-q Franke-Kleinjung bucket lattice siever with cheaper-side-first early-abort
// and 2LP/3LP cofactorization (via sbn4::factor::cofact_composite / cofact_batch).
// Parallelized across special-q ideals via sbn4::team. Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "factor/gnfs/fb.hpp"
#include "factor/gnfs/lattice.hpp"
#include "factor/gnfs/poly.hpp"
#include "factor/gnfs/rels.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor::gnfs {

struct gnfs_sieve_params {
    uint32_t I = 10u;            // sieve width W = 2^I (i in [-W/2, W/2)), 8 <= I <= 14
    uint32_t J = 0u;             // sieve height J (0 => W/2; must be power of 2 <= W/2)
    uint32_t lpb0 = 20u;         // rational large prime bound = 2^lpb0
    uint32_t lpb1 = 20u;         // algebraic large prime bound = 2^lpb1
    uint32_t mfb0 = 40u;         // rational max cofactor bits (e.g. 2*lpb0 for 2LP)
    uint32_t mfb1 = 40u;         // algebraic max cofactor bits (e.g. 2*lpb1 or 3*lpb1 for 2LP/3LP)
    float fudge0 = 0.0f;         // rational log2 threshold relaxation (0 => auto from mfb0)
    float fudge1 = 0.0f;         // algebraic log2 threshold relaxation (0 => auto from mfb1)
    uint64_t q_min = 0u;         // starting special-q on algebraic side (0 => fb.lim1 + 1)
    uint64_t q_max = 0u;         // hard cap on special-q (0 => auto)
    size_t target_rels = 0u;     // stop sieving once pool.size() >= target_rels
    bool use_batch_smooth = false; // M2: enable Bernstein product/remainder-tree batch smoothness filter
};

struct gnfs_sieve_stats {
    uint64_t special_qs_done = 0;
    uint64_t survivors_raw = 0;
    uint64_t survivors_rat_ok = 0;
    uint64_t rels_found = 0;
    uint64_t rels_0lp = 0;
    uint64_t rels_1lp = 0;
    uint64_t rels_2lp = 0;
    uint64_t rels_3lp = 0;
    uint64_t bucket_overflows = 0;
    uint64_t q_last = 0;
};

// Calibrated CADO-NFS-style sieve threshold relaxation shared identically by CPU & GPU sievers.
inline float gnfs_auto_fudge(uint32_t lpb, uint32_t mfb, float explicit_fudge) noexcept {
    if (explicit_fudge > 0.0f) return explicit_fudge;
    // For 3LP (mfb > 2*lpb), cap at ~2.35*lpb so false survivors stay bounded (CADO-NFS lambda ~ 2.3-2.45).
    // For 2LP (mfb <= 2*lpb), mfb + 1.5 maximizes relations/sq & GPU throughput (CPU drain stays hidden!).
    if (mfb > 2u * lpb) {
        const float f = 2.35f * float(lpb);
        return (f < float(mfb)) ? f : float(mfb);
    }
    return float(mfb) + 1.5f;
}

// Conservative temporary scratch bytes required by `gnfs_sieve_run` for `team_width` workers.
size_t gnfs_sieve_bytes(const gnfs_fb &fb, const gnfs_sieve_params &params, unsigned team_width = 1u) noexcept;

// Run parallel special-q bucket lattice sieving into `pool` until `pool.size() >= params.target_rels`
// or `q >= q_max` or `pool` reaches capacity.
status gnfs_sieve_run(const exec &e, const gnfs_poly &P, const gnfs_fb &fb, const gnfs_sieve_params &params,
                      gnfs_rel_pool &pool, frame &scratch, gnfs_sieve_stats *stats = nullptr) noexcept;

}  // namespace sbn4::factor::gnfs
