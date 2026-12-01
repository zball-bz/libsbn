// SPDX-License-Identifier: LGPL-3.0-or-later
// GNFS rational + algebraic square root extraction via balanced binary product tree
// and 60-bit inert-prime p-adic Newton/Hensel lifting (CADO-NFS Zimmermann/Thome design),
// powered by libsbn_v4 plan::mul_call (NTT48/PQ16/u52) and plan::fsqrt_residue.
// Zero heap allocation, zero TLS (contract 01).
#pragma once
#include "common/frame.hpp"
#include "common/status.hpp"
#include "core/word.hpp"
#include "factor/gnfs/poly.hpp"
#include "factor/gnfs/rels.hpp"
#include "plan/tuning.hpp"
#include "team/exec.hpp"
#include <cstddef>
#include <cstdint>

namespace sbn4::factor::gnfs {

struct gnfs_sqrt_stats {
    uint32_t deps_tried = 0;
    uint32_t dep_rels = 0;
    uint32_t dep_free_rels = 0;
    uint32_t alg_bits = 0;
    uint32_t lift_steps = 0;
    bool rat_square_ok = false;
    bool alg_square_ok = false;
    bool cong_ok = false;  // X^2 == Y^2 (mod N)
    uint8_t fail_stage = 0; // 1=par/qc, 2=rat_rem, 3=inert_p, 4=fpd_inv_sqrt, 5=alg_chk, 6=cong, 7=trivial_gcd
};

// Conservative scratch byte quote for extracting square root from a dependency with up to `max_dep_rels` relations.
size_t gnfs_sqrt_bytes(size_t max_dep_rels, uint32_t deg, size_t nm) noexcept;

// Try extracting a non-trivial factor of N[0..nm) from bit-packed dependency masks `rel_parity[0..num_rels)`
// (up to `num_deps <= 64` independent dependencies).
// On success sets `found = true` and writes factor into `factor_out[0..factor_limbs)`.
status gnfs_sqrt_extract(const exec &e, const core::limb *N, size_t nm, const gnfs_poly &P, const gnfs_rel_rec *rels,
                         size_t num_rels, const uint64_t *rel_parity, uint32_t num_deps, core::limb *factor_out,
                         size_t &factor_limbs, bool &found, gnfs_sqrt_stats *stats = nullptr,
                         const plan::tuning &tu = plan::default_tuning()) noexcept;

}  // namespace sbn4::factor::gnfs
