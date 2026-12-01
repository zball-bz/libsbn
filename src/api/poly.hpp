// SPDX-License-Identifier: LGPL-3.0-or-later
// Public modular univariate polynomial API over (Z / N Z)[x] (composite or prime N >= 2).
// Zero heap allocation, zero TLS; unified sbn4::status (contract 01/02).
#pragma once
#include "poly/poly.hpp"

namespace sbn4 {

using poly::ntt_port;
using poly::poly_ctx_bytes;
using poly::poly_ctx_init;
using poly::poly_divrem_monic;
using poly::poly_divrem_monic_bytes;
using poly::poly_eval_multipoint;
using poly::poly_eval_multipoint_bytes;
using poly::poly_eval_multipoint_tree;
using poly::poly_eval_product_tree;
using poly::poly_inv_series;
using poly::poly_inv_series_bytes;
using poly::poly_mod_ctx;
using poly::poly_mul;
using poly::poly_mul_bytes;
using poly::poly_mulmid;
using poly::poly_mulmid_bytes;
using poly::poly_product_roots;
using poly::poly_product_roots_bytes;
using poly::poly_product_tree;
using poly::poly_product_tree_build;
using poly::poly_rem_monic;
using poly::poly_sqr;
using poly::poly_tree_build_bytes;
using poly::poly_tree_persist_bytes;

}  // namespace sbn4
