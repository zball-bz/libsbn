// SPDX-License-Identifier: LGPL-3.0-or-later
// Public integer factorization API (Pollard P-1 and General Edwards/Montgomery EECM/ECM).
// Zero heap allocation, zero TLS; unified sbn4::status (contract 01/02).
#pragma once
#include "factor/ecm.hpp"
#include "factor/pm1.hpp"

namespace sbn4 {

using factor::ecm_bytes;
using factor::ecm_family;
using factor::ecm_params;
using factor::ecm_run;
using factor::factor_result;
using factor::pm1_bytes;
using factor::pm1_params;
using factor::pm1_run;
using factor::stage2_policy;

}  // namespace sbn4
