#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regenerate src/gen/pq16_rule.hpp: build pq16_rule_gate, run it with --emit.

The check is the gate itself (it recomputes every class and compares). On a fresh tree a
placeholder header lets the gate compile before the first emit.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'src/gen/pq16_rule.hpp'
PLACEHOLDER = '''#pragma once
#include "core/pq16/kernels.hpp"
#include <cstdint>
namespace sbn4::gen {
inline constexpr uint64_t pq16_rule_first_total = 0;
inline constexpr unsigned pq16_rule_runs = 1;
inline constexpr uint64_t pq16_rule_last[] = {0};
inline constexpr sbn4::core::pq16::Family pq16_rule_family[] = {{true, 16, 0, 0}};
}
'''

if not OUT.exists():
    OUT.write_text(PLACEHOLDER)
subprocess.run([sys.executable, '-B', str(ROOT / 'tools/build.py'), 'check', '--only', 'pq16_rule_gate', '--build-only'],
               check=True)
text = subprocess.run([str(ROOT / 'build/native/gates/pq16_rule_gate'), '--emit'], check=True, capture_output=True,
                      text=True).stdout
OUT.write_text(text)
print(f'wrote {OUT.relative_to(ROOT)}')
