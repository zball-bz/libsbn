// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 03: the explicit CPU check returns unsupported, naming the feature, for a
// description that lacks any required feature; this host passes.
#include "cpu/cpu.hpp"
#include "support/gate.hpp"

int main() {
    using namespace sbn4;
    const cpu::description host = cpu::detect();
    CHECK_MSG(cpu::check(host).ok(), "host features %#x, required %#x", host.features, cpu::native_required);
    for (uint32_t bit = 1; bit && bit <= cpu::native_required; bit <<= 1) {
        if (!(cpu::native_required & bit)) continue;
        cpu::description d = host;
        d.features &= ~bit;
        const status s = cpu::check(d);
        CHECK(s.c == code::unsupported && s.about == subject::cpu_feature && s.value == bit);
    }
    CHECK(cpu::check(cpu::description{}).c == code::unsupported);
    return gate::finish("cpu_gate");
}
