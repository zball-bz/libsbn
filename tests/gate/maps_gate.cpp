// SPDX-License-Identifier: LGPL-3.0-or-later
// Contract 01 "表": no implicit initialization. In a fresh process the first call of every public operation (the
// integer products on each tier, division, square root, gcd, radix both ways, the middle product, fp functions in the
// S tier and planned, balls, a constant) leaves the process's mappings exactly as they were: no table, cache or buffer
// is mapped behind the caller's back. Inputs, outputs and the region exist before the first snapshot; /proc/self/maps
// is read with read(2) into a static buffer (nothing allocates between the snapshots); the main thread's [stack] line is
// left out (its start moves as the stack grows, within one mapping).
#include "api/div.hpp"
#include "api/fp.hpp"
#include "api/gcd.hpp"
#include "api/mul.hpp"
#include "api/mulmid.hpp"
#include "api/radix.hpp"
#include "api/sqrt.hpp"
#include "ball/elem.hpp"
#include "region/region.hpp"
#include "support/gate.hpp"
#include <algorithm>
#include <cstring>
#include <string>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

namespace {

using sbn4::core::limb;
using sbn4::fp::fx;
using sbn4::fp::fxr;

char snap[2][1 << 20];
size_t snap_n[2];

void snapshot(int which) {
    const int fd = open("/proc/self/maps", O_RDONLY);
    CHECK(fd >= 0);
    size_t n = 0;
    for (ssize_t r; (r = read(fd, snap[which] + n, sizeof snap[which] - 1 - n)) > 0;) n += size_t(r);
    close(fd);
    CHECK(n < sizeof snap[which] - 1);
    snap[which][n] = 0;
    snap_n[which] = n;
}
// the mappings without the [stack] line
std::vector<std::string> lines_of(int which) {
    std::vector<std::string> out;
    const char *p = snap[which], *end = p + snap_n[which];
    while (p < end) {
        const char *q = static_cast<const char *>(memchr(p, '\n', size_t(end - p)));
        if (!q) q = end;
        std::string l(p, size_t(q - p));
        if (l.find("[stack]") == std::string::npos) out.push_back(l);
        p = q + 1;
    }
    return out;
}

}  // namespace

int main() {
    const double t0 = gate::seconds();
    sbn4::region reg;
    sbn4::region_options o;
    o.bytes = uint64_t(1) << 31;
    CHECK(reg.create(o).ok());
    const sbn4::exec e = reg.exec();
    gate::rng R(0x6d617073);
    auto random = [&](size_t n) {
        std::vector<limb> v(n);
        for (auto &w : v) w = R();
        v.back() |= limb(1) << 63;
        return v;
    };
    // every buffer before the snapshot
    const size_t sizes[] = {3, 40, 2000, 100000};
    std::vector<std::vector<limb>> A, B, P;
    for (size_t n : sizes) A.push_back(random(n)), B.push_back(random(n)), P.emplace_back(2 * n + 8);
    const std::vector<limb> num = random(60000), den = random(30000), sq = random(3000), g1 = random(3000), g2 = random(2900);
    std::vector<limb> q(30008), rem(30008), s(1508), sr(3008), g(3008), mm(4000);
    const std::vector<limb> mid_a = random(3000), mid_b = random(1000);
    std::vector<uint8_t> text(80000), digits(10000);
    for (auto &c : digits) c = uint8_t('0' + R() % 10);
    std::vector<limb> parsed(10000);
    std::vector<limb> z(8192);
    const std::vector<limb> fa = random(1000), fb = random(1000);
    std::vector<limb> fz(4096);
    std::vector<limb> bz(256);
    sbn4::format_shape fs{10, 3000, 0, 0, sbn4::radix_mode::exact};
    const sbn4::format_layout fl = sbn4::format_layout_of(fs);
    CHECK(fl.bytes <= text.size());
    const sbn4::parse_shape ps{10, 10000, 0, 0};

    snapshot(0);
    unsigned calls = 0;
    // integer products on every tier, squares
    for (size_t i = 0; i < 4; ++i) {
        const size_t n = sizes[i];
        CHECK(sbn4::mul(e, P[i].data(), A[i].data(), n, B[i].data(), n).ok());
        CHECK(sbn4::sqr(e, P[i].data(), A[i].data(), n).ok());
        calls += 2;
    }
    CHECK(sbn4::divrem(e, q.data(), rem.data(), num.data(), num.size(), den.data(), den.size()).ok());
    CHECK(sbn4::sqrtrem(e, s.data(), sr.data(), sq.data(), sq.size()).ok());
    size_t gn = 0;
    CHECK(sbn4::gcd(e, g.data(), gn, g1.data(), g1.size(), g2.data(), g2.size()).ok());
    CHECK(sbn4::mulmid(e, mm.data(), mid_a.data(), mid_a.size(), mid_b.data(), mid_b.size()).ok());
    sbn4::format_result fr{};
    CHECK(sbn4::format(e, text.data(), fr, g1.data(), fs).ok());   // (g1: the shape's 3000 limbs)
    uint64_t bad = 0;
    CHECK(sbn4::parse(e, parsed.data(), bad, digits.data(), ps).ok());
    calls += 6;
    // fp: the S tier (k 4) and planned (k 1000), each family
    for (int64_t k : {4, 1000}) {
        const fx x{fa.data() + 1000 - k, 0, uint64_t(k)}, y{fb.data() + 1000 - k, 0, uint64_t(k)};
        const int64_t leps = -64 * k;
        fxr r{};
        CHECK(sbn4::fp::mul(e, r, fz.data(), x, y, leps).ok());
        CHECK(sbn4::fp::div(e, r, fz.data(), x, y, leps).ok());
        CHECK(sbn4::fp::sqrt(e, r, fz.data(), x, leps).ok());
        CHECK(sbn4::fp::cbrt(e, r, fz.data(), x, leps).ok());
        CHECK(sbn4::fp::exp(e, r, fz.data(), x, leps).ok());
        CHECK(sbn4::fp::log(e, r, fz.data(), x, leps).ok());
        CHECK(sbn4::fp::sin(e, r, fz.data(), x, leps).ok());
        CHECK(sbn4::fp::atan(e, r, fz.data(), x, leps).ok());
        CHECK(sbn4::fp::sinh(e, r, fz.data(), x, leps).ok());
        CHECK(sbn4::fp::pow(e, r, fz.data(), x, y, leps).ok());
        CHECK(sbn4::fp::root(e, r, fz.data(), x, 7, leps).ok());
        calls += 11;
    }
    // balls and a constant
    {
        namespace bl = sbn4::ball;
        const bl::bx x{fx{fa.data() + 998, 0, 2}, bl::mag_pow2(-120)};
        bl::bxr r{};
        CHECK(bl::exp(e, r, bz.data(), x, 128).ok());
        CHECK(bl::log(e, r, bz.data(), x, 128).ok());
        r = bl::add(bz.data(), x, x, 128);
        CHECK(bl::mul(e, r, bz.data(), x, x, 128).ok());
        CHECK(bl::constant_value(e, r, z.data(), bl::constant::pi, 10000).ok());
        calls += 5;
    }
    snapshot(1);

    const std::vector<std::string> before = lines_of(0), after = lines_of(1);
    // (under TSan its runtime maps memory of its own on the first instrumented accesses: an anonymous mapping grows
    //  there; the check runs in the native, checked and ASan builds, TSan only prints the differences)
    if (!gate::tsan)
        CHECK_MSG(before == after, "the mappings changed across the first calls (%zu lines before, %zu after)", before.size(),
                  after.size());
    else if (before != after)
        std::printf("maps_gate: TSan's runtime changed the mappings (not checked under TSan)\n");
    if (before != after) {
        for (const auto &l : after)
            if (std::find(before.begin(), before.end(), l) == before.end()) std::printf("  new: %s\n", l.c_str());
        for (const auto &l : before)
            if (std::find(after.begin(), after.end(), l) == after.end()) std::printf("  gone: %s\n", l.c_str());
    }
    std::printf("maps_gate: %u first calls, %zu mappings unchanged, %.2f s\n", calls, before.size(), gate::seconds() - t0);
    return gate::finish("maps_gate");
}
