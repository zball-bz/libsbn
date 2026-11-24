// SPDX-License-Identifier: LGPL-3.0-or-later
// Standalone multi-constant decimal benchmark and SHA-256 verifier for libsbn v4.
// Zero external dependencies beyond libsbn4.a and pthreads.
//
// Build:
//   python3 -B tools/build.py lib --variant native
//   clang++ -O2 -std=c++20 -fno-exceptions -fno-rtti -Isrc \
//     -march=x86-64-v4 -madx -mavx512ifma -mavx512vbmi -mavx512vbmi2 \
//     -mavx512vpopcntdq -mpclmul -mvpclmulqdq -mtune=znver5 \
//     examples/pi_bench.cpp build/native/libsbn4.a -lpthread -o build/pi_bench
//
// Usage:
//   ./build/pi_bench <digits> [--constant pi|e|log2|zeta3|catalan] [--threads N] [--mem MiB] [--prefault] [--split]
#include "core/word.hpp"
#include "series/constant.hpp"
#include "team/team.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <vector>

using namespace sbn4;
using namespace sbn4::series;

namespace {

// Self-contained FIPS 180-4 SHA-256 (avoids requiring OpenSSL headers/libraries).
struct sha256_ctx {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t total_bytes = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    static constexpr uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[4 * i]) << 24) | (uint32_t(blk[4 * i + 1]) << 16) |
                   (uint32_t(blk[4 * i + 2]) << 8) | uint32_t(blk[4 * i + 3]);
        }
        for (unsigned i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (unsigned i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void *data, size_t len) noexcept {
        const auto *p = static_cast<const uint8_t *>(data);
        total_bytes += len;
        if (buf_len) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len) {
            std::memcpy(buf, p, len);
            buf_len = len;
        }
    }

    void finish(uint8_t out[32]) noexcept {
        const uint64_t total_bits = total_bytes * 8;
        buf[buf_len++] = 0x80;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (unsigned i = 0; i < 8; ++i) buf[56 + i] = uint8_t(total_bits >> (56 - 8 * i));
        compress(buf);
        for (unsigned i = 0; i < 8; ++i) {
            out[4 * i]     = uint8_t(h[i] >> 24);
            out[4 * i + 1] = uint8_t(h[i] >> 16);
            out[4 * i + 2] = uint8_t(h[i] >> 8);
            out[4 * i + 3] = uint8_t(h[i]);
        }
    }
};

double now_s() noexcept {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + 1e-9 * double(t.tv_nsec);
}

uint8_t *alloc_buf(size_t n, bool prefault) noexcept {
    size_t sz = (n + 4095) & ~size_t(4095);
    if (sz < 4096) sz = 4096;
    void *m = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (sz >= (2u << 20)) madvise(m, sz, MADV_HUGEPAGE);
    if (prefault) {
        for (size_t i = 0; i < sz; i += 4096) static_cast<volatile uint8_t *>(m)[i] = 0;
    }
    return static_cast<uint8_t *>(m);
}

void free_buf(uint8_t *p, size_t n) noexcept {
    if (!p) return;
    size_t sz = (n + 4095) & ~size_t(4095);
    if (sz < 4096) sz = 4096;
    munmap(p, sz);
}

std::vector<int> parse_cpus(unsigned w) {
    std::vector<int> cpus;
    if (const char *env = getenv("SBN_PERF_CPUS")) {
        for (const char *p = env; *p;) {
            char *end = nullptr;
            int a = int(strtol(p, &end, 10));
            p = end;
            int b = a;
            if (*p == '-') {
                ++p;
                b = int(strtol(p, &end, 10));
                p = end;
            }
            for (int c = a; c <= b; ++c) cpus.push_back(c);
            if (*p == ',') ++p;
        }
    } else {
        cpu_set_t set;
        CPU_ZERO(&set);
        sched_getaffinity(0, sizeof set, &set);
        for (int k = 0; k < CPU_SETSIZE; ++k) {
            if (CPU_ISSET(k, &set)) cpus.push_back(k);
        }
    }
    if (cpus.size() < w) {
        fprintf(stderr, "need %u CPUs, got %zu (check CPU affinity or SBN_PERF_CPUS)\n", w, cpus.size());
        std::exit(2);
    }
    cpus.resize(w);
    return cpus;
}

int64_t enclosure_cut_local(fp::limb *z, uint64_t n, int64_t t) noexcept {
    core::sub_1(z + t / 64, n - uint64_t(t / 64), fp::limb(1) << (t % 64));
    bool low_zero = true;
    for (int64_t b = 0; b <= t && low_zero; ++b) low_zero = !(z[b / 64] >> (b % 64) & 1);
    if (low_zero) return t + 1;
    int64_t b = t + 1;
    while (z[b / 64] >> (b % 64) & 1) ++b;
    return b + 1;
}

bool parse_constant(const char *name, constant_id &out) noexcept {
    if (!std::strcmp(name, "pi")) { out = constant_id::pi; return true; }
    if (!std::strcmp(name, "e")) { out = constant_id::e; return true; }
    if (!std::strcmp(name, "log2")) { out = constant_id::log2; return true; }
    if (!std::strcmp(name, "zeta3")) { out = constant_id::zeta3; return true; }
    if (!std::strcmp(name, "catalan")) { out = constant_id::catalan; return true; }
    return false;
}

void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s <digits> [--constant pi|e|log2|zeta3|catalan] [--threads N] [--mem MiB] [--prefault] [--split]\n",
            prog);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    const uint64_t digits = uint64_t(strtoull(argv[1], nullptr, 10));
    const char *cname = "pi";
    constant_id cid = constant_id::pi;
    unsigned w = 1;
    uint64_t mem_mib = 0;
    bool prefault = false;
    bool split = false;

    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--constant") && i + 1 < argc) {
            cname = argv[++i];
            if (!parse_constant(cname, cid)) {
                fprintf(stderr, "unknown constant: %s\n", cname);
                usage(argv[0]);
                return 1;
            }
        } else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) {
            w = unsigned(std::atoi(argv[++i]));
        } else if (!std::strcmp(argv[i], "--mem") && i + 1 < argc) {
            mem_mib = strtoull(argv[++i], nullptr, 10);
        } else if (!std::strcmp(argv[i], "--prefault")) {
            prefault = true;
        } else if (!std::strcmp(argv[i], "--split")) {
            split = true;
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }
    if (w == 0) w = 1;

    const auto cpus = parse_cpus(w);
    cpu_set_t self;
    CPU_ZERO(&self);
    CPU_SET(cpus[0], &self);
    sched_setaffinity(0, sizeof self, &self);

    const double t_start = now_s();

    series_limits lim;
    lim.threads = w;
    lim.memory_bytes = mem_mib << 20;
    series_switches sw;
    digits_plan dp{};
    const status st = constant_digits_query(cid, digits, lim, sw, dp);
    if (!st.ok()) {
        fprintf(stderr, "constant_digits_query(%s, %llu) failed: code=%d needed=%.2f MiB\n",
                cname, (unsigned long long)digits, int(st.c), double(st.needed) / double(1u << 20));
        return 2;
    }
    const double t_after_query = now_s();

    uint8_t *room = alloc_buf(dp.frame_bytes, prefault);
    uint8_t *out = alloc_buf(dp.layout.bytes, prefault);
    if (!room || !out) {
        fprintf(stderr, "mmap failed\n");
        free_buf(room, dp.frame_bytes);
        free_buf(out, dp.layout.bytes);
        return 3;
    }

    team *tm = nullptr;
    std::vector<uint8_t> ts;
    if (w > 1) {
        team_options o;
        o.cpus = cpus.data();
        o.width = w;
        o.stack_bytes = std::max<size_t>(256u << 10, dp.value.worker_stack_bytes);
        ts.resize(team_storage_bytes(o));
        if (!team_prepare(&tm, o, ts.data(), ts.size()).ok()) {
            fprintf(stderr, "team_prepare failed\n");
            free_buf(room, dp.frame_bytes);
            free_buf(out, dp.layout.bytes);
            return 4;
        }
    }
    const double t_after_setup = now_s();

    const team_view tv = tm ? team_view{tm, 0, w} : team_view{};
    frame f(room, dp.frame_bytes);
    plan::format_result res{};
    double t_after_bin = 0.0;

    if (!split) {
        res = constant_digits(dp, exec{f, tv}, out);
    } else {
        static constexpr uint8_t ascii_digits[64] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'};
        exec e{f, tv};
        frame_scope scope(e.stack);
        const int64_t g = (dp.value.op_leps[2] - 2) >> 6;
        const int64_t top = int64_t(std::floor(dp.value.log2_value / 64)) + 2;
        plan::format_shape s0{};
        s0.base = 10;
        s0.exponent = 64 * g + 1;
        s0.fraction_digits = dp.digits;
        s0.mode = plan::radix_mode::enclosed;
        s0.limbs = uint64_t(std::max<int64_t>((64 * top - s0.exponent + 63) / 64, 1));
        const int64_t mlimbs = std::max<int64_t>(dp.value.limbs, int64_t(s0.limbs)) + 2;
        fp::limb *z = e.stack.take<fp::limb>(size_t(mlimbs));
        std::memset(z, 0, size_t(mlimbs) * sizeof(fp::limb));
        const fp::fxr r = constant_execute(dp.value, e, z);
        t_after_bin = now_s();
        {
            const size_t used_pg = (e.stack.used() + 4095) & ~size_t(4095);
            const size_t total_pg = dp.frame_bytes & ~size_t(4095);
            if (total_pg > used_pg) madvise(room + used_pg, total_pg - used_pg, MADV_DONTNEED);
        }
        const int64_t t = std::max<int64_t>(0, dp.value.leps - 64 * g);
        const uint64_t n = uint64_t(fp::len(r.ns));
        const int64_t j = enclosure_cut_local(z, n, t);
        const uint64_t wsh = uint64_t(j / 64), ssh = uint64_t(j % 64), mn = n > wsh ? n - wsh : 0;
        for (uint64_t i = 0; i < mn; ++i) {
            z[i] = ssh ? (z[i + wsh] >> ssh) | (i + wsh + 1 < n ? z[i + wsh + 1] << (64 - ssh) : 0) : z[i + wsh];
        }
        for (uint64_t i = mn; i < uint64_t(mlimbs); ++i) z[i] = 0;
        plan::format_shape shape{};
        shape.base = 10;
        shape.exponent = 64 * g + j;
        shape.fraction_digits = dp.digits;
        shape.mode = plan::radix_mode::enclosed;
        shape.limbs = uint64_t(std::max<int64_t>((64 * top - shape.exponent + 63) / 64, 1));
        const status fst = plan::format_dyadic(e, out, res, z, shape, ascii_digits);
        if (!fst.ok()) {
            fprintf(stderr, "format_dyadic failed: code=%d\n", int(fst.c));
            if (tm) team_destroy(tm);
            free_buf(room, dp.frame_bytes);
            free_buf(out, dp.layout.bytes);
            return 6;
        }
    }
    const double t_end = now_s();

    if (res.fraction_digits < digits) {
        fprintf(stderr, "proven digits %llu < %llu\n", (unsigned long long)res.fraction_digits,
                (unsigned long long)digits);
        if (tm) team_destroy(tm);
        free_buf(room, dp.frame_bytes);
        free_buf(out, dp.layout.bytes);
        return 5;
    }

    const uint8_t zero_digit = '0';
    const bool zero_int = res.integer_first >= dp.layout.integer_digits;
    const uint8_t *int_part = zero_int ? &zero_digit : (out + res.integer_first);
    const uint64_t int_len = zero_int ? 1 : (dp.layout.integer_digits - res.integer_first);
    const uint8_t *frac = out + dp.layout.integer_digits;

    sha256_ctx h;
    h.update(int_part, size_t(int_len));
    const char dot = '.';
    h.update(&dot, 1);
    h.update(frac, size_t(digits));
    uint8_t digest[32]{};
    h.finish(digest);

    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    const double peak_gib = double(ru.ru_maxrss) / (1024.0 * 1024.0);

    const uint64_t head_len = std::min<uint64_t>(32, digits);
    const uint64_t tail_len = std::min<uint64_t>(32, digits);
    printf("Constant: %s (%llu fractional digits, W=%u, mem_budget=%llu MiB)\n",
           cname, (unsigned long long)digits, w, (unsigned long long)mem_mib);
    printf("Head: %.*s.%.*s\n", int(int_len), reinterpret_cast<const char *>(int_part),
           int(head_len), reinterpret_cast<const char *>(frac));
    printf("Tail: %.*s\n", int(tail_len), reinterpret_cast<const char *>(frac + digits - tail_len));
    printf("SHA-256: ");
    for (unsigned i = 0; i < 32; ++i) printf("%02x", digest[i]);
    printf("\n");
    if (!split) {
        printf("Time (cold total): %.6f s  (query=%.4f s, setup=%.4f s, exec+baseconv=%.4f s, frame=%.2f GiB, rss=%.2f GiB)\n",
               t_end - t_start, t_after_query - t_start, t_after_setup - t_after_query, t_end - t_after_setup,
               double(dp.frame_bytes + dp.layout.bytes) / double(1ull << 30), peak_gib);
    } else {
        printf("Time (cold total): %.6f s  (query=%.4f s, setup=%.4f s, binary=%.4f s, baseconv=%.4f s, exec+baseconv=%.4f s, frame=%.2f GiB, rss=%.2f GiB)\n",
               t_end - t_start, t_after_query - t_start, t_after_setup - t_after_query,
               t_after_bin - t_after_setup, t_end - t_after_bin, t_end - t_after_setup,
               double(dp.frame_bytes + dp.layout.bytes) / double(1ull << 30), peak_gib);
    }

    if (tm) team_destroy(tm);
    free_buf(room, dp.frame_bytes);
    free_buf(out, dp.layout.bytes);
    return 0;
}
