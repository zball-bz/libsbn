// SPDX-License-Identifier: LGPL-3.0-or-later
// Synchronization and bandwidth primitives for the MT design round (BRIEF §6). Every thread pins itself.
//
//   mtprobe pingpong A B             one cache line there and back between CPUs A and B (spin, no pause)
//   mtprobe forkjoin CPUS            team episode: CPUS[0] publishes an epoch, every other CPU answers on its own line
//                                    (flags) or one shared counter (counter); plus a symmetric sense barrier
//   mtprobe wake A B GAP_US          worker on B parks on a futex; A wakes it after GAP_US idle: wake -> running
//   mtprobe mwake A B GAP_US         the same with the worker waiting in MONITORX/MWAITX on the flag line
//   mtprobe idle CPUS spin|mwaitx|park SECONDS   idle workers (power is sampled outside)
//   mtprobe burn CPUS SECONDS        AVX-512 FMA load on every CPU (run under perf stat for the delivered clock)
//   mtprobe burn-int|burn-ymm CPUS SECONDS   the same with integer multiply-adds or 256-bit FMA
//   mtprobe bw CPUS BYTES read|write every CPU streams its own BYTES buffer; aggregate GB/s
//   mtprobe handoff P C BYTES        P writes BYTES, then C reads them: C's read GB/s (data dirty in P's caches)
//   mtprobe interleave CPUS CHUNK TOTAL   threads rewrite chunks dealt round robin (or contiguous shares)
//   mtprobe handoffm P C BYTES       read / overwrite in place / copy into its own buffer, after P wrote it
//   mtprobe handoffs PCPUS CCPUS BYTES   the same for k pairs at once: aggregate read GB/s
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using u64 = uint64_t;
constexpr auto acq = std::memory_order_acquire, rel = std::memory_order_release, rlx = std::memory_order_relaxed;

struct alignas(64) Line {
    std::atomic<u64> v{0};
};

void pin(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    if (pthread_setaffinity_np(pthread_self(), sizeof s, &s)) {
        fprintf(stderr, "cannot pin to cpu %d\n", cpu);
        exit(2);
    }
}

double now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

std::vector<int> cpulist(const char *s) {
    std::vector<int> out;
    std::string str(s);
    size_t i = 0;
    while (i < str.size()) {
        size_t j = str.find(',', i);
        std::string part = str.substr(i, j == std::string::npos ? std::string::npos : j - i);
        size_t d = part.find('-');
        int lo = atoi(part.c_str()), hi = d == std::string::npos ? lo : atoi(part.c_str() + d + 1);
        for (int c = lo; c <= hi; ++c) out.push_back(c);
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return out;
}

double tsc_per_ns() {
    double t0 = now_ns();
    u64 c0 = __rdtsc();
    usleep(50000);
    return double(__rdtsc() - c0) / (now_ns() - t0);
}

void pingpong(int a, int b) {
    Line ping, pong;
    std::atomic<int> ready{0};
    const long n = 400000;
    std::thread tb([&] {
        pin(b);
        ready.store(1, rel);
        for (long i = 1; i <= n; ++i) {
            while (ping.v.load(acq) != u64(i)) {
            }
            pong.v.store(i, rel);
        }
    });
    pin(a);
    while (!ready.load(acq)) {
    }
    double best = 1e30;
    for (int rep = 0; rep < 4; ++rep) {
        const long base = rep * (n / 4);
        double t0 = now_ns();
        for (long i = base + 1; i <= base + n / 4; ++i) {
            ping.v.store(i, rel);
            while (pong.v.load(acq) != u64(i)) {
            }
        }
        best = std::min(best, (now_ns() - t0) / (n / 4));
    }
    tb.join();
    printf("pingpong %d %d: %.1f ns per round trip (best of 4 x %ld)\n", a, b, best, n / 4);
}

// Team episode, two ways of answering, and a symmetric barrier.
void forkjoin(const std::vector<int> &cpus) {
    const int k = int(cpus.size());
    const long n = 100000;
    Line epoch, counter, sense;
    std::vector<Line> done(k), arrive(1);
    std::atomic<int> ready{0};
    std::atomic<int> mode{0};  // 0 flags, 1 counter, 2 barrier
    std::vector<std::thread> th;
    for (int w = 1; w < k; ++w)
        th.emplace_back([&, w] {
            pin(cpus[w]);
            ready.fetch_add(1);
            u64 e = 0;
            for (;;) {
                u64 x;
                while ((x = epoch.v.load(acq)) == e) {
                }
                if (x == ~u64(0)) break;
                e = x;
                if (mode.load(rlx) == 0)
                    done[w].v.store(e, rel);
                else if (mode.load(rlx) == 1)
                    counter.v.fetch_add(1, std::memory_order_acq_rel);
                else {  // barrier episode: n rounds of a sense-reversing barrier, then answer on the flag
                    u64 s = sense.v.load(acq);
                    for (long r = 0; r < n; ++r) {
                        if (arrive[0].v.fetch_add(1, std::memory_order_acq_rel) == u64(k - 1)) {
                            arrive[0].v.store(0, rlx);
                            sense.v.store(s + 1, rel);
                        } else
                            while (sense.v.load(acq) == s) {
                            }
                        ++s;
                    }
                    done[w].v.store(e, rel);
                }
            }
        });
    pin(cpus[0]);
    while (ready.load(acq) != k - 1) {
    }
    u64 e = 0;
    for (int m = 0; m < 2; ++m) {
        mode.store(m, rlx);
        u64 c = counter.v.load(acq);
        double best = 1e30;
        for (int rep = 0; rep < 4; ++rep) {
            double t0 = now_ns();
            for (long i = 0; i < n / 4; ++i) {
                epoch.v.store(++e, rel);
                if (m == 0) {
                    for (int w = 1; w < k; ++w)
                        while (done[w].v.load(acq) != e) {
                        }
                } else {
                    c += k - 1;
                    while (counter.v.load(acq) != c) {
                    }
                }
            }
            best = std::min(best, (now_ns() - t0) / (n / 4));
        }
        printf("forkjoin %s k=%d %s: %.1f ns per episode\n", m ? "counter" : "flags  ", k, "", best);
    }
    // symmetric barrier: every thread (controller included) runs n rounds
    mode.store(2, rlx);
    epoch.v.store(++e, rel);
    double t0 = now_ns();
    u64 s = sense.v.load(acq);
    for (long r = 0; r < n; ++r) {
        if (arrive[0].v.fetch_add(1, std::memory_order_acq_rel) == u64(k - 1)) {
            arrive[0].v.store(0, rlx);
            sense.v.store(s + 1, rel);
        } else
            while (sense.v.load(acq) == s) {
            }
        ++s;
    }
    double per = (now_ns() - t0) / n;
    for (int w = 1; w < k; ++w)
        while (done[w].v.load(acq) != e) {
        }
    printf("barrier  sense   k=%d : %.1f ns per round\n", k, per);
    epoch.v.store(~u64(0), rel);
    for (auto &t : th) t.join();
}

long futex(std::atomic<uint32_t> *a, int op, uint32_t v) {
    return syscall(SYS_futex, reinterpret_cast<uint32_t *>(a), op, v, nullptr, nullptr, 0);
}

void wake(int a, int b, int gap_us) {
    const int n = std::max(20, std::min(400, 1000000 / std::max(gap_us, 1)));
    std::atomic<uint32_t> word{0};
    std::atomic<int> ack{0};
    std::vector<u64> sent(n), woke(n), called(n);
    std::thread tb([&] {
        pin(b);
        for (int i = 0; i < n; ++i) {
            while (word.load(acq) == 0) futex(&word, FUTEX_WAIT_PRIVATE, 0);
            woke[i] = __rdtsc();
            word.store(0, rlx);
            ack.store(i + 1, rel);
        }
    });
    pin(a);
    double f = tsc_per_ns();
    for (int i = 0; i < n; ++i) {
        usleep(gap_us);
        sent[i] = __rdtsc();
        word.store(1, rel);
        futex(&word, FUTEX_WAKE_PRIVATE, 1);
        called[i] = __rdtsc();
        while (ack.load(acq) != i + 1) {
        }
    }
    tb.join();
    std::vector<double> lat(n), sys(n);
    for (int i = 0; i < n; ++i) lat[i] = double(woke[i] - sent[i]) / f, sys[i] = double(called[i] - sent[i]) / f;
    std::sort(lat.begin(), lat.end());
    std::sort(sys.begin(), sys.end());
    printf("wake %d -> %d gap %d us: running after median %.0f ns, p10 %.0f, p90 %.0f (n %d); waker's wake call median %.0f ns\n",
           a, b, gap_us, lat[n / 2], lat[n / 10], lat[9 * n / 10], n, sys[n / 2]);
}

// The worker waits on the flag's line with MONITORX/MWAITX (user mode on AMD, C1 hint, timer re-armed every
// 100k TSC ticks); the waker stores the flag after GAP_US of its own idle sleep.
[[gnu::target("mwaitx")]] void mwake(int a, int b, int gap_us) {
    const int n = std::max(20, std::min(400, 1000000 / std::max(gap_us, 1)));
    Line flag;
    std::atomic<int> ack{0};
    std::vector<u64> sent(n), woke(n);
    std::vector<int> naps(n);
    std::thread tb([&] {
        pin(b);
        for (int i = 0; i < n; ++i) {
            int k = 0;
            while (flag.v.load(acq) != u64(i + 1)) {
                _mm_monitorx(&flag, 0, 0);
                if (flag.v.load(acq) == u64(i + 1)) break;
                _mm_mwaitx(2, 0, 100000);
                ++k;
            }
            woke[i] = __rdtsc();
            naps[i] = k;
            ack.store(i + 1, rel);
        }
    });
    pin(a);
    double f = tsc_per_ns();
    for (int i = 0; i < n; ++i) {
        usleep(gap_us);
        sent[i] = __rdtsc();
        flag.v.store(i + 1, rel);
        while (ack.load(acq) != i + 1) {
        }
    }
    tb.join();
    std::vector<double> lat(n);
    for (int i = 0; i < n; ++i) lat[i] = double(woke[i] - sent[i]) / f;
    std::sort(lat.begin(), lat.end());
    std::sort(naps.begin(), naps.end());
    printf("mwaitx %d -> %d gap %d us: running after median %.0f ns, p10 %.0f, p90 %.0f (n %d); mwaitx calls per wait median %d\n",
           a, b, gap_us, lat[n / 2], lat[n / 10], lat[9 * n / 10], n, naps[n / 2]);
}

// Idle workers for SECONDS: spinning on a line, waiting in MWAITX, or parked on a futex (the caller samples power).
[[gnu::target("mwaitx")]] void idle(const std::vector<int> &cpus, const char *how, double seconds) {
    Line stop;
    std::atomic<uint32_t> word{0};
    std::vector<std::thread> th;
    for (int c : cpus)
        th.emplace_back([&, c] {
            pin(c);
            if (!strcmp(how, "spin"))
                while (!stop.v.load(acq)) {
                }
            else if (!strcmp(how, "mwaitx"))
                while (!stop.v.load(acq)) {
                    _mm_monitorx(&stop, 0, 0);
                    if (stop.v.load(acq)) break;
                    _mm_mwaitx(2, 0, 100000);
                }
            else
                while (!word.load(acq)) futex(&word, FUTEX_WAIT_PRIVATE, 0);
        });
    usleep(unsigned(seconds * 1e6));
    stop.v.store(1, rel);
    word.store(1, rel);
    futex(&word, FUTEX_WAKE_PRIVATE, INT32_MAX);
    for (auto &t : th) t.join();
    printf("idle %s on %zu cpus for %.1f s\n", how, cpus.size(), seconds);
}

std::atomic<u64> sink{0};

// The burn load at narrower widths: integer multiply-adds (8 chains) or 256-bit FMA (8 chains).
void burn_narrow(const std::vector<int> &cpus, double seconds, bool ymm) {
    std::atomic<int> stop{0};
    std::vector<std::thread> th;
    for (int c : cpus)
        th.emplace_back([&, c] {
            pin(c);
            if (ymm) {
                __m256d a[8], m = _mm256_set1_pd(0.999999), k = _mm256_set1_pd(1e-7);
                for (int i = 0; i < 8; ++i) a[i] = _mm256_set1_pd(1.0 + i);
                while (!stop.load(rlx))
                    for (int r = 0; r < 4096; ++r)
                        for (int i = 0; i < 8; ++i) a[i] = _mm256_fmadd_pd(a[i], m, k);
                double s = 0;
                for (int i = 0; i < 8; ++i) {
                    alignas(32) double v[4];
                    _mm256_store_pd(v, a[i]);
                    s += v[0] + v[1] + v[2] + v[3];
                }
                sink.fetch_add(u64(s), rlx);
            } else {
                u64 a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
                while (!stop.load(rlx))
                    for (int r = 0; r < 4096; ++r)
                        for (int i = 0; i < 8; ++i) {
                            a[i] = a[i] * 0x9e3779b97f4a7c15ull + r;
                            asm volatile("" : "+r"(a[i]));
                        }
                sink.fetch_add(a[0] ^ a[7], rlx);
            }
        });
    usleep(unsigned(seconds * 1e6));
    stop.store(1);
    for (auto &t : th) t.join();
}

// AVX-512 FMA load on every CPU of the set for SECONDS (8 independent chains per thread); run under perf stat
// -e cycles,task-clock for the delivered clock.
void burn(const std::vector<int> &cpus, double seconds) {
    std::atomic<int> stop{0};
    std::vector<std::thread> th;
    for (int c : cpus)
        th.emplace_back([&, c] {
            pin(c);
            __m512d a[8], m = _mm512_set1_pd(0.999999), k = _mm512_set1_pd(1e-7);
            for (int i = 0; i < 8; ++i) a[i] = _mm512_set1_pd(1.0 + i);
            while (!stop.load(rlx))
                for (int r = 0; r < 4096; ++r)
                    for (int i = 0; i < 8; ++i) a[i] = _mm512_fmadd_pd(a[i], m, k);
            double s = 0;
            for (int i = 0; i < 8; ++i) s += _mm512_reduce_add_pd(a[i]);
            sink.fetch_add(u64(s), rlx);
        });
    usleep(unsigned(seconds * 1e6));
    stop.store(1);
    for (auto &t : th) t.join();
}

char *buffer(size_t bytes) {
    size_t sz = (bytes + (2u << 20) - 1) & ~size_t((2u << 20) - 1);
    char *p = static_cast<char *>(aligned_alloc(2u << 20, sz));
    madvise(p, sz, MADV_HUGEPAGE);
    memset(p, 1, bytes);
    return p;
}

u64 read_pass(const char *p, size_t bytes) {
    __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
    for (size_t i = 0; i < bytes; i += 256) {
        s0 = _mm512_add_epi64(s0, _mm512_load_si512(p + i));
        s1 = _mm512_add_epi64(s1, _mm512_load_si512(p + i + 64));
        s2 = _mm512_add_epi64(s2, _mm512_load_si512(p + i + 128));
        s3 = _mm512_add_epi64(s3, _mm512_load_si512(p + i + 192));
    }
    return _mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_add_epi64(s0, s1), _mm512_add_epi64(s2, s3)));
}

void write_pass(char *p, size_t bytes, u64 v) {
    __m512i x = _mm512_set1_epi64(v);
    for (size_t i = 0; i < bytes; i += 256) {
        _mm512_store_si512(p + i, x);
        _mm512_store_si512(p + i + 64, x);
        _mm512_store_si512(p + i + 128, x);
        _mm512_store_si512(p + i + 192, x);
    }
}

void bw(const std::vector<int> &cpus, size_t bytes, bool write) {
    const int k = int(cpus.size());
    const size_t total = size_t(3) << 30;  // ~3 GB of traffic per thread-set run
    const long passes = std::max<long>(2, long(total / (bytes * k)));
    std::atomic<int> ready{0}, go{0};
    std::vector<double> t(k);
    std::vector<std::thread> th;
    for (int w = 0; w < k; ++w)
        th.emplace_back([&, w] {
            pin(cpus[w]);
            char *p = buffer(bytes);
            for (int r = 0; r < 2; ++r) write ? write_pass(p, bytes, r) : (void)sink.fetch_add(read_pass(p, bytes), rlx);
            ready.fetch_add(1);
            while (!go.load(acq)) {
            }
            double t0 = now_ns();
            u64 acc = 0;
            for (long r = 0; r < passes; ++r) {
                if (write)
                    write_pass(p, bytes, r);
                else
                    acc += read_pass(p, bytes);
            }
            t[w] = now_ns() - t0;
            sink.fetch_add(acc, rlx);
            free(p);
        });
    while (ready.load(acq) != k) {
    }
    go.store(1, rel);
    for (auto &x : th) x.join();
    double worst = *std::max_element(t.begin(), t.end());
    printf("bw %-5s k=%2d %8zu KiB each: %7.1f GB/s total, %6.1f GB/s per thread\n", write ? "write" : "read", k,
           bytes >> 10, double(bytes) * passes * k / worst, double(bytes) * passes / worst);
}

// The consumer's three ways of taking over data the producer just wrote: read it, overwrite it in place (RFO of
// lines modified in the producer's cache), or read it and write a copy into its own buffer (lines it owns).
void handoff_modes(int prod, int cons, size_t bytes) {
    char *p = buffer(bytes), *own = buffer(bytes);
    const int n = std::max(8, int((size_t(128) << 20) / bytes));
    Line req, resp;
    std::vector<double> t[3];
    std::thread tp([&] {
        pin(prod);
        for (int i = 0; i < 3 * n; ++i) {
            while (req.v.load(acq) != u64(i + 1)) {
            }
            write_pass(p, bytes, i);
            resp.v.store(i + 1, rel);
        }
    });
    pin(cons);
    for (int i = 0; i < 3 * n; ++i) {
        req.v.store(i + 1, rel);
        while (resp.v.load(acq) != u64(i + 1)) {
        }
        const int mode = i % 3;
        double t0 = now_ns();
        if (mode == 0) sink.fetch_add(read_pass(p, bytes), rlx);
        else if (mode == 1) write_pass(p, bytes, i);
        else {
            for (size_t k = 0; k < bytes; k += 64) _mm512_store_si512(own + k, _mm512_load_si512(p + k));
        }
        t[mode].push_back(now_ns() - t0);
    }
    tp.join();
    const char *names[] = {"read", "overwrite in place", "copy to own buffer"};
    for (int m = 0; m < 3; ++m) {
        std::sort(t[m].begin() + 1, t[m].end());
        printf("handoff %2d -> %2d %8zu KiB %-20s %6.1f GB/s (median of %d)\n", prod, cons, bytes >> 10, names[m],
               double(bytes) / t[m][1 + (t[m].size() - 1) / 2], n - 1);
    }
    free(p);
    free(own);
}

// k threads rewrite their share of one buffer of TOTAL bytes 200 times: chunks of CHUNK bytes dealt round robin
// (rank r writes chunks r, r + k, ...), or one contiguous block each (CHUNK = TOTAL / k). Per-thread write rate.
void interleave(const std::vector<int> &cpus, size_t chunk, size_t total) {
    const int k = int(cpus.size());
    char *p = buffer(total);
    std::atomic<int> ready{0}, go{0};
    std::vector<double> t(k);
    std::vector<std::thread> th;
    for (int w = 0; w < k; ++w)
        th.emplace_back([&, w] {
            pin(cpus[w]);
            ready.fetch_add(1);
            while (!go.load(acq)) {
            }
            double t0 = now_ns();
            for (int rep = 0; rep < 200; ++rep)
                for (size_t c = size_t(w) * chunk; c < total; c += size_t(k) * chunk) write_pass(p + c, chunk, rep);
            t[w] = now_ns() - t0;
        });
    while (ready.load(acq) != k) {
    }
    go.store(1, rel);
    for (auto &x : th) x.join();
    const double worst = *std::max_element(t.begin(), t.end());
    printf("interleave k=%d chunk %6zu B of %zu KiB: %.1f GB/s per thread (slowest)\n", k, chunk, total >> 10,
           double(total / k) * 200 / worst);
    free(p);
}

void handoff(int prod, int cons, size_t bytes) {
    char *p = buffer(bytes);
    const int n = std::max(8, int((size_t(256) << 20) / bytes));
    Line req, resp;  // one writer each: the consumer asks for round i + 1, the producer answers it
    std::vector<double> rd(n);
    std::thread tp([&] {
        pin(prod);
        for (int i = 0; i < n; ++i) {
            while (req.v.load(acq) != u64(i + 1)) {
            }
            write_pass(p, bytes, i);
            resp.v.store(i + 1, rel);
        }
    });
    pin(cons);
    for (int i = 0; i < n; ++i) {
        req.v.store(i + 1, rel);
        while (resp.v.load(acq) != u64(i + 1)) {
        }
        double t0 = now_ns();
        sink.fetch_add(read_pass(p, bytes), rlx);
        rd[i] = now_ns() - t0;
    }
    tp.join();
    std::sort(rd.begin() + 1, rd.end());
    double med = rd[1 + (n - 1) / 2];
    printf("handoff %2d -> %2d %8zu KiB: consumer reads %6.1f GB/s (median of %d)\n", prod, cons, bytes >> 10,
           double(bytes) / med, n - 1);
    free(p);
}

// Group handoff: producer i (PCPUS[i]) writes its BYTES chunk, then consumer i (CCPUS[i]) reads it; all pairs at once.
void handoff_group(const std::vector<int> &pc, const std::vector<int> &cc, size_t bytes) {
    const int k = int(std::min(pc.size(), cc.size()));
    const int n = std::max(8, int((size_t(128) << 20) / (bytes * k)));
    std::vector<char *> buf(k);
    std::vector<Line> wrote(k), readd(k);
    std::vector<double> span(n);
    Line go, rgo;
    std::atomic<int> ready{0};
    std::vector<std::thread> th;
    for (int w = 0; w < k; ++w) {
        th.emplace_back([&, w] {  // producer
            pin(pc[w]);
            buf[w] = buffer(bytes);
            ready.fetch_add(1);
            for (int i = 0; i < n; ++i) {
                while (go.v.load(acq) != u64(i + 1)) {
                }
                write_pass(buf[w], bytes, i);
                wrote[w].v.store(i + 1, rel);
            }
        });
        th.emplace_back([&, w] {  // consumer
            pin(cc[w]);
            ready.fetch_add(1);
            for (int i = 0; i < n; ++i) {
                while (rgo.v.load(acq) != u64(i + 1)) {
                }
                sink.fetch_add(read_pass(buf[w], bytes), rlx);
                readd[w].v.store(i + 1, rel);
            }
        });
    }
    while (ready.load(acq) != 2 * k) {
    }
    for (int i = 0; i < n; ++i) {  // the read phase: from the last producer's flag to the last consumer's flag
        go.v.store(i + 1, rel);
        for (int w = 0; w < k; ++w)
            while (wrote[w].v.load(acq) != u64(i + 1)) {
            }
        double t0 = now_ns();
        rgo.v.store(i + 1, rel);
        for (int w = 0; w < k; ++w)
            while (readd[w].v.load(acq) != u64(i + 1)) {
            }
        span[i] = now_ns() - t0;
    }
    for (auto &t : th) t.join();
    std::sort(span.begin() + 1, span.end());
    double med = span[1 + (n - 1) / 2];
    printf("handoff group k=%d %8zu KiB each: read phase %.1f GB/s total (median of %d; readers start together after "
           "the last writer)\n",
           k, bytes >> 10, double(bytes) * k / med, n - 1);
    for (int w = 0; w < k; ++w) free(buf[w]);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "pingpong"))
        pingpong(atoi(argv[2]), atoi(argv[3]));
    else if (argc >= 3 && !strcmp(argv[1], "forkjoin"))
        forkjoin(cpulist(argv[2]));
    else if (argc >= 5 && !strcmp(argv[1], "wake"))
        wake(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    else if (argc >= 5 && !strcmp(argv[1], "mwake"))
        mwake(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    else if (argc >= 5 && !strcmp(argv[1], "idle"))
        idle(cpulist(argv[2]), argv[3], atof(argv[4]));
    else if (argc >= 4 && (!strcmp(argv[1], "burn-int") || !strcmp(argv[1], "burn-ymm")))
        burn_narrow(cpulist(argv[2]), atof(argv[3]), !strcmp(argv[1], "burn-ymm"));
    else if (argc >= 4 && !strcmp(argv[1], "burn"))
        burn(cpulist(argv[2]), atof(argv[3]));
    else if (argc >= 5 && !strcmp(argv[1], "bw"))
        bw(cpulist(argv[2]), size_t(atof(argv[3])), !strcmp(argv[4], "write"));
    else if (argc >= 5 && !strcmp(argv[1], "interleave"))
        interleave(cpulist(argv[2]), size_t(atof(argv[3])), size_t(atof(argv[4])));
    else if (argc >= 5 && !strcmp(argv[1], "handoffm"))
        handoff_modes(atoi(argv[2]), atoi(argv[3]), size_t(atof(argv[4])));
    else if (argc >= 5 && !strcmp(argv[1], "handoffs"))
        handoff_group(cpulist(argv[2]), cpulist(argv[3]), size_t(atof(argv[4])));
    else if (argc >= 5 && !strcmp(argv[1], "handoff"))
        handoff(atoi(argv[2]), atoi(argv[3]), size_t(atof(argv[4])));
    else {
        fprintf(stderr, "usage: see the header of mtprobe.cpp\n");
        return 2;
    }
    return 0;
}
