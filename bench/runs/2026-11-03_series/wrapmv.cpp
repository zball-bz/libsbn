// memcpy / memmove / memset bytes by call site (--wrap), printed at exit: the top call sites
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
extern "C" void *__real_memcpy(void *, const void *, size_t);
extern "C" void *__real_memmove(void *, const void *, size_t);
extern "C" void *__real_memset(void *, int, size_t);
namespace {
constexpr unsigned N = 1 << 14;
std::atomic<uintptr_t> site[N];
std::atomic<uint64_t> bytes[N], calls[N];
void note(void *ra, size_t n) {
    if (n < 4096) return;
    uintptr_t a = uintptr_t(ra);
    unsigned h = unsigned((a * 0x9E3779B97F4A7C15ull) >> 50);
    for (unsigned i = 0; i < N; ++i, h = (h + 1) & (N - 1)) {
        uintptr_t cur = site[h].load(std::memory_order_relaxed);
        if (cur == a || (cur == 0 && site[h].compare_exchange_strong(cur, a)) || cur == a) {
            bytes[h] += n, calls[h] += 1;
            return;
        }
    }
}
struct dump {
    ~dump() {
        FILE *f = fopen(getenv("MVOUT") ? getenv("MVOUT") : "mv.txt", "w");
        for (unsigned i = 0; i < N; ++i)
            if (site[i]) fprintf(f, "%#lx %llu %llu\n", (unsigned long)site[i].load(), (unsigned long long)bytes[i].load(), (unsigned long long)calls[i].load());
        fclose(f);
    }
} d;
}
extern "C" void *__wrap_memcpy(void *d, const void *s, size_t n) { note(__builtin_return_address(0), n); return __real_memcpy(d, s, n); }
extern "C" void *__wrap_memmove(void *d, const void *s, size_t n) { note(__builtin_return_address(0), n); return __real_memmove(d, s, n); }
extern "C" void *__wrap_memset(void *d, int c, size_t n) { note(__builtin_return_address(0), n); return __real_memset(d, c, n); }
