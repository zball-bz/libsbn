// SPDX-License-Identifier: LGPL-3.0-or-later
// Guarded memory for gates (contracts 01, 02):
// - guarded<T>: n elements whose end abuts a PROT_NONE page; the bytes in front of the
//   data inside its first page carry a canary, checked by intact().
// - on_guarded_stack(bound, fn, guard): runs fn on a thread whose stack has a PROT_NONE page
//   (or guard bytes: a frame that grows with an operand jumps a single page) below it and
//   returns the measured peak stack use, so a gate can compare it with an entry's declared
//   stack bound.
// - dies(fn): runs fn in a forked child and reports whether it died by a signal.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <pthread.h>
#include <type_traits>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace gate {

inline size_t page_bytes() { return size_t(sysconf(_SC_PAGESIZE)); }

template <class T> class guarded {
    uint8_t *map_ = nullptr;
    size_t map_bytes_ = 0, front_ = 0;
    T *data_ = nullptr;
    size_t n_ = 0;
    static constexpr uint8_t canary = 0xa5;

public:
    explicit guarded(size_t n) : n_(n) {
        const size_t page = page_bytes(), bytes = n * sizeof(T);
        const size_t body = (bytes + page - 1) / page * page + (bytes % page == 0 ? page : 0);
        map_bytes_ = body + page;
        map_ = static_cast<uint8_t *>(
            mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (map_ == MAP_FAILED) abort();
        mprotect(map_ + body, page, PROT_NONE);
        data_ = reinterpret_cast<T *>(map_ + body - bytes);
        front_ = body - bytes;
        memset(map_, canary, front_);
    }
    guarded(const guarded &) = delete;
    guarded &operator=(const guarded &) = delete;
    ~guarded() { munmap(map_, map_bytes_); }
    T *data() const { return data_; }
    size_t size() const { return n_; }
    T &operator[](size_t i) const { return data_[i]; }
    bool intact() const {
        for (size_t i = 0; i < front_; ++i)
            if (map_[i] != canary) return false;
        return true;
    }
};

namespace detail {
struct stack_job {
    void (*call)(void *);
    void *arg;
    uint8_t *low;
    size_t peak;
};
inline constexpr uint8_t stack_fill = 0x5a;

[[gnu::noinline]] inline void *stack_entry(void *p) {
    auto *job = static_cast<stack_job *>(p);
    // Paint everything below the current stack pointer (this function makes calls, so it
    // keeps nothing in the red zone) with rep stosb, which uses no stack itself; the
    // deepest write of the call below is then the lowest byte that lost the paint.
    uint8_t *sp;
    __asm__ volatile("mov %%rsp, %0" : "=r"(sp));
    uint8_t *dst = job->low;
    size_t n = size_t(sp - 8 - dst);
    __asm__ volatile("rep stosb" : "+D"(dst), "+c"(n) : "a"(stack_fill) : "memory");
    job->call(job->arg);
    // Scan before returning: the thread exit path in glibc runs below this frame too.
    const uint8_t *q = job->low;
    while (q < sp && *q == stack_fill) ++q;
    job->peak = size_t(sp - q);
    return nullptr;
}
}  // namespace detail

// Returns the peak stack bytes used below the entry frame, or SIZE_MAX if the run
// could not be set up. Stacks get `bound + slack` usable bytes plus a guard page (guard:
// at least that many PROT_NONE bytes, address space only); glibc keeps the thread
// descriptor and static TLS at the top of a user stack, which the slack absorbs. The gate
// then checks peak <= bound.
template <class F> size_t on_guarded_stack(size_t bound, F &&fn, size_t guard = 0) {
    const size_t page = page_bytes(), slack = 64 * 1024;
    const size_t usable = (bound + slack + page - 1) / page * page;
    const size_t below = guard > page ? (guard + page - 1) / page * page : page;
    const size_t total = usable + below;
    auto *map = static_cast<uint8_t *>(
        mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK, -1, 0));
    if (map == MAP_FAILED) return SIZE_MAX;
    if (mprotect(map + below, usable, PROT_READ | PROT_WRITE)) {
        munmap(map, total);
        return SIZE_MAX;
    }
    using fn_type = std::remove_reference_t<F>;
    struct holder {
        fn_type *f;
        static void call(void *p) { (*static_cast<holder *>(p)->f)(); }
    } h{&fn};
    detail::stack_job job{&holder::call, &h, map + below, SIZE_MAX};
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstack(&attr, map + below, usable);
    pthread_t t;
    size_t peak = SIZE_MAX;
    if (pthread_create(&t, &attr, detail::stack_entry, &job) == 0) {
        pthread_join(t, nullptr);
        peak = job.peak;
    }
    pthread_attr_destroy(&attr);
    munmap(map, total);
    return peak;
}

// True if fn, run in a forked child, does not return normally: killed by a signal (a
// guard page hit, an abort) or, under AddressSanitizer, stopped by its SEGV report. The child
// is not dumpable: an expected death writes no core (systemd-coredump took 0.25 s and the
// process image for each one).
template <class F> bool dies(F &&fn) {
    const pid_t pid = fork();
    if (pid == 0) {
        (void)prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
        fn();
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFSIGNALED(st) || (WIFEXITED(st) && WEXITSTATUS(st) != 0);
}

}  // namespace gate
