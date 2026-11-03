// SPDX-License-Identifier: LGPL-3.0-or-later
// The team's idle wait on x86-64 (docs/design/layout.md 2.2): MONITORX / MWAITX where the CPU has them (AMD, user
// mode, machine::has_monitorx), pause loops without. Included by team/team.cpp inside its anonymous namespace, after
// the futex helpers it uses (futex_wait, rank_bits); not a header of its own (the intrinsics come with
// common/x86_64/machine.hpp).

// An idle worker's wait for its next region: spin, then MWAITX on the mailbox line (pause loops without it), then
// park on the team's futex word. The parked handshake: the worker sets its bit of `parked` (a full barrier), reads
// the word, then rereads the token; the leader stores the token, fences, then reads `parked` (team::run), so one of
// them sees the other; a wake bumps the word before the call, so a worker that read the old word and has not slept
// yet returns at once.
[[gnu::target("mwaitx")]] uint64_t wait_region(team &t, unsigned r, uint64_t seen) {
    detail::team_mailbox &m = t.mail[r];
    uint64_t e = m.token.load(std::memory_order_acquire);
    if (e != seen) return e;
    const uint64_t t0 = machine::cycles();
    while (machine::cycles() - t0 < t.spin_ticks) {
        machine::pause();
        if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
    }
    uint64_t idle0 = machine::cycles();
    for (;;) {
        if (t.mwaitx) {
            _mm_monitorx(&m.token, 0, 0);
            if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
            _mm_mwaitx(2, 0, 200000);  // C1 hint, timer on: rechecks the park clock every ~67 us
        } else {
            for (int i = 0; i < 64; ++i) machine::pause();
        }
        if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
        if (t.park_ticks && machine::cycles() - idle0 > t.park_ticks) {
            const uint64_t bit = uint64_t(1) << r;
            t.parked.fetch_or(bit, std::memory_order_seq_cst);
            const uint32_t word = t.park_word.load(std::memory_order_seq_cst);
            if (m.token.load(std::memory_order_seq_cst) == seen) futex_wait(&t.park_word, word, rank_bits(bit));
            t.parked.fetch_and(~bit, std::memory_order_relaxed);
            if ((e = m.token.load(std::memory_order_acquire)) != seen) return e;
            idle0 = machine::cycles();
        }
    }
}

