#!/usr/bin/env python3
"""Square candidates (scratch): register-column squares with GMP's doubled multiplier.

Row i (i = 0..n-1) of a^2: the diagonal a_i^2 + ci_i at positions 2i, 2i+1 and
u0_i * a_{i+1..n-1} at 2i+1 .. i+n-1, its high at i+n, where u0_i = 2 a_i + c_i mod 2^64,
c_i = a_{i-1} >> 63 (c_0 = 0) and ci_i = c_i ? a_i : 0. Positions 2i and 2i+1 are final after
row i (stored); the rest stay in column registers. Relative mapping: in row i the column of
position 2i+t is COLS[t] (t < R) or memory rp[2i+t] (t >= R); slot t writes COLS[t-2], so the
columns move down two registers per row. A row of length L has slots t = 1..L.

  sqR_<n>(rp, ap)      straight line for one n (rows L = n-1 .. 0), first row store-only.
  sqE<N>(rp, ap, n)    one straight-line kernel for all 1 <= n <= N: ap and rp biased so the row of
                       length L sits at i' = N-1-L; entry by a table to the row of length n-1.
  sqL8(rp, ap, n)      row loop for 1 <= n <= 8: one body of slots 1..7, the row's end found by
                       jrcxz (no flags), a tail per row length (trampolines for the rel8 reach).
"""
import sys

H = ('%r9', '%r10')
COLS9 = ('%r8', '%r11', '%rcx', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')
SAVED = ('%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')


def d32(r):
    return {'%r8': '%r8d', '%r11': '%r11d', '%rcx': '%ecx', '%rbx': '%ebx', '%rbp': '%ebp', '%r12': '%r12d',
            '%r13': '%r13d', '%r14': '%r14d', '%r15': '%r15d'}[r]


def rows(e, N, R, cols, top, first_special, entry_labels=None, skip_top_prep=False):
    """Rows of lengths top .. 0 with biased index i = N-1-L (displacements static)."""
    def col(i, t):                                   # column of position 2i+t in row i
        return cols[t] if t < R else f'{8 * (2 * i + t)}(%rdi)'

    def nxt(i, k, p):                                # home of position p as next row's index k
        return cols[k] if k < R else f'{8 * p}(%rdi)'

    for L in range(top, -1, -1):
        i = N - 1 - L
        first = first_special and L == top
        if first:
            e(f'    movq    {8 * i}(%rsi), %rdx')
            e('    xorl    %eax, %eax')
            e('    mulxq   %rdx, %rax, %r9')
            if L: e('    leaq    (%rdx,%rdx), %rdx')
            e(f'    movq    %rax, {16 * i}(%rdi)')
        elif skip_top_prep and L == top:
            e(f'{entry_labels}{L}:')
            e(f'    adoxq   {col(i, 0)}, %rax')
            e(f'    movq    %rax, {16 * i}(%rdi)')
        else:
            e(f'    movq    {8 * (i - 1)}(%rsi), %r10')
            e(f'    movq    {8 * i}(%rsi), %rdx')
            e('    sarq    $63, %r10')
            e('    mulxq   %rdx, %rax, %r9')
            if L:
                e('    leaq    (%rdx,%rdx), %rdx')
                e('    subq    %r10, %rdx')
            e(f'    andq    {8 * i}(%rsi), %r10')    # ci; CF = OF = 0
            e('    adcxq   %r10, %rax')
            if entry_labels is not None: e(f'{entry_labels}{L}:')
            e(f'    adoxq   {col(i, 0)}, %rax')
            e(f'    movq    %rax, {16 * i}(%rdi)')
        for t in range(1, L + 1):
            p = 2 * i + t
            e(f'    mulxq   {8 * (i + t)}(%rsi), %rax, {H[t & 1]}')
            e(f'    adcxq   {H[(t - 1) & 1]}, %rax')
            if not first: e(f'    adoxq   {col(i, t)}, %rax')
            e(f'    movq    %rax, {8 * p}(%rdi)' if t == 1 else f'    movq    %rax, {nxt(i, t - 2, p)}')
        h = H[L & 1]
        if first:
            if L:
                e('    movl    $0, %eax')
                e(f'    adcxq   %rax, {h}')
        else:
            e('    movl    $0, %eax')
            e(f'    adoxq   %rax, {h}')
            e(f'    adcxq   %rax, {h}')
        p = 2 * i + L + 1
        e(f'    movq    {h}, {8 * p}(%rdi)' if L == 0 else f'    movq    {h}, {nxt(i, L - 1, p)}')


def head(out, sym):
    out += ['    .p2align 6', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']


def sq_r(out, n, R=9):
    sym = f'sqR_{n}'
    head(out, sym)
    e = out.append
    used = [c for c in COLS9[:min(R, max(n - 1, 0))] if c in SAVED]
    for k, x in enumerate(used): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
    rows(e, n, R, COLS9, n - 1, True)
    for k, x in enumerate(used): e(f'    movq    {-8 - 8 * k}(%rsp), {x}')
    out += ['    ret', f'    .size {sym}, .-{sym}']


def sq_e(out, N, R=9):
    sym = f'sqE{N}'
    head(out, sym)
    e = out.append
    cols = COLS9[:R]
    used = [c for c in cols[:min(R, N)] if c in SAVED]
    e(f'    leaq    .L{sym}_tab(%rip), %r10')
    e('    movslq  -4(%r10,%rdx,4), %r11')
    e('    addq    %r11, %r10')                       # entry: the row of length n-1
    e('    movq    (%rsi), %rax')                       # a_0
    for k, x in enumerate(used): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
    if N > R:                                         # memory columns R..n-1 of the entry row: zero
        e(f'    cmpq    ${R}, %rdx')
        e(f'    jbe     .L{sym}_z')
        e(f'    movl    ${R}, %r11d')
        e(f'.L{sym}_zl:')
        e('    movq    $0, (%rdi,%r11,8)')
        e('    incq    %r11')
        e('    cmpq    %rdx, %r11')
        e(f'    jb      .L{sym}_zl')
        e(f'.L{sym}_z:')
    e(f'    leaq    {-8 * N}(%rsi,%rdx,8), %rsi')
    e(f'    leaq    {-16 * N}(%rdi,%rdx,8), %rdi')
    e('    leaq    (%rdi,%rdx,8), %rdi')
    for c in cols[:min(R, N)]: e(f'    xorl    {d32(c)}, {d32(c)}')
    e('    xorl    %r9d, %r9d')                         # flags clear
    e('    movq    %rax, %rdx')
    e('    mulxq   %rdx, %rax, %r9')
    e('    leaq    (%rdx,%rdx), %rdx')
    e('    jmp     *%r10')
    # the row of length N-1 is entered too (n = N): the generic row code with a dummy prep
    # that is never executed before the entry label.
    lab = f'.L{sym}_e'
    rows(e, N, R, cols, N - 1, False, entry_labels=lab)
    for k, x in enumerate(used): e(f'    movq    {-8 - 8 * k}(%rsp), {x}')
    e('    ret')
    e(f'    .p2align 2')
    e(f'.L{sym}_tab:')
    for n in range(1, N + 1): e(f'    .long   {lab}{n - 1} - .L{sym}_tab')
    out += [f'    .size {sym}, .-{sym}']


def sq_l8(out):
    sym = 'sqL8'
    head(out, sym)
    e = out.append
    c = ('%r8', '%r11', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')
    for k, x in enumerate(SAVED): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
    e('    leaq    -1(%rdx), %rcx')
    e('    movq    (%rsi), %rdx')
    for x in c: e(f'    xorl    {d32(x)}, {d32(x)}')
    e('    xorl    %r10d, %r10d')                       # ci = 0, flags clear
    e('    mulxq   %rdx, %rax, %r9')
    e('    leaq    (%rdx,%rdx), %rdx')
    e(f'    jmp     .L{sym}_body')
    for t in (2, 1, 0): e(f'.L{sym}_tr{t}: jmp .L{sym}_t{t}')
    e(f'.L{sym}_body:')
    e('    adcxq   %r10, %rax')
    e(f'    adoxq   {c[0]}, %rax')
    e('    movq    %rax, (%rdi)')
    e(f'    jrcxz   .L{sym}_tr0')
    for t in range(1, 8):
        e(f'    mulxq   {8 * t}(%rsi), %rax, {H[t & 1]}')
        e(f'    adcxq   {H[(t - 1) & 1]}, %rax')
        e(f'    adoxq   {c[t]}, %rax')
        e('    movq    %rax, 8(%rdi)' if t == 1 else f'    movq    %rax, {c[t - 2]}')
        if t < 7:
            e('    leaq    -1(%rcx), %rcx')
            e(f'    jrcxz   .L{sym}_' + ('t6' if t == 6 else f'tr{t}'))
    e(f'    jmp     .L{sym}_t7')
    for t in (3, 4, 5): e(f'.L{sym}_tr{t}: jmp .L{sym}_t{t}')

    def tail(t):
        h = H[t & 1]
        e(f'.L{sym}_t{t}:')
        e('    movl    $0, %eax')
        e(f'    adoxq   %rax, {h}')
        e(f'    adcxq   %rax, {h}')
        if t == 0:
            e(f'    movq    {h}, 8(%rdi)')
            for k, x in enumerate(SAVED): e(f'    movq    {-8 - 8 * k}(%rsp), {x}')
            e('    ret')
            return
        e(f'    movq    {h}, {c[t - 1]}')
        e('    leaq    16(%rdi), %rdi')
        e('    leaq    8(%rsi), %rsi')
        e(f'    movl    ${t - 1}, %ecx')
        e('    movq    -8(%rsi), %r10')
        e('    movq    (%rsi), %rdx')
        e('    sarq    $63, %r10')
        e('    mulxq   %rdx, %rax, %r9')
        e('    leaq    (%rdx,%rdx), %rdx')
        e('    subq    %r10, %rdx')
        e('    andq    (%rsi), %r10')
        e(f'    jmp     .L{sym}_body')
    for t in (6, 7, 5, 4, 3, 2, 1, 0): tail(t)
    out += [f'    .size {sym}, .-{sym}']


def sq_s(out, N, R=9):
    """sqE<N>'s rows entered by one stub per n (sqS<N>_<n>, direct jump, constant bias)."""
    e = out.append
    cols = COLS9[:R]
    lab = f'.LsqS{N}_e'
    for n in range(1, N + 1):
        sym = f'sqS{N}_{n}'
        if n < N: out += ['    .p2align 4']
        out += [f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
        for k, x in enumerate(SAVED): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
        for t in range(R, n): e(f'    movq    $0, {8 * t}(%rdi)')
        e('    movq    (%rsi), %rdx')
        for c in cols[:min(R, n)]: e(f'    xorl    {d32(c)}, {d32(c)}')
        if n <= 1: e('    xorl    %eax, %eax')
        e('    mulxq   %rdx, %rax, %r9')
        if n > 1: e('    leaq    (%rdx,%rdx), %rdx')
        if n < N:
            e(f'    leaq    {-8 * (N - n)}(%rsi), %rsi')
            e(f'    leaq    {-16 * (N - n)}(%rdi), %rdi')
            e(f'    jmp     {lab}{n - 1}')
        out += [f'    .size {sym}, .-{sym}']
    rows(e, N, R, cols, N - 1, False, entry_labels=lab, skip_top_prep=True)
    for k, x in enumerate(SAVED): e(f'    movq    {-8 - 8 * k}(%rsp), {x}')
    e('    ret')


def sq_d(out, n):
    """All registers: the cross triangle by register-column rows, then 2*cross + diag in one pass."""
    sym = f'sqD_{n}'
    head(out, sym)
    e = out.append
    pool = ['%r8', '%r11', '%rcx', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15']
    X = {}
    used = []
    def get(p):
        if p not in X:
            X[p] = pool.pop(0)
            if X[p] in SAVED: used.append(X[p])
        return X[p]
    body = []
    b = body.append
    for i in range(n - 1):
        b(f'    movq    {8 * i}(%rsi), %rdx')
        js = list(range(i + 1, n))
        if i or len(js) > 1: b('    xorl    %eax, %eax')
        for t, j in enumerate(js):
            p = i + j
            b(f'    mulxq   {8 * j}(%rsi), %rax, {H[t & 1]}')
            if t: b(f'    adcxq   {H[(t - 1) & 1]}, %rax')
            if i: b(f'    adoxq   {X[p]}, %rax')
            b(f'    movq    %rax, {get(p)}')
        h = H[(len(js) - 1) & 1]
        if i:
            b('    movl    $0, %eax')
            b(f'    adoxq   %rax, {h}')
            b(f'    adcxq   %rax, {h}')
        elif len(js) > 1:
            b('    movl    $0, %eax')
            b(f'    adcxq   %rax, {h}')
        b(f'    movq    {h}, {get(i + n)}')
    for k, x in enumerate(used): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
    out += body
    e('    xorl    %eax, %eax')
    for i in range(n):
        e(f'    movq    {8 * i}(%rsi), %rdx')
        e('    mulxq   %rdx, %rax, %rdx')
        for k, s in ((2 * i, '%rax'), (2 * i + 1, '%rdx')):
            if k == 0:
                e(f'    movq    %rax, (%rdi)')
                continue
            if k == 2 * n - 1:
                e('    movl    $0, %r9d')
                t = '%r9'
            else:
                t = X[k]
            e(f'    adcxq   {t}, {t}')
            e(f'    adoxq   {s}, {t}')
            e(f'    movq    {t}, {8 * k}(%rdi)')
    for k, x in enumerate(used): e(f'    movq    {-8 - 8 * k}(%rsp), {x}')
    out += ['    ret', f'    .size {sym}, .-{sym}']


def sq_c(out, n, pool0=('%r8', '%r11', '%rcx', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15'), shl=False):
    """The cross triangle by register-column rows (positions final after their row stored, the rest
    in registers or, past the pool, in rp), then rp = 2*cross + diag in one pass."""
    sym = f'sqC2_{n}' if shl else f'sqC_{n}'
    head(out, sym)
    e = out.append
    pool = list(pool0)
    X = {}                                             # open position -> register (None: rp memory)
    used = set()
    over = max(0, (n - 2) - len(pool))                 # row 0 positions 3..n; the lowest go to memory
    def home(p):
        return X[p] if X[p] else f'{8 * p}(%rdi)'
    def new(p, mem=False):
        if mem or not pool: X[p] = None
        else:
            X[p] = pool.pop(0)
            if X[p] in SAVED: used.add(X[p])
        return home(p)
    body = []
    b = body.append
    for i in range(n - 1):
        b(f'    movq    {8 * i}(%rsi), %rdx')
        js = list(range(i + 1, n))
        if i or len(js) > 1: b('    xorl    %eax, %eax')
        for t, j in enumerate(js):
            p = i + j
            b(f'    mulxq   {8 * j}(%rsi), %rax, {H[t & 1]}')
            if t: b(f'    adcxq   {H[(t - 1) & 1]}, %rax')
            if i: b(f'    adoxq   {home(p)}, %rax')
            final = p <= 2 * i + 2 and i < n - 2 or n == 2
            if final:
                b(f'    movq    %rax, {8 * p}(%rdi)')
                if i and X[p]: pool.insert(0, X[p])
                X.pop(p, None)
            else:
                dst = home(p) if i else new(p, mem=(p - 3 < over))
                b(f'    movq    %rax, {dst}')
        h = H[(len(js) - 1) & 1]
        if i:
            b('    movl    $0, %eax')
            b(f'    adoxq   %rax, {h}')
            b(f'    adcxq   %rax, {h}')
        elif len(js) > 1:
            b('    movl    $0, %eax')
            b(f'    adcxq   %rax, {h}')
        b(f'    movq    {h}, {new(i + n)}')
    if shl:
        need = 3                                        # 63, two loaded limbs
        free = [r for r in pool]
        extra = [r for r in ('%r8', '%r11', '%rcx', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15') if r not in free and r not in X.values()]
        free += extra
        k63, ta, tb = free[0], free[1], free[2]
        for r in (k63, ta, tb):
            if r in SAVED: used.add(r)
        for k, x in enumerate(sorted(used)): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
        out += body
        e(f'    movl    $63, {d32(k63)}')
        e('    xorl    %eax, %eax')
        prev = None                                     # register holding cross[k-1]
        for i in range(n):
            e(f'    movq    {8 * i}(%rsi), %rdx')
            e('    mulxq   %rdx, %rax, %rdx')
            for k, s_ in ((2 * i, '%rax'), (2 * i + 1, '%rdx')):
                if k == 0:
                    e('    movq    %rax, (%rdi)')
                    continue
                if k <= 2 * n - 2:
                    if X.get(k): cur_ = X[k]
                    else:
                        cur_ = ta if k & 1 else tb
                        e(f'    movq    {8 * k}(%rdi), {cur_}')
                else:
                    cur_ = None
                if k == 1:
                    e(f'    leaq    ({cur_},{cur_}), %r9')
                elif cur_ is None:
                    e(f'    shrxq   {k63}, {prev}, %r9')
                else:
                    e(f'    shrxq   {k63}, {prev}, %r9')
                    e(f'    leaq    (%r9,{cur_},2), %r9')
                e(f'    adcxq   {s_}, %r9')
                e(f'    movq    %r9, {8 * k}(%rdi)')
                prev = cur_
    else:
        tmp = pool[0] if pool else '%r9'
        if pool and pool[0] in SAVED: used.add(pool[0])
        for k, x in enumerate(sorted(used)): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
        out += body
        e('    xorl    %eax, %eax')
        for i in range(n):
            e(f'    movq    {8 * i}(%rsi), %rdx')
            e('    mulxq   %rdx, %rax, %rdx')
            for k, s in ((2 * i, '%rax'), (2 * i + 1, '%rdx')):
                if k == 0:
                    e('    movq    %rax, (%rdi)')
                    continue
                if k == 2 * n - 1:
                    e('    movl    $0, %r9d')
                    t = '%r9'
                elif X.get(k):
                    t = X[k]
                else:
                    e(f'    movq    {8 * k}(%rdi), {tmp}')
                    t = tmp
                e(f'    adcxq   {t}, {t}')
                e(f'    adoxq   {s}, {t}')
                e(f'    movq    {t}, {8 * k}(%rdi)')
    for k, x in enumerate(sorted(used)): e(f'    movq    {-8 - 8 * k}(%rsp), {x}')
    out += ['    ret', f'    .size {sym}, .-{sym}']


def sq_cs(out, N=12, R=9):
    """sqC's structure as one kernel for 2 <= n <= N: shared rows of lengths N-1 .. 1 (relative
    columns: position 2i+s in index s, slots 1 and 2 final and stored, slot s >= 3 to index s-2) and
    one shared pass, both on ap/rp biased by n - N limbs. Stub sqCS<N>_<n>: saves, zeroes the entry
    row's columns and rp[0], puts the pass entry in the red zone, jumps to the row of length n-1."""
    e = out.append
    c = (None,) + ('%r8', '%r11', '%rcx', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')[:R]
    pfx = f'.LsqCS{N}'
    for n in range(2, N + 1):
        sym = f'sqCS{N}_{n}'
        out += ['    .p2align 4', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
        for k, x in enumerate(SAVED): e(f'    movq    {x}, {-8 - 8 * k}(%rsp)')
        e(f'    leaq    {pfx}_p{N - n}(%rip), %rax')
        e('    movq    %rax, -56(%rsp)')
        e('    movq    $0, (%rdi)')
        for t in range(R + 1, n): e(f'    movq    $0, {8 * t}(%rdi)')
        e('    movq    (%rsi), %rdx')
        for x in c[1:min(n - 1, R) + 1]: e(f'    xorl    {d32(x)}, {d32(x)}')
        if n < N:
            e(f'    leaq    {-8 * (N - n)}(%rsi), %rsi')
            e(f'    leaq    {-16 * (N - n)}(%rdi), %rdi')
            e(f'    jmp     {pfx}_r{n - 1}')
        out += [f'    .size {sym}, .-{sym}']
    def col(i, s):
        return c[s] if s <= R else f'{8 * (2 * i + s)}(%rdi)'
    def nxt(k, p):
        return c[k] if k <= R else f'{8 * p}(%rdi)'
    for L in range(N - 1, 0, -1):
        i = N - 1 - L
        if L < N - 1:
            e(f'    movq    {8 * i}(%rsi), %rdx')
            e('    xorl    %eax, %eax')
        e(f'{pfx}_r{L}:')
        for s in range(1, L + 1):
            p = 2 * i + s
            e(f'    mulxq   {8 * (i + s)}(%rsi), %rax, {H[s & 1]}')
            if s > 1: e(f'    adcxq   {H[(s - 1) & 1]}, %rax')
            e(f'    adoxq   {col(i, s)}, %rax')
            e(f'    movq    %rax, {8 * p}(%rdi)' if s <= 2 else f'    movq    %rax, {nxt(s - 2, p)}')
        h = H[L & 1]
        e('    movl    $0, %eax')
        e(f'    adoxq   %rax, {h}')
        e(f'    adcxq   %rax, {h}')
        p = 2 * i + L + 1
        e(f'    movq    {h}, {8 * p}(%rdi)' if L == 1 else f'    movq    {h}, {nxt(L - 1, p)}')
    e('    xorl    %eax, %eax')
    e('    jmp     *-56(%rsp)')
    T = ('%r9', '%r10', '%r8', '%r11')
    for i in range(N):
        e(f'{pfx}_p{i}:')
        e(f'    movq    {8 * i}(%rsi), %rdx')
        e('    mulxq   %rdx, %rax, %rdx')
        for k, s in ((2 * i, '%rax'), (2 * i + 1, '%rdx')):
            t = T[k & 3]
            if k == 2 * N - 1: e(f'    movl    $0, {t}d' if t.startswith('%r') and t[2:].isdigit() else '')
            else: e(f'    movq    {8 * k}(%rdi), {t}')
            e(f'    adcxq   {t}, {t}')
            e(f'    adoxq   {s}, {t}')
            e(f'    movq    {t}, {8 * k}(%rdi)')
    for k, x in enumerate(SAVED): e(f'    movq    {-8 - 8 * k}(%rsp), {x}')
    e('    ret')


def sq_cs2(out, N=12, R=9):
    """sqCS's rows and pass, entered by direct calls: stub sqCT<N>_<n> saves only the callee-saved
    columns its entry row uses (below the call's return slot), zeroes them, calls the row of length
    n-1 (the rows end in ret), clears the flags, calls the pass entry for n (ends in ret), restores."""
    e = out.append
    c = (None,) + ('%r8', '%r11', '%rcx', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')[:R]
    pfx = f'.LsqCT{N}'
    for n in range(2, N + 1):
        sym = f'sqCT{N}_{n}'
        out += ['    .p2align 4', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
        keep = [x for x in c[1:min(n - 1, R) + 1] if x in SAVED]
        for k, x in enumerate(keep): e(f'    movq    {x}, {-16 - 8 * k}(%rsp)')
        e('    movq    $0, (%rdi)')
        for t in range(R + 1, n): e(f'    movq    $0, {8 * t}(%rdi)')
        e('    movq    (%rsi), %rdx')
        for x in c[1:min(n - 1, R) + 1]: e(f'    xorl    {d32(x)}, {d32(x)}')
        if n < N:
            e(f'    leaq    {-8 * (N - n)}(%rsi), %rsi')
            e(f'    leaq    {-16 * (N - n)}(%rdi), %rdi')
        e(f'    call    {pfx}_r{n - 1}')
        e('    xorl    %eax, %eax')
        e(f'    call    {pfx}_p{N - n}')
        for k, x in enumerate(keep): e(f'    movq    {-16 - 8 * k}(%rsp), {x}')
        e('    ret')
        out += [f'    .size {sym}, .-{sym}']
    def col(i, s):
        return c[s] if s <= R else f'{8 * (2 * i + s)}(%rdi)'
    def nxt(k, p):
        return c[k] if k <= R else f'{8 * p}(%rdi)'
    out += ['    .p2align 4']
    for L in range(N - 1, 0, -1):
        i = N - 1 - L
        if L < N - 1:
            e(f'    movq    {8 * i}(%rsi), %rdx')
            e('    xorl    %eax, %eax')
        e(f'{pfx}_r{L}:')
        for s in range(1, L + 1):
            p = 2 * i + s
            e(f'    mulxq   {8 * (i + s)}(%rsi), %rax, {H[s & 1]}')
            if s > 1: e(f'    adcxq   {H[(s - 1) & 1]}, %rax')
            e(f'    adoxq   {col(i, s)}, %rax')
            e(f'    movq    %rax, {8 * p}(%rdi)' if s <= 2 else f'    movq    %rax, {nxt(s - 2, p)}')
        h = H[L & 1]
        e('    movl    $0, %eax')
        e(f'    adoxq   %rax, {h}')
        e(f'    adcxq   %rax, {h}')
        p = 2 * i + L + 1
        e(f'    movq    {h}, {8 * p}(%rdi)' if L == 1 else f'    movq    {h}, {nxt(L - 1, p)}')
    e('    ret')
    T = ('%r9', '%r10', '%r8', '%r11')
    out += ['    .p2align 4']
    for i in range(N):
        e(f'{pfx}_p{i}:')
        e(f'    movq    {8 * i}(%rsi), %rdx')
        e('    mulxq   %rdx, %rax, %rdx')
        for k, s in ((2 * i, '%rax'), (2 * i + 1, '%rdx')):
            t = T[k & 3]
            if k == 2 * N - 1: e(f'    movl    $0, {t}d')
            else: e(f'    movq    {8 * k}(%rdi), {t}')
            e(f'    adcxq   {t}, {t}')
            e(f'    adoxq   {s}, {t}')
            e(f'    movq    {t}, {8 * k}(%rdi)')
    e('    ret')


def sq_cs3(out, N=12, R=9):
    """sqCT with row 0 in the stub (store-only, n-specific) and position 0 stored by the stub: stub
    sqCU<N>_<n> saves the callee-saved columns row 0 uses, runs row 0 into the relative columns,
    calls the shared row of length n-2, then a_0^2 (lo stored, hi in rdx), clears the flags and calls
    the shared pass just after position 2i' of diag i' = N-n."""  # pass: caller-saved only; tail jump
    e = out.append
    c = (None,) + ('%r8', '%r11', '%rcx', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')[:R]
    pfx = f'.LsqCU{N}'
    for n in range(3, N + 1):
        sym = f'sqCU{N}_{n}'
        out += ['    .p2align 4', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
        L = n - 1                                   # row 0, unbiased: position s in index s
        keep = [x for x in c[1:min(L - 1, R) + 1] if x in SAVED]
        for k, x in enumerate(keep): e(f'    movq    {x}, {-16 - 8 * k}(%rsp)')
        e('    movq    (%rsi), %rdx')
        e('    xorl    %eax, %eax')
        for s_ in range(1, L + 1):
            e(f'    mulxq   {8 * s_}(%rsi), %rax, {H[s_ & 1]}')
            if s_ > 1: e(f'    adcxq   {H[(s_ - 1) & 1]}, %rax')
            k = s_ - 2
            e(f'    movq    %rax, {8 * s_}(%rdi)' if s_ <= 2 else (f'    movq    %rax, {c[k]}' if k <= R else f'    movq    %rax, {8 * s_}(%rdi)'))
        h = H[L & 1]
        e('    movl    $0, %eax')
        e(f'    adcxq   %rax, {h}')
        k = L - 1
        e(f'    movq    {h}, {c[k]}' if k <= R else f'    movq    {h}, {8 * (L + 1)}(%rdi)')
        e(f'    leaq    {-8 * (N - n)}(%rsi), %rsi')
        e(f'    leaq    {-16 * (N - n)}(%rdi), %rdi')
        e(f'    call    {pfx}_r{n - 2}')
        for k, x in enumerate(keep): e(f'    movq    {-16 - 8 * k}(%rsp), {x}')
        e(f'    movq    {8 * (N - n)}(%rsi), %rdx')
        e('    mulxq   %rdx, %rax, %rdx')
        e(f'    movq    %rax, {16 * (N - n)}(%rdi)')
        e('    xorl    %eax, %eax')
        e(f'    jmp     {pfx}_p{N - n}b')
        out += [f'    .size {sym}, .-{sym}']
    def col(i, s):
        return c[s] if s <= R else f'{8 * (2 * i + s)}(%rdi)'
    def nxt(k, p):
        return c[k] if k <= R else f'{8 * p}(%rdi)'
    out += ['    .p2align 4']
    for L in range(N - 2, 0, -1):
        i = N - 1 - L
        e(f'{pfx}_r{L}:')
        e(f'    movq    {8 * i}(%rsi), %rdx')
        e('    xorl    %eax, %eax')
        for s in range(1, L + 1):
            p = 2 * i + s
            e(f'    mulxq   {8 * (i + s)}(%rsi), %rax, {H[s & 1]}')
            if s > 1: e(f'    adcxq   {H[(s - 1) & 1]}, %rax')
            e(f'    adoxq   {col(i, s)}, %rax')
            e(f'    movq    %rax, {8 * p}(%rdi)' if s <= 2 else f'    movq    %rax, {nxt(s - 2, p)}')
        h = H[L & 1]
        e('    movl    $0, %eax')
        e(f'    adoxq   %rax, {h}')
        e(f'    adcxq   %rax, {h}')
        p = 2 * i + L + 1
        e(f'    movq    {h}, {8 * p}(%rdi)' if L == 1 else f'    movq    {h}, {nxt(L - 1, p)}')
    e('    ret')
    T = ('%r9', '%r10', '%r8', '%r11')
    out += ['    .p2align 4']
    for i in range(N):
        if i:
            e(f'    movq    {8 * i}(%rsi), %rdx')
            e('    mulxq   %rdx, %rax, %rdx')
            t = T[(2 * i) & 3]
            e(f'    movq    {16 * i}(%rdi), {t}')
            e(f'    adcxq   {t}, {t}')
            e(f'    adoxq   %rax, {t}')
            e(f'    movq    {t}, {16 * i}(%rdi)')
        e(f'{pfx}_p{i}b:')
        k = 2 * i + 1
        t = T[k & 3]
        if k == 2 * N - 1: e(f'    movl    $0, {t}d')
        else: e(f'    movq    {8 * k}(%rdi), {t}')
        e(f'    adcxq   {t}, {t}')
        e(f'    adoxq   %rdx, {t}')
        e(f'    movq    {t}, {8 * k}(%rdi)')
    e('    ret')


def sq_g(out, n):
    """n = 2, 3 in GNU MP's small-case dataflow (coreibwl sqr_basecase): the cross products summed
    with one add/adc chain, all squares, then the doubling (CF chain) and the diagonal (OF chain)."""
    sym = f'sqG_{n}'
    head(out, sym)
    e = out.append
    if n == 2:
        e('    movq    (%rsi), %rdx')
        e('    movq    8(%rsi), %rcx')
        e('    mulxq   %rcx, %r9, %r10')
        e('    mulxq   %rdx, %rax, %r8')
        e('    movq    %rcx, %rdx')
        e('    mulxq   %rdx, %r11, %rdx')
        e('    addq    %r9, %r9')
        e('    adcq    %r10, %r10')
        e('    adcq    $0, %rdx')
        e('    addq    %r9, %r8')
        e('    adcq    %r11, %r10')
        e('    adcq    $0, %rdx')
        e('    movq    %rax, (%rdi)')
        e('    movq    %r8, 8(%rdi)')
        e('    movq    %r10, 16(%rdi)')
        e('    movq    %rdx, 24(%rdi)')
    else:
        e('    movq    (%rsi), %rdx')
        e('    mulxq   8(%rsi), %r10, %r11')       # w2 w3
        e('    mulxq   16(%rsi), %r8, %r9')        # w0 w1
        e('    addq    %r11, %r8')
        e('    movq    8(%rsi), %rdx')
        e('    mulxq   16(%rsi), %rax, %r11')
        e('    adcq    %rax, %r9')
        e('    adcq    $0, %r11')                  # cross 1..4: r10 r8 r9 r11
        e('    movq    (%rsi), %rdx')
        e('    mulxq   %rdx, %rax, %rcx')
        e('    movq    %rax, (%rdi)')
        e('    movq    8(%rsi), %rdx')
        e('    mulxq   %rdx, %rax, %rdx')
        e('    movq    %rdx, -8(%rsp)')
        e('    movq    16(%rsi), %rdx')
        e('    mulxq   %rdx, %rsi, %rdx')
        e('    testl   %eax, %eax')                # CF = OF = 0 (any test)
        e('    adcxq   %r10, %r10')
        e('    adcxq   %r8, %r8')
        e('    adcxq   %r9, %r9')
        e('    adcxq   %r11, %r11')
        e('    adoxq   %r10, %rcx')
        e('    adoxq   %r8, %rax')
        e('    movq    -8(%rsp), %r10')
        e('    adoxq   %r9, %r10')
        e('    adoxq   %r11, %rsi')
        e('    movl    $0, %r8d')
        e('    adoxq   %r8, %rdx')
        e('    adcxq   %r8, %rdx')
        e('    movq    %rcx, 8(%rdi)')
        e('    movq    %rax, 16(%rdi)')
        e('    movq    %r10, 24(%rdi)')
        e('    movq    %rsi, 32(%rdi)')
        e('    movq    %rdx, 40(%rdi)')
    out += ['    ret', f'    .size {sym}, .-{sym}']


def main():
    out = ['/* scratch square candidates, gen_sqr.py */', '    .text']
    for n in range(1, 17): sq_r(out, n)
    sq_l8(out)
    for n in range(2, 6): sq_d(out, n)
    for n in range(2, 17): sq_c(out, n)
    sq_cs3(out, 12)
    sq_g(out, 2)
    sq_g(out, 3)
    out += ['    .section .note.GNU-stack,"",@progbits']
    sys.stdout.write('\n'.join(out) + '\n')


main()
