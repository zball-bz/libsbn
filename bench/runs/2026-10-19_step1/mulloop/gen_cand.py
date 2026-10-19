#!/usr/bin/env python3
# Candidate loop kernels cand<P>_mul_<N>(rp, ap, bp, bn), an = N >= bn >= 1 (scratch, mulshape probe).
# v0: memory rows in a loop (the accumulator in rp, adox from memory: GMP's addmul rows without
#     its computed entries); v1: the mul_rows design (register columns moved down one register per
#     row); v2: register columns, the product's low half written straight into the freed column
#     register (mulx, adcx, adox per product, no move), no per-row flag clear, one index register
#     for b and the stored column (N <= 7), straight code for N = 1, 2.
H = ('%r9', '%r10')
POOL = ('%r8', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')
SAVED = ('%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')
out = ['    .text']
e = out.append


def v1(n, sym):
    mem = n > len(POOL)
    c = (POOL + ('%rcx',))[:n]
    keep = [x for x in c if x in SAVED]
    e('    movq    %rdx, %r11')
    if mem:
        e('    leaq    -1(%rcx), %rax')
        e('    movq    %rax, -8(%rsp)')
    for k, x in enumerate(keep): e(f'    movq    {x}, {-16 - 8 * k}(%rsp)')
    e('    movq    (%r11), %rdx')
    e('    xorl    %eax, %eax')
    for i in range(n):
        e(f'    mulxq   {8 * i}(%rsi), %rax, {H[i & 1]}')
        if i: e(f'    adcxq   {H[(i - 1) & 1]}, %rax')
        e('    movq    %rax, 0(%rdi)' if i == 0 else f'    movq    %rax, {c[i - 1]}')
    h = H[(n - 1) & 1]
    e('    movl    $0, %eax')
    e(f'    adcxq   %rax, {h}')
    e(f'    movq    {h}, {c[n - 1]}')
    e('    cmpq    $0, -8(%rsp)' if mem else '    decq    %rcx')
    e(f'    je      .L{sym}_done')
    e(f'.L{sym}_row:')
    e('    leaq    8(%r11), %r11')
    e('    leaq    8(%rdi), %rdi')
    e('    movq    (%r11), %rdx')
    e('    xorl    %eax, %eax')
    for i in range(n):
        e(f'    mulxq   {8 * i}(%rsi), %rax, {H[i & 1]}')
        if i: e(f'    adcxq   {H[(i - 1) & 1]}, %rax')
        e(f'    adoxq   {c[i]}, %rax')
        e('    movq    %rax, 0(%rdi)' if i == 0 else f'    movq    %rax, {c[i - 1]}')
    e('    movl    $0, %eax')
    e(f'    adoxq   %rax, {h}')
    e(f'    adcxq   %rax, {h}')
    e(f'    movq    {h}, {c[n - 1]}')
    e('    decq    -8(%rsp)' if mem else '    decq    %rcx')
    e(f'    jnz     .L{sym}_row')
    e(f'.L{sym}_done:')
    for i in range(n): e(f'    movq    {c[i]}, {8 * (i + 1)}(%rdi)')
    for k, x in enumerate(keep): e(f'    movq    {-16 - 8 * k}(%rsp), {x}')


def v0(n, sym, rowxor=True):
    e('    movq    %rdx, %r11')
    e('    movq    (%r11), %rdx')
    e('    xorl    %eax, %eax')
    for i in range(n):
        e(f'    mulxq   {8 * i}(%rsi), %rax, {H[i & 1]}')
        if i: e(f'    adcxq   {H[(i - 1) & 1]}, %rax')
        e(f'    movq    %rax, {8 * i}(%rdi)')
    h = H[(n - 1) & 1]
    e('    movl    $0, %eax')
    e(f'    adcxq   %rax, {h}')
    e(f'    movq    {h}, %r8')
    e('    decq    %rcx')
    e(f'    jz      .L{sym}_done')
    e(f'.L{sym}_row:')
    e('    leaq    8(%r11), %r11')
    e('    leaq    8(%rdi), %rdi')
    e('    movq    (%r11), %rdx')
    e('    xorl    %eax, %eax')
    for i in range(n):
        e(f'    mulxq   {8 * i}(%rsi), %rax, {H[i & 1]}')
        if i: e(f'    adcxq   {H[(i - 1) & 1]}, %rax')
        e('    adoxq   %r8, %rax' if i == n - 1 else f'    adoxq   {8 * i}(%rdi), %rax')
        e(f'    movq    %rax, {8 * i}(%rdi)')
    e('    movl    $0, %eax')
    e(f'    adoxq   %rax, {h}')
    e(f'    adcxq   %rax, {h}')
    e(f'    movq    {h}, %r8')
    e('    decq    %rcx')
    e(f'    jnz     .L{sym}_row')
    e(f'.L{sym}_done:')
    e(f'    movq    %r8, {8 * n}(%rdi)')


def v2(n, sym, rowxor=False):
    if n == 1:
        e('    movq    (%rdx), %rdx')
        e('    mulxq   (%rsi), %rax, %rcx')
        e('    movq    %rax, (%rdi)')
        e('    movq    %rcx, 8(%rdi)')
        return
    if n == 2:
        e('    movq    %rdx, %r11')
        e('    movq    (%r11), %rdx')
        e('    mulxq   (%rsi), %rax, %r8')
        e('    mulxq   8(%rsi), %r9, %r10')
        e('    movq    %rax, (%rdi)')
        e('    addq    %r9, %r8')
        e('    adcq    $0, %r10')
        e('    cmpq    $1, %rcx')
        e(f'    je      .L{sym}_one')
        e('    movq    8(%r11), %rdx')
        e('    mulxq   (%rsi), %rax, %r9')
        e('    mulxq   8(%rsi), %rcx, %rdx')
        e('    addq    %r9, %rcx')
        e('    adcq    $0, %rdx')
        e('    addq    %rax, %r8')
        e('    adcq    %rcx, %r10')
        e('    adcq    $0, %rdx')
        e('    movq    %rdx, 24(%rdi)')
        e(f'.L{sym}_one:')
        e('    movq    %r8, 8(%rdi)')
        e('    movq    %r10, 16(%rdi)')
        return
    mem = n > len(POOL)                             # N = 8: rcx is a column, pointers advance
    c = (POOL + ('%rcx',))[:n]
    keep = [x for x in c if x in SAVED]
    if mem:
        e('    movq    %rdx, %r11')
        e('    leaq    -1(%rcx), %rax')
        e('    movq    %rax, -8(%rsp)')
    for k, x in enumerate(keep): e(f'    movq    {x}, {-16 - 8 * k}(%rsp)')
    if mem:
        e('    movq    (%r11), %rdx')
        col = '(%rdi)'
    else:
        e('    leaq    (%rdx,%rcx,8), %r11')       # b + bn
        e('    leaq    (%rdi,%rcx,8), %rdi')       # rp + bn
        e('    negq    %rcx')                      # k = j - bn
        e('    movq    (%r11,%rcx,8), %rdx')
        col = '(%rdi,%rcx,8)'
    e('    xorl    %eax, %eax')                     # CF = OF = 0; the rows leave them 0
    h = H[(n - 1) & 1]

    def row(first):
        e(f'    mulxq   0(%rsi), %rax, {H[0]}')
        if not first: e(f'    adoxq   {c[0]}, %rax')
        e(f'    movq    %rax, {col}')
        for i in range(1, n):
            e(f'    mulxq   {8 * i}(%rsi), {c[i - 1]}, {H[i & 1]}')
            e(f'    adcxq   {H[(i - 1) & 1]}, {c[i - 1]}')
            if not first: e(f'    adoxq   {c[i]}, {c[i - 1]}')
        e('    movl    $0, %eax')
        if not first: e(f'    adoxq   %rax, {h}')
        e(f'    adcxq   %rax, {h}')
        e(f'    movq    {h}, {c[n - 1]}')
    row(True)
    e('    cmpq    $0, -8(%rsp)' if mem else '    incq    %rcx')
    e(f'    je      .L{sym}_done')
    e(f'.L{sym}_row:')
    if mem:
        e('    leaq    8(%r11), %r11')
        e('    leaq    8(%rdi), %rdi')
        e('    movq    (%r11), %rdx')
    else:
        e('    movq    (%r11,%rcx,8), %rdx')
    if rowxor: e('    xorl    %eax, %eax')
    row(False)
    e('    decq    -8(%rsp)' if mem else '    incq    %rcx')
    e(f'    jnz     .L{sym}_row')
    e(f'.L{sym}_done:')
    for i in range(n): e(f'    movq    {c[i]}, {8 * (i + 1) if mem else 8 * i}(%rdi)')
    for k, x in enumerate(keep): e(f'    movq    {-16 - 8 * k}(%rsp), {x}')


for P, f in enumerate((v0, v1, v2, lambda n, sym: v2(n, sym, True), lambda n, sym: v0(n, sym, False))):
    for n in range(1, 9):
        sym = f'cand{P}_mul_{n}'
        out += ['    .p2align 6', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
        f(n, sym)
        out += ['    ret', f'    .size {sym}, .-{sym}']
out += ['    .section .note.GNU-stack,"",@progbits']
print('\n'.join(out))
