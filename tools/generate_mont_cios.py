#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate fixed-width x86-64 ADX/BMI2 Montgomery kernels (src/core/mont/x86_64/mont_cios.S):

- sbn4_mont_mul_<N>(r, a, b, m, inv)  for N = 2..8  (all-register CIOS, branchless cmov final sub)
- sbn4_mont_mul_<N>(r, a, b, m, inv)  for N = 9..12 (hybrid 6-register window CIOS, red-zone upper limbs)
- sbn4_mont_redc_<N>(r, t, m, inv)    for N = 2..8  (register sliding window REDC, read-only t)
- sbn4_mont_redc_<N>(r, t, m, inv)    for N = 9..16 (hybrid 7-register window REDC, overwrites t)
- sbn4_mont_sqr_<N>(r, a, m, inv)     for N = 2..4  (fused register-only symmetric sqr + REDC)
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'src/core/mont/x86_64/mont_cios.S'

CALLEE_SAVED = ('%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15')
REG_ORDER = ('%r11', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15', '%r8', '%rdi')
REG32 = {
    '%rax': '%eax', '%rdi': '%edi', '%rsi': '%esi', '%rcx': '%ecx', '%rdx': '%edx',
    '%r8': '%r8d', '%r9': '%r9d', '%r10': '%r10d', '%r11': '%r11d',
    '%rbx': '%ebx', '%rbp': '%ebp', '%r12': '%r12d', '%r13': '%r13d',
    '%r14': '%r14d', '%r15': '%r15d',
}


def redzone_saves(out, used_regs):
    saved = [r for r in CALLEE_SAVED if r in used_regs]
    slots = {}
    off = -8
    for r in saved:
        slots[r] = off
        out.append(f'    movq    {r}, {off}(%rsp)')
        off -= 8
    return saved, slots, off


def redzone_restores(out, saved, slots):
    for r in saved:
        out.append(f'    movq    {slots[r]}(%rsp), {r}')


def emit_branchless_sub(out, n, t_regs, ct_reg, m_reg, r_op, d_regs, rz_save_base):
    """Store r[0..n) = (ct, t[0..n)) >= m ? (T - m) : T, using cmovbq.
    r_op is either a GPR (e.g. '%rdi') or a red-zone memory operand (e.g. '-56(%rsp)').
    If len(d_regs) >= n, subtraction outputs go to d_regs; else t_regs are saved to rz_save_base.. and overwritten.
    """
    if len(d_regs) >= n:
        for k in range(n):
            out.append(f'    movq    {t_regs[k]}, {d_regs[k]}')
            if k == 0:
                out.append(f'    subq    0({m_reg}), {d_regs[0]}')
            else:
                out.append(f'    sbbq    {8 * k}({m_reg}), {d_regs[k]}')
        out.append(f'    sbbq    $0, {ct_reg}')
        for k in range(n):
            out.append(f'    cmovbq  {t_regs[k]}, {d_regs[k]}')
        if r_op.endswith(')'):
            # r_op is memory; %rax is free (not in t_regs or d_regs or m_reg)
            out.append(f'    movq    {r_op}, %rax')
            r_reg = '%rax'
        else:
            r_reg = r_op
        for k in range(n):
            out.append(f'    movq    {d_regs[k]}, {8 * k}({r_reg})')
    else:
        for k in range(n):
            out.append(f'    movq    {t_regs[k]}, {rz_save_base - 8 * k}(%rsp)')
        for k in range(n):
            op = 'subq' if k == 0 else 'sbbq'
            out.append(f'    {op}    {8 * k}({m_reg}), {t_regs[k]}')
        out.append(f'    sbbq    $0, {ct_reg}')
        for k in range(n):
            out.append(f'    cmovbq  {rz_save_base - 8 * k}(%rsp), {t_regs[k]}')
        if r_op.endswith(')'):
            out.append(f'    movq    {r_op}, %rax')
            r_reg = '%rax'
        else:
            r_reg = r_op
        for k in range(n):
            out.append(f'    movq    {t_regs[k]}, {8 * k}({r_reg})')


def gen_mul_cios(out, n):
    """sbn4_mont_mul_<n>(r=%rdi, a=%rsi, b=%rdx, m=%rcx, inv=%r8)."""
    sym = f'sbn4_mont_mul_{n}'
    H = ('%r9', '%r10')
    t = list(REG_ORDER[:n + 1])
    free = list(REG_ORDER[n + 1:])
    r_in_reg = '%rdi' in free
    inv_in_reg = '%r8' in free
    r_reg = '%rdi' if r_in_reg else None
    inv_reg = '%r8' if inv_in_reg else None
    other_free = [x for x in free if x not in ('%rdi', '%r8')]
    top_reg = other_free[0] if len(other_free) >= 1 else None
    b_reg = other_free[1] if len(other_free) >= 2 else None

    used_regs = set(t)
    if top_reg:
        used_regs.add(top_reg)
    if b_reg:
        used_regs.add(b_reg)

    out += ['    .p2align 6', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
    saved, slots, next_rz = redzone_saves(out, used_regs)
    rz_r = rz_inv = rz_b = rz_top = None
    if not r_in_reg:
        rz_r = f'{next_rz}(%rsp)'
        out.append(f'    movq    %rdi, {rz_r}')
        next_rz -= 8
    if b_reg:
        out.append(f'    movq    %rdx, {b_reg}')
    else:
        rz_b = f'{next_rz}(%rsp)'
        out.append(f'    movq    %rdx, {rz_b}')
        next_rz -= 8
    if not inv_in_reg:
        rz_inv = f'{next_rz}(%rsp)'
        out.append(f'    movq    %r8, {rz_inv}')
        next_rz -= 8
    if not top_reg:
        rz_top = f'{next_rz}(%rsp)'
        next_rz -= 8
    # Dead rz_b / rz_inv / rz_top slots can be reused for d saves in final subtraction.
    rz_final_base = (-56 if r_in_reg else -64)

    inv_op = inv_reg if inv_in_reg else rz_inv

    for i in range(n):
        if b_reg:
            out.append(f'    movq    {8 * i}({b_reg}), %rdx')
        else:
            out.append(f'    movq    {rz_b}, %rax')
            out.append(f'    movq    {8 * i}(%rax), %rdx')
        out.append('    xorl    %eax, %eax')  # CF = OF = 0

        if i == 0:
            # First row: T starts at 0, so store-only pass; a*b[0] < B^(n+1), so top_c = 0.
            for j in range(n):
                h_cur = H[j & 1]
                out.append(f'    mulxq   {8 * j}(%rsi), {t[j]}, {h_cur}')
                if j > 0:
                    out.append(f'    adcxq   {H[(j - 1) & 1]}, {t[j]}')
            h_last = H[(n - 1) & 1]
            out.append(f'    movq    {h_last}, {t[n]}')
            out.append(f'    adcxq   %rax, {t[n]}')  # %rax is 0 from xorl
            if top_reg:
                out.append(f'    xorl    {REG32[top_reg]}, {REG32[top_reg]}')
            else:
                out.append(f'    movq    $0, {rz_top}')
        else:
            for j in range(n):
                h_cur = H[j & 1]
                out.append(f'    mulxq   {8 * j}(%rsi), %rax, {h_cur}')
                if j > 0:
                    out.append(f'    adcxq   {H[(j - 1) & 1]}, %rax')
                out.append(f'    adoxq   {t[j]}, %rax')
                out.append(f'    movq    %rax, {t[j]}')
            h_last = H[(n - 1) & 1]
            h_other = H[n & 1]
            out.append('    movl    $0, %eax')
            out.append(f'    adcxq   %rax, {h_last}')
            out.append(f'    adoxq   {t[n]}, {h_last}')
            if top_reg:
                out.append(f'    movl    $0, {REG32[top_reg]}')
                out.append(f'    adcxq   %rax, {top_reg}')
                out.append(f'    adoxq   %rax, {top_reg}')
                out.append(f'    movq    {h_last}, {t[n]}')
            else:
                out.append(f'    movl    $0, {REG32[h_other]}')
                out.append(f'    adcxq   %rax, {h_other}')
                out.append(f'    adoxq   %rax, {h_other}')
                out.append(f'    movq    {h_last}, {t[n]}')
                out.append(f'    movq    {h_other}, {rz_top}')

        # Reduction pass: q = t[0] * inv; T = (T + q * m) / 2^64
        out.append(f'    movq    {t[0]}, %rdx')
        out.append(f'    imulq   {inv_op}, %rdx')
        out.append('    xorl    %eax, %eax')
        out.append(f'    mulxq   0(%rcx), %rax, {H[0]}')
        out.append(f'    adcxq   {t[0]}, %rax')
        for j in range(1, n):
            h_cur = H[j & 1]
            out.append(f'    mulxq   {8 * j}(%rcx), %rax, {h_cur}')
            out.append(f'    adcxq   {H[(j - 1) & 1]}, %rax')
            out.append(f'    adoxq   {t[j]}, %rax')
            out.append(f'    movq    %rax, {t[j - 1]}')
        h_last = H[(n - 1) & 1]
        out.append('    movl    $0, %eax')
        out.append(f'    adcxq   %rax, {h_last}')
        out.append(f'    adoxq   {t[n]}, {h_last}')
        if i == 0:
            out.append(f'    movl    $0, {REG32[t[n]]}')
            out.append(f'    adcxq   %rax, {t[n]}')
            out.append(f'    adoxq   %rax, {t[n]}')
        else:
            top_op = top_reg if top_reg else rz_top
            out.append('    adoxq   %rax, %rax')
            out.append(f'    adcxq   {top_op}, %rax')
            out.append(f'    movq    %rax, {t[n]}')
        out.append(f'    movq    {h_last}, {t[n - 1]}')

    # Final subtraction: (t[n], t[0..n-1]) >= m ? -m : same
    # Free GPRs now: %rsi, %rdx, %r9, %r10 (+ any regs not in t[0..n], excluding %rcx=m, %rax=scratch, r_reg).
    live_sub = set(t[:n + 1]) | {'%rcx', '%rax'}
    if r_in_reg:
        live_sub.add(r_reg)
    d_pool = [r for r in ('%rsi', '%rdx', '%r9', '%r10', '%r8', '%r15', '%r14', '%r13', '%r12') if r not in live_sub]
    emit_branchless_sub(out, n, t[:n], t[n], '%rcx', r_reg if r_in_reg else rz_r, d_pool, rz_final_base)
    redzone_restores(out, saved, slots)
    out += ['    ret', f'    .size {sym}, .-{sym}']


def emit_redc_tail_and_sub(out, n, w, ct, m_reg, inv_op, r_op, t_src_fn, free_sub, rz_final_base):
    """Run n-step REDC on sliding window w[0..n-1], ct; bringing in t_src_fn(n+i); then cmov sub into r_op."""
    H = ('%r9', '%r10')
    for i in range(n):
        out.append(f'    movq    {w[0]}, %rdx')
        out.append(f'    imulq   {inv_op}, %rdx')
        out.append('    xorl    %eax, %eax')
        out.append(f'    mulxq   0({m_reg}), %rax, {H[0]}')
        out.append(f'    adcxq   {w[0]}, %rax')
        for j in range(1, n):
            h_cur = H[j & 1]
            out.append(f'    mulxq   {8 * j}({m_reg}), %rax, {h_cur}')
            out.append(f'    adcxq   {H[(j - 1) & 1]}, %rax')
            out.append(f'    adoxq   {w[j]}, %rax')
            out.append(f'    movq    %rax, {w[j - 1]}')
        h_last = H[(n - 1) & 1]
        out.append('    movl    $0, %eax')
        out.append(f'    adcxq   %rax, {h_last}')
        out.append(f'    adoxq   {ct}, {h_last}')
        out.append(f'    movl    $0, {REG32[ct]}')
        out.append(f'    adcxq   %rax, {ct}')
        out.append(f'    adoxq   %rax, {ct}')
        out.append(f'    addq    {t_src_fn(n + i)}, {h_last}')
        out.append(f'    adcq    $0, {ct}')
        out.append(f'    movq    {h_last}, {w[n - 1]}')
    emit_branchless_sub(out, n, w, ct, m_reg, r_op, free_sub, rz_final_base)


def gen_redc(out, n):
    """sbn4_mont_redc_<n>(r=%rdi, t=%rsi, m=%rdx, inv=%rcx)."""
    sym = f'sbn4_mont_redc_{n}'
    # Window + ct take n + 1 GPRs from REG_ORDER.
    w = list(REG_ORDER[:n])
    ct = REG_ORDER[n]
    free = list(REG_ORDER[n + 1:])
    r_in_reg = '%rdi' in free
    inv_in_reg = '%r8' in free
    used_regs = set(w) | {ct}

    out += ['    .p2align 6', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
    saved, slots, next_rz = redzone_saves(out, used_regs)
    rz_r = rz_inv = None
    if not r_in_reg:
        rz_r = f'{next_rz}(%rsp)'
        out.append(f'    movq    %rdi, {rz_r}')
        next_rz -= 8
    if inv_in_reg:
        out.append('    movq    %rcx, %r8')
        inv_op = '%r8'
    else:
        rz_inv = f'{next_rz}(%rsp)'
        out.append(f'    movq    %rcx, {rz_inv}')
        inv_op = rz_inv
    out.append('    movq    %rdx, %rcx')  # %rcx = m
    for k in range(n):
        out.append(f'    movq    {8 * k}(%rsi), {w[k]}')
    out.append(f'    xorl    {REG32[ct]}, {REG32[ct]}')

    live_sub = set(w) | {ct, '%rcx', '%rax'}
    if r_in_reg:
        live_sub.add('%rdi')
    d_pool = [r for r in ('%rsi', '%rdx', '%r9', '%r10', '%r8', '%r15', '%r14', '%r13', '%r12') if r not in live_sub]
    rz_final_base = (-56 if r_in_reg else -64)
    emit_redc_tail_and_sub(out, n, w, ct, '%rcx', inv_op, '%rdi' if r_in_reg else rz_r,
                           lambda idx: f'{8 * idx}(%rsi)', d_pool, rz_final_base)
    redzone_restores(out, saved, slots)
    out += ['    ret', f'    .size {sym}, .-{sym}']


def gen_sqr_mont(out, n):
    """Fused sbn4_mont_sqr_<n>(r=%rdi, a=%rsi, m=%rdx, inv=%rcx) for n in (2, 3, 4)."""
    assert n in (2, 3, 4)
    sym = f'sbn4_mont_sqr_{n}'
    H = ('%r9', '%r10')
    out += ['    .p2align 6', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']

    if n == 2:
        t = ['%r11', '%rbx', '%rbp', '%r12']  # t0..t3
        ct = '%r13'
        used = set(t) | {ct}
        saved, slots, _ = redzone_saves(out, used)
        # Keep %rdi=r, %r8=inv, %rcx=m; %rsi=a.
        out.append('    movq    %rcx, %r8')
        out.append('    movq    %rdx, %rcx')
        out.append('    movq    (%rsi), %rdx')
        out.append(f'    mulxq   8(%rsi), {t[1]}, {t[2]}')
        out.append('    xorl    %eax, %eax')
        out.append(f'    mulxq   %rdx, {t[0]}, %r9')
        out.append(f'    adcxq   {t[1]}, {t[1]}')
        out.append(f'    adoxq   %r9, {t[1]}')
        out.append('    movq    8(%rsi), %rdx')
        out.append(f'    mulxq   %rdx, %rax, {t[3]}')
        out.append(f'    adcxq   {t[2]}, {t[2]}')
        out.append(f'    adoxq   %rax, {t[2]}')
        out.append('    movl    $0, %eax')
        out.append(f'    adcxq   %rax, {t[3]}')
        out.append(f'    adoxq   %rax, {t[3]}')
        out.append(f'    xorl    {REG32[ct]}, {REG32[ct]}')
        emit_redc_tail_and_sub(out, 2, t[:2], ct, '%rcx', '%r8', '%rdi',
                               lambda idx: t[idx], ['%rsi', '%rdx'], -56)
        redzone_restores(out, saved, slots)
        out += ['    ret', f'    .size {sym}, .-{sym}']
        return

    if n == 3:
        t = ['%r11', '%rbx', '%rbp', '%r12', '%r13', '%r14']  # t0..t5
        ct = '%rsi'  # reuse %rsi after squaring
        used = set(t)
        saved, slots, _ = redzone_saves(out, used)
        out.append('    movq    %rcx, %r8')
        out.append('    movq    %rdx, %rcx')
        # Cross triangle c[1..4] in t[1..4]:
        out.append('    movq    0(%rsi), %rdx')
        out.append(f'    mulxq   8(%rsi), {t[1]}, %r9')
        out.append('    xorl    %eax, %eax')
        out.append(f'    mulxq   16(%rsi), {t[2]}, %r10')
        out.append(f'    adcxq   %r9, {t[2]}')
        out.append(f'    movq    %r10, {t[3]}')
        out.append(f'    adcxq   %rax, {t[3]}')
        out.append('    movq    8(%rsi), %rdx')
        out.append(f'    mulxq   16(%rsi), %rax, {t[4]}')
        out.append(f'    addq    %rax, {t[3]}')
        out.append(f'    adcq    $0, {t[4]}')
        # Double cross + add diagonals -> t[0..5]
        out.append('    xorl    %eax, %eax')
        out.append('    movq    0(%rsi), %rdx')
        out.append(f'    mulxq   %rdx, {t[0]}, %r9')
        out.append(f'    adcxq   {t[1]}, {t[1]}')
        out.append(f'    adoxq   %r9, {t[1]}')
        out.append('    movq    8(%rsi), %rdx')
        out.append('    mulxq   %rdx, %rax, %r9')
        out.append(f'    adcxq   {t[2]}, {t[2]}')
        out.append(f'    adoxq   %rax, {t[2]}')
        out.append(f'    adcxq   {t[3]}, {t[3]}')
        out.append(f'    adoxq   %r9, {t[3]}')
        out.append('    movq    16(%rsi), %rdx')
        out.append(f'    mulxq   %rdx, %rax, {t[5]}')
        out.append(f'    adcxq   {t[4]}, {t[4]}')
        out.append(f'    adoxq   %rax, {t[4]}')
        out.append('    movl    $0, %eax')
        out.append(f'    adcxq   %rax, {t[5]}')
        out.append(f'    adoxq   %rax, {t[5]}')
        out.append('    xorl    %esi, %esi')  # ct = 0
        emit_redc_tail_and_sub(out, 3, t[:3], ct, '%rcx', '%r8', '%rdi',
                               lambda idx: t[idx], ['%rdx', '%r9', '%r10'], -56)
        redzone_restores(out, saved, slots)
        out += ['    ret', f'    .size {sym}, .-{sym}']
        return

    # n == 4: t[0..7] = [%rdi, %r11, %rbx, %rbp, %r12, %r13, %r14, %r15], r in -56(%rsp), %rsi becomes ct.
    t = ['%rdi', '%r11', '%rbx', '%rbp', '%r12', '%r13', '%r14', '%r15']
    ct = '%rsi'
    used = set(t)
    saved, slots, next_rz = redzone_saves(out, used)
    rz_r = f'{next_rz}(%rsp)'
    out.append(f'    movq    %rdi, {rz_r}')
    out.append('    movq    %rcx, %r8')
    out.append('    movq    %rdx, %rcx')
    # Cross c[1..6] in t[1..6]:
    out.append('    movq    0(%rsi), %rdx')
    out.append(f'    mulxq   8(%rsi), {t[1]}, %r9')
    out.append('    xorl    %eax, %eax')
    out.append(f'    mulxq   16(%rsi), {t[2]}, %r10')
    out.append(f'    adcxq   %r9, {t[2]}')
    out.append(f'    mulxq   24(%rsi), {t[3]}, %r9')
    out.append(f'    adcxq   %r10, {t[3]}')
    out.append(f'    movq    %r9, {t[4]}')
    out.append(f'    adcxq   %rax, {t[4]}')
    out.append('    movq    8(%rsi), %rdx')
    out.append('    xorl    %eax, %eax')
    out.append('    mulxq   16(%rsi), %rax, %r9')
    out.append(f'    adoxq   %rax, {t[3]}')
    out.append('    mulxq   24(%rsi), %rax, %r10')
    out.append('    adcxq   %r9, %rax')
    out.append(f'    adoxq   %rax, {t[4]}')
    out.append(f'    movq    %r10, {t[5]}')
    out.append('    movl    $0, %eax')
    out.append(f'    adcxq   %rax, {t[5]}')
    out.append(f'    adoxq   %rax, {t[5]}')
    out.append('    movq    16(%rsi), %rdx')
    out.append(f'    mulxq   24(%rsi), %rax, {t[6]}')
    out.append(f'    addq    %rax, {t[5]}')
    out.append(f'    adcq    $0, {t[6]}')
    # Double cross + diagonals -> t[0..7]
    out.append('    xorl    %eax, %eax')
    out.append('    movq    0(%rsi), %rdx')
    out.append(f'    mulxq   %rdx, {t[0]}, %r9')
    out.append(f'    adcxq   {t[1]}, {t[1]}')
    out.append(f'    adoxq   %r9, {t[1]}')
    for i in (1, 2):
        out.append(f'    movq    {8 * i}(%rsi), %rdx')
        out.append('    mulxq   %rdx, %rax, %r9')
        out.append(f'    adcxq   {t[2 * i]}, {t[2 * i]}')
        out.append(f'    adoxq   %rax, {t[2 * i]}')
        out.append(f'    adcxq   {t[2 * i + 1]}, {t[2 * i + 1]}')
        out.append(f'    adoxq   %r9, {t[2 * i + 1]}')
    out.append('    movq    24(%rsi), %rdx')
    out.append(f'    mulxq   %rdx, %rax, {t[7]}')
    out.append(f'    adcxq   {t[6]}, {t[6]}')
    out.append(f'    adoxq   %rax, {t[6]}')
    out.append('    movl    $0, %eax')
    out.append(f'    adcxq   %rax, {t[7]}')
    out.append(f'    adoxq   %rax, {t[7]}')
    out.append('    xorl    %esi, %esi')  # ct = 0
    # After 4 REDC steps read t[4..7], t[4..7] are dead and we have %rdx, %r9, %r10, %r8 (>= 4 free regs) for d!
    emit_redc_tail_and_sub(out, 4, t[:4], ct, '%rcx', '%r8', rz_r,
                           lambda idx: t[idx], ['%rdx', '%r9', '%r10', '%r8'], -64)
    redzone_restores(out, saved, slots)
    out += ['    ret', f'    .size {sym}, .-{sym}']


def gen_mul_cios_w6(out, n):
    """Hybrid 6-register window CIOS for N = 9..12:
       sbn4_mont_mul_<n>(r=%rdi, a=%rsi, b=%rdx, m=%rcx, inv=%r8).
       w[0..5] hold t[0..5]; red zone holds r, t[6..n], and top_c (<= 120 bytes, leaf function).
    """
    assert 9 <= n <= 12
    sym = f'sbn4_mont_mul_{n}'
    W = 6
    w = ['%rbx', '%r11', '%r12', '%r13', '%r14', '%r15']
    H = ('%r9', '%r10')
    used = set(w) | {'%rbp'}
    out += ['    .p2align 6', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
    saved, slots, next_rz = redzone_saves(out, used)
    rz_r = f'{next_rz}(%rsp)'
    out.append(f'    movq    %rdi, {rz_r}')
    next_rz -= 8
    rz_t = {}
    for k in range(W, n + 1):
        rz_t[k] = f'{next_rz}(%rsp)'
        next_rz -= 8
    rz_top = f'{next_rz}(%rsp)'
    assert next_rz >= -128, f'redzone overflow: {next_rz}'

    out.append('    movq    %rdx, %rbp')  # %rbp = b_cur
    for r in w:
        out.append(f'    xorl    {REG32[r]}, {REG32[r]}')
    for k in range(W, n + 1):
        out.append(f'    movq    $0, {rz_t[k]}')
    out.append(f'    movl    ${n}, %edi')

    out.append(f'.L{sym}_row:')
    # Pass 1: T += a * (*b_cur)
    out.append('    movq    0(%rbp), %rdx')
    out.append('    xorl    %eax, %eax')
    for j in range(W):
        h_cur = H[j & 1]
        out.append(f'    mulxq   {8 * j}(%rsi), %rax, {h_cur}')
        if j > 0:
            out.append(f'    adcxq   {H[(j - 1) & 1]}, %rax')
        out.append(f'    adoxq   %rax, {w[j]}')
    for j in range(W, n):
        h_cur = H[j & 1]
        out.append(f'    mulxq   {8 * j}(%rsi), %rax, {h_cur}')
        out.append(f'    adcxq   {H[(j - 1) & 1]}, %rax')
        out.append(f'    adoxq   {rz_t[j]}, %rax')
        out.append(f'    movq    %rax, {rz_t[j]}')
    h_last = H[(n - 1) & 1]
    h_other = H[n & 1]
    out.append('    movl    $0, %eax')
    out.append(f'    adcxq   %rax, {h_last}')
    out.append(f'    adoxq   {rz_t[n]}, {h_last}')
    out.append(f'    movq    {h_last}, {rz_t[n]}')
    out.append(f'    movl    $0, {REG32[h_other]}')
    out.append(f'    adcxq   %rax, {h_other}')
    out.append(f'    adoxq   %rax, {h_other}')
    out.append(f'    movq    {h_other}, {rz_top}')

    # Pass 2: q = w[0] * inv; T = (T + q * m) >> 64
    out.append(f'    movq    {w[0]}, %rdx')
    out.append('    imulq   %r8, %rdx')
    out.append('    xorl    %eax, %eax')
    out.append(f'    mulxq   0(%rcx), %rax, {H[0]}')
    out.append(f'    adcxq   {w[0]}, %rax')
    for j in range(1, W):
        h_cur = H[j & 1]
        out.append(f'    mulxq   {8 * j}(%rcx), {w[j - 1]}, {h_cur}')
        out.append(f'    adcxq   {H[(j - 1) & 1]}, {w[j - 1]}')
        out.append(f'    adoxq   {w[j]}, {w[j - 1]}')
    h_cur = H[W & 1]
    out.append(f'    mulxq   {8 * W}(%rcx), {w[W - 1]}, {h_cur}')
    out.append(f'    adcxq   {H[(W - 1) & 1]}, {w[W - 1]}')
    out.append(f'    adoxq   {rz_t[W]}, {w[W - 1]}')
    for j in range(W + 1, n):
        h_cur = H[j & 1]
        out.append(f'    mulxq   {8 * j}(%rcx), %rax, {h_cur}')
        out.append(f'    adcxq   {H[(j - 1) & 1]}, %rax')
        out.append(f'    adoxq   {rz_t[j]}, %rax')
        out.append(f'    movq    %rax, {rz_t[j - 1]}')
    h_last = H[(n - 1) & 1]
    out.append('    movl    $0, %eax')
    out.append(f'    adcxq   %rax, {h_last}')
    out.append(f'    adoxq   {rz_t[n]}, {h_last}')
    out.append(f'    movq    {h_last}, {rz_t[n - 1]}')
    out.append('    adoxq   %rax, %rax')
    out.append(f'    adcxq   {rz_top}, %rax')
    out.append(f'    movq    %rax, {rz_t[n]}')

    out.append('    leaq    8(%rbp), %rbp')
    out.append('    decl    %edi')
    out.append(f'    jnz     .L{sym}_row')

    # Final conditional sub: (t[n], t[0..n-1]) >= m ? -m : same
    out.append(f'    movq    {rz_r}, %rdx')
    out.append(f'    cmpq    $0, {rz_t[n]}')
    out.append(f'    jnz     .L{sym}_sub')
    for k in range(n - 1, -1, -1):
        if k >= W:
            out.append(f'    movq    {rz_t[k]}, %rax')
            out.append(f'    cmpq    {8 * k}(%rcx), %rax')
        else:
            out.append(f'    cmpq    {8 * k}(%rcx), {w[k]}')
        out.append(f'    ja      .L{sym}_sub')
        out.append(f'    jb      .L{sym}_store')
    out.append(f'.L{sym}_sub:')
    for k in range(W):
        op = 'subq' if k == 0 else 'sbbq'
        out.append(f'    {op}    {8 * k}(%rcx), {w[k]}')
        out.append(f'    movq    {w[k]}, {8 * k}(%rdx)')
    for k in range(W, n):
        out.append(f'    movq    {rz_t[k]}, %rax')
        out.append(f'    sbbq    {8 * k}(%rcx), %rax')
        out.append(f'    movq    %rax, {8 * k}(%rdx)')
    out.append(f'    jmp     .L{sym}_done')
    out.append(f'.L{sym}_store:')
    for k in range(W):
        out.append(f'    movq    {w[k]}, {8 * k}(%rdx)')
    for k in range(W, n):
        out.append(f'    movq    {rz_t[k]}, %rax')
        out.append(f'    movq    %rax, {8 * k}(%rdx)')
    out.append(f'.L{sym}_done:')
    redzone_restores(out, saved, slots)
    out += ['    ret', f'    .size {sym}, .-{sym}']


def gen_redc_w7(out, n):
    """Hybrid 7-register sliding-window REDC for N = 9..16:
       sbn4_mont_redc_<n>(r=%rdi, t=%rsi, m=%rdx, inv=%rcx), overwrites t[0..2*n).
       w[0..6] hold t[i..i+6]; red zone holds callee-saved (48B) + r (8B) + S[7..n-1] (<= 72B) <= 128B.
    """
    assert 9 <= n <= 16
    sym = f'sbn4_mont_redc_{n}'
    W = 7
    w = ['%rdi', '%rbx', '%r11', '%r12', '%r13', '%r14', '%r15']
    H = ('%r9', '%r10')
    used = set(w) | {'%rbp'}
    out += ['    .p2align 6', f'    .globl {sym}', f'    .type {sym}, @function', f'{sym}:']
    saved, slots, next_rz = redzone_saves(out, used)
    rz_r = f'{next_rz}(%rsp)'   # -56(%rsp)
    out.append(f'    movq    %rdi, {rz_r}')
    rz_s_base = next_rz - 8     # -64(%rsp); lowest slot is -64 - 8*(n-8) >= -128 for n <= 16
    assert rz_s_base - 8 * (n - W - 1) >= -128

    out.append('    movq    %rdx, %r8')  # %r8 = m
    for k in range(W):
        out.append(f'    movq    {8 * k}(%rsi), {w[k]}')
    out.append(f'    movl    ${n}, %ebp')

    out.append(f'.L{sym}_row:')
    out.append(f'    movq    {w[0]}, %rdx')
    out.append('    imulq   %rcx, %rdx')
    out.append('    xorl    %eax, %eax')
    out.append(f'    mulxq   0(%r8), %rax, {H[0]}')
    out.append(f'    adcxq   {w[0]}, %rax')
    for j in range(1, W):
        h_cur = H[j & 1]
        out.append(f'    mulxq   {8 * j}(%r8), {w[j - 1]}, {h_cur}')
        out.append(f'    adcxq   {H[(j - 1) & 1]}, {w[j - 1]}')
        out.append(f'    adoxq   {w[j]}, {w[j - 1]}')
    h_cur = H[W & 1]
    out.append(f'    mulxq   {8 * W}(%r8), {w[W - 1]}, {h_cur}')
    out.append(f'    adcxq   {H[(W - 1) & 1]}, {w[W - 1]}')
    out.append(f'    adoxq   {8 * W}(%rsi), {w[W - 1]}')
    for j in range(W + 1, n):
        h_cur = H[j & 1]
        out.append(f'    mulxq   {8 * j}(%r8), %rax, {h_cur}')
        out.append(f'    adcxq   {H[(j - 1) & 1]}, %rax')
        out.append(f'    adoxq   {8 * j}(%rsi), %rax')
        out.append(f'    movq    %rax, {8 * j}(%rsi)')
    h_last = H[(n - 1) & 1]
    out.append('    movl    $0, %eax')
    out.append(f'    adcxq   %rax, {h_last}')
    out.append(f'    adoxq   %rax, {h_last}')
    out.append(f'    movq    {h_last}, 0(%rsi)')
    out.append('    leaq    8(%rsi), %rsi')
    out.append('    decq    %rbp')
    out.append(f'    jnz     .L{sym}_row')

    # S = t_N[n..2n-1] + c[0..n-1]; S[0..6] in w[0..6], S[7..n-1] in red zone (alias-safe even if r == t or r == t+n).
    for k in range(W):
        op = 'addq' if k == 0 else 'adcq'
        out.append(f'    {op}    {-8 * (n - k)}(%rsi), {w[k]}')
    for k in range(W, n):
        out.append(f'    movq    {8 * k}(%rsi), %rax')
        out.append(f'    adcq    {-8 * (n - k)}(%rsi), %rax')
        out.append(f'    movq    %rax, {rz_s_base - 8 * (k - W)}(%rsp)')
    out.append('    setc    %dl')
    out.append('    movzbq  %dl, %rdx')
    out.append(f'    movq    {rz_r}, %rcx')  # %rcx = r

    out.append('    testq   %rdx, %rdx')
    out.append(f'    jnz     .L{sym}_sub')
    for k in range(n - 1, -1, -1):
        if k >= W:
            out.append(f'    movq    {rz_s_base - 8 * (k - W)}(%rsp), %rax')
            out.append(f'    cmpq    {8 * k}(%r8), %rax')
        else:
            out.append(f'    cmpq    {8 * k}(%r8), {w[k]}')
        out.append(f'    ja      .L{sym}_sub')
        out.append(f'    jb      .L{sym}_store')
    out.append(f'.L{sym}_sub:')
    for k in range(W):
        op = 'subq' if k == 0 else 'sbbq'
        out.append(f'    {op}    {8 * k}(%r8), {w[k]}')
        out.append(f'    movq    {w[k]}, {8 * k}(%rcx)')
    for k in range(W, n):
        out.append(f'    movq    {rz_s_base - 8 * (k - W)}(%rsp), %rax')
        out.append(f'    sbbq    {8 * k}(%r8), %rax')
        out.append(f'    movq    %rax, {8 * k}(%rcx)')
    out.append(f'    jmp     .L{sym}_done')
    out.append(f'.L{sym}_store:')
    for k in range(W):
        out.append(f'    movq    {w[k]}, {8 * k}(%rcx)')
    for k in range(W, n):
        out.append(f'    movq    {rz_s_base - 8 * (k - W)}(%rsp), %rax')
        out.append(f'    movq    %rax, {8 * k}(%rcx)')
    out.append(f'.L{sym}_done:')
    redzone_restores(out, saved, slots)
    out += ['    ret', f'    .size {sym}, .-{sym}']


def generate():
    out = [
        '/* Generated by tools/generate_mont_cios.py; do not edit.',
        ' * Scalar ADX/BMI2 fixed-width Montgomery kernels:',
        ' *   sbn4_mont_mul_2..12, sbn4_mont_redc_2..16, sbn4_mont_sqr_2..4. */',
        '    .text',
    ]
    for n in range(2, 9):
        gen_mul_cios(out, n)
    for n in range(9, 13):
        gen_mul_cios_w6(out, n)
    for n in range(2, 9):
        gen_redc(out, n)
    for n in range(9, 17):
        gen_redc_w7(out, n)
    for n in (2, 3, 4):
        gen_sqr_mont(out, n)
    out.append('    .section .note.GNU-stack,"",@progbits')
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    text = generate()
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            raise SystemExit(f'{OUT.relative_to(ROOT)} is stale')
        print('OK: mont_cios kernels mul 2..12, redc 2..16, sqr 2..4')
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)


if __name__ == '__main__':
    main()
