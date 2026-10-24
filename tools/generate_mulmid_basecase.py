#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the register-window MULX/ADX middle-product basecases (docs/design/mulmid.md; owner 2026-10-25: the
scalar middle product as good as the product, its accumulators in registers).

src/core/x86_64/mulmid_rows.S: sbn4_mulmid_rows_<L>(rp, ap, bp, bn) for L in WINDOWS = 1..8 and bn >= 3: the window
rp[0 .. L) of the middle product of ap (L + bn - 1 limbs) by bp (bn limbs) with two guard limbs below it, i.e.
floor(V / B^2) mod B^L for V the sum of the pairs a_i b_j with i + j >= bn - 3 at position i + j - (bn - 3)
(core::mulmid_basecase; docs/proofs/mulmid-error.md: the window is exact up to c = -1 or 0).

The frame (two guards and the window, L + 2 limbs) lives in registers for the whole call; every row of b adds into
it, so nothing is stored until the end and no column moves. Row j = b_j times a from limb bn - 3 - j at position 0
for j <= bn - 3 (the pointer into a moves down a limb a row), then rows bn - 2 and bn - 1 from a[0] at positions 1
and 2 (the band's lower edge). The first row writes the frame (MULX into the frame register, ADCX of the previous
high), the others add (ADCX the low into position e, ADOX the high into e + 1). Carries out of the top position are
the frame modulo B^(L+2): dropped, so a row is L + 2 MULX and no carry limb is kept. The row loop runs on the b
pointer against its end in the red zone; rdi is kept there too (it is a temporary in the rows), as are the
callee-saved frame registers (leaf). --check: fail if the file is stale.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'src/core/x86_64/mulmid_rows.S'
WINDOWS = tuple(range(1, 9))
FRAME = ['%rbx', '%rbp', '%r8', '%r9', '%r10', '%r11', '%r12', '%r13', '%r14', '%r15']   # positions 0 .. 9
T0, T1 = '%rax', '%rdi'                 # the product's low and high (rdi is saved in the red zone)
BP, AP = '%rcx', '%rsi'                 # the b row pointer, the a row pointer
SAVED = {'%rbx': -16, '%rbp': -24, '%r12': -32, '%r13': -40, '%r14': -48, '%r15': -56}
RDI, END = -8, -64                      # the output pointer, the b pointer of row bn - 2


def kernel(L):
    F = FRAME[:L + 2]
    sym = f'sbn4_mulmid_rows_{L}'
    o = []
    w = o.append
    w('    .p2align 6')
    w(f'    .globl {sym}')
    w(f'    .type {sym}, @function')
    w(f'{sym}:')
    w(f'    movq    %rdi, {RDI}(%rsp)')
    for r in F:
        if r in SAVED:
            w(f'    movq    {r}, {SAVED[r]}(%rsp)')
    # b pointer and its end (row bn - 2), the a pointer of row 0 (a + bn - 3)
    w(f'    leaq    -16(%rdx,%rcx,8), {T0}')
    w(f'    movq    {T0}, {END}(%rsp)')
    w(f'    leaq    -24(%rsi,%rcx,8), {AP}')
    w(f'    movq    %rdx, {BP}')
    # row 0: the frame written
    w(f'    movq    ({BP}), %rdx')
    w(f'    xorl    %eax, %eax')
    hi = [T0, T1]
    for e in range(L + 2):
        if e == 0:
            w(f'    mulxq   0({AP}), {F[0]}, {hi[0]}')
        else:
            w(f'    mulxq   {8 * e}({AP}), {F[e]}, {hi[e & 1]}')
            w(f'    adcxq   {hi[(e - 1) & 1]}, {F[e]}')
    w(f'    leaq    8({BP}), {BP}')
    w(f'    leaq    -8({AP}), {AP}')
    # rows 1 .. bn - 3: added
    w(f'    cmpq    {END}(%rsp), {BP}')
    w(f'    jae     .L{sym}_edge')
    w(f'.L{sym}_row:')
    w(f'    movq    ({BP}), %rdx')
    w(f'    xorl    %eax, %eax')
    for e in range(L + 2):
        w(f'    mulxq   {8 * e}({AP}), {T0}, {T1}')
        w(f'    adcxq   {T0}, {F[e]}')
        if e + 1 < L + 2:
            w(f'    adoxq   {T1}, {F[e + 1]}')
    w(f'    leaq    8({BP}), {BP}')
    w(f'    leaq    -8({AP}), {AP}')
    w(f'    cmpq    {END}(%rsp), {BP}')
    w(f'    jb      .L{sym}_row')
    w(f'.L{sym}_edge:')
    # rows bn - 2 and bn - 1: a[0 ..) at positions 1 and 2 (the a pointer is back at a + 0 + 8: undo the last step)
    w(f'    leaq    8({AP}), {AP}')
    for start, boff in ((1, 0), (2, 8)):
        w(f'    movq    {boff}({BP}), %rdx')
        w(f'    xorl    %eax, %eax')
        for e in range(start, L + 2):
            w(f'    mulxq   {8 * (e - start)}({AP}), {T0}, {T1}')
            w(f'    adcxq   {T0}, {F[e]}')
            if e + 1 < L + 2:
                w(f'    adoxq   {T1}, {F[e + 1]}')
    w(f'    movq    {RDI}(%rsp), %rdi')
    for k in range(L):
        w(f'    movq    {F[k + 2]}, {8 * k}(%rdi)')
    for r in F:
        if r in SAVED:
            w(f'    movq    {SAVED[r]}(%rsp), {r}')
    w('    ret')
    w(f'    .size {sym}, .-{sym}')
    return o


# ---- sbn4_mulmid_wide(rp, ap, bp, bn, len): bn >= 3, len >= 9 ----
# The window in register blocks (owner 2026-10-25: every accumulator limb in a register): the bottom block holds the two
# guards and window limbs 0..5, every middle block 8 window limbs, the top block the last 1..8; for each block every row of
# b adds its products at the block's positions into the block's registers, the top product's high and the carries out of
# the block into two overflow registers (exact: a block's value is below bn B^9 + B^2 < B^10), which start the next
# block at its positions 0 and 1 (the top block drops its overflow: the window is mod B^len). Each product is computed
# once; the window is stored once.
W_RDI, W_LEN, W_ABASE, W_BBASE, W_BEND, W_BEDGE, W_LOP = -8, -64, -72, -80, -88, -96, -104
OV = ['%r14', '%r15']   # the overflow registers (frame registers 8, 9)


def add_row(w, F, n, aoff, last_hi_to_ov, first_e=0):
    """One added row: products a[aoff + e - first_e] * b at frame positions e = first_e .. first_e + n - 1 of F; the
    top product's high and the carries out of F[top] into the overflow registers when last_hi_to_ov, else dropped."""
    w('    xorl    %eax, %eax')
    top = first_e + n - 1
    for e in range(first_e, top + 1):
        w(f'    mulxq   {8 * (aoff + e - first_e)}({AP}), {T0}, {T1}')
        w(f'    adcxq   {T0}, {F[e]}')
        if e < top:
            w(f'    adoxq   {T1}, {F[e + 1]}')
        elif last_hi_to_ov:
            w(f'    adoxq   {T1}, {OV[0]}')
            w(f'    movl    $0, %eax')
            w(f'    adcxq   {T0}, {OV[0]}')
            w(f'    adcxq   {T0}, {OV[1]}')
            w(f'    adoxq   {T0}, {OV[1]}')


def wide():
    sym = 'sbn4_mulmid_wide'
    o = []
    w = o.append
    w('    .p2align 6')
    w(f'    .globl {sym}')
    w(f'    .type {sym}, @function')
    w(f'{sym}:')
    w(f'    movq    %rdi, {W_RDI}(%rsp)')
    for r in FRAME:
        if r in SAVED:
            w(f'    movq    {r}, {SAVED[r]}(%rsp)')
    w(f'    movq    %r8, {W_LEN}(%rsp)')
    w(f'    movq    %rsi, {W_ABASE}(%rsp)')
    w(f'    movq    %rdx, {W_BBASE}(%rsp)')
    w(f'    leaq    (%rdx,%rcx,8), {T0}')
    w(f'    movq    {T0}, {W_BEND}(%rsp)')
    w(f'    leaq    -16(%rdx,%rcx,8), {T0}')
    w(f'    movq    {T0}, {W_BEDGE}(%rsp)')
    w(f'    leaq    5(%rcx), {T0}')          # lo + p of the first middle block: bn - 1 + 6
    w(f'    movq    {T0}, {W_LOP}(%rsp)')
    w(f'    leaq    -24(%rsi,%rcx,8), {AP}')  # a + bn - 3: the bottom block's row 0
    w(f'    movq    %rdx, {BP}')
    # bottom block: guards and window 0..5 in FRAME[0..8), overflow in FRAME[8..10)
    F = FRAME[:8]
    w(f'    xorl    {r32(OV[0])}, {r32(OV[0])}')
    w(f'    xorl    {r32(OV[1])}, {r32(OV[1])}')
    w(f'    movq    ({BP}), %rdx')
    w(f'    xorl    %eax, %eax')
    hi = [T0, T1]
    for e in range(8):
        if e == 0:
            w(f'    mulxq   0({AP}), {F[0]}, {hi[0]}')
        else:
            w(f'    mulxq   {8 * e}({AP}), {F[e]}, {hi[e & 1]}')
            w(f'    adcxq   {hi[(e - 1) & 1]}, {F[e]}')
    w(f'    adcxq   {hi[7 & 1]}, {OV[0]}')    # the top product's high into overflow 0
    w(f'    movl    $0, %eax')
    w(f'    adcxq   %rax, {OV[1]}')
    w(f'    leaq    8({BP}), {BP}')
    w(f'    leaq    -8({AP}), {AP}')
    w(f'    cmpq    {W_BEDGE}(%rsp), {BP}')
    w(f'    jae     .L{sym}_b_edge')
    w(f'.L{sym}_b_row:')
    w(f'    movq    ({BP}), %rdx')
    add_row(w, F, 8, 0, True)
    w(f'    leaq    8({BP}), {BP}')
    w(f'    leaq    -8({AP}), {AP}')
    w(f'    cmpq    {W_BEDGE}(%rsp), {BP}')
    w(f'    jb      .L{sym}_b_row')
    w(f'.L{sym}_b_edge:')
    w(f'    leaq    8({AP}), {AP}')           # a + 0
    w(f'    movq    0({BP}), %rdx')
    add_row(w, F, 7, 0, True, first_e=1)
    w(f'    movq    8({BP}), %rdx')
    add_row(w, F, 6, 0, True, first_e=2)
    w(f'    movq    {W_RDI}(%rsp), %rdi')
    for k in range(6):
        w(f'    movq    {F[k + 2]}, {8 * k}(%rdi)')
    w(f'    leaq    48(%rdi), %rdi')
    w(f'    movq    %rdi, {W_RDI}(%rsp)')
    w(f'    movq    {W_LEN}(%rsp), {T0}')
    w(f'    subq    $6, {T0}')                # window limbs left
    w(f'    movq    {T0}, {W_LEN}(%rsp)')
    # middle blocks: 8 window limbs while more than 8 are left
    w(f'.L{sym}_mid:')
    w(f'    cmpq    $8, {W_LEN}(%rsp)')
    w(f'    jbe     .L{sym}_top')
    F = FRAME[:8]
    w(f'    movq    {OV[0]}, {F[0]}')
    w(f'    movq    {OV[1]}, {F[1]}')
    for r in F[2:] + OV:
        w(f'    xorl    {r32(r)}, {r32(r)}')
    w(f'    movq    {W_LOP}(%rsp), {T0}')
    w(f'    movq    {W_ABASE}(%rsp), {AP}')
    w(f'    leaq    ({AP},{T0},8), {AP}')
    w(f'    movq    {W_BBASE}(%rsp), {BP}')
    w(f'.L{sym}_m_row:')
    w(f'    movq    ({BP}), %rdx')
    add_row(w, F, 8, 0, True)
    w(f'    leaq    8({BP}), {BP}')
    w(f'    leaq    -8({AP}), {AP}')
    w(f'    cmpq    {W_BEND}(%rsp), {BP}')
    w(f'    jb      .L{sym}_m_row')
    w(f'    movq    {W_RDI}(%rsp), %rdi')
    for k in range(8):
        w(f'    movq    {F[k]}, {8 * k}(%rdi)')
    w(f'    leaq    64(%rdi), %rdi')
    w(f'    movq    %rdi, {W_RDI}(%rsp)')
    w(f'    addq    $8, {W_LOP}(%rsp)')
    w(f'    subq    $8, {W_LEN}(%rsp)')
    w(f'    jmp     .L{sym}_mid')
    # top block: 1..8 window limbs, the overflow dropped
    w(f'.L{sym}_top:')
    w(f'    movq    {W_LOP}(%rsp), {T0}')
    w(f'    movq    {W_ABASE}(%rsp), {AP}')
    w(f'    leaq    ({AP},{T0},8), {AP}')
    w(f'    movq    {W_BBASE}(%rsp), {BP}')
    w(f'    movq    {W_LEN}(%rsp), {T0}')
    w(f'    leaq    .L{sym}_tab(%rip), {T1}')
    w(f'    movslq  -4({T1},{T0},4), {T0}')
    w(f'    addq    {T1}, {T0}')
    w(f'    jmp     *{T0}')
    w('    .p2align 2')
    w(f'.L{sym}_tab:')
    for K in range(1, 9):
        w(f'    .long   .L{sym}_t{K} - .L{sym}_tab')
    for K in range(1, 9):
        F = FRAME[:K]
        w(f'.L{sym}_t{K}:')
        w(f'    movq    {OV[0]}, {F[0]}')     # the carry in (overflow 1 only when the block has two limbs)
        if K >= 2:
            w(f'    movq    {OV[1]}, {F[1]}')
        for r in F[2:]:
            w(f'    xorl    {r32(r)}, {r32(r)}')
        w(f'.L{sym}_t{K}_row:')
        w(f'    movq    ({BP}), %rdx')
        add_row(w, F, K, 0, False)
        w(f'    leaq    8({BP}), {BP}')
        w(f'    leaq    -8({AP}), {AP}')
        w(f'    cmpq    {W_BEND}(%rsp), {BP}')
        w(f'    jb      .L{sym}_t{K}_row')
        w(f'    movq    {W_RDI}(%rsp), %rdi')
        for k in range(K):
            w(f'    movq    {F[k]}, {8 * k}(%rdi)')
        w(f'    jmp     .L{sym}_out')
    w(f'.L{sym}_out:')
    for r in FRAME:
        if r in SAVED:
            w(f'    movq    {SAVED[r]}(%rsp), {r}')
    w('    ret')
    w(f'    .size {sym}, .-{sym}')
    return o


def r32(r):
    return {'%rbx': '%ebx', '%rbp': '%ebp', '%r8': '%r8d', '%r9': '%r9d', '%r10': '%r10d', '%r11': '%r11d',
            '%r12': '%r12d', '%r13': '%r13d', '%r14': '%r14d', '%r15': '%r15d'}[r]


def render():
    head = ['/* Generated by tools/generate_mulmid_basecase.py; do not edit. sbn4_mulmid_rows_<L>(rp, ap, bp, bn) for',
            ' * L = 1..8, bn >= 3: rp[0 .. L) = the middle product\'s window of ap (L + bn - 1 limbs) by bp (bn limbs), two',
            ' * guard limbs below it, the frame in registers; sbn4_mulmid_wide(rp, ap, bp, bn, len) for bn >= 3, len >= 9: the same',
            ' * window in register blocks of 8; see the generator. rp disjoint from ap and bp. */',
            '    .text']
    body = []
    for L in WINDOWS:
        body += kernel(L)
    body += wide()
    return '\n'.join(head + body + ['    .section .note.GNU-stack,"",@progbits', '']) + ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    text = render()
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            raise SystemExit(f'{OUT.relative_to(ROOT)} is stale: run tools/generate_mulmid_basecase.py')
        print('OK: middle-product register-window basecases, L = 1..8')
        return
    OUT.write_text(text)


if __name__ == '__main__':
    main()
