# SPDX-License-Identifier: LGPL-3.0-or-later
# The fp exp kernel's shifted additions (src/core/fp/exp.cpp, docs/proofs/fp-exp.md section 2): one pass each, the two
# shifted halves joined by lea (no flags) so the carry chain stays in CF across the limbs (shrx, shlx, lea, mov, dec and
# jrcxz leave CF alone). Counts n >= 1, shift counts 1 <= cnt <= 63.
#
#   uint64_t sbn4_fp_addlsh_n(uint64_t *rp, const uint64_t *up, const uint64_t *vp, long n, unsigned cnt)
#     rp[i] = up[i] + ((vp[i] << cnt) | (vp[i - 1] >> (64 - cnt))), vp[-1] = 0, i < n; returns vp[n - 1] >> (64 - cnt)
#     plus the carry. rp may equal up; rp and vp must not overlap.
#   uint64_t sbn4_fp_addrsh_n(uint64_t *rp, const uint64_t *up, long n, unsigned cnt)
#     rp[i] += (up[i] >> cnt) | (up[i + 1] << (64 - cnt)) for i < n - 1, rp[n - 1] += up[n - 1] >> cnt; returns the
#     carry. In place for rp <= up (each up[j] is read before rp[j] is written).

	.text
	.align	32
	.globl	sbn4_fp_addlsh_n
	.type	sbn4_fp_addlsh_n,@function
sbn4_fp_addlsh_n:
	push	%rbx
	mov	%r8d, %r8d
	mov	$64, %r9d
	sub	%r8d, %r9d			# tnc = 64 - cnt
	mov	%rcx, %r11
	shr	$2, %r11			# blocks of 4
	and	$3, %ecx			# the rest first
	xor	%r10d, %r10d			# prev = 0, CF = 0
	jrcxz	.La_blk
.La_rem:
	mov	(%rdx), %rax			# cur = vp[i]
	shrx	%r9, %r10, %r10			# prev >> tnc
	shlx	%r8, %rax, %rbx			# cur << cnt
	lea	(%r10,%rbx), %rbx
	mov	%rax, %r10
	adc	(%rsi), %rbx
	mov	%rbx, (%rdi)
	lea	8(%rdx), %rdx
	lea	8(%rsi), %rsi
	lea	8(%rdi), %rdi
	dec	%ecx
	jnz	.La_rem
.La_blk:
	mov	%r11, %rcx
	jrcxz	.La_end
	.align	16
.La_top:
	mov	(%rdx), %rax			# cur0 (r10 = prev)
	shrx	%r9, %r10, %r10
	shlx	%r8, %rax, %rbx
	lea	(%r10,%rbx), %rbx
	adc	(%rsi), %rbx
	mov	%rbx, (%rdi)
	mov	8(%rdx), %r10			# cur1 (prev = cur0 in rax)
	shrx	%r9, %rax, %rax
	shlx	%r8, %r10, %rbx
	lea	(%rax,%rbx), %rbx
	adc	8(%rsi), %rbx
	mov	%rbx, 8(%rdi)
	mov	16(%rdx), %rax			# cur2 (prev = cur1 in r10)
	shrx	%r9, %r10, %r10
	shlx	%r8, %rax, %rbx
	lea	(%r10,%rbx), %rbx
	adc	16(%rsi), %rbx
	mov	%rbx, 16(%rdi)
	mov	24(%rdx), %r10			# cur3 (prev = cur2 in rax); r10 = cur3 for the next block
	shrx	%r9, %rax, %rax
	shlx	%r8, %r10, %rbx
	lea	(%rax,%rbx), %rbx
	adc	24(%rsi), %rbx
	mov	%rbx, 24(%rdi)
	lea	32(%rdx), %rdx
	lea	32(%rsi), %rsi
	lea	32(%rdi), %rdi
	dec	%rcx
	jnz	.La_top
.La_end:
	shrx	%r9, %r10, %rax			# the last limb's top bits
	adc	$0, %rax
	pop	%rbx
	ret
	.size	sbn4_fp_addlsh_n,.-sbn4_fp_addlsh_n

	.align	32
	.globl	sbn4_fp_addrsh_n
	.type	sbn4_fp_addrsh_n,@function
sbn4_fp_addrsh_n:
	mov	%ecx, %r8d			# cnt
	mov	$64, %r9d
	sub	%r8d, %r9d			# tnc = 64 - cnt
	mov	(%rsi), %r10			# cur = up[0]
	lea	-1(%rdx), %rcx			# the limbs with a next one: n - 1
	mov	%rcx, %r11
	shr	$2, %r11			# blocks of 4
	and	$3, %ecx			# the rest first
	clc
	jrcxz	.Lr_blk
.Lr_rem:
	mov	8(%rsi), %rax			# next
	shrx	%r8, %r10, %r10
	shlx	%r9, %rax, %rdx
	lea	(%r10,%rdx), %rdx
	adc	%rdx, (%rdi)
	mov	%rax, %r10
	lea	8(%rsi), %rsi
	lea	8(%rdi), %rdi
	dec	%ecx
	jnz	.Lr_rem
.Lr_blk:
	mov	%r11, %rcx
	jrcxz	.Lr_last
	.align	16
.Lr_top:
	mov	8(%rsi), %rax
	shrx	%r8, %r10, %r10
	shlx	%r9, %rax, %rdx
	lea	(%r10,%rdx), %rdx
	adc	%rdx, (%rdi)
	mov	16(%rsi), %r10
	shrx	%r8, %rax, %rax
	shlx	%r9, %r10, %rdx
	lea	(%rax,%rdx), %rdx
	adc	%rdx, 8(%rdi)
	mov	24(%rsi), %rax
	shrx	%r8, %r10, %r10
	shlx	%r9, %rax, %rdx
	lea	(%r10,%rdx), %rdx
	adc	%rdx, 16(%rdi)
	mov	32(%rsi), %r10
	shrx	%r8, %rax, %rax
	shlx	%r9, %r10, %rdx
	lea	(%rax,%rdx), %rdx
	adc	%rdx, 24(%rdi)
	lea	32(%rsi), %rsi
	lea	32(%rdi), %rdi
	dec	%rcx
	jnz	.Lr_top
.Lr_last:
	shrx	%r8, %r10, %rax			# up[n - 1] >> cnt
	adc	%rax, (%rdi)
	mov	$0, %eax
	adc	$0, %eax
	ret
	.size	sbn4_fp_addrsh_n,.-sbn4_fp_addrsh_n

	.section	.note.GNU-stack,"",@progbits
