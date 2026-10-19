# AMD64 mpn_addmul_2 optimised for Intel Haswell.
#
# Contributed to the GNU project by Torbjörn Granlund.
#
# Copyright 2013 Free Software Foundation, Inc.
#
# This file is part of the GNU MP Library.
#
# The GNU MP Library is free software; you can redistribute it and/or modify
# it under the terms of either:
#
#   * the GNU Lesser General Public License as published by the Free
#     Software Foundation; either version 3 of the License, or (at your
#     option) any later version.
#
# or
#
#   * the GNU General Public License as published by the Free Software
#     Foundation; either version 2 of the License, or (at your option) any
#     later version.
#
# or both in parallel, as here.
#
# The GNU MP Library is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
# for more details.
#
# You should have received copies of the GNU General Public License and the
# GNU Lesser General Public License along with the GNU MP Library.  If not,
# see https://www.gnu.org/licenses/.
#
# Imported for libsbn v4 from GNU MP 6.3.0 mpn/x86_64/coreihwl/addmul_2.asm: the m4-expanded text kept by
# libsbn v3 (src/core/x86_64/addmul_2.s), unchanged except for the symbol prefix
# sbn3i_ -> sbn4_ and this restored notice. Provenance: src/core/x86_64/IMPORTS.json.

	.text
	.align	32, 0x90
	.globl	sbn4_addmul_2
		.type	sbn4_addmul_2,@function
	
sbn4_addmul_2:

	
	push	%rbx
	push	%rbp
	push	%r12
	push	%r13

	mov	(%rcx), %r8
	mov	8(%rcx), %r9

	mov	%rdx, %r11
	shr	$2, %r11

	test	$1, %dl
	jnz	.Lbx1

.Lbx0:	mov	(%rdi), %r12
	mov	8(%rdi), %r13
	test	$2, %dl
	jnz	.Lb10

.Lb00:	mov	(%rsi), %rdx
	lea	16(%rsi), %rsi
	.byte	0xc4,194,251,0xf6,200
	add	%rax, %r12
	.byte	0xc4,194,251,0xf6,233
	adc	$0, %rcx
	mov	%r12, (%rdi)
	add	%rax, %r13
	adc	$0, %rbp
	mov	-8(%rsi), %rdx
	lea	16(%rdi), %rdi
	jmp	.Llo0

.Lb10:	mov	(%rsi), %rdx
	inc	%r11
	.byte	0xc4,194,251,0xf6,200
	add	%rax, %r12
	adc	$0, %rcx
	.byte	0xc4,194,251,0xf6,233
	mov	%r12, (%rdi)
	mov	16(%rdi), %r12
	add	%rax, %r13
	adc	$0, %rbp
	xor	%rbx, %rbx
	jmp	.Llo2

.Lbx1:	mov	(%rdi), %r13
	mov	8(%rdi), %r12
	test	$2, %dl
	jnz	.Lb11

.Lb01:	mov	(%rsi), %rdx
	.byte	0xc4,66,251,0xf6,208
	add	%rax, %r13
	adc	$0, %r10
	.byte	0xc4,194,251,0xf6,217
	add	%rax, %r12
	adc	$0, %rbx
	mov	8(%rsi), %rdx
	mov	%r13, (%rdi)
	mov	16(%rdi), %r13
	.byte	0xc4,194,251,0xf6,200
	lea	24(%rdi), %rdi
	lea	24(%rsi), %rsi
	jmp	.Llo1

.Lb11:	mov	(%rsi), %rdx
	inc	%r11
	.byte	0xc4,66,251,0xf6,208
	add	%rax, %r13
	adc	$0, %r10
	.byte	0xc4,194,251,0xf6,217
	add	%rax, %r12
	adc	$0, %rbx
	mov	%r13, (%rdi)
	mov	8(%rsi), %rdx
	.byte	0xc4,194,251,0xf6,200
	lea	8(%rdi), %rdi
	lea	8(%rsi), %rsi
	jmp	.Llo3

	.align	16, 0x90
.Ltop:	.byte	0xc4,66,251,0xf6,208
	add	%rbx, %r13
	adc	$0, %rbp
	add	%rax, %r13
	adc	$0, %r10
	.byte	0xc4,194,251,0xf6,217
	add	%rax, %r12
	adc	$0, %rbx
	lea	32(%rdi), %rdi
	add	%rcx, %r13
	mov	-16(%rsi), %rdx
	mov	%r13, -24(%rdi)
	adc	$0, %r10
	add	%rbp, %r12
	mov	-8(%rdi), %r13
	.byte	0xc4,194,251,0xf6,200
	adc	$0, %rbx
.Llo1:	add	%rax, %r12
	.byte	0xc4,194,251,0xf6,233
	adc	$0, %rcx
	add	%r10, %r12
	mov	%r12, -16(%rdi)
	adc	$0, %rcx
	add	%rax, %r13
	adc	$0, %rbp
	add	%rbx, %r13
	mov	-8(%rsi), %rdx
	adc	$0, %rbp
.Llo0:	.byte	0xc4,66,251,0xf6,208
	add	%rax, %r13
	adc	$0, %r10
	mov	(%rdi), %r12
	.byte	0xc4,194,251,0xf6,217
	add	%rax, %r12
	adc	$0, %rbx
	add	%rcx, %r13
	mov	%r13, -8(%rdi)
	adc	$0, %r10
	mov	(%rsi), %rdx
	add	%rbp, %r12
	.byte	0xc4,194,251,0xf6,200
	adc	$0, %rbx
.Llo3:	add	%rax, %r12
	adc	$0, %rcx
	.byte	0xc4,194,251,0xf6,233
	add	%r10, %r12
	mov	8(%rdi), %r13
	mov	%r12, (%rdi)
	mov	16(%rdi), %r12
	adc	$0, %rcx
	add	%rax, %r13
	adc	$0, %rbp
.Llo2:	mov	8(%rsi), %rdx
	lea	32(%rsi), %rsi
	dec	%r11
	jnz	.Ltop

.Lend:	.byte	0xc4,66,251,0xf6,208
	add	%rbx, %r13
	adc	$0, %rbp
	add	%rax, %r13
	adc	$0, %r10
	.byte	0xc4,194,235,0xf6,193
	add	%rcx, %r13
	mov	%r13, 8(%rdi)
	adc	$0, %r10
	add	%rbp, %rdx
	adc	$0, %rax
	add	%r10, %rdx
	mov	%rdx, 16(%rdi)
	adc	$0, %rax

	pop	%r13
	pop	%r12
	pop	%rbp
	pop	%rbx
	
	ret
		.size	sbn4_addmul_2,.-sbn4_addmul_2
