# AMD64 mpn_addmul_1 and mpn_submul_1 for CPUs with mulx.
#
# Copyright 2012, 2013, 2017 Free Software Foundation, Inc.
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
# Imported for libsbn v4 from GNU MP 6.3.0 mpn/x86_64/zen/aorsmul_1.asm: the m4-expanded text kept by
# libsbn v3 (src/core/x86_64/submul_1.s), unchanged except for the symbol prefix
# sbn3i_ -> sbn4_ and this restored notice. Provenance: src/core/x86_64/IMPORTS.json.

	.text
	.align	16, 0x90
	.globl	sbn4_submul_1
		.type	sbn4_submul_1,@function
	
sbn4_submul_1:

	
	mov	(%rsi), %r8

	push	%rbx
	push	%r12
	push	%r13

	lea	(%rsi,%rdx,8), %rsi
	lea	-32(%rdi,%rdx,8), %rdi
	mov	%edx, %eax
	xchg	%rcx, %rdx		

	neg	%rcx

	and	$3, %al
	jz	.Lb0
	cmp	$2, %al
	jz	.Lb2
	jg	.Lb3

.Lb1:	.byte	0xc4,194,227,0xf6,192
	sub	$-1, %rcx
	jz	.Lwd1
	.byte	0xc4,0x62,0xb3,0xf6,0x04,0xce		
	.byte	0xc4,0x62,0xa3,0xf6,0x54,0xce,0x08	
	test	%eax, %eax		
	jmp	.Llo1

.Lb0:	.byte	0xc4,66,179,0xf6,192
	.byte	0xc4,0x62,0xa3,0xf6,0x54,0xce,0x08	
	.byte	0xc4,0x62,0x93,0xf6,0x64,0xce,0x10	
	xor	%eax, %eax
	jmp	.Llo0

.Lb3:	.byte	0xc4,66,163,0xf6,208
	.byte	0xc4,0x62,0x93,0xf6,0x64,0xce,0x08	
	.byte	0xc4,0xe2,0xe3,0xf6,0x44,0xce,0x10	
	add	%r10, %r13
	adc	%r12, %rbx
	adc	$0, %rax
	sub	$-3, %rcx
	jz	.Lwd3
	test	%eax, %eax		
	jmp	.Llo3

.Lb2:	.byte	0xc4,66,147,0xf6,224
	.byte	0xc4,0xe2,0xe3,0xf6,0x44,0xce,0x08	
	add	%r12, %rbx
	adc	$0, %rax
	sub	$-2, %rcx
	jz	.Lwd2
	.byte	0xc4,0x62,0xb3,0xf6,0x04,0xce		
	test	%eax, %eax		
	jmp	.Llo2

.Ltop:	sub	%r9, (%rdi,%rcx,8)
.Llo3:	.byte	0xc4,0x62,0xb3,0xf6,0x04,0xce		
	sbb	%r11, 8(%rdi,%rcx,8)
.Llo2:	.byte	0xc4,0x62,0xa3,0xf6,0x54,0xce,0x08	
	sbb	%r13, 16(%rdi,%rcx,8)
.Llo1:	.byte	0xc4,0x62,0x93,0xf6,0x64,0xce,0x10	
	sbb	%rbx, 24(%rdi,%rcx,8)
	adc	%rax, %r9
.Llo0:	.byte	0xc4,0xe2,0xe3,0xf6,0x44,0xce,0x18	
	adc	%r8, %r11
	adc	%r10, %r13
	adc	%r12, %rbx
	adc	$0, %rax		
	add	$4, %rcx
	js	.Ltop

.Lend:	sub	%r9, (%rdi)
.Lwd3:	sbb	%r11, 8(%rdi)
.Lwd2:	sbb	%r13, 16(%rdi)
.Lwd1:	sbb	%rbx, 24(%rdi)
	adc	%rcx, %rax
	pop	%r13
	pop	%r12
	pop	%rbx
	
	ret
		.size	sbn4_submul_1,.-sbn4_submul_1

