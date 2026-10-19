# AMD64 mpn_add_n, mpn_sub_n
#
# Copyright 2003-2005, 2007, 2008, 2010-2012 Free Software Foundation, Inc.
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
# Imported for libsbn v4 from GNU MP 6.3.0 mpn/x86_64/aors_n.asm: the m4-expanded text kept by
# libsbn v3 (src/core/x86_64/sub_n.s), unchanged except for the symbol prefix
# sbn3i_ -> sbn4_ and this restored notice. Provenance: src/core/x86_64/IMPORTS.json.

	.text
	.align	16, 0x90
	.globl	sbn4_sub_nc
		.type	sbn4_sub_nc,@function
	
sbn4_sub_nc:

	

	mov	%ecx, %eax
	shr	$2, %rcx
	and	$3, %eax
	bt	$0, %r8			
	jrcxz	.Llt4

	mov	(%rsi), %r8
	mov	8(%rsi), %r9
	dec	%rcx
	jmp	.Lmid

		.size	sbn4_sub_nc,.-sbn4_sub_nc
	.align	16, 0x90
	.globl	sbn4_sub_n
		.type	sbn4_sub_n,@function
	
sbn4_sub_n:

	
	mov	%ecx, %eax
	shr	$2, %rcx
	and	$3, %eax
	jrcxz	.Llt4

	mov	(%rsi), %r8
	mov	8(%rsi), %r9
	dec	%rcx
	jmp	.Lmid

.Llt4:	dec	%eax
	mov	(%rsi), %r8
	jnz	.L2
	sbb	(%rdx), %r8
	mov	%r8, (%rdi)
	adc	%eax, %eax
	
	ret

.L2:	dec	%eax
	mov	8(%rsi), %r9
	jnz	.L3
	sbb	(%rdx), %r8
	sbb	8(%rdx), %r9
	mov	%r8, (%rdi)
	mov	%r9, 8(%rdi)
	adc	%eax, %eax
	
	ret

.L3:	mov	16(%rsi), %r10
	sbb	(%rdx), %r8
	sbb	8(%rdx), %r9
	sbb	16(%rdx), %r10
	mov	%r8, (%rdi)
	mov	%r9, 8(%rdi)
	mov	%r10, 16(%rdi)
	setc	%al
	
	ret

	.align	16, 0x90
.Ltop:	sbb	(%rdx), %r8
	sbb	8(%rdx), %r9
	sbb	16(%rdx), %r10
	sbb	24(%rdx), %r11
	mov	%r8, (%rdi)
	lea	32(%rsi), %rsi
	mov	%r9, 8(%rdi)
	mov	%r10, 16(%rdi)
	dec	%rcx
	mov	%r11, 24(%rdi)
	lea	32(%rdx), %rdx
	mov	(%rsi), %r8
	mov	8(%rsi), %r9
	lea	32(%rdi), %rdi
.Lmid:	mov	16(%rsi), %r10
	mov	24(%rsi), %r11
	jnz	.Ltop

.Lend:	lea	32(%rsi), %rsi
	sbb	(%rdx), %r8
	sbb	8(%rdx), %r9
	sbb	16(%rdx), %r10
	sbb	24(%rdx), %r11
	lea	32(%rdx), %rdx
	mov	%r8, (%rdi)
	mov	%r9, 8(%rdi)
	mov	%r10, 16(%rdi)
	mov	%r11, 24(%rdi)
	lea	32(%rdi), %rdi

	inc	%eax
	dec	%eax
	jnz	.Llt4
	adc	%eax, %eax
	
	ret
		.size	sbn4_sub_n,.-sbn4_sub_n
