#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
# The source layout's rules (docs/design/layout.md 2.1, 2.2): architecture-dependent code (assembly, intrinsics,
# inline assembly with instructions, ISA-specific builtins, target attributes) only in ISA directories (x86_64/,
# avx512/, later avx2/ ...); no AVX-512 in x86_64/; includes only downwards through the layers; the public layers' headers
# (api, ball, cxx, region) use one status type (contract 02).
# usage: check_layout.py [--strict] [--quiet]     (default: report and exit 0; --strict: exit 1 on any violation)
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISA_DIRS = {'x86_64', 'avx512', 'avx2'}
GPU_ISA_DIRS = {'prim', 'arch'}

# layer ranks (an include must not go to a higher rank); gen/ is data, included by its users
RANK = {'common': 0, 'cpu': 1, 'team': 1, 'gpu': 1, 'core': 2, 'nt': 3, 'plan': 4, 'poly': 5, 'region': 5, 'factor': 6, 'api': 7, 'series': 8, 'ball': 9, 'partitions': 9, 'special': 9, 'cxx': 10}
ALLOWED_UP = {}   # (from, to) pairs the layout allows above the ranks: none

ARCH = [
    ('intrinsics header', re.compile(r'#\s*include\s*<(immintrin|x86intrin|emmintrin|xmmintrin|smmintrin|tmmintrin|nmmintrin|wmmintrin|avx\w*intrin|x86gprintrin)\.h>')),
    ('vector intrinsic', re.compile(r'\b_mm(256|512)?_\w+|\b__m(128|256|512)[di]?\b|\b__mmask(8|16|32|64)\b')),
    ('ISA builtin', re.compile(r'\b(_addcarry_u\d+|_subborrow_u\d+|_mulx_u\d+|_pdep_u\d+|_pext_u\d+|__rdtscp?|_rdtsc|__builtin_ia32_\w+|_lzcnt_u\d+|_tzcnt_u\d+|_bzhi_u\d+)\b')),
    ('target attribute', re.compile(r'\[\[\s*gnu::target|__attribute__\s*\(\(\s*target')),
]
INLINE_ASM = re.compile(r'\b(?:asm|__asm__)\s*(?:volatile|__volatile__)?\s*\(\s*"([^"]*)"')
AVX512_IN_X86 = re.compile(r'%zmm\d|%k[1-7]\b|\{1to\d+\}|\bv(pmadd52|rsqrt14|rcp14|cvtusi2|cvtsd2usi|cvttsd2usi|fixupimm|getexp|scalef)\w*|\b_mm512_|\b__m512|\b__mmask')
INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
SYS_INCLUDE = re.compile(r'^\s*#\s*include\s*<([^>]+)>', re.M)
# Explicit allowlist of system headers in src/ (zero-allocation C++/C/POSIX/ISA headers only).
# Non-cxx layers must not pull STL containers/algorithms/allocating headers; algorithms live in
# common/algo.hpp (sbn4::algo). src/cxx/ additionally allows <string>, <string_view>, <compare>,
# and <mimalloc.h> for its public C++ boundary.
ALLOWED_SYS_HEADERS = {
    'array', 'atomic', 'bit', 'cfloat', 'chrono', 'climits', 'cmath', 'cpuid.h',
    'cstddef', 'cstdint', 'cstdio', 'cstdlib', 'cstring', 'ctime', 'fcntl.h',
    'immintrin.h', 'initializer_list', 'limits', 'linux/futex.h', 'math.h', 'new',
    'pthread.h', 'sanitizer/asan_interface.h', 'sched.h', 'stddef.h', 'stdint.h',
    'stdio.h', 'stdlib.h', 'string.h', 'sys/mman.h', 'sys/stat.h', 'sys/syscall.h',
    'time.h', 'type_traits', 'unistd.h', 'utility', 'x86intrin.h',
}
ALLOWED_CXX_HEADERS = ALLOWED_SYS_HEADERS | {'compare', 'mimalloc.h', 'string', 'string_view'}
ALLOWED_GPU_HEADERS = ALLOWED_SYS_HEADERS | {'hip/hip_runtime.h', 'cuda_runtime.h', 'cuda.h'}
COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)
# contract 02 "一套状态码": the public layers' headers return one status type (sbn4::status, common/status.hpp) and declare
# no other
PUBLIC = {'api', 'ball', 'cxx', 'region'}
STATUS_TYPE = re.compile(r'\b(?:enum\s+class|enum|struct|class|using)\s+(\w*(?:status|errc|error_code)\w*)\b')
STATUS_RET = re.compile(r'\b(\w*status\w*)\s+(?:[\w:]+::)?(\w+)\s*\(')


def strip_comments(s, asm):
    if asm:   # assembly: /* */, // and # line comments (not #define / #include / #if...)
        s = re.sub(r'/\*.*?\*/', '', s, flags=re.S)
        s = re.sub(r'//[^\n]*', '', s)
        return re.sub(r'(?m)^\s*#(?!\s*(define|include|if|ifdef|ifndef|else|elif|endif|undef))[^\n]*', '', s)
    return COMMENT.sub('', s)


def layer_of(rel):
    parts = rel.split('/')
    return parts[1] if len(parts) > 2 and parts[0] == 'src' else None


def check():
    out = []
    for root, _, files in os.walk(os.path.join(ROOT, 'src')):
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, ROOT)
            parts = rel.split('/')
            in_gpu = 'gpu' in parts[:-1]
            in_isa = next((d for d in parts[:-1] if d in ISA_DIRS), None)
            if in_isa is None and in_gpu:
                in_isa = next((d for d in parts[:-1] if d in GPU_ISA_DIRS), None)
            asm = f.endswith(('.s', '.S', '.ptx'))
            if not f.endswith(('.s', '.S', '.ptx', '.cpp', '.hpp', '.h', '.inc', '.c')):
                continue
            raw = open(p, errors='replace').read()
            s = strip_comments(raw, asm)
            if asm and not in_isa:
                out.append((rel, 'assembly outside an ISA directory'))
            if not asm and not in_isa:
                for what, r in ARCH:
                    m = r.search(s)
                    if m:
                        out.append((rel, f'{what} outside an ISA directory: {m.group(0)}'))
                for m in INLINE_ASM.finditer(s):
                    if m.group(1).strip():
                        out.append((rel, f'inline assembly outside an ISA directory: {m.group(1).strip()[:40]}'))
                        break
            if in_isa == 'x86_64':
                m = AVX512_IN_X86.search(s)
                if m:
                    out.append((rel, f'AVX-512 in x86_64/: {m.group(0)}'))
            if not asm and layer_of(rel) in PUBLIC and f.endswith(('.hpp', '.h')):
                for m in STATUS_TYPE.finditer(s):
                    out.append((rel, f'a status type besides sbn4::status in a public header: {m.group(1)}'))
                for m in STATUS_RET.finditer(s):
                    if m.group(1) != 'status' and m.group(1) != 'return':
                        out.append((rel, f'a public function returns another status type: {m.group(1)} {m.group(2)}'))
            if not asm:
                me = layer_of(rel)
                for inc in INCLUDE.findall(s):
                    to = inc.split('/')[0]
                    if me in RANK and to in RANK and RANK[to] > RANK[me] and (me, to) not in ALLOWED_UP:
                        out.append((rel, f'include upwards ({me} -> {to}): {inc}'))
                    if me != 'cxx' and ('mimalloc' in inc or inc.startswith('third_party/') or '/third_party/' in inc):
                        out.append((rel, f'disallowed quoted third_party/mimalloc include in non-cxx src/: "{inc}"'))
                allowed = ALLOWED_CXX_HEADERS if me == 'cxx' else (ALLOWED_GPU_HEADERS if in_gpu else ALLOWED_SYS_HEADERS)
                for hdr in SYS_INCLUDE.findall(s):
                    if hdr not in allowed:
                        scope = 'cxx/' if me == 'cxx' else ('gpu/' if in_gpu else 'non-cxx src/')
                        out.append((rel, f'disallowed system header in {scope}: <{hdr}>'))
    # the build table's isa matches each file's directory
    import json
    for e in json.load(open(os.path.join(ROOT, 'config', 'sources.json')))['entries']:
        parts = e['path'].split('/')[:-1]
        want = next((d for d in ('avx512', 'avx2', 'x86_64') if d in parts), 'any')
        if e.get('isa') != want:
            out.append((e['path'], f"config/sources.json isa {e.get('isa')!r}, the directory says {want!r}"))
    return out


def main():
    strict, quiet = '--strict' in sys.argv, '--quiet' in sys.argv
    v = check()
    if not quiet:
        by = {}
        for rel, why in v:
            by.setdefault(why.split(':')[0], []).append((rel, why))
        for kind, xs in sorted(by.items()):
            print(f'== {kind}: {len(xs)}')
            for rel, why in xs:
                print(f'   {rel}: {why}')
    files = len({r for r, _ in v})
    print(f'check_layout: {len(v)} violations in {files} files' + (' (report only)' if not strict else ''))
    return 1 if strict and v else 0


if __name__ == '__main__':
    sys.exit(main())
