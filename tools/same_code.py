#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
# Do two library archives hold the same machine code (docs/design/layout.md 2.5)? Every object is built with
# -ffunction-sections, so each function is one section; the archives match when the multisets of their executable
# sections match, each section by its bytes and its relocations' (offset, type, addend), symbol names and paths
# ignored (a move or a rename keeps them; the bytes at relocation sites are zero in RELA objects). Read-only data
# sections (.rodata.*, not the string pools) are compared the same way, separately.
# usage: same_code.py OLD.a NEW.a [-v]      exit 0: same code (and data); 1: differences, listed
import collections, hashlib, struct, subprocess, sys

SHF_EXECINSTR, SHT_PROGBITS, SHT_RELA = 0x4, 1, 4


def members(path):
    """(name, bytes) of every member of an ar archive (GNU/LLVM format, long names table)."""
    data = open(path, 'rb').read()
    if not data.startswith(b'!<arch>\n'):
        raise SystemExit(f'{path}: not an ar archive')
    pos, names, out = 8, b'', []
    while pos + 60 <= len(data):
        hdr = data[pos:pos + 60]
        name, size = hdr[:16].decode().strip(), int(hdr[48:58].decode().strip())
        body = data[pos + 60:pos + 60 + size]
        pos += 60 + size + (size & 1)
        if name == '//':
            names = body
            continue
        if name in ('/', '/SYM64/'):
            continue
        if name.startswith('/') and name[1:].isdigit():
            off = int(name[1:])
            name = names[off:names.index(b'\n', off)].decode().rstrip('/')
        out.append((name.rstrip('/'), body))
    return out


def sections(obj):
    """{section name: (flags, type, bytes, relocations)} of an ELF64 little-endian relocatable object."""
    if obj[:4] != b'\x7fELF' or obj[4] != 2 or obj[5] != 1:
        return {}
    shoff, = struct.unpack_from('<Q', obj, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', obj, 0x3a)
    sh = [struct.unpack_from('<IIQQQQIIQQ', obj, shoff + i * shentsize) for i in range(shnum)]
    stro = sh[shstrndx][4]

    def name(i):
        s = stro + i
        return obj[s:obj.index(b'\0', s)].decode()

    # the symbol table: each symbol's section, so a relocation into a string pool drops its addend (the strings'
    # offsets shift when a path or a check's line changes; the strings themselves are not code)
    symsec = []
    for nm, typ, flags, _addr, off, size, link, info, _al, entsize in sh:
        if typ == 2:   # SHT_SYMTAB
            for j in range(size // 24):
                _n, _info, _other, shndx, _v, _s = struct.unpack_from('<IBBHQQ', obj, off + 24 * j)
                symsec.append(shndx)
    out, rel = {}, collections.defaultdict(list)
    for i, (nm, typ, flags, _addr, off, size, link, info, _al, entsize) in enumerate(sh):
        if typ == SHT_RELA:
            for j in range(size // 24):
                r_off, r_info, r_add = struct.unpack_from('<QQq', obj, off + 24 * j)
                sym = r_info >> 32
                tsec = symsec[sym] if sym < len(symsec) else 0
                if 0 < tsec < len(sh) and name(sh[tsec][0]).startswith('.rodata.str'):
                    r_add = 0
                rel[info].append((r_off, r_info & 0xffffffff, r_add))
    for i, (nm, typ, flags, _addr, off, size, link, info, _al, entsize) in enumerate(sh):
        if typ != SHT_PROGBITS or not size:
            continue
        n = name(nm)
        out[n] = (flags, obj[off:off + size], tuple(sorted(rel.get(i, ()))))
    return out


def inventory(path):
    code, data = collections.Counter(), collections.Counter()
    where = collections.defaultdict(list)
    for mname, obj in members(path):
        for sname, (flags, body, rel) in sections(obj).items():
            key = hashlib.sha256(body + repr(rel).encode()).hexdigest()[:24]
            if flags & SHF_EXECINSTR:
                code[key] += 1
                where[('code', key)].append(f'{mname}:{sname}')
            elif sname.startswith('.rodata') and not sname.startswith('.rodata.str'):
                data[key] += 1
                where[('data', key)].append(f'{mname}:{sname}')
    return code, data, where


def demangle(names):
    try:
        p = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True)
        return p.stdout.splitlines()
    except OSError:
        return names


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    verbose = '-v' in sys.argv
    if len(args) != 2:
        raise SystemExit(__doc__ or 'usage: same_code.py OLD.a NEW.a [-v]')
    (c0, d0, w0), (c1, d1, w1) = inventory(args[0]), inventory(args[1])
    bad = False
    for kind, a, b, wa, wb in (('code', c0, c1, w0, w1), ('data', d0, d1, w0, w1)):
        gone, new = a - b, b - a
        print(f'{kind}: {sum(a.values())} -> {sum(b.values())} sections, {sum(gone.values())} only in old, '
              f'{sum(new.values())} only in new')
        if gone or new:
            bad = True
            for label, diff, w in (('old', gone, wa), ('new', new, wb)):
                names = [n for k in diff for n in w[(kind, k)]]
                shown = names if verbose else names[:20]
                for line in demangle([n.split(':', 1)[1].split('.', 2)[-1] for n in shown]):
                    print(f'  only in {label}: {line}')
                if len(names) > len(shown):
                    print(f'  ... {len(names) - len(shown)} more (-v)')
    print('same machine code' if not bad else 'DIFFERENT')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
