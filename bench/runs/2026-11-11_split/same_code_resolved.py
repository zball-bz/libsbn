#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""tools/same_code.py with the data a relocation points at instead of its offset (refactor R5, README.md here).

same_code.py compares each function section's bytes and its relocations' (offset, type, addend). A relocation into one of
the object's pooled data sections has an addend that is an offset into that pool: the generic .rodata (the translation
unit's internal arrays and switch tables, without -fdata-sections) and the mergeable constants .rodata.cstN. When a
translation unit is split, each new object's pools hold only its own functions' constants, so the same instruction loads
the same constant at another offset and same_code.py reports the function as different. Here such a relocation is
compared by what it reaches: for .rodata.cstN the N-byte entry (cst entries are N-aligned; the immediate after a
RIP-relative displacement, 0-4 bytes, is recovered from that alignment); for the other sections the object symbol that
contains the target (its bytes and its own relocations, normalized the same way, and the offset inside it), or, where no
symbol covers it (a switch table), the bytes and relocations from the target to the next symbol or target. Everything
else is as in same_code.py: bytes, relocation offsets and types, names and paths ignored, string-pool addends dropped.
Data: the named objects of those sections and every other .rodata.* section (jump tables), as multisets; the pools
themselves are not compared (their entries are compared through the code that reads them). A section in a COMDAT group
(an inline function or variable each object that uses it emits; the linker keeps one) counts once however many objects
hold it.

usage: same_code_resolved.py OLD.a NEW.a [-v]      exit 0: same code; 1: differences, listed with their sizes
"""
import collections, hashlib, struct, subprocess, sys

sys.dont_write_bytecode = True
SHF_GROUP, SHF_EXECINSTR, SHT_PROGBITS, SHT_NOBITS, SHT_RELA, SHT_SYMTAB = 0x200, 0x4, 1, 8, 4, 2
PCREL = {2, 4, 9, 41, 42, 24}   # R_X86_64_PC32, PLT32, GOTPCREL, GOTPCRELX, REX_GOTPCRELX, PC64
SIZE_OF = {2: 4, 4: 4, 9: 4, 41: 4, 42: 4, 24: 8, 1: 8, 10: 4, 11: 4}


def members(path):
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


class Obj:
    def __init__(self, obj):
        self.ok = obj[:4] == b'\x7fELF' and obj[4] == 2 and obj[5] == 1
        if not self.ok:
            return
        shoff, = struct.unpack_from('<Q', obj, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from('<HHH', obj, 0x3a)
        self.sh = [struct.unpack_from('<IIQQQQIIQQ', obj, shoff + i * shentsize) for i in range(shnum)]
        stro = self.sh[shstrndx][4]
        self.obj = obj

        def name(i):
            s = stro + i
            return obj[s:obj.index(b'\0', s)].decode()
        self.names = [name(h[0]) for h in self.sh]
        self.syms = []   # (name offset, info, shndx, value, size)
        strtab = None
        for nm, typ, flags, _a, off, size, link, info, _al, ent in self.sh:
            if typ == SHT_SYMTAB:
                strtab = self.sh[link][4]
                for j in range(size // 24):
                    n, inf, _o, shndx, v, s = struct.unpack_from('<IBBHQQ', obj, off + 24 * j)
                    nmb = obj[strtab + n:obj.index(b'\0', strtab + n)].decode()
                    self.syms.append((nmb, inf, shndx, v, s))
        self.rel = collections.defaultdict(list)
        for i, (nm, typ, flags, _a, off, size, link, info, _al, ent) in enumerate(self.sh):
            if typ == SHT_RELA:
                for j in range(size // 24):
                    r_off, r_info, r_add = struct.unpack_from('<QQq', obj, off + 24 * j)
                    self.rel[info].append((r_off, r_info & 0xffffffff, r_info >> 32, r_add))
        # object symbols by section, sorted
        self.objs = collections.defaultdict(list)
        for nmb, inf, shndx, v, s in self.syms:
            if (inf & 0xf) == 1 and 0 < shndx < len(self.sh):   # STT_OBJECT
                self.objs[shndx].append((v, s, nmb))
        for k in self.objs:
            self.objs[k].sort()
        self.memo = {}

    def body(self, i):
        h = self.sh[i]
        return b'' if h[1] == SHT_NOBITS else self.obj[h[4]:h[4] + h[5]]

    def pooled(self, i):
        n = self.names[i]
        return (n == '.rodata' or n.startswith('.rodata.cst') or n in ('.data', '.bss', '.data.rel.ro')
                or n.startswith('.data.rel.ro.local'))

    def item(self, i, T):
        """What a reference to offset T of pooled section i reaches: (kind, bytes, relocations, offset inside)."""
        n, h = self.names[i], self.sh[i]
        if n.startswith('.rodata.cst'):
            N = h[9] or 1
            a = T - (T % N)
            return ('cst', N, self.body(i)[a:a + N], T - a)
        key = (i, T)
        if key in self.memo:
            return self.memo[key]
        self.memo[key] = ('cycle',)
        for v, s, nmb in self.objs.get(i, ()):
            if v <= T < v + max(s, 1):
                lo, hi = v, v + s
                break
        else:   # no symbol: to the next symbol start or relocation target in this section
            bounds = [v for v, s, nmb in self.objs.get(i, ()) if v > T]
            for sec, rels in self.rel.items():
                for r_off, typ, sym, add in rels:
                    tsec = self.syms[sym][2] if sym < len(self.syms) else 0
                    if tsec == i:
                        t = add + (4 if typ in PCREL else 0)
                        if t > T:
                            bounds.append(t)
            lo, hi = T, min(bounds + [h[5]])
        data = self.body(i)[lo:hi] if h[1] != SHT_NOBITS else b'\0' * (hi - lo)
        rels = tuple(sorted((r_off - lo, typ, self.target(typ, sym, add, i)) for r_off, typ, sym, add in self.rel.get(i, ())
                            if lo <= r_off < hi))
        out = ('obj', n.split('.')[1] if '.' in n[1:] else n, hashlib.sha256(data).hexdigest()[:16], hi - lo, rels, T - lo)
        self.memo[key] = out
        return out

    def target(self, typ, sym, add, insec, roff=None, code=None):
        if sym >= len(self.syms):
            return ('?', add)
        nmb, inf, shndx, v, s = self.syms[sym]
        if 0 < shndx < len(self.sh):
            tn = self.names[shndx]
            if tn.startswith('.rodata.str'):
                return ('str',)
            if self.pooled(shndx):
                base = v + add
                if typ in PCREL:
                    base += 4
                    if tn.startswith('.rodata.cst'):
                        N = self.sh[shndx][9] or 1
                        k = (-base) % N
                        if k <= 4:
                            base += k
                return ('data', self.item(shndx, base))
        return (add,)


def inventory(path):
    code, data = collections.Counter(), collections.Counter()
    where, size = collections.defaultdict(list), {}
    group = set()   # (kind, key) of COMDAT sections: counted once
    for mname, raw in members(path):
        o = Obj(raw)
        if not o.ok:
            continue
        for i, (nm, typ, flags, _a, off, sz, link, info, _al, ent) in enumerate(o.sh):
            if typ not in (SHT_PROGBITS, SHT_NOBITS) or not sz:
                continue
            sname = o.names[i]
            if flags & SHF_EXECINSTR:
                rel = tuple(sorted((r_off, t, o.target(t, sym, add, i)) for r_off, t, sym, add in o.rel.get(i, ())))
                key = hashlib.sha256(o.body(i) + repr(rel).encode()).hexdigest()[:24]
                if flags & SHF_GROUP:
                    if ('code', key) in group:
                        continue
                    group.add(('code', key))
                code[key] += 1
                where[('code', key)].append(f'{mname}:{sname}')
                size[('code', key)] = sz
            elif sname.startswith('.rodata.str'):
                continue
            elif o.pooled(i):
                for v, s, nmb in o.objs.get(i, ()):
                    it = o.item(i, v)
                    key = hashlib.sha256(repr(it).encode()).hexdigest()[:24]
                    data[key] += 1
                    where[('data', key)].append(f'{mname}:{nmb}')
                    size[('data', key)] = s
            elif sname.startswith('.rodata'):
                rel = tuple(sorted((r_off, t, o.target(t, sym, add, i)) for r_off, t, sym, add in o.rel.get(i, ())))
                key = hashlib.sha256(o.body(i) + repr(rel).encode()).hexdigest()[:24]
                if flags & SHF_GROUP:
                    if ('data', key) in group:
                        continue
                    group.add(('data', key))
                data[key] += 1
                where[('data', key)].append(f'{mname}:{sname}')
                size[('data', key)] = sz
    return code, data, where, size


def demangle(names):
    try:
        return subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True).stdout.splitlines()
    except OSError:
        return names


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    verbose = '-v' in sys.argv
    if len(args) != 2:
        raise SystemExit(__doc__)
    (c0, d0, w0, s0), (c1, d1, w1, s1) = inventory(args[0]), inventory(args[1])
    bad = False
    for kind, a, b, wa, wb, sa, sb in (('code', c0, c1, w0, w1, s0, s1), ('data', d0, d1, w0, w1, s0, s1)):
        gone, new = a - b, b - a
        print(f'{kind}: {sum(a.values())} -> {sum(b.values())} sections, {sum(gone.values())} only in old, '
              f'{sum(new.values())} only in new')
        if gone or new:
            bad = True
            for label, diff, w, sz in (('old', gone, wa, sa), ('new', new, wb, sb)):
                items = [(n, sz[(kind, k)]) for k in diff for n in w[(kind, k)][:diff[k]]]
                shown = items if verbose else items[:40]
                names = demangle([n.split(':', 1)[1].split('.', 2)[-1] if kind == 'code' else n.split(':', 1)[1]
                                  for n, _ in shown])
                for (n, s), d in zip(shown, names):
                    print(f'  only in {label}: {s:7d} B  {d}')
                if len(items) > len(shown):
                    print(f'  ... {len(items) - len(shown)} more (-v)')
    print('same machine code (data references resolved)' if not bad else 'DIFFERENT')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
