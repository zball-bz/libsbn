#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Top-level items of a C++ file and who uses whom (rough: textual identifiers, comments and strings skipped).
usage: xref.py FILE [--items] [--graph] [--uses NAME]"""
import re, sys, collections

src = open(sys.argv[1]).read()

# blank out comments and strings, keep newlines and lengths
out = []
i, n = 0, len(src)
while i < n:
    c = src[i]
    if src.startswith('//', i):
        j = src.find('\n', i)
        j = n if j < 0 else j
        out.append(' ' * (j - i)); i = j
    elif src.startswith('/*', i):
        j = src.find('*/', i) + 2
        out.append(re.sub(r'[^\n]', ' ', src[i:j])); i = j
    elif c == '"' or (c == "'" and not (i > 0 and (src[i-1].isalnum()))):
        q = c; j = i + 1
        while j < n and src[j] != q:
            j += 2 if src[j] == '\\' else 1
        j += 1
        out.append(q + ' ' * (j - i - 2) + q); i = j
    elif c == '#':
        # preprocessor line (with continuations)
        j = i
        while True:
            k = src.find('\n', j)
            k = n if k < 0 else k
            if src[k-1] == '\\':
                j = k + 1; continue
            break
        out.append(re.sub(r'[^\n]', ' ', src[i:k])); i = k
    else:
        out.append(c); i += 1
text = ''.join(out)
line_of = lambda pos: text.count('\n', 0, pos) + 1

# walk: namespaces are transparent; an item ends at ';' or '}' at item depth 0
items = []
ns_stack = []
toks = [(m.start(), m.end(), m.group()) for m in re.finditer(r'[A-Za-z_]\w*|\S', text)]
k = 0
while k < len(toks):
    s0, e0, t = toks[k]
    if t == '}' and ns_stack:
        ns_stack.pop(); k += 1; continue
    if t == ';':
        k += 1; continue
    if t == 'namespace':
        j = k + 1; nm = ''
        while toks[j][2] not in ('{', ';', '='):
            nm += toks[j][2]; j += 1
        if toks[j][2] == '{':
            ns_stack.append(nm or '<anon>'); k = j + 1; continue
    # an item
    depth = 0; j = k; is_type = None
    while j < len(toks):
        t2 = toks[j][2]
        if t2 in '{([':
            if t2 == '{' and depth == 0 and is_type is None:
                head = text[s0:toks[j][0]]
                is_type = bool(re.match(r'\s*(template\s*<.*>\s*)?(struct|class|union|enum)\b', head, re.S)) and '(' not in head.split('struct')[-1].split('class')[-1]
            depth += 1
        elif t2 in '})]':
            depth -= 1
            if depth == 0 and t2 == '}' and not is_type:
                # a function body, unless '=' initializer or a type: then wait for ';'
                head = text[s0:toks[j][1]]
                hb = head.split('{')[0]
                if '=' in hb and '(' not in hb.split('=')[0]:
                    pass
                else:
                    items.append((s0, toks[j][1], '/'.join(ns_stack))); break
        elif t2 == ';' and depth == 0:
            items.append((s0, toks[j][1], '/'.join(ns_stack))); break
        j += 1
    k = j + 1

KW = set('const constexpr static inline noexcept template typename class struct union enum return if else for while do '
         'switch case default break continue auto void bool int unsigned signed long short char double float using '
         'namespace operator sizeof alignof alignas decltype true false nullptr this new delete public private '
         'friend virtual explicit extern volatile mutable register thread_local static_assert typedef goto try catch '
         'throw consteval constinit requires concept co_await noreturn gnu always_inline noinline likely unlikely '
         'maybe_unused nodiscard fallthrough'.split())


def name_of(body):
    head = body.split('{')[0]
    m = re.match(r'\s*(?:template\s*<[^>]*(?:<[^>]*>[^>]*)*>\s*)?(struct|class|union|enum(?:\s+class)?)\s+(\w+)', head)
    if m:
        return m.group(2), 'type'
    m = re.match(r'\s*using\s+(\w+)\s*=', head)
    if m:
        return m.group(1), 'alias'
    m = re.match(r'\s*using\s+([\w:]+)\s*;', body)
    if m:
        return m.group(1).split(':')[-1], 'using'
    # function: identifier (possibly operator) before the first '(' that is not in a template arg list
    m = re.search(r'(operator\s*\S+|~?\w+)\s*\(', head)
    eq = head.find('=')
    if m and (eq < 0 or m.start() < eq):
        return m.group(1).replace(' ', ''), 'func'
    m = re.search(r'(\w+)\s*(?:\[[^\]]*\]\s*)*(?:=|\{|;)', body)
    if m:
        return m.group(1), 'var'
    return '?', '?'


recs = []
for s, e, ns in items:
    body = text[s:e]
    nm, kind = name_of(body)
    recs.append(dict(name=nm, kind=kind, start=line_of(s), end=line_of(e), ns=ns, s=s, e=e,
                     ids=set(re.findall(r'[A-Za-z_]\w*', body)) - KW))

names = collections.defaultdict(list)
for i, r in enumerate(recs):
    names[r['name']].append(i)

if '--items' in sys.argv or len(sys.argv) == 2:
    for r in recs:
        print(f"{r['start']:5d}-{r['end']:5d} {r['kind']:5s} {r['ns']:20s} {r['name']}")
if '--graph' in sys.argv:
    for r in recs:
        deps = sorted({d for d in r['ids'] if d in names and d != r['name']})
        print(f"{r['start']:5d} {r['name']}: {' '.join(deps)}")
if '--users' in sys.argv:
    users = collections.defaultdict(set)
    for r in recs:
        for d in r['ids']:
            if d in names and d != r['name']:
                users[d].add(f"{r['name']}@{r['start']}")
    for r in recs:
        print(f"{r['start']:5d} {r['ns']:12s} {r['name']} <- {' '.join(sorted(users[r['name']]))}")

if '--spans' in sys.argv:
    lines = src.split('\n')
    for r in recs:
        s = r['start']
        while s > 1 and lines[s - 2].lstrip().startswith('//'):
            s -= 1
        print(f"{s:5d} {r['start']:5d}-{r['end']:5d} {r['kind']:5s} {r['ns']:22s} {r['name']}")
