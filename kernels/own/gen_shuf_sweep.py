#!/usr/bin/env python3
"""Generate packs to probe SHUFFLE_D16 up/idx/xor candidates (core 1-3)."""
import os, sys, struct, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A

OUT = os.path.join(HERE, 'build', 'sweep_shuf2')
os.makedirs(OUT, exist_ok=True)
sk = A.Skeleton('bin')


def to_f16(v):
    if v == 0:
        return 0
    e = 0
    f = float(v)
    while f >= 2.0:
        f /= 2.0
        e += 1
    while f < 1.0:
        f *= 2.0
        e -= 1
    return ((e + 15) << 10) | int(round((f - 1.0) * 1024))


vals = [to_f16(i) for i in range(128)]
open(os.path.join(OUT, 'a.bin'), 'wb').write(b''.join(struct.pack('<H', v) for v in vals * 4))


def make_body(cands):
    b = []
    for s in range(4):
        b.append(A.ld(s, 8 + s, 1, 0x40 * s))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        b.append(A.mov3(12 + s, 8 + s, 0))
    b += [A.nop(s) for s in range(4)]
    for s in range(4):
        c = cands[s]
        imm = ((c.get('imm3', 0x10) << 24) | (c.get('delta', 0x40) << 8) | (8 + s)) & 0xFFFFFFFF
        op = ((c.get('op', 0x3a000e00) & 0xFFFFFF00) | (12 + s)) & 0xFFFFFFFF
        b.append((imm, op))
    b += [A.nop(s) for s in range(8)]
    for s in range(4):
        b.append(A.st(s, 1, 12 + s, 0x40 * s))
    return b


def mkpack(name, cands):
    body = make_body(cands)
    tpl = sk.words(sk.assemble(body))
    k = A.build_kernel('bin256', tpl)
    A.write_pack(os.path.join(OUT, name + '.pack'), k)
    return name


def cand(**kw):
    d = dict(op=0x3a000e00, imm3=0x10, delta=0x40)
    d.update(kw)
    return d


packs = []
meta = {}
packs.append(mkpack('ctl_dn', [cand() for _ in range(4)]))
meta['ctl_dn'] = ['dn'] * 4


def group(prefix, items):
    for i in range(0, len(items), 4):
        g = items[i:i + 4]
        while len(g) < 4:
            g.append(g[-1])
        nm = '%s%02d' % (prefix, i // 4)
        packs.append(mkpack(nm, [cand(**kw) for _, kw in g]))
        meta[nm] = [l for l, _ in g]


negs = [('neg_c0', dict(delta=0xFFC0)), ('neg_80', dict(delta=0xFF80)),
        ('neg_00', dict(delta=0xFF00)), ('neg_fe', dict(delta=0xFE00)),
        ('neg_f0', dict(delta=0xF000)), ('neg_80b', dict(delta=0x8000)),
        ('neg_ff', dict(delta=0xFFFF)), ('neg_f0b', dict(delta=0xFFF0)),
        ('neg_40', dict(delta=0xFF40)), ('neg_04', dict(delta=0xFF04)),
        ('neg_10', dict(delta=0xFF10)), ('neg_20', dict(delta=0xFF20))]
group('N', negs)

b1s = [('b6e', 0x6e), ('b7e', 0x7e), ('b9e', 0x9e), ('bbe', 0xbe), ('bde', 0xde), ('bfe', 0xfe),
       ('b3e', 0x3e), ('b1e2', 0x1e), ('b0e2', 0x0e), ('b2e2', 0x2e), ('b4e2', 0x4e), ('b8e2', 0x8e)]
group('O', [(l, dict(op=(0x3a << 24) | (b << 8))) for l, b in b1s])

b2s = [('b2_10', 0x10), ('b2_20', 0x20), ('b2_40', 0x40), ('b2_80', 0x80),
       ('b2_02', 0x02), ('b2_06', 0x06), ('b2_0a', 0x0a), ('b2_0e', 0x0e)]
group('P', [(l, dict(op=(0x3a << 24) | (b << 16) | 0x0e00)) for l, b in b2s])

open(os.path.join(OUT, 'packs.txt'), 'w').write('\n'.join(packs) + '\n')
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
print(packs)
