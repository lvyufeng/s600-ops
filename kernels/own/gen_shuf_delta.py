#!/usr/bin/env python3
"""Probe SHUFFLE delta semantics: find up-shift/broadcast and clamp model."""
import os, sys, struct, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A

OUT = os.path.join(HERE, 'build', 'sweep_shuf3')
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


BASE = 100
vals = [to_f16(BASE + i) for i in range(128)]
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


def mkpack(name, deltas, op=0x3a000e00):
    cands = [dict(delta=d, op=op) for d in deltas]
    body = make_body(cands)
    tpl = sk.words(sk.assemble(body))
    k = A.build_kernel('bin256', tpl)
    A.write_pack(os.path.join(OUT, name + '.pack'), k)
    return name


packs = []
meta = {}
# delta = s*8 for s = 0,1,2,3,4,8,16,24,30,31,32,33,48,56,62,63  and some extras
deltas = [0, 8, 16, 24, 32, 64, 128, 0x100, 0x1F0, 0x1F8, 0x200, 0x208, 0x3F8, 0x400, 0x408, 0x7F8,
          0xFF00, 0xFFC0, 0xFFF0, 0xFFF8, 0xFFFE, 0xFFFF, 0x8000, 0x7FFF,
          0xFF04, 0xFF10, 0xFF20, 0xFF40, 0xFF80, 0xFE00, 0xF000, 0xF800,
          0x0FF0, 0x0FF8, 0x1000, 0x1008, 0x1FF8, 0x2000, 0x3FF8, 0x4000]
for i in range(0, len(deltas), 4):
    g = deltas[i:i + 4]
    while len(g) < 4:
        g.append(g[-1])
    nm = 'D%02d' % (i // 4)
    packs.append(mkpack(nm, g))
    meta[nm] = ['%04x' % d for d in g]

open(os.path.join(OUT, 'packs.txt'), 'w').write('\n'.join(packs) + '\n')
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=1)
print(packs)
