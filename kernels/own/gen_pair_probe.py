#!/usr/bin/env python3
"""Probe the 0x30022c00 / 0x30002c01 'pair' ops from p2_layernorm_f16 head."""
import os, sys, struct, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A

OUT = os.path.join(HERE, 'build', 'pair_probe')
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


# iota 0..127 per chunk of 128 f16 (4 chunks)
vals = [to_f16(i) for i in range(128)]
open(os.path.join(OUT, 'a.bin'), 'wb').write(b''.join(struct.pack('<H', v) for v in vals * 4))

body = []
# load v3c..v3f from A chunks (4 slots)
for s in range(4):
    body.append(A.ld(s, 0x3c + s, 1, 0x40 * s))
body += [A.nop(s) for s in range(8)]
# pair ops as in template (126..133 for v3c..v3f)
for i, r in enumerate(range(0x3c, 0x40)):
    b2 = 0x02 if i == 0 else 0x00
    body.append((0xc0110800 | r, 0x30000000 | (b2 << 16) | 0x2c00 | 0))
    body.append((0xc041e000 | r, 0x30002c01))
body += [A.nop(s) for s in range(8)]
# store v0, v1, v3c, v3d
body.append(A.st(0, 1, 0x00, 0x00))
body.append(A.st(1, 1, 0x01, 0x40))
body.append(A.st(2, 1, 0x3c, 0x80))
body.append(A.st(3, 1, 0x3d, 0xc0))
tpl = sk.words(sk.assemble(body))
k = A.build_kernel('bin256', tpl)
A.write_pack(os.path.join(OUT, 'pair.pack'), k)
open(os.path.join(OUT, 'packs.txt'), 'w').write('pair\n')
print('wrote pair probe body', len(body))
