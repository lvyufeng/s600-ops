#!/usr/bin/env python3
"""Patch an emitted Qwen-i8 ACU image for a larger M (candidate single-kernel
M scaling) and write a board-probe directory.

Motivation: the Qwen-i8 GEMM schedule is only captured for M=1 and M=16.
  * M=1 uses a reduced GEMV path (1 CFG setup, 1 FIN group);
  * M=16 is the GEMM path (2 CFG setups, 2 FIN groups, 4 TAE groups per
    N-tile body).
This tool takes the M=16 image (emitted by kernels/tae/emit) and rewrites the
M-dependent DIM fields with the candidate scaling rules, so the single-kernel
M>16 hypothesis can be tested on the board (the probe compares with CPU).

Candidate rules (derived from the M=1 -> M=16 delta and the mm-family MAC
field model, see docs/acu_isa.md 9.4/9.5):
  group 00400003 (load A, preamble):
      DIM0 = ((K/64)*(M/4) - 1) << 16 | (M/4 - 1)        [M>=16]
  group 00600003 (preamble):
      DIM0 = (2*(K/64) - 1) << 16 | (M/2 - 1)
      DIM2 = 0x00010000 | M
  group 00600003 (body, per N tile):
      DIM0 = (M/2 - 1) << 16 | (N_tile/8 - 1)
      DIM1 = M << 16 | 1
  group 12400003 (final MAC):
      DIM0 = (M-1) << 16 | (N_tile/16 - 1)
      DIM1 = (N_tile/32) << 16 | 1   (kept)
      DIM2 = (N_tile/16) << 16 | 1   (kept)

Also updates meta.txt (M / buffer sizes), spec.txt and the blob size fields
(0x0e0 = buf1 bytes, 0x1e8 = buf2 bytes).

Usage:
  python3 tools/acu_mprobe.py --src DIR --M 64 --out DIR2
  python3 tools/acu_mprobe.py --src DIR --M 64 --out DIR2 --no-patch   # control
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import acu_disasm as A  # noqa: E402


def load_dir(src):
    meta = A.parse_meta(os.path.join(src, 'meta.txt'))
    with open(os.path.join(src, 'image.bin'), 'rb') as f:
        image = bytearray(f.read())
    with open(os.path.join(src, 'blob.bin'), 'rb') as f:
        blob = bytearray(f.read())
    spec = open(os.path.join(src, 'spec.txt')).read() \
        if os.path.exists(os.path.join(src, 'spec.txt')) else ''
    return meta, image, blob, spec


def tae_groups(dec):
    """engine -> list of groups (each a dict slot -> Insn), in order."""
    by = {}
    for ins in dec:
        if ins.cls == 'tae' and ins.group is not None:
            by.setdefault(ins.engine, []).append(ins)
    groups = {}
    for eng, lst in by.items():
        gs = {}
        for ins in lst:
            gs.setdefault(ins.group, {})[ins.slot] = ins
        out = []
        for gid in sorted(gs):
            d = gs[gid]
            if len(d) == 8 and d[0].name == 'START':
                out.append(d)
        groups[eng] = out
    return groups


def plan_patches(groups, M, K):
    """Return {insn_index: new_imm} for the candidate M scaling."""
    patches = {}
    for eng, gs in groups.items():
        # preamble: first 00400003 and the following 00600003
        i = 0
        while i < len(gs) and gs[i][7].imm != 0x00400003:
            i += 1
        if i >= len(gs):
            continue
        g = gs[i]
        patches[g[2].idx] = (((K // 64) * (M // 4) - 1) << 16) | (M // 4 - 1)
        i += 1
        if i < len(gs) and gs[i][7].imm == 0x00600003:
            g = gs[i]
            patches[g[2].idx] = (((2 * (K // 64) - 1) << 16) |
                                 (M // 2 - 1))
            patches[g[5].idx] = 0x00010000 | M
            i += 1
        # bodies: 4 groups per N tile: 00011000, 00500003, 00600003, 12400003
        while i + 3 < len(gs):
            body = gs[i:i + 4]
            if [b[7].imm for b in body] != [0x00011000, 0x00500003,
                                            0x00600003, 0x12400003]:
                i += 1
                continue
            g6, gmac = body[2], body[3]
            n_tile = (gmac[2].imm & 0xFFFF) + 1
            n_tile *= 16
            patches[g6[2].idx] = ((M // 2 - 1) << 16) | (n_tile // 8 - 1)
            patches[g6[3].idx] = (M << 16) | 1
            patches[gmac[2].idx] = ((M - 1) << 16) | (n_tile // 16 - 1)
            i += 4
    return patches


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--M', type=int, required=True)
    ap.add_argument('--no-patch', action='store_true')
    ap.add_argument('--patch-setup', action='store_true',
                    help='also scale the setup-group F0/F3/F5 fields '
                         '(unverified guess; off by default)')
    args = ap.parse_args(argv)

    meta, image, blob, spec = load_dir(args.src)
    os.makedirs(args.out, exist_ok=True)
    acu, tb = meta['acu_off'], meta['text_bytes']
    K, N = meta['K'], meta['N']
    raw = []
    for off in range(0, tb - 7, 8):
        imm, op = struct.unpack_from('<II', image, acu + off)
        raw.append((imm, op))
    dec = A.disassemble(raw, acu)
    groups = tae_groups(dec)
    patches = {} if args.no_patch else plan_patches(groups, args.M, K)
    changed = 0
    for idx, val in patches.items():
        off = acu + idx * 8
        old = struct.unpack_from('<I', image, off)[0]
        if old != (val & 0xFFFFFFFF):
            struct.pack_into('<I', image, off, val & 0xFFFFFFFF)
            changed += 1
    # update meta: M and buffer sizes
    oldM = meta['M']
    if args.M != oldM:
        a_bytes = args.M * K
        c_bytes = args.M * N * 4
        text = open(os.path.join(args.src, 'meta.txt')).read()
        text = text.replace('M %d\n' % oldM, 'M %d\n' % args.M)
        text = text.replace('buf 1 %d ' % (oldM * K), 'buf 1 %d ' % a_bytes)
        text = text.replace('buf 2 %d ' % (oldM * N * 4), 'buf 2 %d ' % c_bytes)
        open(os.path.join(args.out, 'meta.txt'), 'w').write(text)
        # blob size fields: 0x0e0 = buf1.bytes, 0x1e8 = buf2.bytes
        struct.pack_into('<I', blob, 0x0e0, a_bytes)
        struct.pack_into('<I', blob, 0x1e8, c_bytes)
    else:
        open(os.path.join(args.out, 'meta.txt'), 'w').write(
            open(os.path.join(args.src, 'meta.txt')).read())
    if spec:
        s = spec.replace('buf 1 %d ' % (oldM * K), 'buf 1 %d ' % (args.M * K))
        s = s.replace('buf 2 %d ' % (oldM * N * 4),
                      'buf 2 %d ' % (args.M * N * 4))
        open(os.path.join(args.out, 'spec.txt'), 'w').write(s)
    open(os.path.join(args.out, 'image.bin'), 'wb').write(bytes(image))
    open(os.path.join(args.out, 'blob.bin'), 'wb').write(bytes(blob))
    print('M=%d -> %s : %d imm slots patched (of %d planned), %d groups'
          % (args.M, args.out, changed, len(patches), len(next(iter(groups.values())))
             if groups else 0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
