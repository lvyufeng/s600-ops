#!/usr/bin/env python3
"""Build ACU/VPU sync probe variants for the s600 TAE engine.

This script uses the self-hosted hybrid emitter (``kernels/tae/emit``) to
produce variants of ``tae_mm64_si8`` that differ only in the sequence of
CTL/VPU control instructions, so that the FLAG/SYNC/SYNC_REQ/SYNC_WAIT
semantics can be pinned down with board measurements.

It is a *research* helper (writes probe directories only); see
``docs/acu_isa.md`` for the field definitions it uses.

Usage:
    python3 tools/acu_probe.py --list
    python3 tools/acu_probe.py --variant base --out /tmp/probe/base
    python3 tools/acu_probe.py --all /tmp/probe
"""
import argparse
import base64
import copy
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'kernels', 'tae', 'emit'))

import hybrid_emit as HE            # noqa: E402
from acu_emit import EmittedKernel  # noqa: E402

# ---------------------------------------------------------------------------
# small instruction helpers (see docs/acu_isa.md)
# ---------------------------------------------------------------------------
S1 = [0x1, 0x4, 0x4000, 0x10000]
S2 = [0x100, 0x200, 0x1000000, 0x2000000]
S3 = [0x10, 0x20, 0x40, 0x100000]
S4 = [0x400, 0x800, 0x4000000, 0x8000000]

OP_FLAG = 0xFC000000      # CTL.FLAG: imm = event bit
OP_SYNC = 0xFC000000      # | arg (1/2/0x10/0x20)
OP_SYNC_REQ = 0xF840001D  # imm = seq
OP_SYNC_REQ_B = 0xF840201D
OP_SYNC_WAIT = 0xF8F00008


def flag_ops(bits):
    """CTL.FLAG writes for a set of event bits: [(imm, op), ...]"""
    return [(b, OP_FLAG) for b in bits]


def sync_ops(seq, kind=0):
    """The barrier candidate sequence.

    kind=0: fc0000<seq> imm=0x20000000 ; f840001d imm=seq ; f8f00008 imm=0
    kind=1: fc0000<seq><<4> imm=0x40000000 ; f840201d imm=seq ; f8f00008
    """
    if kind == 0:
        return [(0x20000000, OP_SYNC | seq),
                (seq, OP_SYNC_REQ),
                (0, OP_SYNC_WAIT)]
    return [(0x40000000, OP_SYNC | (seq << 4)),
            (seq, OP_SYNC_REQ_B),
            (0, OP_SYNC_WAIT)]


def vpu_call(blk, slot=0, ch=1):
    """4-instruction VPU dispatch for command block `blk` (dict with size/addr).

    Returns (ops, imms, toks) where toks maps instruction index -> [kind,target].
    """
    base = 0x10 if slot else 0x00
    hi = 0xF8C10000 | ((ch - 1) << 16)
    ops = [hi | base,
           hi | base | 1,
           hi | base | 3,
           hi | (0x40 | (base >> 4))]
    ctrl = 0x00010000 | (blk['size'] // 16)
    imms = [ctrl, HE.encode_token(0, blk['addr']), 1, 1]
    toks = {1: [0, blk['addr']]}
    return ops, imms, toks


# ---------------------------------------------------------------------------
# program plumbing
# ---------------------------------------------------------------------------
def _b64_u32(vals):
    return base64.b64encode(struct.pack('<%dI' % len(vals), *vals)).decode('ascii')


def load_prog(em, name):
    p = copy.deepcopy(em.model['programs'][name])
    ops = HE._u32s(p['acu_ops_b64'])
    imms = HE._u32s(p['acu_imms_b64'])
    toks = {int(k): list(v) for k, v in p.get('acu_tokens', {}).items()}
    return p, ops, imms, toks


def store_prog(p, ops, imms, toks):
    p['acu_ops_b64'] = _b64_u32(ops)
    p['acu_imms_b64'] = _b64_u32(imms)
    p['acu_tokens'] = {str(k): v for k, v in toks.items()}
    blob = bytearray(base64.b64decode(p['blob_b64']))
    struct.pack_into('<I', blob, 0x260, len(ops) * 8)   # ACU text bytes
    p['blob_b64'] = base64.b64encode(bytes(blob)).decode('ascii')
    p['relocs'] = None
    return p


def insert(ops, imms, toks, pos, seq, seq_toks=None):
    """Insert [(imm,op), ...] `seq` at instruction index `pos`.

    `seq_toks` maps an index *within* `seq` to a reloc token [kind,target];
    those tokens must be carried so the runtime patches the @VCMD4 words.
    """
    nops = [x[1] for x in seq]
    nimms = [x[0] for x in seq]
    n = len(seq)
    new_toks = {}
    for i, v in toks.items():
        new_toks[i + (n if i >= pos else 0)] = v
    if seq_toks:
        for k, v in seq_toks.items():
            new_toks[pos + k] = list(v)
    ops = ops[:pos] + nops + ops[pos:]
    imms = imms[:pos] + nimms + imms[pos:]
    return ops, imms, new_toks


def delete(ops, imms, toks, pos, count):
    """Delete `count` instructions at index `pos`."""
    new_toks = {}
    for i, v in toks.items():
        if pos <= i < pos + count:
            continue
        new_toks[i - count if i >= pos + count else i] = v
    ops = ops[:pos] + ops[pos + count:]
    imms = imms[:pos] + imms[pos + count:]
    return ops, imms, new_toks


def add_block(p, src_idx, new_addr):
    blk = copy.deepcopy(p['vpu_cmd'][src_idx])
    blk['addr'] = new_addr
    p['vpu_cmd'].append(blk)
    return blk


def _tok_shift(seq_toks, base_idx):
    return {base_idx + k: v for k, v in seq_toks.items()}


# ---------------------------------------------------------------------------
# variants
# ---------------------------------------------------------------------------
def variant_base(em):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    return store_prog(p, ops, imms, toks)


def _plus_calls(em, sep_seq, slot0=0, slot1=1, n_calls=2, ch=1):
    """Insert `n_calls` VPU calls before the final S4 flags, separated by
    `sep_seq` (a list of (imm,op) instructions)."""
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    end = len(ops) - 4              # index of the final S4 flag group
    assert [imms[i] for i in range(end, end + 4)] == S4, 'unexpected tail'
    seq = []
    seq_toks = {}
    for k in range(n_calls):
        blk = add_block(p, 3, 0xA9400 + 0x100 * k)
        slot = slot0 if (k % 2 == 0) else slot1
        c_ops, c_imms, c_toks = vpu_call(blk, slot=slot, ch=ch)
        base_i = len(seq)
        seq.extend(zip(c_imms, c_ops))
        for ti, tv in c_toks.items():
            seq_toks[base_i + ti] = tv
        if k != n_calls - 1:
            seq.extend(sep_seq)
    ops, imms, toks = insert(ops, imms, toks, end, seq, seq_toks)
    return store_prog(p, ops, imms, toks)


def variant_vpu1(em):
    return _plus_calls(em, [], n_calls=1)


def variant_vpu2_none(em):
    return _plus_calls(em, [], n_calls=2)


def variant_vpu2_s1(em):
    return _plus_calls(em, flag_ops(S1), n_calls=2)


def variant_vpu2_s2(em):
    return _plus_calls(em, flag_ops(S2), n_calls=2)


def variant_vpu2_sync1(em):
    return _plus_calls(em, sync_ops(1), n_calls=2)


def variant_vpu2_s1_sync1(em):
    return _plus_calls(em, flag_ops(S1) + sync_ops(1), n_calls=2)


def variant_vpu2_sync1_s1(em):
    return _plus_calls(em, sync_ops(1) + flag_ops(S1), n_calls=2)


def variant_vpu2_s4(em):
    return _plus_calls(em, flag_ops(S4), n_calls=2)


def variant_vpu2_s1_same_slot(em):
    # both calls on slot 0, S1 between
    return _plus_calls(em, flag_ops(S1), slot0=0, slot1=0, n_calls=2)


def variant_vpu2_s1_ch2(em):
    return _plus_calls(em, flag_ops(S1), n_calls=2, ch=2)


# --- second round: minimal separator / nop / deletion probes ---------------
def variant_vpu2_s3(em):
    return _plus_calls(em, flag_ops(S3), n_calls=2)


def variant_vpu2_flag1_b0(em):
    # a single FLAG write (bit 0, member of S1)
    return _plus_calls(em, [(0x1, OP_FLAG)], n_calls=2)


def variant_vpu2_flag1_b1(em):
    # a single FLAG write with a bit that never appears in the baseline
    return _plus_calls(em, [(0x2, OP_FLAG)], n_calls=2)


def variant_vpu2_nop4(em):
    # four "FLAG imm=0" (mask 0) writes: a pure timing nop?
    return _plus_calls(em, [(0, OP_FLAG)] * 4, n_calls=2)


def variant_vpu2_flag0(em):
    return _plus_calls(em, [(0, OP_FLAG)], n_calls=2)


def variant_nos4(em):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    ops, imms, toks = delete(ops, imms, toks, len(ops) - 4, 4)
    return store_prog(p, ops, imms, toks)


def _pad_before_s4(em, n):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    end = len(ops) - 4
    ops, imms, toks = insert(ops, imms, toks, end, [(0, OP_FLAG)] * n)
    return store_prog(p, ops, imms, toks)


def variant_nop1_end(em):
    return _pad_before_s4(em, 1)


def variant_nop2_end(em):
    return _pad_before_s4(em, 2)


def variant_nop3_end(em):
    return _pad_before_s4(em, 3)


def variant_nop4_end(em):
    return _pad_before_s4(em, 4)


def _calls_with_toks(p, n, first_block, addrs, slots, sep_seq, tail_seq=()):
    """Build (seq, seq_toks): n VPU calls separated by sep_seq."""
    seq, seq_toks = [], {}
    for k in range(n):
        if addrs and k < len(addrs):
            blk = add_block(p, first_block, addrs[k])
        else:
            blk = p['vpu_cmd'][first_block]
        c_ops, c_imms, c_toks = vpu_call(blk, slot=slots[k])
        base_i = len(seq)
        seq.extend(zip(c_imms, c_ops))
        for ti, tv in c_toks.items():
            seq_toks[base_i + ti] = tv
        if k != n - 1:
            seq.extend(sep_seq)
    seq.extend(tail_seq)
    return seq, seq_toks


def variant_vpu2_flag1_pad3(em):
    # 2 calls, one FLAG between, plus 3 FLAG(0) nops before S4 so total %4==0
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    end = len(ops) - 4
    seq, st = _calls_with_toks(p, 2, 3, [0xA9400, 0xA9500], [0, 1],
                               [(0x1, OP_FLAG)],
                               [(0, OP_FLAG)] * 3)
    ops, imms, toks = insert(ops, imms, toks, end, seq, st)
    return store_prog(p, ops, imms, toks)


def variant_vpu2_nop4_pad3(em):
    # 2 calls, 4 nops between, plus 3 nops before S4
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    end = len(ops) - 4
    seq, st = _calls_with_toks(p, 2, 3, [0xA9400, 0xA9500], [0, 1],
                               [(0, OP_FLAG)] * 4,
                               [(0, OP_FLAG)] * 3)
    ops, imms, toks = insert(ops, imms, toks, end, seq, st)
    return store_prog(p, ops, imms, toks)


def variant_nop1_patch(em):
    """nop1_end but the 8-byte word right after the ACU text is patched to
    a valid no-op (FLAG imm=0) instead of zero: tests whether the odd-length
    penalty is 'one extra word executed past the end'."""
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    end = len(ops) - 4
    ops, imms, toks = insert(ops, imms, toks, end, [(0, OP_FLAG)])
    p = store_prog(p, ops, imms, toks)
    # patch happens in the emitted image; stash the patch offset in a field
    p['_patch_after_text'] = True
    return p


def variant_vpu2_sync1_pad1(em):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    end = len(ops) - 4
    seq, st = _calls_with_toks(p, 2, 3, [0xA9400, 0xA9500], [0, 1],
                               sync_ops(1), [(0, OP_FLAG)])
    ops, imms, toks = insert(ops, imms, toks, end, seq, st)
    return store_prog(p, ops, imms, toks)


def variant_vpu2_none_same_slot(em):
    return _plus_calls(em, [], slot0=0, slot1=0, n_calls=2)


def variant_vpu2_none_same_block(em):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    end = len(ops) - 4
    # same block address for both calls: only one new block is added
    blk = add_block(p, 3, 0xA9400)
    seq, st = [], {}
    for k in range(2):
        c_ops, c_imms, c_toks = vpu_call(blk, slot=k)
        base_i = len(seq)
        seq.extend(zip(c_imms, c_ops))
        for ti, tv in c_toks.items():
            st[base_i + ti] = tv
    ops, imms, toks = insert(ops, imms, toks, end, seq, st)
    return store_prog(p, ops, imms, toks)


def _replace(em, pos, count, seq, seq_toks=None):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    ops, imms, toks = delete(ops, imms, toks, pos, count)
    # insert at the same position (after shifting); adjust if len differs
    ops, imms, toks = insert(ops, imms, toks, pos, seq, seq_toks)
    return store_prog(p, ops, imms, toks)


def variant_rep579_s2(em):
    return _replace(em, 579, 4, flag_ops(S2))


def variant_rep579_s3(em):
    return _replace(em, 579, 4, flag_ops(S3))


def variant_rep579_s4(em):
    return _replace(em, 579, 4, flag_ops(S4))


def variant_rep579_nop4(em):
    return _replace(em, 579, 4, [(0, OP_FLAG)] * 4)


def variant_rep579_b1(em):
    # replace S1 with a single bit-0 write + one FLAG(0) pad (keeps len even)
    return _replace(em, 579, 4, [(0x1, OP_FLAG), (0, OP_FLAG)])


def variant_rep579_b4(em):
    return _replace(em, 579, 4, [(0x4, OP_FLAG), (0, OP_FLAG)])


def variant_nosync_540_nop3(em):
    return _replace(em, 540, 3, [(0, OP_FLAG)] * 3)


def variant_nosync_540_pad1(em):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    ops, imms, toks = delete(ops, imms, toks, 540, 3)
    ops, imms, toks = insert(ops, imms, toks, 540, [(0, OP_FLAG)])
    return store_prog(p, ops, imms, toks)


def variant_nos1_615(em):
    return _delete_range(em, 615, 4)


def variant_nos1_694(em):
    return _delete_range(em, 694, 4)


def variant_nos1_1228(em):
    return _delete_range(em, 1228, 4)


def variant_swap_vpu1_s1(em):
    """Swap [VPU call #1][S1] at 575..582 to [S1][VPU call #1]"""
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    blk = p['vpu_cmd'][1]           # block 0xa8b00 (240B)
    c_ops, c_imms, c_toks = vpu_call(blk, slot=1)
    seq = flag_ops(S1) + list(zip(c_imms, c_ops))
    st = {4 + ti: tv for ti, tv in c_toks.items()}
    ops, imms, toks = delete(ops, imms, toks, 575, 8)
    ops, imms, toks = insert(ops, imms, toks, 575, seq, st)
    return store_prog(p, ops, imms, toks)


def variant_nos2_409(em):
    return _delete_range(em, 409, 4)


def variant_nos2_193(em):
    return _delete_range(em, 193, 4)


def variant_nos3_1156(em):
    return _delete_range(em, 1156, 4)


def variant_sync_early(em):
    """Insert a VPU sync triple (+1 FLAG(0) pad to keep length even) right
    after START: does a VPU wait at a point with no VPU work still cost time?"""
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    seq = sync_ops(1) + [(0, OP_FLAG)]
    ops, imms, toks = insert(ops, imms, toks, 1, seq)
    return store_prog(p, ops, imms, toks)


def _delete_range(em, pos, count):
    p, ops, imms, toks = load_prog(em, 'tae_mm64_si8')
    ops, imms, toks = delete(ops, imms, toks, pos, count)
    return store_prog(p, ops, imms, toks)


def variant_nos1_579(em):
    """Drop the S1 flags that follow VPU call #1 (mm64 idx 579..582)."""
    return _delete_range(em, 579, 4)


def variant_nosync_540(em):
    """Drop the SYNC triple at mm64 idx 540..542."""
    return _delete_range(em, 540, 3)


def variant_nos1_536(em):
    """Drop the S1 flags right before the SYNC triple (idx 536..539)."""
    return _delete_range(em, 536, 4)


VARIANTS = {
    'base': variant_base,
    'vpu1': variant_vpu1,
    'vpu2_none': variant_vpu2_none,
    'vpu2_s1': variant_vpu2_s1,
    'vpu2_s2': variant_vpu2_s2,
    'vpu2_sync1': variant_vpu2_sync1,
    'vpu2_s1_sync1': variant_vpu2_s1_sync1,
    'vpu2_sync1_s1': variant_vpu2_sync1_s1,
    'vpu2_s4': variant_vpu2_s4,
    'vpu2_s1_same_slot': variant_vpu2_s1_same_slot,
    'vpu2_s1_ch2': variant_vpu2_s1_ch2,
    'nos1_579': variant_nos1_579,
    'nosync_540': variant_nosync_540,
    'nos1_536': variant_nos1_536,
    'vpu2_s3': variant_vpu2_s3,
    'vpu2_flag1_b0': variant_vpu2_flag1_b0,
    'vpu2_flag1_b1': variant_vpu2_flag1_b1,
    'vpu2_flag0': variant_vpu2_flag0,
    'vpu2_nop4': variant_vpu2_nop4,
    'nos4': variant_nos4,
    'nop1_end': variant_nop1_end,
    'nop2_end': variant_nop2_end,
    'nop3_end': variant_nop3_end,
    'nop4_end': variant_nop4_end,
    'vpu2_flag1_pad3': variant_vpu2_flag1_pad3,
    'vpu2_nop4_pad3': variant_vpu2_nop4_pad3,
    'nop1_patch': variant_nop1_patch,
    'vpu2_sync1_pad1': variant_vpu2_sync1_pad1,
    'vpu2_none_same_slot': variant_vpu2_none_same_slot,
    'vpu2_none_same_block': variant_vpu2_none_same_block,
    'rep579_s2': variant_rep579_s2,
    'rep579_s3': variant_rep579_s3,
    'rep579_s4': variant_rep579_s4,
    'rep579_nop4': variant_rep579_nop4,
    'rep579_b1': variant_rep579_b1,
    'rep579_b4': variant_rep579_b4,
    'nosync_540_nop3': variant_nosync_540_nop3,
    'nosync_540_pad1': variant_nosync_540_pad1,
    'nos1_615': variant_nos1_615,
    'nos1_694': variant_nos1_694,
    'nos1_1228': variant_nos1_1228,
    'swap_vpu1_s1': variant_swap_vpu1_s1,
    'nos2_409': variant_nos2_409,
    'nos2_193': variant_nos2_193,
    'nos3_1156': variant_nos3_1156,
    'sync_early': variant_sync_early,
}


def build(em, variant, out_dir):
    p = VARIANTS[variant](em)
    name = 'tae_mm64_si8_' + variant
    patch_after = p.pop('_patch_after_text', False)
    em.model['programs'][name] = p
    k = em._emit_program(p, name)
    if patch_after:
        img = bytearray(k.image)
        end = k.layout['acu_off'] + k.layout['text_bytes']
        # write a valid no-op (FLAG imm=0) as the word right after the text
        struct.pack_into('<II', img, end, 0, OP_FLAG)
        k.image = bytes(img)
    k.name = name
    k.write(out_dir)
    return k


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--variant')
    ap.add_argument('--out')
    ap.add_argument('--all', metavar='OUTROOT')
    args = ap.parse_args(argv)
    em = HE.HybridEmitter()
    if args.list:
        for v in VARIANTS:
            print(v)
        return 0
    if args.all:
        for v in VARIANTS:
            k = build(em, v, os.path.join(args.all, v))
            print('%-20s image=%d text=%d vpu_blocks=%d' % (
                v, len(k.image), k.layout['text_bytes'], len(
                    em.model['programs']['tae_mm64_si8_' + v]['vpu_cmd'])))
        return 0
    if not args.variant:
        ap.error('--variant or --all required')
    out = args.out or os.path.join('/tmp/acu_probe', args.variant)
    k = build(em, args.variant, out)
    print('emitted %s -> %s (image=%d text=%d relocs=%d)' % (
        k.name, out, len(k.image), k.layout['text_bytes'], len(k.relocs)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
