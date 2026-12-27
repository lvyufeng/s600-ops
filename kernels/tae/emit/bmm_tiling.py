#!/usr/bin/env python3
"""24-slot GQA prefill bmm model (8 KV heads x 3 hi/lo terms).

The captured bmm48 TAE programs (ir_bmm/bmm48_m16_k*.ir) compute 48 batch
slots: slot 3h+t is A/B/C slot (h in 0..15, t in 0..2 hi/lo terms).

The ACU program is a straight-line, fully unrolled sequence of "batch
chunks".  Each chunk has:
  * one **A setup group** (`setup` engine, F0 encodes the chunk byte size
    as (F0+1)*0x80) that copies `nA = chunk_bytes / (M*K)` consecutive A
    slots from DDR into local SRAM; the group's `CMD` (reg 0x55/0xd5 sub0
    arg 0x22) is the DDR byte offset / 0x20;
  * one **B setup group** (same encoding) copying `nB = chunk_bytes /
    (K*N)` consecutive B slots; its `CMD` is the B offset / 0x20;
  * one or more FIN groups writing the C chunk; FIN CMD is C offset / 0x20.

Per shape:
  QK (M=16,K=128,N=64): A slot 0x800, B slot 0x2000, C slot 0x1000.
      A chunks: 24 x 2 slots (0x1000), CMD 0x80*k (k=0..23)
      B chunks: 24 x 2 slots (0x4000), CMD 0x200*k (k=0..23)
      C FIN  : 24 groups x 2 slots (0x2000), CMD 0x100*k
  PV (M=16,K=64,N=128): A slot 0x400, B slot 0x2000, C slot 0x2000.
      A chunks: 8 x 6 slots (0x1800), CMD 0xc0*k (k=0..7)
      B chunks: 48 x 1 slot (0x2000), CMD 0x100*k (k=0..47)
      C FIN  : 48 groups x 1 slot (0x2000), CMD 0x100*k

GQA 8-head packing: head h uses KV head g = h//2, so B only needs 24 slots
(8 KV heads x 3 terms): B24[q] = (g=q//3, t=q%3), B24 size = 24*K*N.

For PV each B chunk is one slot: retarget chunk k to B slot b(k) =
3*(k//6)+k%3.  A/C layouts stay in logical order slot=3h+t.

For QK each B chunk is two *consecutive* slots, so the two logical slots
paired in a chunk must map to an adjacent pair (q, q+1).  With logical order
s=3h+t the pairs are triangles {3g,3g+1,3g+2} which cannot be embedded as
adjacent pairs of a 24-slot line.  We therefore permute the A/C slot order
for QK:
    new slot n (0..47) -> (h,t):
        j = n//4; q = 2*j + (n%2); L = (n//2)%2
        g = q//3; t = q%3; h = 2*g + L
    so new slots (4j, 4j+1) use B (2j, 2j+1) and (4j+2, 4j+3) use
    (2j, 2j+1) again.  Chunk c (new slots 2c, 2c+1) therefore reads B pair
    starting at slot 2*(c//2), i.e. CMD = 0x200*(c//2), where c is the
    chunk's original index k (old CMD = 0x200*k).
    A/C host buffers are packed/unpacked in this new order.

The program text length, instruction count and all non-B fields are
unchanged, so device time is unchanged; only host->device B upload shrinks
(QK 393,216 -> 196,608 B, PV same; total per launch -40% / -44.5%).
The blob's B-size field at 0x138 is updated to 24*K*N.

Usage:
  python3 kernels/tae/emit/bmm_tiling.py --list
  python3 kernels/tae/emit/bmm_tiling.py --shape qk --mode gqa24 --out-dir DIR
  python3 kernels/tae/emit/bmm_tiling.py --emit-c [--check]
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'kernels', 'tae'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import gen_tae  # noqa: E402
import acu_disasm as A  # noqa: E402

IR_DIR = os.path.join(ROOT, 'kernels', 'tae', 'ir_bmm')
SHAPES = {
    'qk': dict(ir='bmm48_m16_k128_n64', M=16, K=128, N=64),
    'pv': dict(ir='bmm48_m16_k64_n128', M=16, K=64, N=128),
    # compact variants: reuse the captured M=1 IR (C/A have no 16-row padding)
    'qk_compact': dict(ir='bmm48_m1_k128_n64', M=1, K=128, N=64),
    'pv_compact': dict(ir='bmm48_m1_k64_n128', M=1, K=64, N=128),
}
COMPACT_KINDS = {'qk_compact': 'qk', 'pv_compact': 'pv'}
LOW_LEN = 0x0A0000
CMD_STRIDE_BYTES = 0x20  # setup CMD immediates are DDR byte offsets / 32


def _setup_ops(dec):
    """Return one entry per setup CMD (one per 10-slot half): idx, F0, CMD, ADDR.

    The bank1 half of a setup group can be separated from its CMD by a long
    init run, and the disassembler names its START as INIT, so locate the
    setup ops by their CMD (reg 0x55/0xd5, sub 0, arg 0x22) and scan back a
    short window for the group's ADDR/F0.
    """
    out = []
    for i, x in enumerate(dec):
        reg = (x.op >> 20) & 0xff
        sub = (x.op >> 16) & 0xf
        arg = x.op & 0xffff
        if reg not in (0x55, 0xd5) or sub != 0 or arg != 0x22:
            continue
        h = dict(idx=i, f0=None, cmd=x.imm, adr=None)
        for j in range(max(0, i - 12), i):
            y = dec[j]
            r = (y.op >> 20) & 0xff
            s = (y.op >> 16) & 0xf
            if r in (0x10, 0x90) and s == 0:
                h['f0'] = y.imm
            elif r in (0x01, 0x81) and s in (5, 7):
                h['adr'] = y.imm
        out.append(h)
    return out


class BmmModel:
    def __init__(self, kind, compact=False):
        if compact:
            kind = kind + '_compact'
        self.compact = bool(compact)
        self.kind = COMPACT_KINDS.get(kind, kind)
        spec = SHAPES[kind]
        self.name48 = spec['ir']
        self.ir_path = os.path.join(IR_DIR, self.name48 + '.ir')
        self.M, self.K, self.N = spec['M'], spec['K'], spec['N']
        self.A_slot = self.M * self.K
        self.B_slot = self.K * self.N
        self.C_slot = self.M * self.N * 4
        self.total_A = 48 * self.A_slot
        self.total_B = 48 * self.B_slot
        self.total_C = 48 * self.C_slot
        self.ir = gen_tae.parse_ir(self.ir_path)
        self.dec = A.disassemble(A.parse_ir(self.ir_path).insns, 0)
        assert len(self.dec) == len(self.ir['acu_text']['ins'])
        # collect setup ops with chunk size
        ops = _setup_ops(self.dec)
        self.setup_ops = []
        for h in ops:
            if h['f0'] is None or h['cmd'] is None:
                continue
            chunk = (h['f0'] + 1) * 0x80
            self.setup_ops.append(dict(idx=h['idx'], f0=h['f0'],
                                       cmd=h['cmd'], chunk=chunk,
                                       adr=h['adr']))
        # cluster by chunk size and classify A / B / other
        self.chunks = {}
        for op in self.setup_ops:
            self.chunks.setdefault(op['chunk'], []).append(op)
        self.kind_of_chunk = {}
        self.A_chunk = self.B_chunk = None
        for chunk, lst in sorted(self.chunks.items()):
            n = len(lst)
            if n * chunk == self.total_A:
                self.kind_of_chunk[chunk] = 'A'
                self.A_chunk = chunk
            elif n * chunk == self.total_B:
                self.kind_of_chunk[chunk] = 'B'
                self.B_chunk = chunk
            else:
                self.kind_of_chunk[chunk] = 'other'
        assert self.A_chunk is not None and self.B_chunk is not None, \
            'cannot classify setup chunks: %r' % (
                {k: len(v) for k, v in self.chunks.items()},)
        # validate CMD sequences (logical order)
        for chunk, kind in self.kind_of_chunk.items():
            lst = self.chunks[chunk]
            step = chunk // CMD_STRIDE_BYTES
            cmds = sorted(o['cmd'] for o in lst)
            exp = [i * step for i in range(len(lst))]
            assert cmds == exp, '%s %s CMD mismatch' % (self.name48, kind)
        self.B_setup = sorted(self.chunks[self.B_chunk],
                              key=lambda o: o['cmd'])
        self.A_setup = sorted(self.chunks[self.A_chunk],
                              key=lambda o: o['cmd'])
        self.nB_chunk_slots = self.B_chunk // self.B_slot
        self.nA_chunk_slots = self.A_chunk // self.A_slot
        assert self.nB_chunk_slots in (1, 2)
        assert self.nA_chunk_slots * len(self.A_setup) == 48
        # FIN chunks (C): CMD imm 0x100*k, C slot = C_chunk / n_fin_slots
        fin = []
        for i, (imm0, op) in enumerate(self.ir['acu_text']['ins']):
            imm = gen_tae.resolve(imm0, self.ir) & 0xffffffff
            op = op & 0xffffffff
            reg = (op >> 20) & 0xff
            sub = (op >> 16) & 0xf
            arg = op & 0xffff
            if reg in (0x55, 0xd5) and sub == 4 and arg == 0x4022:
                fin.append((i, imm))
        self.fin = fin
        self.fin_cmd_step = self.total_C // (len(fin) * CMD_STRIDE_BYTES)
        self.n_fin_slots = 48 // len(fin)
        assert 48 % len(fin) == 0
        assert [v for _, v in fin] == [i * self.fin_cmd_step
                                       for i in range(len(fin))]

    # ---- slot maps ----
    def bslot(self, h, t):
        return 3 * (h // 2) + t

    def qk_map(self, n):
        """new A/C slot n -> (h, t); see module docstring."""
        j = n // 4
        q = 2 * j + (n % 2)
        L = (n // 2) % 2
        g, t = divmod(q, 3)
        return 2 * g + L, t

    def identity_map(self, n):
        return divmod(n, 3)

    def ac_map(self):
        if self.kind == 'qk':
            return [self.qk_map(n) for n in range(48)]
        return [self.identity_map(n) for n in range(48)]

    def bmap(self):
        # B24 slot q -> (kv head g, term t)
        return [divmod(q, 3) for q in range(24)]

    def check_perm(self):
        m = self.ac_map()
        assert sorted(m) == [(h, t) for h in range(16) for t in range(3)]
        # verify chunk pair consistency
        c = 0
        for o in self.B_setup:
            k = o['cmd'] // (self.B_chunk // CMD_STRIDE_BYTES)
            if self.kind == 'qk':
                # new chunk c -> B pair? new slot 2c/2c+1 -> q == 2*(c//2)
                q = 2 * (c // 2)
                assert self.bslot(*m[2 * c]) == q
                assert self.bslot(*m[2 * c + 1]) == q + 1
                assert k == c
            else:
                assert self.bslot(*m[c]) == 3 * (c // 6) + c % 3
                assert k == c
            c += 1
        assert c == len(self.B_setup)

    # ---- device-int8 (1-term / 2-term) layouts ----
    # Physical head permutation for QK A/C: pair Q heads of adjacent KV
    # heads so each chunk's two slots may share one adjacent B pair.
    QK_PERM = [0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15]

    def i8_layout(self, terms):
        """Return dict describing physical buffers and chunk CMD tables.

        terms=2: 3-product hi/lo (o0=Qh*Kh, o1=Qh*Kl, o2=Ql*Kh)
        terms=1: single int8 product

        Compact variants (self.compact) use the captured M=1 IR, so the
        physical A/C slots are M=1 (K int8 / N f32 per slot) and C/A have no
        16-row padding.  All chunk CMDs are derived from the slot sizes, so
        the same logical mapping applies to M=16 and compact M=1.
        """
        assert terms in (1, 2)
        assert not (self.compact and terms != 2), \
            'compact kernels are 2-term only'
        if self.compact and terms == 1:
            raise ValueError('compact kernels are 2-term only')
        d = dict(kind=self.kind, terms=terms, M=self.M, K=self.K, N=self.N,
                 compact=self.compact, A_chunks=[], B_chunks=[], C_chunks=[])
        # all CMD immediates are DDR byte offsets / 32
        a_chunk = self.A_chunk // CMD_STRIDE_BYTES       # QK: 2 slots
        b_chunk = self.B_chunk // CMD_STRIDE_BYTES       # QK/PV: 2/1 slots
        b_slot = self.B_slot // CMD_STRIDE_BYTES
        a_slot = self.A_slot // CMD_STRIDE_BYTES
        c_slot = self.C_slot // CMD_STRIDE_BYTES
        c_chunk = self.fin_cmd_step                      # FIN chunk bytes/32
        if self.kind == 'qk':
            if terms == 2:
                a_term = 16 * a_slot                     # 16 heads = 16 slots
                b_term = 8 * b_slot                      # 8 KV heads
                c_term = 16 * c_slot
                for c in range(24):
                    i, r = divmod(c, 3)
                    j = i // 2
                    a = a_chunk * i if r < 2 else a_term + a_chunk * i
                    b = b_term + b_chunk * j if r == 1 else b_chunk * j
                    cc = c_term * r + c_chunk * i
                    d['A_chunks'].append(a)
                    d['B_chunks'].append(b)
                    d['C_chunks'].append(cc)
                d.update(A_slots=32, B_slots=16, C_slots=48,
                         A_bytes=32 * self.A_slot,
                         B_bytes=16 * self.B_slot,
                         C_bytes=48 * self.C_slot)
                d['c_map'] = [[t * 16 + self.QK_PERM.index(h)
                               for t in range(3)] for h in range(16)]
            else:
                for c in range(24):
                    i, r = divmod(c, 3)
                    j = i // 2
                    d['A_chunks'].append(a_chunk * i)
                    d['B_chunks'].append(b_chunk * j)
                    d['C_chunks'].append(c_chunk * i)
                d.update(A_slots=16, B_slots=8, C_slots=16,
                         A_bytes=16 * self.A_slot,
                         B_bytes=8 * self.B_slot,
                         C_bytes=16 * self.C_slot)
                d['c_map'] = [[self.QK_PERM.index(h)] for h in range(16)]
            d['perm'] = list(self.QK_PERM)
            d['ac_map'] = None
        elif self.compact:
            # PV compact (M=1 IR, 2-term only):
            #   A chunks: 4 x 12 slots; B chunks: 24 x 2 slots;
            #   FIN chunks: 24 x 2 slots (C compact [48][N] f32).
            # Since a B chunk loads TWO consecutive physical B slots, the
            # 16-slot (Vh,Vl) x 8 GQA layout of the M=16 kernel cannot be
            # addressed in pairs.  We therefore use a 24-slot physical B
            # layout, 3 slots per KV head: [Vh, Vh, Vl], and pair the 48
            # logical products (h,t) into 24 C/A slot pairs per KV head:
            #   p=0: (2g,t2),(2g+1,t2)  -> B pair (Vh,Vh)  [slot 3g]
            #   p=1: (2g,t0),(2g,t1)    -> B pair (Vh,Vl)  [slot 3g+1]
            #   p=2: (2g+1,t0),(2g+1,t1)-> B pair (Vh,Vl)  [slot 3g+1]
            # A and C host buffers are packed in this physical slot order.
            if terms != 2:
                raise ValueError('compact PV is 2-term only')
            perm = []           # physical slot -> (h,t)
            c_map = [[-1] * 3 for _ in range(16)]
            for g in range(8):
                h0, h1 = 2 * g, 2 * g + 1
                pairs = [((h0, 2), (h1, 2)),
                         ((h0, 0), (h0, 1)),
                         ((h1, 0), (h1, 1))]
                for p, (lt0, lt1) in enumerate(pairs):
                    for lt in (lt0, lt1):
                        phys_slot = len(perm)
                        perm.append(lt)
                        c_map[lt[0]][lt[1]] = phys_slot
            assert len(perm) == 48 and all(-1 not in r for r in c_map)
            for c in range(len(self.A_setup)):
                d['A_chunks'].append(a_chunk * c)
            for c in range(24):
                g, p = divmod(c, 3)
                start_slot = 3 * g + (0 if p == 0 else 1)
                d['B_chunks'].append(b_slot * start_slot)
                d['C_chunks'].append(c_chunk * c)
            d.update(A_slots=48, B_slots=24, C_slots=48,
                     A_bytes=48 * self.A_slot,
                     B_bytes=24 * self.B_slot,
                     C_bytes=48 * self.C_slot,
                     pv_compact_perm=perm)
            d['c_map'] = c_map
            d['perm'] = list(range(16))
            d['ac_map'] = None
        else:
            # PV: M=16 has A chunks 8x6 slots; B chunks 48x1 slot;
            # FIN chunks 48x1 slot.
            for c in range(len(self.A_setup)):
                d['A_chunks'].append(a_chunk * c)
            for s in range(48):
                h, t = divmod(s, 3)
                g = h // 2
                if terms == 2:
                    phys = (8 + g) if t == 1 else g
                    d['B_chunks'].append(b_slot * phys)
                    d['C_chunks'].append(c_slot * s)
                else:
                    d['B_chunks'].append(b_slot * g)
                    d['C_chunks'].append(c_slot * (s // 3))
            if terms == 2:
                d.update(A_slots=48, B_slots=16, C_slots=48,
                         A_bytes=48 * self.A_slot,
                         B_bytes=16 * self.B_slot,
                         C_bytes=48 * self.C_slot)
                d['c_map'] = [[s + t for t in range(3)]
                              for s in range(0, 48, 3)]
            else:
                d.update(A_slots=48, B_slots=8, C_slots=16,
                         A_bytes=48 * self.A_slot,
                         B_bytes=8 * self.B_slot,
                         C_bytes=16 * self.C_slot)
                d['c_map'] = [[h] for h in range(16)]
            d['perm'] = list(range(16))
            d['ac_map'] = None
        assert len(d['A_chunks']) == len(self.A_setup), \
            'A chunk count %d vs %d' % (len(d['A_chunks']),
                                        len(self.A_setup))
        assert len(d['B_chunks']) == len(self.B_setup), \
            'B chunk count %d vs %d' % (len(d['B_chunks']),
                                        len(self.B_setup))
        assert len(d['C_chunks']) == len(self.fin), \
            'C chunk count %d vs %d' % (len(d['C_chunks']), len(self.fin))
        # sanity: all offsets inside the physical buffer
        for arr, stride, total in (
                (d['A_chunks'], self.A_chunk, d['A_bytes']),
                (d['B_chunks'], self.B_chunk, d['B_bytes']),
                (d['C_chunks'], self.C_slot * self.n_fin_slots, d['C_bytes'])):
            for cmd in arr:
                assert cmd * CMD_STRIDE_BYTES + stride <= total, \
                    '%s chunk 0x%x outside %d' % (self.kind, cmd, total)
        return d

    def i8_kernel_name(self, terms):
        if self.compact:
            return ('tae_bmm_i8_%dterm_%s_compact_m1_k%d_n%d'
                    % (terms, self.kind, self.K, self.N))
        return ('tae_bmm_i8_%dterm_%s_m16_k%d_n%d'
                % (terms, self.kind, self.K, self.N))

    # ---- patch / emit ----
    def build(self, mode='gqa24'):
        """Return (ir_dict, patches, ops) for mode 'base'/'gqa24'."""
        if mode not in ('base', 'gqa24', 'i8_1term', 'i8_2term',
                        'i8_2term_compact'):
            raise ValueError(mode)
        ir = self.ir
        ins = [[gen_tae.resolve(imm, ir) & 0xffffffff, op & 0xffffffff]
               for imm, op in ir['acu_text']['ins']]
        blob = bytearray(ir['blob'])
        if mode == 'base':
            return ir, ins, blob
        if mode in ('i8_1term', 'i8_2term', 'i8_2term_compact'):
            terms = 1 if mode == 'i8_1term' else 2
            lay = self.i8_layout(terms)
            for o, cmd in zip(self.A_setup, lay['A_chunks']):
                ins[o['idx']][0] = cmd
            for o, cmd in zip(self.B_setup, lay['B_chunks']):
                ins[o['idx']][0] = cmd
            for (idx, _old), cmd in zip(self.fin, lay['C_chunks']):
                ins[idx][0] = cmd
            # blob size fields: A@0xe0, B@0x138, C@0x1e8
            assert struct.unpack_from('<I', blob, 0xe0)[0] == \
                self.total_A, '%s A size field mismatch' % self.name48
            assert struct.unpack_from('<I', blob, 0x138)[0] == \
                self.total_B, '%s B size field mismatch' % self.name48
            assert struct.unpack_from('<I', blob, 0x1e8)[0] == \
                self.total_C, '%s C size field mismatch' % self.name48
            struct.pack_into('<I', blob, 0xe0, lay['A_bytes'])
            struct.pack_into('<I', blob, 0x138, lay['B_bytes'])
            struct.pack_into('<I', blob, 0x1e8, lay['C_bytes'])
            self._i8_layout = lay
            return ir, ins, blob
        self.check_perm()
        for o in self.B_setup:
            k = o['cmd'] // (self.B_chunk // CMD_STRIDE_BYTES)
            if self.kind == 'qk':
                new = (self.B_chunk // CMD_STRIDE_BYTES) * (k // 2)
            else:
                b = 3 * (k // 6) + k % 3
                new = (self.B_chunk // CMD_STRIDE_BYTES) * b
            ins[o['idx']][0] = new
        # blob: B total size at 0x138 (buf0).  Validate the old value.
        assert struct.unpack_from('<I', blob, 0x138)[0] == self.total_B
        struct.pack_into('<I', blob, 0x138, 24 * self.B_slot)
        return ir, ins, blob

    def build_image(self, ins, blob):
        ir = dict(self.ir)
        ir['acu_text'] = dict(ir['acu_text'])
        ir['acu_text']['ins'] = [('%08x' % (imm & 0xffffffff), op)
                                 for imm, op in ins]
        ir['blob'] = bytes(blob)
        # gen_tae.build_image fills quantInfo at rodata.addr from ro['q']
        # ([0,1,1,0] for the bmm IRs); the emitted C file fills the same
        # pattern at init after zeroing rodata, so both paths agree.
        return bytes(gen_tae.build_image(ir, bytes(LOW_LEN)))

    def write_dir(self, out, mode='gqa24', buf_sizes=None):
        ir, ins, blob = self.build(mode)
        img = self.build_image(ins, blob)
        sizes = self.buf_sizes(mode)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'image.bin'), 'wb') as f:
            f.write(img)
        with open(os.path.join(out, 'blob.bin'), 'wb') as f:
            f.write(bytes(blob))
        if mode in ('i8_1term', 'i8_2term', 'i8_2term_compact'):
            name = self.i8_kernel_name(
                1 if mode == 'i8_1term' else 2)
        else:
            name = ('tae_bmm48_' if mode == 'base' else 'tae_bmm24_') + \
                ('m16_k128_n64' if self.kind == 'qk' else 'm16_k64_n128')
        with open(os.path.join(out, 'meta.txt'), 'w') as f:
            f.write('name %s\n' % name)
            f.write('kind %s\n' % self.kind)
            f.write('mode %s\n' % mode)
            f.write('M %d\n' % self.M)
            f.write('K %d\n' % self.K)
            f.write('N %d\n' % self.N)
            f.write('image_len %d\n' % len(img))
            f.write('blob_len %d\n' % len(blob))
            f.write('ro_off %d\n' % ir['rodata']['addr'])
            f.write('acu_off %d\n' % ir['acu_text']['addr'])
            f.write('text_bytes %d\n' % (len(ir['acu_text']['ins']) * 8))
            bufs = [(idx, sizes.get(idx, sz), usage)
                    for idx, sz, usage in ir['bufs']]
            f.write('nbufs %d\n' % len(bufs))
            for idx, sz, usage in bufs:
                f.write('buf %d %d %d\n' % (idx, sz, usage))
            f.write('npatches %d\n' % len(ir['patches']))
            for kind, off, buf, delta in ir['patches']:
                f.write('patch %d %d %d %d\n' % (kind, off, buf, delta))
            rel = gen_tae.relocs_from_ir(ir)
            f.write('nrelocs %d\n' % len(rel))
            for off, k in rel:
                f.write('reloc %d %d\n' % (off, k))
        return name, len(img), len(blob)

    def buf_sizes(self, mode):
        if mode in ('i8_1term', 'i8_2term', 'i8_2term_compact'):
            terms = 1 if mode == 'i8_1term' else 2
            lay = self.i8_layout(terms)
            return {0: lay['B_bytes'], 1: lay['A_bytes'],
                    2: lay['C_bytes']}
        return {0: (self.total_B if mode == 'base' else 24 * self.B_slot),
                1: self.total_A, 2: self.total_C}


def model_json():
    out = {'note': '24-slot GQA bmm model: A/C 48 logical slots, B 24 slots',
           'cmd_stride_bytes': CMD_STRIDE_BYTES, 'shapes': {}}
    for kind in ('qk', 'pv'):
        m = BmmModel(kind)
        m.check_perm()
        bpatches = []
        for o in m.B_setup:
            k = o['cmd'] // (m.B_chunk // CMD_STRIDE_BYTES)
            if kind == 'qk':
                new = (m.B_chunk // CMD_STRIDE_BYTES) * (k // 2)
                base_slot = 2 * (k // 2)
            else:
                b = 3 * (k // 6) + k % 3
                new = (m.B_chunk // CMD_STRIDE_BYTES) * b
                base_slot = b
            bpatches.append(dict(insn_idx=o['idx'], old_cmd=o['cmd'],
                                 new_cmd=new, base_b_slot=base_slot))
        out['shapes'][kind] = dict(
            kernel='tae_bmm24_m16_k128_n64' if kind == 'qk'
                   else 'tae_bmm24_m16_k64_n128',
            M=m.M, K=m.K, N=m.N,
            A_slot_bytes=m.A_slot, B_slot_bytes=m.B_slot,
            C_slot_bytes=m.C_slot,
            A_chunk_bytes=m.A_chunk, B_chunk_bytes=m.B_chunk,
            A_chunk_slots=m.nA_chunk_slots,
            B_chunk_slots=m.nB_chunk_slots,
            n_fin=len(m.fin), fin_cmd_step=m.fin_cmd_step,
            A_buf_bytes=48 * m.A_slot,
            B_buf_bytes=24 * m.B_slot,
            C_buf_bytes=48 * m.C_slot,
            blob_B_size_off=0x138,
            blob_B_size_old=m.total_B,
            blob_B_size_new=24 * m.B_slot,
            B_patches=bpatches,
            ac_map=[list(x) for x in m.ac_map()],
            bmap=[list(x) for x in m.bmap()],
        )
    return out


BMM24_HEADER = '''/* 24-slot GQA prefill bmm kernels (generated by
 * kernels/tae/emit/bmm_tiling.py --emit-c).
 *
 * The ACU program still runs 48 logical batch slots (16 Q heads x 3 hi/lo
 * terms) for A and C, but B only has 24 slots (8 KV heads x 3 terms):
 *
 *   QK^T : A(48,16,128) @ B(24,128,64)  -> C(48,16,64)
 *   PV   : A(48,16,64)  @ B(24,64,128)  -> C(48,16,128)
 *
 * Slot semantics:
 *   B slot q = 3*g + t  -> KV head g=q/3, term t=q%3
 *       t=0 Bhi, t=1 Blo, t=2 Bhi   (same as the 48-slot kernels)
 *   A/C new slot n      -> (Q head h, term t) = ac_map[n]
 *       t=0 Ahi, t=1 Ahi, t=2 Alo
 *       PV: identity (new slot n = 3*h+t)
 *       QK: permuted so that each B setup chunk (two consecutive B slots)
 *           matches the two computed slots; host packs A by ac_map and
 *           reads C back through the inverse map.  Combine formula is
 *           unchanged: C = sa[h]*sb[g]*(65536*o0 + 256*(o1+o2)).
 *
 * The generated data file is a separate translation unit: reference
 * s600__tae_bmm24_shapes from tae_bmm.c so the static archive pulls it in
 * (a constructor in an unreferenced member is not run).
 */
#ifndef S600_TAE_BMM24_INTERNAL_H
#define S600_TAE_BMM24_INTERNAL_H

#include "s600ops.h"

typedef struct {
    int B;       /* 24: B slots (8 KV heads x 3 terms); A/C keep 48 slots */
    int M, K, N; /* kernel dimensions */
    const s600_kernel_t *kernel;
    const uint8_t (*ac_map)[2]; /* new A/C slot n -> (Q head h, term t) */
} s600_tae_bmm24_shape_t;

extern const s600_tae_bmm24_shape_t s600__tae_bmm24_shapes[];
extern const int s600__tae_bmm24_nshapes;

/* A/C slot maps: new slot n -> {h, t}; B map: slot q -> {g, t}. */
extern const uint8_t s600__tae_bmm24_qk_map[48][2];
extern const uint8_t s600__tae_bmm24_pv_map[48][2];
extern const uint8_t s600__tae_bmm24_bmap[24][2];

/* Idempotent; also called by the generated constructor. */
void s600__tae_bmm24_init_static(void);

#endif /* S600_TAE_BMM24_INTERNAL_H */
'''


def emit_header():
    path = os.path.join(ROOT, 'src', 'tae', 'tae_bmm24_internal.h')
    with open(path, 'w') as f:
        f.write(BMM24_HEADER)
    print('wrote %s' % path)


def model_json():
    out = {'note': '24-slot GQA bmm model: A/C 48 logical slots, B 24 slots',
           'cmd_stride_bytes': CMD_STRIDE_BYTES, 'shapes': {}}
    for kind in ('qk', 'pv'):
        m = BmmModel(kind)
        m.check_perm()
        bpatches = []
        for o in m.B_setup:
            k = o['cmd'] // (m.B_chunk // CMD_STRIDE_BYTES)
            if kind == 'qk':
                new = (m.B_chunk // CMD_STRIDE_BYTES) * (k // 2)
                base_slot = 2 * (k // 2)
            else:
                b = 3 * (k // 6) + k % 3
                new = (m.B_chunk // CMD_STRIDE_BYTES) * b
                base_slot = b
            bpatches.append(dict(insn_idx=o['idx'], old_cmd=o['cmd'],
                                 new_cmd=new, base_b_slot=base_slot))
        out['shapes'][kind] = dict(
            kernel='tae_bmm24_m16_k128_n64' if kind == 'qk'
                   else 'tae_bmm24_m16_k64_n128',
            M=m.M, K=m.K, N=m.N,
            A_slot_bytes=m.A_slot, B_slot_bytes=m.B_slot,
            C_slot_bytes=m.C_slot,
            A_chunk_bytes=m.A_chunk, B_chunk_bytes=m.B_chunk,
            A_chunk_slots=m.nA_chunk_slots,
            B_chunk_slots=m.nB_chunk_slots,
            n_fin=len(m.fin), fin_cmd_step=m.fin_cmd_step,
            A_buf_bytes=48 * m.A_slot,
            B_buf_bytes=24 * m.B_slot,
            C_buf_bytes=48 * m.C_slot,
            blob_B_size_off=0x138,
            blob_B_size_old=m.total_B,
            blob_B_size_new=24 * m.B_slot,
            B_patches=bpatches,
            ac_map=[list(x) for x in m.ac_map()],
            bmap=[list(x) for x in m.bmap()],
        )
    return out


BMM24_HEADER = '''/* 24-slot GQA prefill bmm kernels (generated by
 * kernels/tae/emit/bmm_tiling.py --emit-c).
 *
 * The ACU program still runs 48 logical batch slots (16 Q heads x 3 hi/lo
 * terms) for A and C, but B only has 24 slots (8 KV heads x 3 terms):
 *
 *   QK^T : A(48,16,128) @ B(24,128,64)  -> C(48,16,64)
 *   PV   : A(48,16,64)  @ B(24,64,128)  -> C(48,16,128)
 *
 * Slot semantics:
 *   B slot q = 3*g + t  -> KV head g=q/3, term t=q%3
 *       t=0 Bhi, t=1 Blo, t=2 Bhi   (same as the 48-slot kernels)
 *   A/C new slot n      -> (Q head h, term t) = ac_map[n]
 *       t=0 Ahi, t=1 Ahi, t=2 Alo
 *       PV: identity (new slot n = 3*h+t)
 *       QK: permuted so that each B setup chunk (two consecutive B slots)
 *           matches the two computed slots; host packs A by ac_map and
 *           reads C back through the inverse map.  Combine formula is
 *           unchanged: C = sa[h]*sb[g]*(65536*o0 + 256*(o1+o2)).
 *
 * The generated data file is a separate translation unit: reference
 * s600__tae_bmm24_shapes from tae_bmm.c so the static archive pulls it in
 * (a constructor in an unreferenced member is not run).
 */
#ifndef S600_TAE_BMM24_INTERNAL_H
#define S600_TAE_BMM24_INTERNAL_H

#include "s600ops.h"

typedef struct {
    int B;       /* 24: B slots (8 KV heads x 3 terms); A/C keep 48 slots */
    int M, K, N; /* kernel dimensions */
    const s600_kernel_t *kernel;
    const uint8_t (*ac_map)[2]; /* new A/C slot n -> (Q head h, term t) */
} s600_tae_bmm24_shape_t;

extern const s600_tae_bmm24_shape_t s600__tae_bmm24_shapes[];
extern const int s600__tae_bmm24_nshapes;

/* A/C slot maps: new slot n -> {h, t}; B map: slot q -> {g, t}. */
extern const uint8_t s600__tae_bmm24_qk_map[48][2];
extern const uint8_t s600__tae_bmm24_pv_map[48][2];
extern const uint8_t s600__tae_bmm24_bmap[24][2];

/* Idempotent; also called by the generated constructor. */
void s600__tae_bmm24_init_static(void);

#endif /* S600_TAE_BMM24_INTERNAL_H */
'''


def emit_header():
    path = os.path.join(ROOT, 'src', 'tae', 'tae_bmm24_internal.h')
    with open(path, 'w') as f:
        f.write(BMM24_HEADER)
    print('wrote %s' % path)


def emit_c(check=False):
    """Emit src/tae/tae_bmm24_data.c (compact: LZ4 high region + rodata fill)."""
    out = []
    w = out.append
    kernels = []
    for kind in ('qk', 'pv'):
        m = BmmModel(kind)
        ir, ins, blob = m.build('gqa24')
        img = bytearray(m.build_image(ins, blob))
        ro = ir['rodata']
        ro_off = ro['addr']
        ro_len = ro['channels'] * 16
        q_fill = img[ro_off:ro_off + ro_len]
        img[ro_off:ro_off + ro_len] = b'\x00' * ro_len
        high = bytes(img[LOW_LEN:])
        high_lz = gen_tae.lz4_compress(high)
        if check:
            back = gen_tae.lz4_decompress(high_lz, len(high))
            assert back == high, 'lz4 roundtrip failed for %s' % kind
            # emulate C runtime: zeros low, decompress high, fill quantInfo
            sim = bytearray(LOW_LEN) + bytearray(back)
            sim[ro_off:ro_off + ro_len] = q_fill
            sim = bytes(sim)
            ref = m.build_image(ins, blob)
            assert sim == ref, 'emit-c image != tested image for %s' % kind
        name = 'bmm24_m16_k128_n64' if kind == 'qk' else 'bmm24_m16_k64_n128'
        bufs = [(0, 24 * m.B_slot, 1), (1, m.total_A, 1),
                (2, m.total_C, 2)]
        patches = list(ir['patches'])
        rel = gen_tae.relocs_from_ir(ir)
        kernels.append(dict(name=name, kind=kind, M=m.M, K=m.K, N=m.N,
                            blob=bytes(blob), high_lz=high_lz,
                            image_len=len(img), bufs=bufs,
                            patches=patches, rel=rel,
                            ro_off=ir['rodata']['addr'],
                            channels=ir['rodata']['channels'],
                            q=ir['rodata']['q'],
                            ac_map=m.ac_map()))
    w('/* Generated by kernels/tae/emit/bmm_tiling.py --emit-c.')
    w(' * 24-slot GQA prefill bmm kernels (8 KV heads x 3 hi/lo terms):')
    w(' *   A/C still 48 logical slots (16 Q heads), B only 24 slots.')
    w(' *   bmm24_m16_k128_n64 : QK^T  A(48,16,128) @ B(24,128,64) -> C(48,16,64)')
    w(' *   bmm24_m16_k64_n128: PV    A(48,16,64)  @ B(24,64,128) -> C(48,16,128)')
    w(' * QK A/C slot order is permuted: see s600__tae_bmm24_qk_map.')
    w(' * Do not edit by hand. */')
    w('#include "tae_bmm24_internal.h"')
    w('#include "tae_bmm_internal.h"')
    w('#include "tae_internal.h"')
    w('#include <stdint.h>')
    w('#include <string.h>')
    w('')
    w('#define S600_TAE_I8_LOW_LEN 0x0a0000u')
    w('')
    for k in kernels:
        b = k['name']
        w('/* %s: A=48 slots, B=24 slots, %d x %d x %d */'
          % (b, k['M'], k['K'], k['N']))
        w('static const uint8_t blob_%s[] = {' % b)
        for i in range(0, len(k['blob']), 16):
            w('    ' + ', '.join('0x%02x' % x for x in k['blob'][i:i + 16])
              + ',')
        w('};')
        w('static const uint8_t high_%s[] = {' % b)
        for i in range(0, len(k['high_lz']), 16):
            w('    ' + ', '.join('0x%02x' % x
                                 for x in k['high_lz'][i:i + 16]) + ',')
        w('};')
        w('static const s600_buf_desc_t bufs_%s[] = {' % b)
        for idx, sz, usage in k['bufs']:
            w('    { .idx = %uu, .size = %dull, .usage = %d },'
              % (idx, sz, usage))
        w('};')
        w('static const s600_patch_t patches_%s[] = {' % b)
        for kind, off, buf, delta in k['patches']:
            w('    { .kind = %uu, .off = %uu, .buf = %d, .delta = %dull },'
              % (kind, off, buf, delta))
        w('};')
        w('const s600_reloc_t reloc_%s[] = {' % b)
        if k['rel']:
            for off, kind in k['rel']:
                w('    { 0x%xu, %du },' % (off, kind))
        else:
            w('    { 0x0u, 0u }, /* placeholder; nreloc == 0 */')
        w('};')
        w('static uint8_t img_%s[%d] __attribute__((aligned(64)));'
          % (b, k['image_len']))
        w('static const uint32_t q_%s[4] = { %s };'
          % (b, ', '.join('0x%08xu' % struct.unpack('<I',
              struct.pack('<f', x))[0] for x in k['q'])))
        w('static const s600_kernel_t kern_%s = {' % b)
        w('    .name = "tae_%s",' % b)
        w('    .blob = blob_%s, .blob_len = sizeof(blob_%s),' % (b, b))
        w('    .image = img_%s, .image_len = sizeof(img_%s),' % (b, b))
        w('    .bufs = bufs_%s, .nbufs = sizeof(bufs_%s) / sizeof(bufs_%s[0]),'
          % (b, b, b))
        w('    .patches = patches_%s, .npatches = sizeof(patches_%s) / '
          'sizeof(patches_%s[0]),' % (b, b, b))
        w('    .reloc = reloc_%s, .nreloc = %d,' % (b, len(k['rel'])))
        w('};')
        w('')
    w('/* A/C slot maps: new slot n -> (Q head h, term t).')
    w(' * QK permutes A/C slots (see bmm_tiling.py); PV is identity.')
    w(' * B slot q -> (KV head g=q/3, term t=q%3) for both shapes. */')
    w('const uint8_t s600__tae_bmm24_qk_map[48][2] = {')
    qkmap = kernels[0]['ac_map']
    for i in range(0, 48, 6):
        w('    ' + ', '.join('{ %d, %d }' % qkmap[j]
                             for j in range(i, i + 6)) + ',')
    w('};')
    w('const uint8_t s600__tae_bmm24_pv_map[48][2] = {')
    pvmap = kernels[1]['ac_map']
    for i in range(0, 48, 6):
        w('    ' + ', '.join('{ %d, %d }' % pvmap[j]
                             for j in range(i, i + 6)) + ',')
    w('};')
    w('')
    w('const s600_tae_bmm24_shape_t s600__tae_bmm24_shapes[] = {')
    for k in kernels:
        b = k['name']
        w('    { 24, %d, %d, %d, &kern_%s, s600__tae_bmm24_%s_map },'
          % (k['M'], k['K'], k['N'], b, k['kind']))
    w('};')
    w('const int s600__tae_bmm24_nshapes =')
    w('    (int)(sizeof(s600__tae_bmm24_shapes) / '
      'sizeof(s600__tae_bmm24_shapes[0]));')
    w('')
    w('void s600__tae_bmm24_init_static(void)')
    w('{')
    w('    static int ready;')
    w('    if (ready)')
    w('        return;')
    w('    ready = 1;')
    for k in kernels:
        b = k['name']
        w('    if (s600__tae_lz4_decompress(high_%s, sizeof(high_%s),'
          % (b, b))
        w('                                img_%s + S600_TAE_I8_LOW_LEN,' % b)
        w('                                sizeof(img_%s) - S600_TAE_I8_LOW_LEN) == 0) {'
          % b)
        w('        uint8_t *p = img_%s + %du;' % (b, k['ro_off']))
        w('        size_t i;')
        w('        for (i = 0; i < %du; ++i)' % k['channels'])
        w('            memcpy(p + i * 16u, q_%s, 16u);' % b)
        w('    }')
    w('}')
    w('')
    w('static void __attribute__((constructor)) s600__tae_bmm24_ctor(void)')
    w('{')
    w('    s600__tae_bmm24_init_static();')
    w('}')
    w('')
    path = os.path.join(ROOT, 'src', 'tae', 'tae_bmm24_data.c')
    txt = '\n'.join(out)
    with open(path, 'w') as f:
        f.write(txt)
    emit_header()
    print('wrote %s (%d bytes)' % (path, len(txt)))
    for k in kernels:
        print('  %-24s img=%d high_lz=%d B=%d' %
              (k['name'], k['image_len'], len(k['high_lz']), 24 * k['K'] * k['N']))



BMM_I8_HEADER = """/* Device-int8 GQA bmm kernels (generated by
 * kernels/tae/emit/bmm_tiling.py --emit-i8-c).
 *
 * Four kernels, all ACU-only single launches, A/B/C device int8/f32, no host
 * upload of tensor data:
 *   1) 2-term QK: tae_bmm_i8_2term_qk_m16_k128_n64
 *        A [2][16][M][128]  int8  (hi section 0..15, lo 16..31; head order p)
 *        B [nblk][2][8][128][64] int8 K^T (hi 0..7, lo 8..15; key pad 0)
 *        C [nblk][3][16][M][64] f32 (o0=Qh*Kh, o1=Qh*Kl, o2=Ql*Kh; head p)
 *   2) 2-term PV: tae_bmm_i8_2term_pv_m16_k64_n128
 *        A [nblk][48][M][64] int8 logical 3h+t (P hi, hi, lo)
 *        B [nblk][2][8][64][128] int8 (V hi 0..7, lo 8..15; rows>=L zero)
 *        C [nblk][48][M][128] f32 logical 3h+t
 *   3) 1-term QK: tae_bmm_i8_1term_qk_m16_k128_n64
 *        A [16][M][128] int8 (head order p), B [nblk][8][128][64] K^T,
 *        C [nblk][16][M][64] f32 (head order p)
 *   4) 1-term PV: tae_bmm_i8_1term_pv_m16_k64_n128
 *        A [nblk][48][M][64] int8 (each head's 3 slots = P),
 *        B [nblk][8][64][128] int8 V, C [nblk][16][M][128] f32 (per head)
 *
 * Head order p = [0,2,1,3,4,6,5,7,8,10,9,11,12,14,13,15] (swap 1<->2 in each
 * 4-head group; QK only; PV uses natural order).  It is its own inverse.
 * All A/B/C base pointers are single device allocations (memspaces A/B/C);
 * hi and lo are sections of the same allocation.  Runtime patch table is the
 * same 26 entries as the bmm48/bmm24 kernels; B/A/C sizes are in the blob at
 * 0x138 / 0xe0 / 0x1e8.  Multi-block: pass base + blk*block_stride per call
 * (A_block_stride is 0 for QK, A_bytes for PV).
 *
 * The data file is a separate translation unit; reference
 * s600__tae_bmm_i8_shapes from tae so the static archive pulls it in.
 */
#ifndef S600_TAE_BMM_I8_INTERNAL_H
#define S600_TAE_BMM_I8_INTERNAL_H

#include "s600ops.h"

typedef struct {
    int terms;                 /* 1 or 2 */
    int kind;                  /* 0 = QK, 1 = PV */
    int M, K, N;               /* kernel dims (M=16,K=128/64,N=64/128) */
    const s600_kernel_t *kernel;
    int A_slots, B_slots, C_slots;      /* physical slots per 64-key block */
    unsigned A_bytes, B_bytes, C_bytes; /* physical bytes per 64-key block */
    unsigned A_block_stride;   /* 0 for QK (Q independent of key block) */
    unsigned B_block_stride;
    unsigned C_block_stride;
    const int16_t (*c_slots)[3]; /* [head][t] -> C slot (t < terms) */
    const uint8_t *perm;       /* 16-byte A/C head order (QK p; PV identity) */
} s600_tae_bmm_i8_shape_t;

/* Order: [0]=2term QK, [1]=2term PV, [2]=1term QK, [3]=1term PV. */
extern const s600_tae_bmm_i8_shape_t s600__tae_bmm_i8_shapes[];
extern const int s600__tae_bmm_i8_nshapes;

extern const int16_t s600__tae_bmm_i8_qk2_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_pv2_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_qk1_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_pv1_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_qk2c_cmap[16][3];
extern const int16_t s600__tae_bmm_i8_pv2c_cmap[16][3];
extern const uint8_t s600__tae_bmm_i8_qk_perm[16];
extern const uint8_t s600__tae_bmm_i8_pv_perm[16];

/* Idempotent; also called by the generated constructor. */
void s600__tae_bmm_i8_init_static(void);

#endif /* S600_TAE_BMM_I8_INTERNAL_H */
"""


def i8_model_json():
    out = {'note': 'device-int8 1-term/2-term GQA bmm physical layouts',
           'head_perm_qk': BmmModel.QK_PERM,
           'kernels': []}
    for terms in (2, 1):
        for kind in ('qk', 'pv'):
            for compact in ((False, True) if terms == 2 else (False,)):
                m = BmmModel(kind, compact=compact)
                name = m.i8_kernel_name(terms)
                lay = m.i8_layout(terms)
                cmap = []
                for h in range(16):
                    row = list(lay['c_map'][h])
                    row += [-1] * (3 - len(row))
                    cmap.append(row)
                ent = dict(
                    name=name, terms=terms, kind=kind, M=m.M, K=m.K, N=m.N,
                    compact=compact,
                    A_slots=lay['A_slots'], B_slots=lay['B_slots'],
                    C_slots=lay['C_slots'], A_bytes=lay['A_bytes'],
                    B_bytes=lay['B_bytes'], C_bytes=lay['C_bytes'],
                    A_block_stride=0 if kind == 'qk' else lay['A_bytes'],
                    B_block_stride=lay['B_bytes'],
                    C_block_stride=lay['C_bytes'],
                    c_slots=cmap, perm=list(m.QK_PERM if kind == 'qk'
                                            else range(16)))
                if lay.get('pv_compact_perm'):
                    ent['pv_compact_perm'] = [list(x) for x in
                                              lay['pv_compact_perm']]
                out['kernels'].append(ent)
    return out


def emit_c_i8(check=False):
    """Emit src/tae/tae_bmm_i8_data.c and tae_bmm_i8_internal.h."""
    import json
    out = []
    w = out.append
    kernels = []
    combos = [(t, k, False) for t in (2, 1) for k in ('qk', 'pv')]
    combos += [(2, k, True) for k in ('qk', 'pv')]
    for terms, kind, compact in combos:
            m = BmmModel(kind, compact=compact)
            mode = ('i8_2term_compact' if compact else
                    ('i8_2term' if terms == 2 else 'i8_1term'))
            ir, ins, blob = m.build(mode)
            lay = m.i8_layout(terms)
            img = bytearray(m.build_image(ins, blob))
            ro = ir['rodata']
            ro_off, ro_len = ro['addr'], ro['channels'] * 16
            q_fill = bytes(img[ro_off:ro_off + ro_len])
            img[ro_off:ro_off + ro_len] = b'\x00' * ro_len
            high = bytes(img[LOW_LEN:])
            high_lz = gen_tae.lz4_compress(high)
            if check:
                back = gen_tae.lz4_decompress(high_lz, len(high))
                assert back == high, 'lz4 roundtrip failed for %s' % mode
                sim = bytearray(LOW_LEN) + bytearray(back)
                sim[ro_off:ro_off + ro_len] = q_fill
                ref = m.build_image(ins, blob)
                assert bytes(sim) == ref, 'emit-c image mismatch %s' % mode
            cmap = []
            for h in range(16):
                row = list(lay['c_map'][h]) + [-1] * (3 - len(lay['c_map'][h]))
                cmap.append(row)
            perm = list(BmmModel.QK_PERM if kind == 'qk' else range(16))
            kernels.append(dict(
                name=m.i8_kernel_name(terms), terms=terms, kind=kind,
                compact=compact,
                M=m.M, K=m.K, N=m.N, blob=bytes(blob), high_lz=high_lz,
                image_len=len(img), bufs=[
                    (0, lay['B_bytes'], 1), (1, lay['A_bytes'], 1),
                    (2, lay['C_bytes'], 2)],
                patches=list(ir['patches']), rel=gen_tae.relocs_from_ir(ir),
                ro_off=ro_off, channels=ro['channels'], q=ro['q'],
                lay=lay, cmap=cmap, perm=perm))
    w('/* Generated by kernels/tae/emit/bmm_tiling.py --emit-i8-c.  Do not edit. */')
    w('#include "tae_bmm_i8_internal.h"')
    w('#include "tae_bmm_internal.h"')
    w('#include "tae_internal.h"')
    w('#include <stdint.h>')
    w('#include <string.h>')
    w('')
    w('#define S600_TAE_I8_LOW_LEN 0x0a0000u')
    w('')
    for k in kernels:
        b = k['name']
        w('/* %s: terms=%d kind=%s %dx%dx%d  A=%u B=%u C=%u bytes */'
          % (b, k['terms'], k['kind'], k['M'], k['K'], k['N'],
             k['bufs'][1][1], k['bufs'][0][1], k['bufs'][2][1]))
        w('static const uint8_t blob_%s[] = {' % b)
        for i in range(0, len(k['blob']), 16):
            w('    ' + ', '.join('0x%02x' % x for x in k['blob'][i:i + 16])
              + ',')
        w('};')
        w('static const uint8_t high_%s[] = {' % b)
        for i in range(0, len(k['high_lz']), 16):
            w('    ' + ', '.join('0x%02x' % x
                                 for x in k['high_lz'][i:i + 16]) + ',')
        w('};')
        w('static const s600_buf_desc_t bufs_%s[] = {' % b)
        for idx, sz, usage in k['bufs']:
            w('    { .idx = %uu, .size = %dull, .usage = %d },'
              % (idx, sz, usage))
        w('};')
        w('static const s600_patch_t patches_%s[] = {' % b)
        for kind, off, buf, delta in k['patches']:
            w('    { .kind = %uu, .off = %uu, .buf = %d, .delta = %dull },'
              % (kind, off, buf, delta))
        w('};')
        w('static uint8_t img_%s[%d] __attribute__((aligned(64)));'
          % (b, k['image_len']))
        w('static const uint32_t q_%s[4] = { %s };'
          % (b, ', '.join('0x%08xu' % struct.unpack('<I',
              struct.pack('<f', x))[0] for x in k['q'])))
        # Non-NULL placeholder reloc table with nreloc == 0: keeps the image
        # on the runtime arena path (reloc == NULL forces the legacy base-0
        # copy path, which drains and copies 1.38MB on every QK<->PV switch).
        w('const s600_reloc_t reloc_%s[] = {' % b)
        w('    { 0x0u, 0u }, /* placeholder; nreloc == 0 */')
        w('};')
        w('static const s600_kernel_t kern_%s = {' % b)
        w('    .name = "tae_%s",' % b)
        w('    .blob = blob_%s, .blob_len = sizeof(blob_%s),' % (b, b))
        w('    .image = img_%s, .image_len = sizeof(img_%s),' % (b, b))
        w('    .bufs = bufs_%s, .nbufs = 3,' % b)
        w('    .patches = patches_%s, .npatches = %d,'
          % (b, len(k['patches'])))
        w('    .reloc = reloc_%s, .nreloc = 0,' % b)
        w('};')
        w('')
    for key, sel in (('qk2', (2, 'qk', False)), ('pv2', (2, 'pv', False)),
                     ('qk1', (1, 'qk', False)), ('pv1', (1, 'pv', False)),
                     ('qk2c', (2, 'qk', True)), ('pv2c', (2, 'pv', True))):
        k = next(x for x in kernels
                 if x['terms'] == sel[0] and x['kind'] == sel[1]
                 and x.get('compact', False) == sel[2])
        w('const int16_t s600__tae_bmm_i8_%s_cmap[16][3] = {' % key)
        for i in range(0, 16, 4):
            w('    ' + ', '.join('{ %d, %d, %d }' % tuple(k['cmap'][j])
                                 for j in range(i, i + 4)) + ',')
        w('};')
    w('const uint8_t s600__tae_bmm_i8_qk_perm[16] = { %s };'
      % ', '.join(str(x) for x in BmmModel.QK_PERM))
    w('const uint8_t s600__tae_bmm_i8_pv_perm[16] = { %s };'
      % ', '.join(str(x) for x in range(16)))
    w('')
    w('const s600_tae_bmm_i8_shape_t s600__tae_bmm_i8_shapes[] = {')
    for k in kernels:
        b = k['name']
        cmapname = 's600__tae_bmm_i8_%s%s_cmap' % (
            k['kind'], ('2c' if k.get('compact') else
                        ('2' if k['terms'] == 2 else '1')))
        permname = ('s600__tae_bmm_i8_qk_perm' if k['kind'] == 'qk'
                    else 's600__tae_bmm_i8_pv_perm')
        w('    { %d, %d, %d, %d, %d, &kern_%s, %d, %d, %d, %u, %u, %u, %u, %u, %u, %s, %s },'
          % (k['terms'], 0 if k['kind'] == 'qk' else 1, k['M'], k['K'],
             k['N'], b, k['lay']['A_slots'], k['lay']['B_slots'],
             k['lay']['C_slots'], k['lay']['A_bytes'],
             k['lay']['B_bytes'], k['lay']['C_bytes'],
             0 if k['kind'] == 'qk' else k['lay']['A_bytes'],
             k['lay']['B_bytes'], k['lay']['C_bytes'],
             cmapname, permname))
    w('};')
    w('const int s600__tae_bmm_i8_nshapes =')
    w('    (int)(sizeof(s600__tae_bmm_i8_shapes) / '
      'sizeof(s600__tae_bmm_i8_shapes[0]));')
    w('')
    w('void s600__tae_bmm_i8_init_static(void)')
    w('{')
    w('    static int ready;')
    w('    if (ready)')
    w('        return;')
    w('    ready = 1;')
    for k in kernels:
        b = k['name']
        w('    if (s600__tae_lz4_decompress(high_%s, sizeof(high_%s),'
          % (b, b))
        w('                                img_%s + S600_TAE_I8_LOW_LEN,' % b)
        w('                                sizeof(img_%s) - S600_TAE_I8_LOW_LEN) == 0) {'
          % b)
        w('        uint8_t *p = img_%s + %du;' % (b, k['ro_off']))
        w('        size_t i;')
        w('        for (i = 0; i < %du; ++i)' % k['channels'])
        w('            memcpy(p + i * 16u, q_%s, 16u);' % b)
        w('    }')
    w('}')
    w('')
    w('static void __attribute__((constructor)) s600__tae_bmm_i8_ctor(void)')
    w('{')
    w('    s600__tae_bmm_i8_init_static();')
    w('}')
    w('')
    path = os.path.join(ROOT, 'src', 'tae', 'tae_bmm_i8_data.c')
    txt = '\n'.join(out)
    with open(path, 'w') as f:
        f.write(txt)
    hpath = os.path.join(ROOT, 'src', 'tae', 'tae_bmm_i8_internal.h')
    with open(hpath, 'w') as f:
        f.write(BMM_I8_HEADER)
    jpath = os.path.join(HERE, 'bmm_i8_model.json')
    with open(jpath, 'w') as f:
        json.dump(i8_model_json(), f, indent=1)
    print('wrote %s (%d bytes), %s, %s'
          % (path, len(txt), hpath, jpath))
    for k in kernels:
        print('  %-32s img=%d high_lz=%d B=%u A=%u C=%u'
              % (k['name'], k['image_len'], len(k['high_lz']),
                 k['bufs'][0][1], k['bufs'][1][1], k['bufs'][2][1]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', choices=['qk', 'pv'])
    ap.add_argument('--mode', choices=['base', 'gqa24', 'i8_1term', 'i8_2term'], default='gqa24')
    ap.add_argument('--out-dir')
    ap.add_argument('--emit-c', action='store_true')
    ap.add_argument('--emit-i8-c', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args(argv)
    if args.list:
        for kind in ('qk', 'pv'):
            m = BmmModel(kind)
            print('%s: A_slot=%d B_slot=%d C_slot=%d A_chunk=%#x(%d slots) '
                  'B_chunk=%#x(%d slots) fin=%d'
                  % (kind, m.A_slot, m.B_slot, m.C_slot,
                     m.A_chunk, m.nA_chunk_slots,
                     m.B_chunk, m.nB_chunk_slots, len(m.fin)))
        return 0
    if args.check:
        for kind in ('qk', 'pv'):
            m = BmmModel(kind)
            m.check_perm()
            print('%s: model OK' % kind)
        return 0
    if args.emit_c:
        emit_c(check=args.check)
        return 0
    if args.emit_i8_c:
        emit_c_i8(check=True)
        return 0
    if not args.shape or not args.out_dir:
        ap.error('--shape and --out-dir required (or --emit-c/--check/--list)')
    m = BmmModel(args.shape)
    name, ilen, blen = m.write_dir(args.out_dir, args.mode)
    print('%s mode=%s -> %s (img=%d blob=%d)' % (name, args.mode,
                                                args.out_dir, ilen, blen))
    return 0


if __name__ == '__main__':
    sys.exit(main())
