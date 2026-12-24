#!/usr/bin/env python3
"""Parameterized image/blob generator for the TAE mm64k family.

Family: M = N = 64, K = 128 * n with n >= 3.  K=256 (n=2) is provided as a
fixed special case because it uses the VPU template B / BBBB schedule;
K=128 (n=1) is not handled here.

The ACU program is a fixed 880-instruction skeleton parameterised by n:
    op_i  = op_base_i  + op_slope_i  * (n - 3)
    imm_i = imm_base_i + imm_slope_i * (n - 3)
For n a power of two (observed n = 4, 8) the compiler uses a second opcode
variant at 24 positions and special encodings for the four 00400003 groups;
those are applied on top of the normal model.

Data provenance: the tables in mm64k_model.json were derived offline from
development hbdk captures (K = 256/384/512/640/768/896/1024/1152) and then
cross-checked on held-out K values.  No capture bytes are read at runtime.
"""
import argparse
import json
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'mm64k_model.json')

# high-region addresses of the family (also stored in the model)
IMG_LOW_LEN = 0x0a0000
LOW_UNUSED_HEAD = 0x7000


def load_model(path=MODEL_PATH):
    with open(path) as f:
        return json.load(f)


def variant_for(K):
    if K == 256:
        return 'k256'
    if K % 128:
        raise ValueError('K must be a multiple of 128 (got %d)' % K)
    n = K // 128
    if n < 3:
        raise ValueError('K=%d (n=%d) uses a different codegen variant; '
                         'mm64k supports K=256 and K >= 384' % (K, n))
    if n & (n - 1) == 0:
        return 'pow2'
    return 'normal'


def get_layout(model, K):
    if K == 256:
        return model['k256']['layout']
    return model['layout']


def _normal_ops_imms(n, model):
    m = model['normal']
    base_ops, base_imms = m['ops'], m['imms']
    op_slope, imm_slope = m['op_slope'], m['imm_slope']
    d = n - m['n_ref']
    ops = [(base_ops[i] + op_slope.get(str(i), 0) * d) & 0xffffffff
           for i in range(len(base_ops))]
    imms = [(base_imms[i] + imm_slope.get(str(i), 0) * d) & 0xffffffff
            for i in range(len(base_imms))]
    return ops, imms


def _pow2_f5(n):
    """f5 for the 004 groups of the power-of-two variant.

    Observed: n=4 -> 0x00000004, n=8 -> 0x00010008.
    The scaling n//8 reproduces both and is the working hypothesis for n>=16.
    """
    return ((n // 8) << 16) | n


def _pow2_ops_imms(n, model):
    ops, imms = _normal_ops_imms(n, model)
    for s_idx, op in model['pow2']['op_overrides'].items():
        ops[int(s_idx)] = op
    for e in range(4):
        b = 404 + 8 * e
        # 00400003 group fields (engine e).  See docs/tae_acu_ir.md.
        f1_hi = (125 * n) // 2 - 1
        f1_lo = 128 * n + 8 + e * (n // 2)
        imms[b + 1] = ((f1_hi << 16) | (f1_lo & 0xffff)) & 0xffffffff
        imms[b + 2] = (((2 * n - 1) << 16) | 0x3f) & 0xffffffff
        f4_hi = f1_hi + 3 * (n // 4)
        f4_lo = e * (n // 4)
        imms[b + 4] = ((f4_hi << 16) | (f4_lo & 0xffff)) & 0xffffffff
        imms[b + 5] = _pow2_f5(n)
    return ops, imms


def acu_ops_imms(K, model):
    if K == 256:
        k = model['k256']
        return list(k['ops']), list(k['imms'])
    n = K // 128
    if variant_for(K) == 'normal':
        return _normal_ops_imms(n, model)
    return _pow2_ops_imms(n, model)


def _vpu_block_values(K, model):
    n = K // 128
    # f00167fc (buffer size/address-ish), f00167f8, f00167f4 per block.
    fc = [K * 256,
          K * 256 + 0x2000 * (n // 2),
          0,
          0x2000 * (n // 2)]
    f8 = [0,
          0x8000 * (n // 2),
          0xa000 * n,
          0xe000 * n - (0x4000 if (n & 1) else 0)]
    f4 = [2 * ((n + 1) // 2)] * 4
    return fc, f8, f4


def build_image(K, model, shared_low):
    if len(shared_low) != IMG_LOW_LEN:
        raise ValueError('shared_low must be 0x%x bytes' % IMG_LOW_LEN)
    lay = get_layout(model, K)
    img = bytearray(model['image_len'])
    img[0:IMG_LOW_LEN] = shared_low
    img[0:LOW_UNUSED_HEAD] = bytes(LOW_UNUSED_HEAD)

    # quantInfo (.rodata): 64 channels * {0, scale^2, 1, 0}
    ro = model['rodata']
    q = ro['q']
    for c in range(ro['channels']):
        struct.pack_into('<4f', img, lay['rodata_addr'] + c * 16, *q)

    ops, imms = acu_ops_imms(K, model)
    a = lay['acu_text_addr']
    for i in range(lay['insn_count']):
        struct.pack_into('<II', img, a + i * 8, imms[i], ops[i])

    if K == 256:
        k = model['k256']
        base = bytes.fromhex(k['vpu_cmd_base_hex'])
        fc, f8, f4 = k['vpu_cmd_values']
        vt = bytes.fromhex(k['vpu_template_hex'])
    else:
        base = bytes.fromhex(model['vpu']['cmd_base_hex'])
        fc, f8, f4 = _vpu_block_values(K, model)
        vt = bytes.fromhex(model['vpu']['template_hex'])
    if len(base) != lay['vpu_cmd_size']:
        raise AssertionError('vpu command block length mismatch')
    for b, addr in enumerate(lay['vpu_cmd_addrs']):
        blk = bytearray(base)
        struct.pack_into('<I', blk, 52, fc[b])
        struct.pack_into('<I', blk, 60, f8[b])
        struct.pack_into('<I', blk, 68, f4[b])
        img[addr:addr + lay['vpu_cmd_size']] = blk

    if len(vt) != lay['vpu_text_len']:
        raise AssertionError('vpu template length mismatch')
    img[lay['vpu_text_addr']:lay['vpu_text_addr'] + lay['vpu_text_len']] = vt
    return bytes(img)


def build_blob(K, model):
    b = bytearray.fromhex(model['blob']['template_hex'])
    for off in model['blob']['variable_offsets']['buf_size']:
        struct.pack_into('<I', b, off, K * 256)
    # The hash/metadata fields (0xa8, 0x3bc, 0x3c8..0x3cf) stay zero: verified
    # on the board to have no effect on execution.
    return bytes(b)


def build_bufs(K):
    return [(0, K * 256, 1), (1, K * 256, 1), (2, 16384, 2)]


def build_patches(model):
    return [tuple(p) for p in model['patches']]


def spec_text(K, model):
    lay = get_layout(model, K)
    lines = ['img_size %d' % model['image_len'],
             'n %d' % (K * 64),
             'nbuf 3']
    for idx, size, usage in build_bufs(K):
        lines.append('buf %d %d %d' % (idx, size, usage))
    for ent in model['spec']:
        if ent[0] == 'core':
            lines.append('core %d' % ent[1])
        elif ent[0] in ('addr', 'dev', 'host'):
            lines.append('%s %d %d' % (ent[0], ent[1], ent[2]))
        else:
            lines.append('%s %d %d' % (ent[0], ent[1], ent[2]))
    return '\n'.join(lines) + '\n'


def region_list(model, K=None):
    lay = get_layout(model, K) if K is not None else model['layout']
    regs = [('rodata', lay['rodata_addr'], lay['rodata_addr'] + lay['rodata_size']),
            ('acu_text', lay['acu_text_addr'],
             lay['acu_text_addr'] + lay['acu_text_len'])]
    for i, a in enumerate(lay['vpu_cmd_addrs']):
        regs.append(('vpu_cmd%d' % i, a, a + lay['vpu_cmd_size']))
    regs.append(('vpu_text', lay['vpu_text_addr'],
                 lay['vpu_text_addr'] + lay['vpu_text_len']))
    return regs


_FUNCTIONAL_MD5 = {
    256: '46f129beba7b6b1aa0e1b0566a0d3a84',   # k256 special (template B)
    384: '5990050d6373e45feab4f2e993a5bd93',   # normal, n=3
    512: 'd7d6a615da3c79099fda75cd79cac18a',   # pow2,   n=4
    640: '56970e2a9b7acad8da079f9722c586fa',   # normal, n=5
    768: 'a88d359599e599d8dc4013a9823b07be',   # normal, n=6
    896: 'ff84c0f76f5508e75bee4ef106d07517',   # normal, n=7 (held out)
    1024: 'ae971b128f982d10aaf693d97f2d310d',  # pow2,   n=8
    1152: 'ff8d790a69f1b94a5426a9b6530de95d',  # normal, n=9 (held out)
}


def self_test():
    import hashlib
    import sys
    sys.path.insert(0, HERE)
    import gen_tae
    model = load_model()
    low = gen_tae.lz4_decompress(
        open(os.path.join(HERE, 'shared_low.lz4'), 'rb').read(), IMG_LOW_LEN)
    ok = True
    for K, want in sorted(_FUNCTIONAL_MD5.items()):
        img = build_image(K, model, low)
        h = hashlib.md5()
        for _, a, b in region_list(model, K):
            h.update(img[a:b])
        got = h.hexdigest()
        if got != want:
            ok = False
            print('FAIL K=%d variant=%s functional md5 %s != %s'
                  % (K, variant_for(K), got, want))
        else:
            print('ok   K=%d variant=%s functional md5 %s'
                  % (K, variant_for(K), got[:12]))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('K', type=int, nargs='?',
                    help='K (256 or a multiple of 128, >= 384)')
    ap.add_argument('--self-test', action='store_true',
                    help='check known functional-region hashes and exit')
    ap.add_argument('--low', default=os.path.join(HERE, 'shared_low.lz4'),
                    help='shared low region (LZ4, 0xa0000 raw)')
    ap.add_argument('--out-image')
    ap.add_argument('--out-blob')
    ap.add_argument('--out-spec')
    ap.add_argument('--oracle-image', help='oracle image for functional diff')
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.K is None:
        ap.error('K is required unless --self-test is given')

    # Import the LZ4 helper from the sibling generator to avoid a second copy.
    import sys
    sys.path.insert(0, HERE)
    import gen_tae
    model = load_model()
    shared_low = gen_tae.lz4_decompress(open(args.low, 'rb').read(), IMG_LOW_LEN)
    img = build_image(args.K, model, shared_low)
    blob = build_blob(args.K, model)
    if args.out_image:
        open(args.out_image, 'wb').write(img)
    if args.out_blob:
        open(args.out_blob, 'wb').write(blob)
    if args.out_spec:
        open(args.out_spec, 'w').write(spec_text(args.K, model))
    if args.oracle_image:
        orc = open(args.oracle_image, 'rb').read()
        total = 0
        for nm, a, b in region_list(model, args.K):
            mism = sum(1 for x, y in zip(img[a:b], orc[a:b]) if x != y)
            total += mism
            print('  %-10s 0x%06x..0x%06x: %d mismatches' % (nm, a, b, mism))
        low_mism = sum(1 for x, y in zip(img[:IMG_LOW_LEN], orc[:IMG_LOW_LEN])
                       if x != y)
        print('  low        0x000000..0x0a0000: %d mismatches (class-dependent)'
              % low_mism)
        print('functional mismatches (excl. low): %d' % total)
    if not (args.out_image or args.out_blob or args.out_spec or args.oracle_image):
        print('variant=%s image=%d blob=%d' % (variant_for(args.K),
                                               len(img), len(blob)))


if __name__ == '__main__':
    main()
