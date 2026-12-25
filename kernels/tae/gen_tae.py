#!/usr/bin/env python3
"""gen_tae.py -- generate the TAE/ACU static kernel tables for s600-ops.

Reads the structured IR in kernels/tae/ir/*.ir and emits src/tae/tae_data.c.
No hbdk / hbm / capture file is read at build time: the IR files contain the
instruction sequences and configuration fields produced by our own reverse
engineering (see docs/tae_acu_ir.md).  The shared 0xa0000 constant region is
stored once as kernels/tae/shared_low.lz4.

Usage:
    python3 kernels/tae/gen_tae.py [--ir DIR] [--out FILE]

Output:
    src/tae/tae_data.c   LZ4 compressed image chunks + blob/buf/patch/reloc
                         tables + const s600_kernel_t definitions + static init
"""
import argparse
import glob
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
IMG_LOW_LEN = 0x0a0000
LOW_UNUSED_HEAD = 0x7000


# ------------------------------------------------------------------ LZ4 block
def lz4_decompress(src, dlen):
    ip = op = 0
    out = bytearray(dlen)
    n = len(src)
    while ip < n:
        token = src[ip]
        ip += 1
        ll = token >> 4
        if ll == 15:
            while True:
                b = src[ip]
                ip += 1
                ll += b
                if b != 255:
                    break
        out[op:op + ll] = src[ip:ip + ll]
        ip += ll
        op += ll
        if ip >= n:
            break
        off = src[ip] | (src[ip + 1] << 8)
        ip += 2
        assert 0 < off <= op
        ml = (token & 15) + 4
        if (token & 15) == 15:
            while True:
                b = src[ip]
                ip += 1
                ml += b
                if b != 255:
                    break
        for i in range(ml):
            out[op + i] = out[op - off + i]
        op += ml
    assert op == dlen, (op, dlen)
    return bytes(out)


def lz4_compress(src):
    n = len(src)
    out = bytearray()
    table = {}
    anchor = 0
    i = 0

    def emit(ls, le, off=0, ml=0):
        ll = le - ls
        tok = min(ll, 15) << 4
        mc = 0
        if ml:
            mc = ml - 4
            tok |= min(mc, 15)
        out.append(tok)
        if ll >= 15:
            x = ll - 15
            while x >= 255:
                out.append(255)
                x -= 255
            out.append(x)
        out.extend(src[ls:le])
        if ml:
            out.extend(struct.pack('<H', off))
            if mc >= 15:
                x = mc - 15
                while x >= 255:
                    out.append(255)
                    x -= 255
                out.append(x)

    while i + 4 <= n:
        key = src[i:i + 4]
        cand = table.get(key)
        table[key] = i
        if cand is not None and 0 < i - cand < 65536:
            ml = 4
            while i + ml < n and src[cand + ml] == src[i + ml] and ml < 65535:
                ml += 1
            emit(anchor, i, i - cand, ml)
            end = min(i + ml, n - 3)
            for k in range(i + 1, end):
                table[src[k:k + 4]] = k
            i += ml
            anchor = i
        else:
            i += 1
    if anchor < n or not out:
        emit(anchor, n)
    return bytes(out)


# ------------------------------------------------------------------ IR parse
def _kv(tok):
    k, _, v = tok.partition('=')
    return k, v


def parse_ir(path):
    ir = {'name': None, 'image_len': None, 'low_region': None, 'rodata': None,
          'acu_text': None, 'vpu_cmd': None, 'vpu_text': None, 'blob': b'',
          'bufs': [], 'patches': [], 'low_zero_prefix': 0,
          'const_pre': None, 'shape': None}
    sec = None
    for raw in open(path):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        p = line.split()
        k = p[0]
        if k == 'kernel':
            ir['name'] = p[1]
        elif k == 'shape':
            ir['shape'] = (int(p[1]), int(p[2]), int(p[3]), float(p[4]))
        elif k == 'image_len':
            ir['image_len'] = int(p[1], 0)
        elif k == 'outer_elf':
            pass
        elif k == 'low_zero_prefix':
            ir['low_zero_prefix'] = int(p[1], 0)
        elif k == 'low_region':
            ir['low_region'] = (p[1], int(p[2], 0))
        elif k == 'rodata':
            d = {'addr': int(p[1], 0), 'const0': None, 'count': 0, 'value': 1.0}
            for t in p[2:]:
                kk, vv = _kv(t)
                if kk == 'channels':
                    d['channels'] = int(vv)
                elif kk == 'q':
                    d['q'] = [float(x) for x in vv.split(',')]
                elif kk == 'const0':
                    d['const0'] = int(vv, 0)
                elif kk == 'count':
                    d['count'] = int(vv)
                elif kk == 'value':
                    d['value'] = float(vv)
            ir['rodata'] = d
        elif k == 'const_pre':
            caddr, ccount, cval = int(p[1], 0), 0, 1.0
            for t in p[2:]:
                kk, vv = _kv(t)
                if kk == 'count':
                    ccount = int(vv)
                elif kk == 'value':
                    cval = float(vv)
            ir['const_pre'] = (caddr, ccount, cval)
        elif k == 'acu_text':
            ir['acu_text'] = {'addr': int(p[1], 0), 'ins': []}
            sec = 'acu_text'
        elif k == 'vpu_cmd':
            ir['vpu_cmd'] = {'blocks': []}
            sec = 'vpu_cmd'
        elif k == 'block':
            ir['vpu_cmd']['blocks'].append({'addr': int(p[1], 0),
                                            'size': int(p[2]), 'pairs': []})
        elif k == 'vpu_text':
            ir['vpu_text'] = {'addr': int(p[1], 0), 'ins': []}
            sec = 'vpu_text'
        elif k == 'blob_hex':
            ir['blob'] = bytes.fromhex(p[1])
            sec = None
        elif k == 'spec':
            sec = 'spec'
        else:
            if sec == 'acu_text':
                ir['acu_text']['ins'].append((p[0], int(p[1], 16)))
            elif sec == 'vpu_cmd':
                ir['vpu_cmd']['blocks'][-1]['pairs'].append(
                    (int(p[0], 16), int(p[1], 16), p[2]))
            elif sec == 'vpu_text':
                ir['vpu_text']['ins'].append((int(p[0], 16), int(p[1], 16)))
            elif sec == 'spec':
                if k == 'buf':
                    ir['bufs'].append((int(p[1]), int(p[2]), int(p[3])))
                elif k == 'core':
                    ir['patches'].append((0, int(p[1]), 0, 0))
                elif k in ('addr', 'dev', 'host'):
                    kind = {'addr': 1, 'dev': 2, 'host': 3}[k]
                    ir['patches'].append((kind, int(p[1]), int(p[2]), 0))
                elif k in ('imgdev', 'imghost', 'imgaddr'):
                    kind = {'imgdev': 4, 'imghost': 5, 'imgaddr': 6}[k]
                    ir['patches'].append((kind, int(p[1]), -1, int(p[2])))
                else:
                    raise SystemExit('bad spec line: ' + line)
            else:
                raise SystemExit('unexpected line: ' + line)
    return ir


# ------------------------------------------------------------------ image
def resolve(tok, ir):
    if tok.startswith('@VCMD4('):
        a = int(tok[7:-1], 0)
        return 0x10000000 | (a >> 4)
    if tok.startswith('@VTEXT4('):
        a = int(tok[8:-1], 0)
        return 0x10000000 | (a >> 4)
    if tok.startswith('@VTEXT8('):
        a = int(tok[8:-1], 0)
        return 0x01000000 | (a >> 8)
    return int(tok, 16)


def relocs_from_ir(ir):
    """Return [(image_word_off, kind)] for every image-relative symbol token.

    extract_ir.py symbolizes the image-relative pointers it recognizes as
    @VCMD4/@VTEXT4/@VTEXT8 tokens:
      * @VCMD4(a)  / @VTEXT4(a) : word = 0x10000000 | (a >> 4)  -> kind 0
      * @VTEXT8(a)              : word = 0x01000000 | (a >> 8)  -> kind 1
    These occur in ACU text immediates (32-bit word at acu_addr + ins*8) and
    in VPU task-command pairs (the value word at block_addr + off + 4).
    Plain raw image byte offsets would be kind 2, but no current TAE IR
    contains one; the shifted-image test (tests/test_tae_reloc.c) checks
    completeness for every kernel.
    """
    rel = []
    for i, (imm, op) in enumerate(ir['acu_text']['ins']):
        if isinstance(imm, str) and imm.startswith('@'):
            if imm.startswith('@VTEXT8('):
                kind = 1
            elif imm.startswith('@VCMD4(') or imm.startswith('@VTEXT4('):
                kind = 0
            else:
                raise SystemExit('%s: unknown token %s' % (ir['name'], imm))
            rel.append((ir['acu_text']['addr'] + i * 8, kind))
    for blk in ir['vpu_cmd']['blocks']:
        for o, reg, val in blk['pairs']:
            if isinstance(val, str) and val.startswith('@'):
                if val.startswith('@VTEXT8('):
                    kind = 1
                elif val.startswith('@VCMD4(') or val.startswith('@VTEXT4('):
                    kind = 0
                else:
                    raise SystemExit('%s: unknown token %s'
                                     % (ir['name'], val))
                rel.append((blk['addr'] + o + 4, kind))
    rel.sort()
    return rel


def build_image(ir, shared_low):
    n = ir['image_len']
    img = bytearray(n)
    img[0:IMG_LOW_LEN] = shared_low
    # The first 0x7000 bytes of the low region are graph-dependent and are
    # not referenced by the TAE programs (verified on the board: zeroing them
    # for mm64 leaves the output bit-identical).  Zero them so every TAE
    # kernel has the same canonical low region.
    img[0:LOW_UNUSED_HEAD] = bytes(LOW_UNUSED_HEAD)
    ro = ir['rodata']
    if ir.get('shape') is not None:
        # Parameterised quantInfo: channels = N, q = [0, scale^2, 1, 0].
        # The IR may omit channels/q when a shape line is present; if it
        # does carry them, they must agree with the shape.
        M, N, K, scale = ir['shape']
        eq = [0.0, scale * scale, 1.0, 0.0]
        if ro.get('channels') is not None and ro['channels'] != N:
            raise SystemExit('%s: rodata channels %d != shape N %d'
                             % (ir['name'], ro['channels'], N))
        if ro.get('q') is not None and any(abs(a - b) > 1e-9 for a, b in zip(ro['q'], eq)):
            raise SystemExit('%s: rodata q %s != shape-derived %s'
                             % (ir['name'], ro['q'], eq))
        ro['channels'] = N
        ro['q'] = eq
    if ro.get('channels') is None:
        raise SystemExit('%s: rodata needs channels=... or a shape line' % ir['name'])
    if ir.get('const_pre') is not None:
        off, count, value = ir['const_pre']
        for i in range(count):
            struct.pack_into('<f', img, off + i * 4, value)
    off = ro['addr']
    for c in range(ro['channels']):
        struct.pack_into('<4f', img, off + c * 16, *ro['q'])
    if ro.get('const0') is not None:
        off = ro['const0']
        for i in range(ro['count']):
            struct.pack_into('<f', img, off + i * 4, ro['value'])
    a = ir['acu_text']['addr']
    for i, (imm, op) in enumerate(ir['acu_text']['ins']):
        struct.pack_into('<II', img, a + i * 8, resolve(imm, ir), op)
    for blk in ir['vpu_cmd']['blocks']:
        for o, reg, val in blk['pairs']:
            struct.pack_into('<II', img, blk['addr'] + o, reg,
                             resolve(val, ir))
    a = ir['vpu_text']['addr']
    for i, (imm, op) in enumerate(ir['vpu_text']['ins']):
        struct.pack_into('<II', img, a + i * 8, imm, op)
    return bytes(img)


# ------------------------------------------------------------------ C emit
def c_bytes(name, data, indent='    ', per_line=16):
    lines = ['static const uint8_t %s[%d] = {' % (name, len(data))]
    for i in range(0, len(data), per_line):
        chunk = data[i:i + per_line]
        lines.append(indent + ' '.join('0x%02x,' % b for b in chunk))
    lines.append('};')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir', default=os.path.join(HERE, 'ir'))
    ap.add_argument('--low', default=os.path.join(HERE, 'shared_low.lz4'))
    ap.add_argument('--out', default=os.path.join(REPO, 'src', 'tae', 'tae_data.c'))
    ap.add_argument('--check-image', help='optional oracle image for byte diff')
    ap.add_argument('--mm64k', type=int, metavar='K',
                    help='generate a full image/blob for the M=N=64, '
                         'K=128*n (n>=3, and the K=256 special case) family '
                         'from the parameterised model instead of reading IR '
                         'files')
    ap.add_argument('--out-image', help='with --mm64k: write generated image')
    ap.add_argument('--out-blob', help='with --mm64k: write generated blob')
    ap.add_argument('--out-spec', help='with --mm64k: write mk_run3 spec')
    ap.add_argument('--mm64k-oracle-image',
                    help='with --mm64k: oracle image for functional byte diff')
    args = ap.parse_args()

    if args.mm64k is not None:
        import sys
        sys.path.insert(0, HERE)
        import mm64k
        model = mm64k.load_model()
        low = lz4_decompress(open(args.low, 'rb').read(), IMG_LOW_LEN)
        img = mm64k.build_image(args.mm64k, model, low)
        blob = mm64k.build_blob(args.mm64k, model)
        if args.out_image:
            open(args.out_image, 'wb').write(img)
        if args.out_blob:
            open(args.out_blob, 'wb').write(blob)
        if args.out_spec:
            open(args.out_spec, 'w').write(mm64k.spec_text(args.mm64k, model))
        if args.mm64k_oracle_image:
            orc = open(args.mm64k_oracle_image, 'rb').read()
            total = 0
            for nm, a, b in mm64k.region_list(model, args.mm64k):
                mism = sum(1 for x, y in zip(img[a:b], orc[a:b]) if x != y)
                total += mism
                print('  %-10s 0x%06x..0x%06x: %d mismatches'
                      % (nm, a, b, mism))
            low_mism = sum(1 for x, y in zip(img[:IMG_LOW_LEN],
                                             orc[:IMG_LOW_LEN]) if x != y)
            print('  low        0x000000..0x0a0000: %d mismatches '
                  '(class-dependent)' % low_mism)
            print('functional mismatches (excl. low): %d' % total)
        if not (args.out_image or args.out_blob or args.out_spec
                or args.mm64k_oracle_image):
            print('mm64k K=%d variant=%s image=%d blob=%d bufs=%s'
                  % (args.mm64k, mm64k.variant_for(args.mm64k),
                     len(img), len(blob), mm64k.build_bufs(args.mm64k)))
        return 0

    irs = []
    for path in sorted(glob.glob(os.path.join(args.ir, '*.ir'))):
        irs.append(parse_ir(path))
    if not irs:
        raise SystemExit('no IR files in ' + args.ir)

    low_lz4 = open(args.low, 'rb').read()
    shared_low = lz4_decompress(low_lz4, IMG_LOW_LEN)

    out = []
    w = out.append
    w('/* Generated by kernels/tae/gen_tae.py -- do not edit. */')
    w('#include "s600ops.h"')
    w('#include <stdint.h>')
    w('#include <string.h>')
    w('#include "tae_internal.h"')
    w('')
    w(c_bytes('shared_low_lz4', low_lz4))
    w('')

    for ir in irs:
        img = build_image(ir, shared_low)
        hi = img[IMG_LOW_LEN:]
        hi_lz4 = lz4_compress(hi)
        nm = ir['name'].replace('tae_', '')
        w('/* ---- %s: image %d B, high chunk %d B -> lz4 %d B ---- */'
          % (ir['name'], len(img), len(hi), len(hi_lz4)))
        w(c_bytes('high_lz4_' + nm, hi_lz4))
        w(c_bytes('blob_' + nm, ir['blob'], per_line=12))
        w('static const s600_buf_desc_t bufs_%s[] = {' % nm)
        for idx, size, usage in ir['bufs']:
            w('    { %d, %d, %d },' % (idx, size, usage))
        w('};')
        w('static const s600_patch_t patches_%s[] = {' % nm)
        for kind, off, buf, delta in ir['patches']:
            w('    { %d, %d, %d, %d },' % (kind, off, buf, delta))
        w('};')
        # Relocation table: all @VCMD4/@VTEXT4/@VTEXT8 tokens in the image.
        # A non-NULL table with nreloc==0 means "safe to place at a non-zero
        # arena slot, no image words need rewriting"; the runtime treats
        # reloc==NULL as the legacy base-0 path, so always emit an array.
        relocs = relocs_from_ir(ir)
        w('const s600_reloc_t reloc_%s[] = {' % nm)
        if relocs:
            for off, kind in relocs:
                w('    { 0x%xu, %du },' % (off, kind))
        else:
            w('    { 0x0u, 0u }, /* placeholder; nreloc == 0 */')
        w('};')
        w('uint8_t s600__tae_img_%s[%d];' % (nm, len(img)))
        w('const s600_kernel_t s600_kernel_%s = {' % ir['name'])
        w('    "%s",' % ir['name'])
        w('    blob_%s, sizeof(blob_%s),' % (nm, nm))
        w('    s600__tae_img_%s, %d,' % (nm, len(img)))
        w('    bufs_%s, sizeof(bufs_%s) / sizeof(bufs_%s[0]),' % (nm, nm, nm))
        w('    patches_%s, sizeof(patches_%s) / sizeof(patches_%s[0]),'
          % (nm, nm, nm))
        w('    reloc_%s, %d' % (nm, len(relocs)))
        w('};')
        w('')
        if args.check_image:
            orc = open(args.check_image, 'rb').read()
            ro = ir['rodata']
            regions = [(LOW_UNUSED_HEAD, IMG_LOW_LEN, 'low_common')]
            if ir.get('const_pre') is not None:
                a0, cnt, _ = ir['const_pre']
                regions.append((a0, a0 + cnt * 4, 'const_pre'))
            regions.append((ro['addr'], ro['addr'] + ro['channels'] * 16, 'quant'))
            if ro.get('const0') is not None:
                regions.append((ro['const0'], ro['const0'] + ro['count'] * 4, 'const0'))
            regions += [(ir['acu_text']['addr'], ir['acu_text']['addr'] + len(ir['acu_text']['ins']) * 8, 'acu_text')]
            for blk in ir['vpu_cmd']['blocks']:
                regions.append((blk['addr'], blk['addr'] + blk['size'],
                                'vpu_cmd@%x' % blk['addr']))
            regions.append((ir['vpu_text']['addr'],
                            ir['vpu_text']['addr'] + len(ir['vpu_text']['ins']) * 8,
                            'vpu_text'))
            total = 0
            print('  (low head [0,0x%x) is zeroed by the generator and ignored)' % LOW_UNUSED_HEAD)
            for a, b, nmr in regions:
                if len(orc) < b:
                    print('  %-8s oracle too short' % nmr); continue
                mism = sum(1 for x, y in zip(img[a:b], orc[a:b]) if x != y)
                total += mism
                print('  %-8s 0x%06x..0x%06x: %d mismatches' % (nmr, a, b, mism))
                if mism:
                    for i in range(a, b):
                        if img[i] != orc[i]:
                            print('    first @0x%x gen=%02x oracle=%02x' % (i, img[i], orc[i])); break
            print('byte-diff %s: functional mismatches=%d' % (ir['name'], total))

    w('static int g_tae_inited;')
    w('void s600__tae_init_static(void)')
    w('{')
    w('    uint8_t *low;')
    w('    if (g_tae_inited) return;')
    w('    low = s600__tae_low_buf();')
    w('    if (s600__tae_lz4_decompress(shared_low_lz4, sizeof(shared_low_lz4),')
    w('                                low, S600_TAE_LOW_LEN) != 0) return;')
    for ir in irs:
        nm = ir['name'].replace('tae_', '')
        w('    memcpy(s600__tae_img_%s, low, S600_TAE_LOW_LEN);' % nm)
        w('    if (s600__tae_lz4_decompress(high_lz4_%s, sizeof(high_lz4_%s),' % (nm, nm))
        w('                                s600__tae_img_%s + S600_TAE_LOW_LEN,' % nm)
        w('                                (size_t)sizeof(s600__tae_img_%s) - S600_TAE_LOW_LEN) != 0) return;' % nm)
    w('    g_tae_inited = 1;')
    w('}')
    w('extern void s600__tae_init_static(void);')
    w('__attribute__((constructor))')
    w('static void s600__tae_data_init(void) { s600__tae_init_static(); }')
    w('')
    open(args.out, 'w').write('\n'.join(out))
    print('wrote %s (%d kernels, %.1f KB)' % (args.out, len(irs), os.path.getsize(args.out) / 1024))


if __name__ == '__main__':
    raise SystemExit(main())
