#!/usr/bin/env python3
"""extract_ir.py -- developer tool: turn a captured TAE/ACU kernel into the
structured IR stored under kernels/tae/ir/.

This script is NOT used when building the library.  It parses the hbm image's
embedded ELF headers/symbols, so it works for any shape whose layout follows
the hbdk pattern, and removes every base-dependent value:

  * ACU instruction stream  -> list of (imm32, op32) words; VPU task command
    pointers are replaced by symbolic tokens
  * ACU .rodata             -> parameters (quantInfo pattern + optional 1.0f
    constant buffer)
  * VPU task commands       -> (reg, value) word pairs per block; VPU
    instruction PCs are replaced by symbolic tokens
  * VPU template code       -> list of (imm32, op32) words
  * blob                    -> canonical template (runtime-patched fields
    zeroed) + patch table
  * shared low 0xa0000      -> shared_low.lz4 (currently the L0 codegen
    class; other shape classes use different low data, see docs/tae_acu_ir.md §10)

Usage:
    python3 kernels/tae/extract_ir.py NAME IMG_BIN BLOB_BEFORE SPEC OUT_IR \
            [M N K SCALE]

If M N K SCALE are given, a `shape M N K SCALE` line is written to the IR;
gen_tae.py then derives quantInfo (channels=N, q=[0,scale^2,1,0]) from it
instead of trusting the per-shape numbers.

The capture itself is never stored in the repository.
"""
import struct
import sys

IMAGE_LEN = 0x150000   # conservative capture image size


def parse_elf(im, base):
    e = im[base:base + 64]
    if e[:4] != b'\x7fELF':
        return None
    e_shoff = struct.unpack_from('<Q', e, 40)[0]
    e_shentsize = struct.unpack_from('<H', e, 58)[0]
    e_shnum = struct.unpack_from('<H', e, 60)[0]
    e_shstrndx = struct.unpack_from('<H', e, 62)[0]
    if e_shoff == 0 or e_shnum == 0 or e_shnum > 200:
        return None

    def sh(k):
        o = base + e_shoff + k * e_shentsize
        return struct.unpack('<IIQQQQIIQQ', im[o:o + 64])

    shstr = sh(e_shstrndx)
    sbase = base + shstr[4]
    secs = {}
    for k in range(e_shnum):
        name, typ, flags, addr, offset, size, link, info, align, entsize = sh(k)
        nm = im[sbase + name:im.find(b'\0', sbase + name)].decode(errors='replace')
        secs[nm] = {'off': base + offset, 'size': size, 'link': link,
                    'entsize': entsize}
    return secs


def find_outer_elf(im):
    pos = 0
    while True:
        pos = im.find(b'\x7fELF', pos)
        if pos < 0:
            raise SystemExit('no outer hbm ELF found')
        secs = parse_elf(im, pos)
        # int8-input ACU-only kernels have no .horizon.vpu_elf section.
        if secs and '.horizon.acu_elf' in secs:
            return pos, secs
        pos += 4


def elf_symbols(im, base, secs):
    if '.symtab' not in secs:
        return []
    st = secs['.symtab']
    strtab = im[secs['.strtab']['off']:secs['.strtab']['off'] + secs['.strtab']['size']]
    out = []
    for o in range(st['off'], st['off'] + st['size'], 24):
        name, info, other, shndx, val, size = struct.unpack_from('<IBBHQQ', im, o)
        nm = strtab[name:strtab.find(b'\0', name)].decode(errors='replace')
        out.append((nm, val, size))
    return out


def parse_spec(path):
    bufs, patches = [], []
    img_size = None
    for line in open(path):
        p = line.split()
        if not p:
            continue
        k = p[0]
        if k == 'buf':
            bufs.append((int(p[1]), int(p[2]), int(p[3])))
        elif k == 'img_size':
            img_size = int(p[1])
        elif k == 'core':
            patches.append(('core', int(p[1]), 0))
        elif k in ('addr', 'dev', 'host'):
            patches.append((k, int(p[1]), int(p[2])))
        elif k in ('imgdev', 'imghost', 'imgaddr'):
            patches.append((k, int(p[1]), int(p[2])))
    return bufs, patches, img_size


def main():
    if len(sys.argv) not in (6, 10):
        print(__doc__)
        return 1
    name, img_path, blob_path, spec_path, out_path = sys.argv[1:6]
    shape = None
    if len(sys.argv) == 10:
        shape = (int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]),
                 float(sys.argv[9]))
    im = open(img_path, 'rb').read()
    blob = bytearray(open(blob_path, 'rb').read())
    bufs, patches, img_size = parse_spec(spec_path)
    if img_size is None:
        img_size = IMAGE_LEN

    outer_base, outer = find_outer_elf(im)
    acu_base = outer['.horizon.acu_elf']['off']
    acu = parse_elf(im, acu_base)
    vpu_present = '.horizon.vpu_elf' in outer
    if vpu_present:
        vpu_base = outer['.horizon.vpu_elf']['off']
        vpu = parse_elf(im, vpu_base)
        vpu_syms = elf_symbols(im, vpu_base, vpu)
    else:
        vpu_base = None
        vpu = {}
        vpu_syms = []

    # ---- ACU rodata -> parameters ----
    # The .rodata section is a concatenation of zero, one or two all-1.0f
    # constant buffers and the quantInfo table.  The table is not always at
    # the start (rectangular / non-64-multiple shapes put a constant buffer
    # before it), so search for the longest run of
    #   (0.0, 1/scale, 1.0, 0.0)
    # records, then verify that everything else is 1.0f.
    ro = acu['.rodata']
    ro_off, ro_len = ro['off'], ro['size']
    rod = im[ro_off:ro_off + ro_len]
    # Collect matching records in one pass, then find the longest contiguous
    # same-scale run.  (A naive scan re-counting the run at every position is
    # O(channels^2) and hangs on lm_head-sized rodata: 151936 records.)
    matches = []
    for pos in range(0, ro_len - 15, 16):
        x = struct.unpack_from('<4f', rod, pos)
        if x[0] == 0.0 and x[2] == 1.0 and x[3] == 0.0 and x[1] > 0.0:
            matches.append((pos, x))
    best = (0, 0, None)
    if matches:
        run_pos, run_x = matches[0]
        run_len = 1
        prev = run_pos
        for pos, x in matches[1:]:
            if pos == prev + 16 and abs(x[1] - run_x[1]) < 1e-12:
                run_len += 1
            else:
                if run_len > best[0]:
                    best = (run_len, run_pos, run_x)
                run_pos, run_x, run_len = pos, x, 1
            prev = pos
        if run_len > best[0]:
            best = (run_len, run_pos, run_x)
    channels, qpos, q = best
    assert channels > 0, 'no quantInfo pattern in .rodata'
    qaddr = ro_off + qpos

    def _ones_count(start, length, what):
        assert length % 4 == 0, '%s is not a whole number of floats' % what
        cnt = length // 4
        if cnt:
            vals = struct.unpack_from('<%df' % cnt, im, start)
            assert all(v == 1.0 for v in vals), 'unexpected %s (not all 1.0f)' % what
        return cnt

    const_pre = None
    if qpos:
        const_pre = (ro_off, _ones_count(ro_off, qpos, 'constant_pre'))
    post_off = qpos + channels * 16
    post_len = ro_len - post_off
    const0 = None
    if post_len:
        cnt = _ones_count(ro_off + post_off, post_len, 'constant_0')
        const0 = (ro_off + post_off, cnt)

    acu_text = acu['.text']
    acu_addr, acu_len = acu_text['off'], acu_text['size']

    # ---- VPU layout from symbols ----
    vpu_cmds = []
    vpu_insts = []
    if vpu_present:
        for nm, val, size in vpu_syms:
            if '_vpu_task_command_' in nm:
                vpu_cmds.append((vpu_base + val, size, nm.rsplit('_', 1)[-1]))
            elif '_vpu_inst_' in nm:
                vpu_insts.append((vpu_base + val, size))
    vpu_cmds.sort(key=lambda x: int(x[2]))
    if vpu_present:
        assert vpu_cmds and vpu_insts, 'missing VPU symbols'
        vtext_addr = min(a for a, _ in vpu_insts)
        vtext_end = max(a + s for a, s in vpu_insts)
        vtext_len = vtext_end - vtext_addr
    else:
        vtext_addr = 0
        vtext_end = 0
        vtext_len = 0

    # ---- token helpers ----
    def tok(v):
        if (v & 0xF0000000) == 0x10000000:
            a = (v & 0x0FFFFFFF) << 4
            for ca, csz, _ in vpu_cmds:
                if a == ca:
                    return '@VCMD4(0x%x)' % a
            if vtext_addr <= a < vtext_end:
                return '@VTEXT4(0x%x)' % a
        if (v & 0xFF000000) == 0x01000000:
            a = (v & 0x00FFFFFF) << 8
            if vtext_addr <= a < vtext_end:
                return '@VTEXT8(0x%x)' % a
        return '%08x' % v

    # ---- canonical blob: zero every runtime-patched field ----
    for kind, off, arg in patches:
        if kind == 'core':
            struct.pack_into('<I', blob, off, 0xFFFFFFFF)
        else:
            struct.pack_into('<Q', blob, off, 0)

    out = []
    w = out.append
    w('# TAE/ACU kernel structured IR (generated by extract_ir.py from a')
    w('# development oracle; no capture bytes are stored: the program is')
    w('# described as instruction words + configuration fields).')
    w('# tokens: @VCMD4(a)  = 0x10000000 | (a >> 4)   (a = VPU task cmd addr)')
    w('#         @VTEXT4(a) = 0x10000000 | (a >> 4)   (a = VPU code addr)')
    w('#         @VTEXT8(a) = 0x01000000 | (a >> 8)   (a = VPU code addr)')
    w('kernel %s' % name)
    if shape is not None:
        w('shape %d %d %d %g' % shape)
    w('image_len 0x%x' % img_size)
    w('outer_elf 0x%x' % outer_base)
    w('low_region shared_low.lz4 0x0')
    roline = ('rodata 0x%x channels=%d q=%.9g,%.9g,%.9g,%.9g'
              % (qaddr, channels, q[0], q[1], q[2], q[3]))
    if const0:
        roline += ' const0=0x%x count=%d value=1' % const0
    w(roline)
    if const_pre:
        w('const_pre 0x%x count=%d value=1' % const_pre)
    w('')
    w('acu_text 0x%x' % acu_addr)
    for i in range(acu_len // 8):
        imm, op = struct.unpack_from('<II', im, acu_addr + i * 8)
        w('  %s %08x' % (tok(imm), op))
    w('')
    w('vpu_cmd')
    for ca, csz, idx in vpu_cmds:
        w('block 0x%x %d' % (ca, csz))
        for o in range(0, csz, 8):
            a, v = struct.unpack_from('<II', im, ca + o)
            if a == 0 and v == 0:
                continue
            w('  %02x %08x %s' % (o, a, tok(v)))
    w('')
    w('vpu_text 0x%x' % vtext_addr)
    for i in range(vtext_len // 8):
        imm, op = struct.unpack_from('<II', im, vtext_addr + i * 8)
        w('  %08x %08x' % (imm, op))
    w('')
    w('blob_hex %s' % bytes(blob).hex())
    w('spec')
    for b in bufs:
        w('  buf %d %d %d' % b)
    for kind, off, arg in patches:
        if kind == 'core':
            w('  core %d' % off)
        else:
            w('  %s %d %d' % (kind, off, arg))
    open(out_path, 'w').write('\n'.join(out) + '\n')
    ntok = sum(1 for l in out if '@' in l and not l.startswith('#'))
    print('wrote %s: %d ACU instr (%d B), %d VPU instr (%d B), %d patches, '
          '%d blob, %d tokens'
          % (out_path, acu_len // 8, acu_len, vtext_len // 8, vtext_len,
             len(patches), len(blob), ntok))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
