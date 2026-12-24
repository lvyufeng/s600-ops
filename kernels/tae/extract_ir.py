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
  * shared low 0xa0000      -> shared_low.lz4 (graph independent VPU data)

Usage:
    python3 kernels/tae/extract_ir.py NAME IMG_BIN BLOB_BEFORE SPEC OUT_IR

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
        if secs and '.horizon.acu_elf' in secs and '.horizon.vpu_elf' in secs:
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
    for line in open(path):
        p = line.split()
        if not p:
            continue
        k = p[0]
        if k == 'buf':
            bufs.append((int(p[1]), int(p[2]), int(p[3])))
        elif k == 'core':
            patches.append(('core', int(p[1]), 0))
        elif k in ('addr', 'dev', 'host'):
            patches.append((k, int(p[1]), int(p[2])))
        elif k in ('imgdev', 'imghost', 'imgaddr'):
            patches.append((k, int(p[1]), int(p[2])))
    return bufs, patches


def main():
    if len(sys.argv) != 6:
        print(__doc__)
        return 1
    name, img_path, blob_path, spec_path, out_path = sys.argv[1:6]
    im = open(img_path, 'rb').read()
    blob = bytearray(open(blob_path, 'rb').read())
    bufs, patches = parse_spec(spec_path)

    outer_base, outer = find_outer_elf(im)
    acu_base = outer['.horizon.acu_elf']['off']
    vpu_base = outer['.horizon.vpu_elf']['off']
    acu = parse_elf(im, acu_base)
    vpu = parse_elf(im, vpu_base)
    vpu_syms = elf_symbols(im, vpu_base, vpu)

    # ---- ACU rodata -> parameters ----
    ro = acu['.rodata']
    ro_off, ro_len = ro['off'], ro['size']
    rod = im[ro_off:ro_off + ro_len]
    q = struct.unpack_from('<4f', rod, 0)
    channels = 0
    while (channels + 1) * 16 <= ro_len:
        x = struct.unpack_from('<4f', rod, channels * 16)
        if x[0] == 0.0 and abs(x[1] - q[1]) < 1e-12 and x[2] == 1.0 and x[3] == 0.0:
            channels += 1
        else:
            break
    assert channels > 0, 'no quantInfo pattern in .rodata'
    rest = rod[channels * 16:]
    const0 = None
    if rest:
        cnt = len(rest) // 4
        vals = struct.unpack_from('<%df' % cnt, rest, 0)
        assert all(v == 1.0 for v in vals), 'unexpected constant_0 (not all 1.0f)'
        const0 = (ro_off + channels * 16, cnt)

    acu_text = acu['.text']
    acu_addr, acu_len = acu_text['off'], acu_text['size']

    # ---- VPU layout from symbols ----
    vpu_cmds = []
    vpu_insts = []
    for nm, val, size in vpu_syms:
        if '_vpu_task_command_' in nm:
            vpu_cmds.append((vpu_base + val, size, nm.rsplit('_', 1)[-1]))
        elif '_vpu_inst_' in nm:
            vpu_insts.append((vpu_base + val, size))
    vpu_cmds.sort(key=lambda x: int(x[2]))
    assert vpu_cmds and vpu_insts, 'missing VPU symbols'
    vtext_addr = min(a for a, _ in vpu_insts)
    vtext_end = max(a + s for a, s in vpu_insts)
    vtext_len = vtext_end - vtext_addr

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
    w('image_len 0x%x' % IMAGE_LEN)
    w('outer_elf 0x%x' % outer_base)
    w('low_region shared_low.lz4 0x0')
    roline = ('rodata 0x%x channels=%d q=%.9g,%.9g,%.9g,%.9g'
              % (ro_off, channels, q[0], q[1], q[2], q[3]))
    if const0:
        roline += ' const0=0x%x count=%d value=1' % const0
    w(roline)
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
