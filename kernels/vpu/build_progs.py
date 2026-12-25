#!/usr/bin/env python3
"""build_progs.py -- pack captured elementwise VPU programs into our compact
image layout and emit kernels/vpu/vpu_progs.py.

This is a *development* tool: it reads board captures (full hbdk image +
task blob + derived spec) of the prebuilt oplib kernels and produces a
self-contained table of LZ4-compressed images, blobs, patches and buffer
descriptions.  The library and gen_vpu_self.py only consume the emitted
vpu_progs.py; no capture / hbdk file is needed at build or run time.

Usage:
    python3 kernels/vpu/build_progs.py --caps <dir> [--out vpu_progs.py]

<dir> must contain, for each captured (op, bucket n):
    <op>_<n>_i.bin   captured hbm image
    <op>_<n>_b.bin   captured task blob (before run)
    <op>_<n>_s.txt   derived spec (bufs + patches, see tools/derive_spec.py)
"""
import argparse
import base64
import glob
import re
import os
import struct
import sys

IMG_LEN = 0x28000          # must match S600_VPU_IMAGE_LEN
TEXT_OFF = 0x1000
BUCKETS = [8, 16, 32, 64, 128, 256, 512, 1024]
OPS = ["log", "sigmoid", "rsqrt", "abs", "tanh", "pow", "mod", "swish",
       "leaky_relu", "elu", "gelu", "softplus", "erf", "sinh", "cosh",
       "sign", "reciprocal", "ceil", "floor", "round", "tan"]
# pair0 header -> command length in bytes
CMD_LEN = {0x10017: 0xd0, 0x1001a: 0xe0, 0x1001b: 0xf0, 0x1001d: 0x100,
           0x10027: 0x150, 0x1002c: 0x170}
PATCH_KIND = {"core": 0, "addr": 1, "dev": 2, "host": 3,
              "imgdev": 4, "imghost": 5, "imgaddr": 6}


# ------------------------------------------------------------------ lz4
def lz4_compress(src):
    """Raw LZ4 block compressor (overlapping matches allowed)."""
    src = bytes(src)
    n = len(src)
    out = bytearray()
    if n == 0:
        return b""
    table = {}
    prev = [-1] * n
    i = 0
    anchor = 0
    while i + 4 <= n:
        key = src[i:i + 4]
        ref = table.get(key, -1)
        prev[i] = ref
        table[key] = i
        # find the newest candidate at distance >= 4 (overlapping matches
        # with offset 1..3 are legal LZ4 and the decoder copies bytewise)
        while ref >= 0 and i - ref < 4:
            ref = prev[ref]
        if ref >= 0 and i - ref <= 65535:
            m = 4
            maxm = n - i
            while m < maxm and src[ref + m] == src[i + m]:
                m += 1
            litlen = i - anchor
            out.append((min(litlen, 15) << 4) | min(m - 4, 15))
            if litlen >= 15:
                l = litlen - 15
                while l >= 255:
                    out.append(255)
                    l -= 255
                out.append(l)
            out += src[anchor:i]
            off = i - ref
            out.append(off & 0xff)
            out.append((off >> 8) & 0xff)
            if m - 4 >= 15:
                l = m - 4 - 15
                while l >= 255:
                    out.append(255)
                    l -= 255
                out.append(l)
            i += m
            anchor = i
        else:
            i += 1
    litlen = n - anchor
    out.append(min(litlen, 15) << 4)
    if litlen >= 15:
        l = litlen - 15
        while l >= 255:
            out.append(255)
            l -= 255
        out.append(l)
    out += src[anchor:]
    return bytes(out)


# ------------------------------------------------------------ spec/blob parse
def u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def parse_spec(path):
    d = {"imgdev": {}, "bufs": [], "lines": []}
    for line in open(path):
        t = line.split()
        if not t:
            continue
        d["lines"].append(t)
        if t[0] == "n":
            d["n"] = int(t[1])
        elif t[0] == "nbuf":
            d["nbuf"] = int(t[1])
        elif t[0] == "buf":
            d["bufs"].append((int(t[1]), int(t[2]), int(t[3])))
        elif t[0] in ("imgdev", "imghost", "imgaddr"):
            d["imgdev"][int(t[1])] = int(t[2])
    return d


def parse_blob(b):
    r = 0x88 + u32(b, 0x88)
    v = r + 8 + u32(b, r + 8)
    n = u32(b, v)
    ms = []
    for i in range(n):
        e = v + 4 + 4 * i
        t = e + u32(b, e)
        vt = t - i32(b, t)
        vs = u16(b, vt)
        offs = [u16(b, vt + 4 + 2 * j) for j in range((vs - 4) // 2)]
        f = lambda j: (t + offs[j]) if j < len(offs) and offs[j] else 0
        ms.append(dict(t=t, s=u64(b, f(1)), f5=t + 24))
    return ms


# --------------------------------------------------------------- packing
def a256(x):
    return (x + 255) & ~255


def tpl_size(img, start):
    """Every VPU template ends with (0xc0000000, 0x8c000000)."""
    for off in range(0, 4096 - 7, 8):
        if start + off + 8 > len(img):
            break
        imm, opw = struct.unpack_from("<II", img, start + off)
        if imm == 0xC0000000 and opw == 0x8C000000:
            return off + 8
    raise RuntimeError("no template epilogue at %#x" % start)


def cmd_length(img, co, next_co):
    """Actual command length: scan until the next command/template or a
    template-start word.  Handles old and large-N command headers."""
    p0 = u32(img, co)
    if p0 in CMD_LEN:
        return CMD_LEN[p0]
    lim = (next_co - co) if next_co is not None else 0x400
    last = -1
    k = 0
    while k * 8 < lim:
        r, v = struct.unpack_from("<II", img, co + k * 8)
        if k > 0 and (r & 0xFFFFF000) == 0x15400000 and v < 0x2000:
            break
        if r or v:
            last = k
        k += 1
    if last < 0:
        raise RuntimeError("empty command at %#x" % co)
    return (last + 1) * 8


def pack_capture(img, blob, spec, op):
    spd = parse_spec(spec)
    ms = parse_blob(blob)
    for m in ms:
        m["delta"] = spd["imgdev"].get(m["f5"])
    assert ms[0]["delta"] is not None
    text_delta, text_size = ms[0]["delta"], ms[0]["s"]
    rols = [m for m in ms[1:] if m["delta"] is not None]
    assert len(rols) <= 1, [hex(m["s"]) for m in rols]
    ro_delta = rols[0]["delta"] if rols else None
    ro_size = rols[0]["s"] if rols else 0
    text = bytearray(img[text_delta:text_delta + text_size])
    rodata = bytes(img[ro_delta:ro_delta + ro_size]) if rols else b""

    # call instructions: imm high nibble 1 AND opword 0xf8c1*/0xf8c2*
    # (small buckets can contain unrelated constants with high nibble 1)
    CALL_OPW = (0xF8C10001, 0xF8C10011, 0xF8C20001, 0xF8C20011)
    call_sites = []
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", text, i * 8)
        if (imm >> 28) == 1 and opw in CALL_OPW:
            call_sites.append((i * 8, (imm & 0x0FFFFFFF) << 4))
    extra = []
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", text, i * 8)
        in_img = (text_delta <= imm < text_delta + text_size or
                  (rols and ro_delta <= imm < ro_delta + ro_size))
        if (imm >> 28) != 1 and in_img:
            extra.append((i * 8, imm, opw))
    if extra:
        raise RuntimeError("unrelocated image immediate in %s: %r" % (op, extra[:4]))

    old_cmds = sorted(set(c for _, c in call_sites))
    cmds = {}
    tpl_info = {}
    for ci, co in enumerate(old_cmds):
        nxt = old_cmds[ci + 1] if ci + 1 < len(old_cmds) else None
        clen = cmd_length(img, co, nxt)
        if nxt is not None:
            assert clen <= nxt - co, (hex(co), hex(clen), hex(nxt - co))
        raw = bytearray(img[co:co + clen])
        tpl = None
        for k in range(clen // 8):
            r, v = struct.unpack_from("<II", raw, k * 8)
            if r == 0xF0003048:
                tpl = (v & 0x0FFFFFFF) << 4
        if tpl is None:
            raise RuntimeError("cmd without template at %#x in %s" % (co, op))
        tpl_info[tpl] = tpl_size(img, tpl)
        cmds[co] = (bytes(raw), tpl)

    # dedup templates by content
    uniq_tpls = []
    tpl_by_old = {}
    for old in tpl_info:
        data = bytes(img[old:old + tpl_info[old]])
        target = None
        for d, olds in uniq_tpls:
            if d == data:
                target = olds
                break
        if target is None:
            uniq_tpls.append([data, [old]])
            target = uniq_tpls[-1][1]
        else:
            target.append(old)
    off = a256(TEXT_OFF + text_size)
    ro_off = a256(off) if rols else 0
    used = a256(ro_off + ro_size) if rols else off
    tpl_new_off = {}
    tpl_blob = []
    for data, olds in uniq_tpls:
        used = a256(used)
        tpl_blob.append((used, data))
        for old in olds:
            tpl_new_off[old] = used
        used += len(data)

    # relocate + dedup commands; record parameter slots (leaky_relu slope)
    uniq_cmds = []
    cmd_new_off = {}
    params_old = []  # (old_cmd, pair_idx) for F0016024 == default slope
    for old in old_cmds:
        data, old_tpl = cmds[old]
        b = bytearray(data)
        newoff = tpl_new_off[old_tpl]
        for k in range(len(b) // 8):
            r, v = struct.unpack_from("<II", b, k * 8)
            if r == 0xF0003048:
                struct.pack_into("<I", b, k * 8 + 4, 0x10000000 | (newoff >> 4))
            elif r == 0xF000401C:
                struct.pack_into("<I", b, k * 8 + 4, 0x01000000 | (newoff >> 8))
            elif op == "leaky_relu" and r == 0xF0016024 and v == 0x3C23D70A:
                params_old.append((old, k))
        b = bytes(b)
        target = None
        for d, olds in uniq_cmds:
            if d == b:
                target = olds
                break
        if target is None:
            uniq_cmds.append([b, [old]])
            target = uniq_cmds[-1][1]
        else:
            target.append(old)
    used = a256(used)
    cmd_blob = []
    for data, olds in uniq_cmds:
        used = a256(used)
        cmd_blob.append((used, data))
        for old in olds:
            cmd_new_off[old] = used
        used += len(data)

    img_len = max(0x1000, (used + 0xFFF) & ~0xFFF)
    if img_len > IMG_LEN:
        raise RuntimeError("packed image too large: %s %#x" % (op, img_len))
    out = bytearray(img_len)
    for toff, oldc in call_sites:
        struct.pack_into("<I", text, toff, 0x10000000 | (cmd_new_off[oldc] >> 4))
    out[TEXT_OFF:TEXT_OFF + text_size] = text
    if rols:
        out[ro_off:ro_off + ro_size] = rodata
    for noff, data in tpl_blob:
        out[noff:noff + len(data)] = data
    for noff, data in cmd_blob:
        out[noff:noff + len(data)] = data

    # parameters (image offsets of the 32-bit float slots)
    params = []
    for old, k in params_old:
        params.append(cmd_new_off[old] + k * 8 + 4)

    # ---- relocation table (image is position dependent) -----------------
    # The image contains absolute image-relative addresses at two kinds of
    # sites:
    #   kind 0: 0x1??????? words  (off>>4)  in text call instructions and in
    #           command pairs whose first word is 0xF0003048 (template ref)
    #   kind 1: 0x01?????? words (off>>8)   in command pairs whose first word
    #           is 0xF000401C (second template reference form)
    # Scan the FINAL packed image so the recorded word offsets are exact.
    # Any other image-range immediate in text or command regions is an
    # unexpected relocation site and must fail (unless it is a small literal:
    # image data starts at TEXT_OFF, so decoded offsets < TEXT_OFF are not
    # image pointers, e.g. the 0x01000001 flag literal in some reduce cmds).
    img_lo = TEXT_OFF
    def _looks_img0(w):
        return (w >> 28) == 1 and img_lo <= ((w & 0x0FFFFFFF) << 4) < img_len
    def _looks_img1(w):
        return (w >> 24) == 1 and img_lo <= ((w & 0x00FFFFFF) << 8) < img_len
    reloc = []
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", out, TEXT_OFF + i * 8)
        if (imm >> 28) == 1 and opw in CALL_OPW:
            tgt = (imm & 0x0FFFFFFF) << 4
            if not (img_lo <= tgt < img_len):
                raise RuntimeError("call target out of image in %s @%#x: %#x"
                                   % (op, TEXT_OFF + i * 8, imm))
            reloc.append((TEXT_OFF + i * 8, 0))
        elif _looks_img0(imm) or _looks_img1(imm):
            raise RuntimeError("unexpected image-range immediate in text of %s "
                               "@%#x: %#x" % (op, TEXT_OFF + i * 8, imm))
    for noff, data in cmd_blob:
        for k in range(len(data) // 8):
            r, v = struct.unpack_from("<II", out, noff + k * 8)
            if r == 0xF0003048:
                tgt = (v & 0x0FFFFFFF) << 4
                if (v >> 28) != 1 or not (img_lo <= tgt < img_len):
                    raise RuntimeError("bad kind-0 template ref in %s @%#x: %#x"
                                       % (op, noff + k * 8 + 4, v))
                reloc.append((noff + k * 8 + 4, 0))
            elif r == 0xF000401C:
                tgt = (v & 0x00FFFFFF) << 8
                if (v >> 24) != 1 or not (img_lo <= tgt < img_len):
                    raise RuntimeError("bad kind-1 template ref in %s @%#x: %#x"
                                       % (op, noff + k * 8 + 4, v))
                reloc.append((noff + k * 8 + 4, 1))
            else:
                if _looks_img0(r) or _looks_img1(r):
                    raise RuntimeError("unexpected image-range word in cmd of %s "
                                       "@%#x: %#x" % (op, noff + k * 8, r))
                if _looks_img0(v) or _looks_img1(v):
                    raise RuntimeError("unexpected image-range value in cmd of %s "
                                       "@%#x: %#x" % (op, noff + k * 8 + 4, v))
    reloc.sort()
    if len(set(reloc)) != len(reloc):
        raise RuntimeError("duplicate reloc entry in %s" % op)

    # patches
    patches = []
    for t in spd["lines"]:
        k = t[0]
        if k not in PATCH_KIND:
            continue
        kind = PATCH_KIND[k]
        if k in ("addr", "dev", "host"):
            patches.append((kind, int(t[1]), int(t[2]), 0))
        elif k == "core":
            patches.append((kind, int(t[1]), -1, 0))
        else:
            oldd = int(t[2])
            if oldd == text_delta:
                newd = TEXT_OFF
            elif rols and oldd == ro_delta:
                newd = ro_off
            else:
                raise RuntimeError("unexpected image delta %#x in %s" % (oldd, op))
            patches.append((kind, int(t[1]), -1, newd))
    bufs = [list(x) for x in spd["bufs"]]
    # Normalise binary input order.  hbdk sometimes lists the two input
    # memory spaces the other way round (e.g. mod buckets 8 and 16 have the
    # first operand field pointing at buffer 1).  The lowest-offset `addr`
    # patch is always the first semantic operand; make it buffer 0.
    ins = sorted(b[0] for b in bufs if b[2] == 1)
    addrs = sorted((p for p in patches if p[0] == PATCH_KIND["addr"]),
                   key=lambda p: p[1])
    if len(ins) == 2 and len(addrs) >= 2 and {addrs[0][2], addrs[1][2]} == set(ins):
        l, r = addrs[0][2], addrs[1][2]
        if (l, r) != (ins[0], ins[1]):
            mp = {l: r, r: l}
            for b in bufs:
                if b[0] in mp:
                    b[0] = mp[b[0]]
            bufs.sort(key=lambda b: b[0])
            patches = [(k, off, mp.get(buf, buf) if buf >= 0 else buf, delta)
                       for (k, off, buf, delta) in patches]
    return dict(image=bytes(out), img_len=img_len, blob=bytes(blob),
                bufs=bufs, patches=patches,
                params=params, reloc=reloc, n=spd["n"])


# --------------------------------------------------------------- emit
def b85(data):
    s = base64.b85encode(data).decode("ascii")
    return "(\n" + "\n".join('        "%s"' % s[i:i + 100] for i in range(0, len(s), 100)) + "\n    )"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "vpu_progs.py"))
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    caps = args.caps

    # Discover captures by filename: <prog>_<bucket>_{i.bin,b.bin,s.txt}.
    # Program names may contain dots (e.g. f16.binary.add, f16.silu).
    groups = {}
    for sf in glob.glob(os.path.join(caps, "*_s.txt")):
        fn = os.path.basename(sf)
        m = re.match(r"^(.+)_(\d+)_s\.txt$", fn)
        if not m:
            continue
        op, n = m.group(1), int(m.group(2))
        groups.setdefault(op, {})[n] = os.path.join(caps, "%s_%d" % (op, n))
    progs = {}
    for op in sorted(groups):
        recs = {}
        for n in sorted(groups[op]):
            base = groups[op][n]
            fi, fb, fs = base + "_i.bin", base + "_b.bin", base + "_s.txt"
            if not (os.path.exists(fi) and os.path.exists(fb) and os.path.exists(fs)):
                continue
            r = pack_capture(open(fi, "rb").read(), open(fb, "rb").read(), fs, op)
            # The spec's n is the vector width (small shapes round up to 64;
            # f16 n is derived as bytes//4), so keep the filename bucket n.
            r["vec_n"] = r["n"]
            r["n"] = n
            recs[n] = r
        if not recs:
            continue
        stream = bytearray()
        for n in sorted(recs):
            r = recs[n]
            r["off"] = len(stream)
            stream += r["image"]
            r["img_len"] = len(r["image"])
            del r["image"]
        progs[op] = dict(buckets=recs, stream=bytes(stream),
                         stream_lz4=lz4_compress(stream))

    lines = ["# Generated by kernels/vpu/build_progs.py -- do not edit by hand.",
             "# Packed elementwise VPU programs (LZ4-compressed images, blobs,",
             "# patches, buffer tables).  Regenerate from board captures with:",
             "#   python3 kernels/vpu/build_progs.py --caps <capture dir>",
             "import base64", "",
             "def _b85(s):", "    return base64.b85decode(s.encode('ascii'))", "",
             "PROGS = {"]
    for op in sorted(progs):
        opd = progs[op]
        lines.append('    "%s": {' % op)
        lines.append("        'img_total': %d," % len(opd["stream"]))
        lines.append("        'img_lz4': _b85%s," % b85(opd["stream_lz4"]))
        lines.append("        'buckets': {")
        for n in sorted(opd["buckets"]):
            r = opd["buckets"][n]
            lines.append("            %d: {'n': %d, 'off': %d, 'img_len': %d,"
                         % (n, r["n"], r["off"], r["img_len"]))
            lines.append("                 'bufs': %r, 'patches': %r, 'params': %r,"
                         % (r["bufs"], r["patches"], r["params"]))
            lines.append("                 'reloc': %r," % (r["reloc"],))
            lines.append("                 'blob': _b85%s}," % b85(r["blob"]))
        lines.append("        },")
        lines.append("    },")
    lines.append("}")
    lines.append("")
    open(args.out, "w").write("\n".join(lines))
    total = sum(len(opd["stream_lz4"]) + sum(len(r["blob"]) for r in opd["buckets"].values())
                for opd in progs.values())
    print("emitted %s: %d ops, %d progs, %d bytes compressed payload"
          % (args.out, len(progs), sum(len(v["buckets"]) for v in progs.values()), total))


if __name__ == "__main__":
    main()
