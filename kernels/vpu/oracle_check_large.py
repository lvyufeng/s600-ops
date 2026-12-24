#!/usr/bin/env python3
"""Dev-only byte-diff of the packed large-N/f16 programs against board captures.

For every (program, bucket) found in both `vpu_progs.PROGS` and the capture
directory this script checks, independently of offline packing:

  * ACU text: identical apart from the call-target immediates, and every call
    target in the packed image points at a command that matches the captured
    command after PC relocation;
  * VPU templates: packed template bytes at the relocated PC equal the
    captured template bytes, and every template used by a command is covered;
  * ACU rodata: byte-identical (or both absent);
  * blob: byte-identical to the captured pre-patch blob;
  * buffers / patches: identical to the normalized spec.

Captures are only an oracle for development; the library build/run never reads
them.  Usage (on the board, from the repo root):

    python3 kernels/vpu/oracle_check_large.py --caps ~/vpu_work_p0b/caps
"""
import argparse
import importlib.util
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_progs as bp  # noqa: E402

CALL_OPW = (0xF8C10001, 0xF8C10011, 0xF8C20001, 0xF8C20011)


def load_progs(path):
    spec = importlib.util.spec_from_file_location("vpu_progs_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROGS


def lz4_decompress(src, dst_len):
    src = bytes(src)
    dst = bytearray()
    ip = 0
    while ip < len(src):
        tok = src[ip]
        ip += 1
        lit = tok >> 4
        if lit == 15:
            while True:
                b = src[ip]
                ip += 1
                lit += b
                if b != 255:
                    break
        dst += src[ip:ip + lit]
        ip += lit
        if ip >= len(src):
            break
        off = src[ip] | (src[ip + 1] << 8)
        ip += 2
        m = (tok & 0xF) + 4
        if (tok & 0xF) == 15:
            while True:
                b = src[ip]
                ip += 1
                m += b
                if b != 255:
                    break
        for _ in range(m):
            dst.append(dst[-off])
    if len(dst) != dst_len:
        raise RuntimeError("lz4: got %d want %d" % (len(dst), dst_len))
    return bytes(dst)


def call_sites(text):
    out = []
    for i in range(len(text) // 8):
        imm, opw = struct.unpack_from("<II", text, i * 8)
        if (imm >> 28) == 1 and opw in CALL_OPW:
            out.append((i * 8, (imm & 0x0FFFFFFF) << 4))
    return out


def norm_cmd(raw):
    b = bytearray(raw)
    for k in range(len(b) // 8):
        r, v = struct.unpack_from("<II", b, k * 8)
        if r in (0xF0003048, 0xF000401C):
            struct.pack_into("<I", b, k * 8 + 4, 0)
    return bytes(b)


def cmd_tpls(raw):
    out = []
    for k in range(len(raw) // 8):
        r, v = struct.unpack_from("<II", raw, k * 8)
        if r == 0xF0003048:
            out.append((v & 0x0FFFFFFF) << 4)
    return out


def check_one(base, progs, name, bn):
    opd = progs[name]
    rec = opd["buckets"][bn]
    all_img = lz4_decompress(opd["img_lz4"], opd["img_total"])
    pimg = all_img[rec["off"]:rec["off"] + rec["img_len"]]
    pblob = rec["blob"]
    cimg = open(base + "_i.bin", "rb").read()
    cblob = open(base + "_b.bin", "rb").read()
    spd = bp.parse_spec(base + "_s.txt")
    ms = bp.parse_blob(cblob)
    for m in ms:
        m["delta"] = spd["imgdev"].get(m["f5"])
    assert ms[0]["delta"] is not None
    td, ts = ms[0]["delta"], ms[0]["s"]
    ctext = cimg[td:td + ts]
    rols = [m for m in ms[1:] if m["delta"] is not None]
    assert len(rols) <= 1
    cro = cimg[rols[0]["delta"]:rols[0]["delta"] + rols[0]["s"]] if rols else b""
    er = []
    # blob
    if pblob != cblob:
        er.append("blob differs (%d vs %d)" % (len(pblob), len(cblob)))
    # text (packed text is at TEXT_OFF)
    ptext = pimg[0x1000:0x1000 + ts]
    if len(ptext) != len(ctext):
        er.append("text length")
    else:
        pc = call_sites(ptext)
        cc = call_sites(ctext)
        if len(pc) != len(cc):
            er.append("call count %d != %d" % (len(pc), len(cc)))
        else:
            # every non-call word identical
            cmap = []
            for (po, pcmd), (co, ccmd) in zip(pc, cc):
                cmap.append((pcmd, ccmd))
            # compare text words with call imm excluded
            ci = 0
            for off in range(0, len(ctext), 8):
                if ci < len(pc) and pc[ci][0] == off:
                    ci += 1
                    continue
                if ptext[off:off + 8] != ctext[off:off + 8]:
                    er.append("text differs at %#x" % off)
                    break
            # commands + templates + rodata
            cmd_by_old = {}
            ctgts = sorted(set(t for _, t in cc))
            for idx, ct in enumerate(ctgts):
                nxt = ctgts[idx + 1] if idx + 1 < len(ctgts) else None
                cmd_by_old[ct] = cimg[ct:ct + bp.cmd_length(cimg, ct, nxt)]
            for pcmd, ccmd in cmap:
                if ccmd not in cmd_by_old:
                    er.append("packed call target %#x has no captured cmd" % ccmd)
                    continue
                raw = cmd_by_old[ccmd]
                if pcmd + len(raw) > len(pimg):
                    er.append("cmd out of range")
                    continue
                praw = pimg[pcmd:pcmd + len(raw)]
                if norm_cmd(praw) != norm_cmd(raw):
                    er.append("cmd bytes differ at %#x" % pcmd)
                    continue
                # every template PC must point at identical template bytes
                pt = cmd_tpls(praw)
                ot = cmd_tpls(raw)
                if len(pt) != len(ot):
                    er.append("template ref count")
                    continue
                for pv, ov in zip(pt, ot):
                    csz = bp.tpl_size(cimg, ov)
                    psz = bp.tpl_size(pimg, pv)
                    if csz != psz or cimg[ov:ov + csz] != pimg[pv:pv + psz]:
                        er.append("template differs at %#x" % pv)
                        break
            # rodata
            pro = pimg[0x1000 + ts + ((0x100 - ((0x1000 + ts) & 0xFF)) & 0xFF):
                       0x1000 + ts + ((0x100 - ((0x1000 + ts) & 0xFF)) & 0xFF) + len(cro)]
            if cro and pro != cro:
                er.append("rodata differs")
    # buffers + patches normalized (same input-order normalization as the packer)
    old_ro_d = rols[0]["delta"] if rols else None
    sbufs = [list(x) for x in spd["bufs"]]
    raw_patches = []
    for t in spd["lines"]:
        k = t[0]
        if k not in bp.PATCH_KIND:
            continue
        kind = bp.PATCH_KIND[k]
        if k in ("addr", "dev", "host"):
            raw_patches.append((kind, int(t[1]), int(t[2]), 0))
        elif k == "core":
            raw_patches.append((kind, int(t[1]), -1, 0))
        else:
            d = int(t[2])
            raw_patches.append((kind, int(t[1]), -1,
                                1 if d == td else (2 if d == old_ro_d else 99)))
    ins = sorted(b[0] for b in sbufs if b[2] == 1)
    addrs = sorted((p for p in raw_patches if p[0] == bp.PATCH_KIND["addr"]),
                   key=lambda p: p[1])
    if len(ins) == 2 and len(addrs) >= 2 and {addrs[0][2], addrs[1][2]} == set(ins):
        l, r = addrs[0][2], addrs[1][2]
        if (l, r) != (ins[0], ins[1]):
            mp = {l: r, r: l}
            for b in sbufs:
                if b[0] in mp:
                    b[0] = mp[b[0]]
            sbufs.sort(key=lambda b: b[0])
            raw_patches = [(k, o, mp.get(b, b) if b >= 0 else b, d)
                           for (k, o, b, d) in raw_patches]
    if [tuple(b) for b in rec["bufs"]] != [tuple(b) for b in sbufs]:
        er.append("bufs differ")

    def norm_spec_patches():
        return raw_patches
    got = [(k, o, b, (1 if d else 0) if k in (4, 5, 6) else 0)
           for (k, o, b, d) in rec["patches"]]
    # normalize packed image deltas: text delta == 0x1000; rodata anything >0x1000
    got2 = []
    for k, o, b, d in rec["patches"]:
        if k in (4, 5, 6):
            got2.append((k, o, b, 1 if d == 0x1000 else 2))
        else:
            got2.append((k, o, b, 0))
    if got2 != norm_spec_patches():
        er.append("patches differ")
    return er


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", required=True)
    ap.add_argument("--progs", default=os.path.join(HERE, "vpu_progs.py"))
    ap.add_argument("--filter", default="")
    args = ap.parse_args()
    progs = load_progs(args.progs)
    total = ok = 0
    fails = []
    for name in sorted(progs):
        opd = progs[name]
        for bn in sorted(opd["buckets"]):
            if args.filter and args.filter not in name:
                continue
            base = os.path.join(args.caps, "%s_%d" % (name, bn))
            if not (os.path.exists(base + "_i.bin") and os.path.exists(base + "_b.bin")
                    and os.path.exists(base + "_s.txt")):
                continue
            total += 1
            try:
                er = check_one(base, progs, name, bn)
            except Exception as e:
                er = ["exception: %s" % e]
            if er:
                fails.append((name, bn, er[:3]))
                print("FAIL %-22s %-6d %s" % (name, bn, er[:3]))
            else:
                ok += 1
    print("oracle_check_large: %d/%d programs byte-identical" % (ok, total))
    if fails:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
