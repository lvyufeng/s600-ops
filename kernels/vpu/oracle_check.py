#!/usr/bin/env python3
"""oracle_check.py -- byte-diff our generated VPU/ACU streams against a
research-repo capture (the capture is only read here as a test oracle; the
library/generator itself never reads it).

Usage:
    python3 kernels/vpu/oracle_check.py --src ../../.. [--op mul]
"""
import argparse
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_vpu_self as G  # noqa: E402

# offsets inside the mul 1x1024 capture (used only for the oracle diff)
ORA_TPL_OFF = 0xA5D00
ORA_CMD_OFF = 0xA5C00
ORA_ACU_ELF = 0xA08C0
ORA_ACU_RODATA = 0x280
ORA_ACU_TEXT = 0x3280


def diff(a, b, what):
    n = min(len(a), len(b))
    d = [i for i in range(n) if a[i] != b[i]]
    print("%-28s len %d/%d  differing bytes: %d" % (what, len(a), len(b), len(d)))
    if d:
        i = d[0]
        print("   first diff @%#x: ours=%s oracle=%s" % (
            i, a[max(0, i - 4):i + 8].hex(), b[max(0, i - 4):i + 8].hex()))
    return len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "..", "..", ".."),
                    help="research repo root (contains data/)")
    ap.add_argument("--op", default="mul")
    args = ap.parse_args()
    src = os.path.abspath(args.src)
    img_path = os.path.join(src, "data", "snapshot", "bpumirror", "bpumirror",
                            "cap_img.bin")
    img = open(img_path, "rb").read()
    tpl = img[ORA_TPL_OFF:ORA_TPL_OFF + G.IMG_TPL_LEN]
    cmd = img[ORA_CMD_OFF:ORA_CMD_OFF + G.IMG_CMD_LEN]
    acu = img[ORA_ACU_ELF:ORA_ACU_ELF + 0x4F48]
    ro = acu[ORA_ACU_RODATA:ORA_ACU_RODATA + G.IMG_RODATA_LEN]
    tx = acu[ORA_ACU_TEXT:ORA_ACU_TEXT + G.IMG_ACU_TEXT_LEN]

    bad = 0
    # template: oracle capture is the mul template; compare for each op by
    # patching the oracle op nibbles the same decoded way.
    for op in ("add", "max", "min", "mul", "sub"):
        ot = bytearray(tpl)
        for sidx in G.ALU_SLOTS:
            off = sidx * 8 + 4
            w = struct.unpack_from("<I", ot, off)[0]
            w = (w & ~0xF00) | (G.BIN_OPS[op] << 8)
            struct.pack_into("<I", ot, off, w)
        bad += diff(G.build_template(op), bytes(ot), "VPU template %s" % op)
    bad += diff(G.build_cmd(ORA_TPL_OFF), cmd, "VPU cmd (1x1024)")
    bad += diff(G.build_acu_text(ORA_CMD_OFF), tx, "ACU scheduler text")
    bad += diff(G.build_rodata(), ro, "ACU rodata")
    print("oracle_check:", "PASS (all byte-identical)" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
