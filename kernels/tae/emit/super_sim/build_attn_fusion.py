#!/usr/bin/env python3
"""Decode attention-block fusion prototypes (worktree /tmp/s600ops_super).

Cases:
  qknorm  : fused q+k qknorm+rope in ONE super-task (2 VPU segments),
            replacing FD's two separate `QkNormRopeExt` launches.
            q: rows=16 heads, D=128 (f16 4096 B), table 4096 B -> bin1024
            k: rows=8  heads, D=128 (f16 2048 B), table 2048 B -> bin512
            buffers: 0 q(in) 1 qtab(in) 2 qn(out) 3 k(in) 4 ktab(in) 5 kn(out)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
OWN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "own"))
for p in (EMIT, OWN):
    if p not in sys.path:
        sys.path.insert(0, p)
import super_emit as se  # noqa: E402
import own_asm as A  # noqa: E402
import own_qknorm as Q  # noqa: E402


def build_qknorm(out):
    em = se.SuperEmitter()
    sk = A.Skeleton("bin")
    tpl = sk.words(sk.assemble(Q.gen_body_qknorm()))

    def vpu(shape, gpr_roles, buf, ro_key):
        return {"dtype": "vpu", "shape_key": shape, "template_bytes": tpl,
                "gpr": gpr_roles, "buf": buf, "ro_key": ro_key}

    segs = [
        # q: 16 heads x 128 f16
        vpu("bin1024", {"b0": 4, "b1": 5, "b2": 6, "ro": 7},
            {"b0": 0, "b1": 1, "b2": 2}, ("vpu", "bin1024")),
        # k: 8 heads x 128 f16
        vpu("bin512", {"b0": 8, "b1": 9, "b2": 10, "ro": 11},
            {"b0": 3, "b1": 4, "b2": 5}, ("vpu", "bin512")),
    ]
    ker = em.emit(segs, name="super_qknorm_rope_qk")
    ker.write(out)
    print("qknorm -> %s image=%d blob=%d bufs=%s" % (
        out, len(ker.image), len(ker.blob), ker.bufs))


def build_single(out, which):
    """One side only (decomposition): q -> buffers 0,1,2 (bin1024);
    k -> buffers 3,4,5 (bin512).  Same buffer numbering as the fused task so
    the same in_*.bin files can be reused."""
    em = se.SuperEmitter()
    sk = A.Skeleton("bin")
    tpl = sk.words(sk.assemble(Q.gen_body_qknorm()))
    if which == "q":
        shape, gpr, buf, key = ("bin1024", {"b0": 4, "b1": 5, "b2": 6, "ro": 7},
                                {"b0": 0, "b1": 1, "b2": 2}, ("vpu", "bin1024"))
    else:
        # NOTE: buffer indices MUST be dense 0..nbufs-1 (the runtime patches
        # index a per-task array by buf id; sparse ids like 3,4,5 give rc=-1).
        shape, gpr, buf, key = ("bin512", {"b0": 4, "b1": 5, "b2": 6, "ro": 7},
                                {"b0": 0, "b1": 1, "b2": 2}, ("vpu", "bin512"))
    segs = [{"dtype": "vpu", "shape_key": shape, "template_bytes": tpl,
             "gpr": gpr, "buf": buf, "ro_key": key}]
    ker = em.emit(segs, name="super_qknorm_rope_" + which)
    ker.write(out)
    print("%s_only -> %s image=%d blob=%d bufs=%s" % (
        which, out, len(ker.image), len(ker.blob), ker.bufs))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/attn_fusion/qknorm"
    case = sys.argv[2] if len(sys.argv) > 2 else "qknorm"
    os.makedirs(out, exist_ok=True)
    if case == "qknorm":
        build_qknorm(out)
    elif case in ("q_only", "k_only"):
        build_single(out, case[0])
    else:
        raise SystemExit("unknown case %s" % case)


if __name__ == "__main__":
    main()
