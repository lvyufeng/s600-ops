#!/usr/bin/env python3
"""build_a3qkv8s.py -- Task-P' (A3 QKV projection) super-task builder.

Static-ro A3 QKV prototype (T2-style TAE layout):
  - TAE (16,1024,2048) with bcat weight [1024, 2048] per slice (row k = [Whi|Wlo])
    -> C rows: row0=[o1|o2], row1=[o3|o4], row2=[o5|o6]  (T1/T2 layout)
  - ro[1] = sB/4096 STATIC (init once, 4x 32KB, no per-step rewrite)
  - sA taken from Aq3[3K] = Aq3 byte offset 3072 (f32 s = amax/127, = 256*sA)
  - combine: comb_f32 -> P; stage2 -> S (f32); scale_to_f16(1024) -> out f16
    (out = S * s * 16 / 4096 = S * sA  with sA = s/256 -> exact A3 formula)

Variants:
  --k        (release model a3qkv8s_k), 17 segs / 19 bufs / 25 GPR
             appends one bin512 qknorm segment: reads k + ktab (2 KB) -> kn
             (2 KB).  kn is then ready as soon as P' finishes, so the host can
             build qk_b while Task-A1 runs (A1 then uses a1q4b, no k path).
  --no-k     (legacy a3qkv8s), 16 segs / 17 bufs / 22 GPR
             P' outputs q0,q1,k,v only; A1 (a1q4) computes kn itself.

Buffers (--k): 0 Aq3 16384 in | 1-4 Wq0,Wq1,Wk,Wv 2 MB in | 5 C 128 KB out |
6 ALIAS (= C+16384) 8 KB | 7 P 4 KB | 8 S 4 KB | 9-12 ro_q0,q1,k,v 32 KB in |
13 q0 | 14 q1 | 15 k | 16 v (2 KB out each) | 17 ktab (2 KB in) | 18 kn (2 KB out)
alias.txt: alias 6 5 16384
"""
import os, sys, shutil, json
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.normpath(os.path.join(HERE, '..'))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import mk_a3 as H
import super_emit as SE
OWN = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'own'))
if OWN not in sys.path:
    sys.path.insert(0, OWN)
import own_asm as A
import own_qknorm as QK

def build(out, name="a3_qkv8s", with_k=False):
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    AQ, WQ0, WQ1, WK, WV, CW, ALIAS, P, S, RQ0, RQ1, RK, RV, Q0, Q1, K, V = range(17)
    NB = 19 if with_k else 17
    names = ["Aq3", "Wq0", "Wq1", "Wk", "Wv", "C", "ALIAS", "P", "S",
             "ro_q0", "ro_q1", "ro_k", "ro_v", "q0", "q1", "k", "v"]
    usage = [1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2]
    size = {AQ: 16384}
    for b in (WQ0, WQ1, WK, WV): size[b] = 1024 * 2048
    size[CW] = 131072; size[ALIAS] = 8192; size[P] = 4096; size[S] = 4096
    for b in (RQ0, RQ1, RK, RV): size[b] = 2048 * 16
    for b in (Q0, Q1, K, V): size[b] = 2048
    if with_k:
        KTAB, KN = 17, 18
        names += ["ktab", "kn"]; usage += [1, 2]
        size[KTAB] = 2048; size[KN] = 2048
    regs = [2] + list(range(4, 4 + NB)); GPR = {i: regs[i] for i in range(NB)}
    sgpr = lambda a, b, c: {'b0': GPR[a], 'b1': GPR[b], 'b2': GPR[c]}
    segs = []
    CTPL = H.comb_f32_tpl(); ST2 = H.stage2_tpl(); S2F = H.scale_to_f16_tpl(1024)
    for WB, RB, OB in ((WQ0, RQ0, Q0), (WQ1, RQ1, Q1), (WK, RK, K), (WV, RV, V)):
        segs.append({"dtype": "tae", "shape": (16, 1024, 2048),
                     "buf": {"A": AQ, "B": WB, "C": CW}, "ro_buf": RB,
                     "gpr": {"A": GPR[AQ], "B": GPR[WB], "C": GPR[CW], "ro": GPR[RB]}})
        segs.append({"dtype": "vpu_packed", "packed_base": "binary.mul", "packed_bucket": 4096,
                     "template_bytes": CTPL, "buf": {"b0": CW, "b1": P, "b2": P},
                     "gpr": sgpr(CW, P, P)})
        g = sgpr(ALIAS, P, S); g['ro'] = 31
        segs.append({"dtype": "vpu_packed", "packed_base": "binary.mul", "packed_bucket": 2048,
                     "template_bytes": ST2, "buf": {"b0": ALIAS, "b1": P, "b2": S},
                     "gpr": g, "ro_key": ("vpu", "bin512")})
        g = sgpr(AQ, S, OB); g['ro'] = 31
        segs.append({"dtype": "vpu_packed", "packed_base": "binary.mul", "packed_bucket": 2048,
                     "template_bytes": S2F, "buf": {"b0": AQ, "b1": S, "b2": OB},
                     "gpr": g, "ro_key": ("vpu", "bin512")})
    if with_k:
        tpl_qk = A.Skeleton("bin").words(
            A.Skeleton("bin").assemble(QK.gen_body_qknorm()))
        segs.append({"dtype": "vpu", "shape_key": "bin512",
                     "template_bytes": tpl_qk,
                     "gpr": {"b0": GPR[K], "b1": GPR[KTAB], "b2": GPR[KN],
                             "ro": 23},
                     "buf": {"b0": K, "b1": KTAB, "b2": KN},
                     "ro_key": ("vpu-qknorm", "bin512")})
    se = SE.SuperEmitter(); ker = se.emit(segs, name=name); ker.write(out)
    outs = (Q0, Q1, K, V, KN) if with_k else (Q0, Q1, K, V)
    open(out + '/outs.txt', 'w').write('\n'.join('out %d' % i for i in outs) + '\n')
    H.patch_meta(out, NB, size)
    open(out + '/alias.txt', 'w').write('alias %d %d 16384\n' % (ALIAS, CW))
    with open(out + '/bufroles.txt', 'w') as f:
        for i in range(NB):
            f.write('%d %s %d %d\n' % (i, names[i], size[i], usage[i]))
    print("built", out, "nsegs", len(segs), "img", len(ker.image), "blob", len(ker.blob) if hasattr(ker, 'blob') else '?')

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build the Task-P' (A3 QKV) model")
    ap.add_argument("out", nargs="?", default=None,
                    help="output model directory (default models/a3qkv8s_{k,legacy})")
    ap.add_argument("k", nargs="?", default=None, help="legacy positional: 'k' -> with k path")
    ap.add_argument("--k", dest="k_opt", action="store_true", help="add the k qknorm segment (release)")
    ap.add_argument("--no-k", dest="no_k", action="store_true", help="legacy P' without k qknorm")
    a = ap.parse_args(argv)
    with_k = bool(a.k_opt or (a.k == "k"))
    if a.no_k:
        with_k = False
    name = "a3_qkv8s_k" if with_k else "a3_qkv8s"
    out = a.out or os.path.join(HERE, "models", "a3qkv8s_k" if with_k else "a3qkv8s")
    build(out, name, with_k=with_k)


if __name__ == '__main__':
    main()
