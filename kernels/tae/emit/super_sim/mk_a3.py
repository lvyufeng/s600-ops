#!/usr/bin/env python3
"""mk_a3.py -- shared A3 (2-term i8 A3) templates and small utilities.

Used by build_a3qkv8s.py (P'), mk_a3_full.py (T1/T2/T3) and the tools under
examples/qwen3_a3/tools/.  The templates are the byte-exact ones validated on
board (T1/T2/T3, P'):
  comb_f32_tpl()        packed-4096 combine: C[48 slots] -> P (f32, 4KB)
  stage2_tpl()          packed-2048: P + 64*o5 + 0.25*o6 -> S (f32)
  scale_to_f16_tpl(K)   packed-2048: S * sA * 16 -> out f16 (K=1024/2048)
  split_row(vals)       i8 2-term row quantizer (hi, lo, scale)
  patch_meta()          rewrite meta.txt buffer sizes / patch lines
  RD                    weights directory for optional fixture writers
                        (set A3_REAL_DIR or assign mk_a3.RD = <dir>)
"""
import os, sys, struct, math
HERE = os.path.dirname(os.path.abspath(__file__))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
OWN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "own"))
for _p in (HERE, EMIT, OWN):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import own_asm as A, rmsnorm_gen as RG, own_kernels as OK
import gen_a3v2 as G
from own_multiadd import (B, I, IC, LD, ST, CVT16, U_M1, U_S1, U_S2, U_S7,
                          U_S3F, IADD, ISUB, ISHL, ISHR, IASHR, IAND, IOR,
                          IXOR, f32op)
from own_quant import shl, shr, shr16, add_small_const, build_const_pair

RD = os.environ.get("A3_REAL_DIR", "")


def q_i8(v):
    y=int(math.floor(v+0.5)) if v>=0 else int(math.ceil(v-0.5))
    return 127 if y>127 else -128 if y<-128 else y
def split_row(vals):
    amax=max(abs(x) for x in vals); s=amax/32512.0 if amax>0 else 1.0
    if s==0: s=1.0
    inv=1.0/(256.0*s); hi=[]; lo=[]
    for x in vals:
        q=q_i8(x*inv); hi.append(q); lo.append(q_i8(x*inv*256.0-q*256.0))
    return hi,lo,s

def patch_meta(out,nbuf,size,alias=None):
    """alias: dict {alias_buf_id: (real_buf_id, delta_bytes)} applied to patch lines."""
    lines=open(out+'/meta.txt').read().splitlines(); have={}
    for l in lines:
        if l.startswith('buf '):
            a=l.split(); have[int(a[1])]=int(a[2])
    for i in range(nbuf):
        have[i]=max(have.get(i,0),size.get(i,8192))
    outl=[]
    for l in lines:
        if l.startswith('buf '):
            a=l.split(); a[2]=str(have[int(a[1])]); outl.append(' '.join(a))
        elif l.startswith('nbufs '): outl.append('nbufs %d'%nbuf)
        elif l.startswith('patch ') and alias:
            a=l.split(); bi=int(a[3]); d=int(a[4])
            if bi in alias:
                rb,dd=alias[bi]; a[3]=str(rb); a[4]=str(d+dd)
            outl.append(' '.join(a))
        else: outl.append(l)
    present={int(l.split()[1]) for l in outl if l.startswith('buf ')}
    for i in range(nbuf):
        if i not in present: outl.append('buf %d %d 0'%(i,have[i]))
    open(out+'/meta.txt','w').write('\n'.join(outl)+'\n')

def comb_f32_tpl():
    sk=A.Skeleton("bin"); e=RG.B()
    def _bint(dst,val):
        e.em(I(IADD,dst,20,20),4)
        for ch in bin(val)[2:]:
            e.em(IC(ISHL,dst,dst,U_S1),4)
            if ch=='1': e.em(IC(IADD,dst,dst,U_S1),4)
    e.em(I(ISUB,20,6,6),4); _bint(29,0x47800000)
    e.em(IC(IADD,31,20,U_S1),4); shl(e,31,26); e.em(I(ISUB,30,29,31,0),4)
    e.em(IC(IADD,17,20,U_M1,0),4); shl(e,17,10)
    e.em(I(IAND,14,1,17,0),4); e.em(I(IADD,22,14,20,0),4)
    _bint(21,8191)
    e.em(I(ISUB,24,21,22,0),4); e.em(IC(IASHR,24,24,U_S3F,0),4); e.em(IC(IXOR,24,24,U_M1,0),4)
    e.em(I(IAND,24,22,24,0),4); e.em(I(ISUB,25,1,22,0),4)
    e.em(I(IADD,23,14,20,0),4); shr(e,23,1)
    e.em(I(IADD,26,25,25,0),4); e.em(I(IADD,23,23,26,0),4)
    e.em(IC(IADD,28,20,U_S1),4); shl(e,28,12)
    e.em(I(IADD,26,25,25,0),4); e.em(I(IADD,27,24,20,0),4); shr(e,27,1); e.em(I(IADD,27,27,26,0),4)
    e.em(I(IADD,20,27,20,0),4); e.em(I(IADD,21,27,28,0),4); e.em(I(IADD,22,21,28,0),4); e.em(I(IADD,16,22,28,0),4)
    e.em(RG.LD(0,8,20,0),8); e.em(RG.LD(0,9,20,1),8)
    e.em(RG.LD(0,10,21,0),8); e.em(RG.LD(0,11,21,1),8)
    e.em(RG.LD(0,12,22,0),8); e.em(RG.LD(0,13,22,1),8)
    e.em(RG.LD(0,14,16,0),8); e.em(RG.LD(0,15,16,1),8)
    e.em(A.binop('add',24,10,12,slot=0,f16=False),4); e.em(A.binop('mul',24,24,30,slot=0,f16=False),4)
    e.em(A.binop('mul',25,8,29,slot=0,f16=False),4); e.em(A.binop('add',25,25,24,slot=0,f16=False),4); e.em(A.binop('add',25,25,14,slot=0,f16=False),4)
    e.em(A.binop('add',26,11,13,slot=0,f16=False),4); e.em(A.binop('mul',26,26,30,slot=0,f16=False),4)
    e.em(A.binop('mul',27,9,29,slot=0,f16=False),4); e.em(A.binop('add',27,27,26,slot=0,f16=False),4); e.em(A.binop('add',27,27,15,slot=0,f16=False),4)
    e.em(RG.ST(0,23,25,0),8); e.em(RG.ST(0,23,27,1),8)   # RG.ST writes b1
    return sk.words(sk.assemble(e.b))

def stage2_tpl():
    """b0=alias(C row2: o5 at0,o6 at4KB), b1=P(f32), b2=out raw A3 f32.
       out = P + 64*o5 + 0.25*o6 (f32, 1024 elems 4KB)."""
    sk=A.Skeleton('bin'); e=B()
    e.em(I(ISUB,20,6,6),4)
    # constants v21=64.0, v22=0.25 (scratch 22..30, before v30/v31 setup)
    build_const_pair(e,8,0x3C00,[22,23,24,25,26,27,28,29,30])
    e.em((CVT16|8,0x200|21),6)
    for _ in range(6): f32op(e,'add',21,21,21,gap=6)   # 64.0
    build_const_pair(e,8,0x3400,[22,23,24,25,26,27,28,29,30])
    e.em((CVT16|8,0x200|22),6)                          # 0.25
    e.em(IC(IADD,17,20,U_M1,0),4); shl(e,17,10)
    e.em(I(IAND,30,1,17,0),4); e.em(I(ISUB,31,1,30,0),6)   # v30=cb,v31=4lane
    e.em(IC(ISHR,17,30,U_S1,0),4)             # v17=c*512
    e.em(I(IADD,18,31,31,0),4)                # v18=8lane
    e.em(I(IADD,16,17,18,0),4)                # v16=o5 addr = c*512+8lane
    add_small_const(e,19,4096); e.em(I(IADD,19,19,16,0),4)  # v19=o6 addr
    e.em(I(ISUB,25,5,30,0),4); e.em(I(IADD,25,25,31,0),4); e.em(I(IADD,25,25,17,0),6)  # P addr v25
    e.em(LD(0,8,16,0),8); e.em(LD(0,9,16,1),8)       # o5
    e.em(LD(0,10,19,0),8); e.em(LD(0,11,19,1),8)     # o6 (v10/v11)
    e.em(LD(0,12,25,0),8); e.em(LD(0,13,25,1),8)     # P (v12/v13)
    # even result v14, odd v15
    e.em(A.binop('mul',14,8,21,slot=0,f16=False),6)
    e.em(A.binop('mul',23,10,22,slot=0,f16=False),6)
    e.em(A.binop('add',14,14,12,slot=0,f16=False),6); e.em(A.binop('add',14,14,23,slot=0,f16=False),6)
    e.em(A.binop('mul',15,9,21,slot=0,f16=False),6)
    e.em(A.binop('mul',24,11,22,slot=0,f16=False),6)
    e.em(A.binop('add',15,15,13,slot=0,f16=False),6); e.em(A.binop('add',15,15,24,slot=0,f16=False),6)
    e.em(ST(0,16,14,0),8); e.em(ST(0,16,15,1),8)     # ST writes b2
    return sk.words(sk.assemble(e.b))

def scale_to_f16_tpl(K):
    """b0=AOUT(sA at3K), b1=S f32 4KB, b2=out f16 2KB; out = S*sA*16."""
    sk=A.Skeleton('bin'); e=B()
    e.em(I(ISUB,20,6,6),4)
    build_const_pair(e,8,0x3C00,[22,23,24,25,26,27,28,29,30])
    e.em((CVT16|8,0x200|21),6)
    for _ in range(4): f32op(e,'add',21,21,21,gap=6)
    e.em(IC(IADD,17,20,U_M1,0),4); shl(e,17,10)
    e.em(I(IAND,30,1,17,0),4); e.em(I(ISUB,31,1,30,0),6)
    add_small_const(e,15,3*K); e.em(I(IADD,15,15,31,0),4); e.em(LD(0,19,15,0),8)
    f32op(e,'mul',19,19,21,gap=6)
    e.em(IC(ISHR,17,30,U_S1,0),4)             # c*512
    e.em(I(IADD,18,31,31,0),4)                # 8lane
    e.em(I(IADD,16,17,18,0),4)                # f32 in addr (b1 handled below)
    # input f32 from b1: v5 base
    e.em(I(ISUB,15,5,30,0),4); e.em(I(IADD,15,15,31,0),4); e.em(I(IADD,15,15,17,0),6)
    e.em(LD(0,8,15,0),8); e.em(LD(0,9,15,1),8)
    e.em(IC(ISHR,17,17,U_S1,0),4)             # c*256
    e.em(I(IADD,18,17,31,0),4)                # out f16 addr c*256+4lane
    f32op(e,'mul',8,8,19,gap=6); f32op(e,'mul',9,9,19,gap=6)
    RG.cvt(e,RG.CVT32,10,8,gap=8); RG.cvt(e,RG.CVT32,11,9,gap=8); RG.em_shl16(e,11); e.em(I(IOR,10,10,11,0),4)
    e.em(ST(0,18,10,0),8)
    return sk.words(sk.assemble(e.b))

