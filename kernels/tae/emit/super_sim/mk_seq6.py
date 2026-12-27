#!/usr/bin/env python3
"""mk_seq6.py -- shared T1/T2/T3 helper templates and weight-fixture writers.

Library module used by mk_a3_full.py:
  add_f32_tpl(), cast_f32_f16_tpl()        VPU templates (T3)
  gen_gateup_chunks()/gen_down_chunks()    per-chunk bcat weight + ro writers
  split_row()                              i8 2-term row quantizer
  wfile()                                  in_<buf>.bin writer

All weight writers take an explicit weights directory (`rd`): nothing is read
from or written to hard-coded paths.  When `rd` is None the writers are no-ops
(the model files themselves do not depend on the weights).
"""
import os, sys, struct
HERE = os.path.dirname(os.path.abspath(__file__))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
OWN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "own"))
for _p in (HERE, EMIT, OWN):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import own_asm as A, rmsnorm_gen as RG
from own_multiadd import (B, I, IC, LD, ST, CVT16, U_M1, U_S1, U_S2, U_S7,
                          U_S3F, IADD, ISUB, ISHL, ISHR, IASHR, IAND, IOR,
                          IXOR, f32op)
from own_quant import shl, shr, shr16, add_small_const, build_const_pair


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
def add_f32_tpl():
    """C(f32)=A(f32)+B(f32), 1024 elems; b0=A(base0), b1=B, b2=C."""
    sk=A.Skeleton('bin'); e=B()
    e.em(I(ISUB,20,6,6),4)
    e.em(IC(IADD,17,20,U_M1,0),4); shl(e,17,10)
    e.em(I(IAND,30,1,17,0),4); e.em(I(ISUB,31,1,30,0),6)   # v30=cb,v31=4lane
    e.em(IC(ISHR,17,30,U_S1,0),4)             # c*512
    e.em(I(IADD,18,17,31,0),4); e.em(I(IADD,18,18,31,0),4) # out/c*512+8lane
    # A base=0
    e.em(LD(0,8,18,0),8); e.em(LD(0,9,18,1),8)
    # B base from v5
    e.em(I(ISUB,16,5,30,0),4); e.em(I(IADD,16,16,31,0),4); e.em(I(IADD,16,16,17,0),6)
    e.em(LD(0,10,16,0),8); e.em(LD(0,11,16,1),8)
    e.em(A.binop('add',12,8,10,slot=0,f16=False),6); e.em(A.binop('add',13,9,11,slot=0,f16=False),6)
    e.em(ST(0,18,12,0),8); e.em(ST(0,18,13,1),8)
    return sk.words(sk.assemble(e.b))

def cast_f32_f16_tpl():
    """f32 1024 (4KB, b1) -> f16 1024 (2KB, b2)."""
    sk=A.Skeleton('bin'); e=B()
    e.em(I(ISUB,20,6,6),4)
    e.em(IC(IADD,17,20,U_M1,0),4); shl(e,17,10)
    e.em(I(IAND,30,1,17,0),4); e.em(I(ISUB,31,1,30,0),6)   # v30=cb,v31=4lane
    e.em(IC(ISHR,17,30,U_S1,0),4)             # c*512
    e.em(I(ISUB,16,5,30,0),4); e.em(I(IADD,16,16,31,0),4); e.em(I(IADD,16,16,17,0),6)  # in addr
    e.em(LD(0,8,16,0),8); e.em(LD(0,9,16,1),8)
    # out addr = c*256 +4lane
    e.em(IC(ISHR,18,17,U_S1,0),4)  # c*256
    e.em(I(IADD,18,18,31,0),4)
    RG.cvt(e,RG.CVT32,10,8,gap=8); RG.cvt(e,RG.CVT32,11,9,gap=8); RG.em_shl16(e,11); e.em(I(IOR,10,10,11,0),4)
    e.em(ST(0,18,10,0),8)
    return sk.words(sk.assemble(e.b))

def wfile(out,b,data,size,size_map):
    open(out+'/in_%d.bin'%b,'wb').write(data); size_map[b]=max(size_map.get(b,0),size,len(data))

def gen_gateup_chunks(out, size_map, prefix, fname, base_bid, base_rid, rd=None):
    if rd is None:
        return
    K=1024; N=3072
    wb=open(os.path.join(rd, fname),'rb').read(); W=struct.unpack('<%de'%(N*K),wb[:2*N*K])
    sw=[]; bhi=[]; blo=[]
    for n in range(N):
        row=W[n*K:(n+1)*K]; h,l,s=split_row(row); bhi.append(h); blo.append(l); sw.append(s)
    for j in range(3):
        n0=j*1024; bcat=bytearray(K*2048)
        for k in range(K):
            r=bytearray(2048)
            for n in range(1024):
                r[n]=bhi[n0+n][k]&0xff; r[1024+n]=blo[n0+n][k]&0xff
            bcat[k*2048:(k+1)*2048]=r
        bi=base_bid[j]; ri=base_rid[j]
        wfile(out,bi,bytes(bcat),len(bcat),size_map)
        ro=bytearray(2048*16)
        for c in range(2048): struct.pack_into('<4f',ro,c*16,0.0,sw[n0+(c%1024)]*(1.0/4096.0),1.0,0.0)
        wfile(out,ri,bytes(ro),len(ro),size_map)

def gen_down_chunks(out,size_map,DW,ROD,rd=None):
    if rd is None:
        return
    K=3072; N=1024; Kc=1024
    wb=open(os.path.join(rd, 'w_Wd.bin'),'rb').read(); W=struct.unpack('<%de'%(N*K),wb[:2*N*K])
    bhi=[]; blo=[]; sw=[]
    for n in range(N):
        row=W[n*K:(n+1)*K]; h,l,s=split_row(row); bhi.append(h); blo.append(l); sw.append(s)
    for j in range(3):
        k0=j*Kc; bcat=bytearray(Kc*2048)
        for k in range(Kc):
            r=bytearray(2048)
            for n in range(N):
                r[n]=bhi[n][k0+k]&0xff; r[N+n]=blo[n][k0+k]&0xff
            bcat[k*2048:(k+1)*2048]=r
        wfile(out,DW[j],bytes(bcat),len(bcat),size_map)
    ro=bytearray(2048*16)
    for c in range(2048): struct.pack_into('<4f',ro,c*16,0.0,sw[c%N]*(1.0/4096.0),1.0,0.0)
    wfile(out,ROD,bytes(ro),len(ro),size_map)

