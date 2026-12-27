#!/usr/bin/env python3
"""mk_a3_full.py -- build the Post-attention super tasks T1/T2/T3 (A3 full-device).

  T1  o-proj (M=16?) : ATT(16x1024 f16) -> O -> x1 = x + O ; h' = rmsnorm(x1)*postnorm
  T2  gate/up+SILU   : 3 chunks of 1024 out channels (K=1024) -> ACT[0..2]
  T3  down+residual  : 3 chunks of K=1024 -> sum -> f16 -> x2 = x1 + D ;
                       hnext = rmsnorm(x2)*inputnorm(l+1)  (or final_norm on last layer)

The model files (image.bin/blob.bin/meta.txt/alias.txt/outs.txt/kernel.json/
spec.txt) do not depend on the weights or on activations.  The old script also
wrote in_<buf>.bin fixtures (weights / sample activations) into the model dir;
that is kept behind --weights / --acts so the model can be rebuilt without any
external data:

  # model files only (this is what examples/qwen3_a3/models/a3_t{1,2,3} needs)
  python3 mk_a3_full.py --out /tmp/a3 --models all
  # also emit in_<buf>.bin fixtures (legacy behaviour)
  python3 mk_a3_full.py --out /tmp/a3 --models all --weights <dir> --acts <dir>

--weights DIR must contain w_Wo.bin, w_Wg.bin, w_Wu.bin, w_Wd.bin and the
T1 reference fixtures ref_attn.bin / f16_ref_x.bin / f16_ref_post.bin /
f16_ref_next.bin (legacy /tmp/a2real).  --acts DIR holds the legacy T2/T3
activation fixtures (t1_5.bin, t1_9.bin, t2_23..25.bin; legacy /tmp/a3_out).
"""
import os, sys, struct, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
EMIT = os.path.normpath(os.path.join(HERE, ".."))
OWN = os.path.normpath(os.path.join(HERE, "..", "..", "..", "own"))
for _p in (HERE, EMIT, OWN):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import os as _os
import shutil
import mk_a3 as H
import mk_seq6 as S6
import super_emit as SE
import own_asm as A, own_multiadd as OMD, rmsnorm_gen as RG, own_add as OAD
from own_multiadd import (B, I, IC, LD, ST, U_M1, U_S1, U_S2, U_S7, U_S3F,
                          IADD, ISUB, ISHL, ISHR, IASHR, IAND, IOR, IXOR,
                          f32op)
from own_quant import shl, shr, add_small_const, build_const_pair
ib_cell=H.G  # gen_a3v2

def scale_f32_a3_tpl(K):
    sk=A.Skeleton('bin'); e=B()
    e.em(I(ISUB,20,6,6),4)
    build_const_pair(e,8,0x3C00,[22,23,24,25,26,27,28,29,30]); e.em((0x200|21),6) if False else None
    from own_multiadd import CVT16
    e.em((CVT16|8,0x200|21),6)
    for _ in range(4): f32op(e,'add',21,21,21,gap=6)
    e.em(IC(IADD,17,20,U_M1,0),4); shl(e,17,10)
    e.em(I(IAND,30,1,17,0),4); e.em(I(ISUB,31,1,30,0),6)
    add_small_const(e,15,3*K); e.em(I(IADD,15,15,31,0),4); e.em(LD(0,19,15,0),8)
    f32op(e,'mul',19,19,21,gap=6)
    e.em(IC(ISHR,17,30,U_S1,0),4)
    e.em(I(ISUB,16,5,30,0),4); e.em(I(IADD,16,16,31,0),4); e.em(I(IADD,16,16,17,0),6)
    e.em(I(IADD,18,17,31,0),4); e.em(I(IADD,18,18,31,0),4)
    e.em(LD(0,8,16,0),8); e.em(LD(0,9,16,1),8)
    f32op(e,'mul',8,8,19,gap=6); f32op(e,'mul',9,9,19,gap=6)
    e.em(ST(0,18,8,0),8); e.em(ST(0,18,9,1),8)
    return sk.words(sk.assemble(e.b))

def write_O(out,size,WO,RO,wdir):
    if wdir is None:
        return
    K,N=2048,1024
    wb=open(os.path.join(wdir,'w_Wo.bin'),'rb').read(); W=struct.unpack('<%de'%(N*K),wb[:2*N*K])
    sw=[]; bhi=[]; blo=[]
    for n in range(N):
        row=W[n*K:(n+1)*K]; h,l,s=H.split_row(row); bhi.append(h); blo.append(l); sw.append(s)
    bcat=bytearray(K*2048)
    for k in range(K):
        r=bytearray(2048)
        for n in range(N): r[n]=bhi[n][k]&0xff; r[N+n]=blo[n][k]&0xff
        bcat[k*2048:(k+1)*2048]=r
    open(out+'/in_%d.bin'%WO,'wb').write(bcat); size[WO]=len(bcat)
    ro=bytearray(2048*16)
    for c in range(2048): struct.pack_into('<4f',ro,c*16,0.0,sw[c%N]*(1.0/4096.0),1.0,0.0)
    open(out+'/in_%d.bin'%RO,'wb').write(ro); size[RO]=len(ro)

def common_setup(NB):
    regs=[2]+list(range(4,4+NB)); GPR={i:regs[i] for i in range(NB)}
    sgpr=lambda a,b,c: {'b0':GPR[a],'b1':GPR[b],'b2':GPR[c]}
    return GPR,sgpr


def _write_bufroles(out, rows):
    """rows: [(name, size, usage)] -> bufroles.txt (usage 0 = alias, 1 = in, 2 = out)."""
    with open(os.path.join(out, "bufroles.txt"), "w") as f:
        for i, (nm, sz, us) in enumerate(rows):
            f.write("%d %s %d %d\n" % (i, nm, sz, us))


def q_seg(segs,sgpr,ti,CS,AC,ob,AWK):
    g=sgpr(CS,AC,AWK); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":ti,
                 "buf":{"b0":CS,"b1":AC,"b2":AWK},"gpr":g,"ro_key":("vpu","bin512")})

def build_t1(out, wdir=None, acts=None):
    shutil.rmtree(out,ignore_errors=True); os.makedirs(out)
    WO,RO,X,CW,AWK,AOUT,P,S,O16,X1,H1,PW,ALIAS,ATT=0,1,2,3,4,5,6,7,8,9,10,11,12,13; NB=14
    size={WO:2048*2048,RO:2048*16,X:8192,CW:131072,AWK:8192,AOUT:49152,P:4096,S:4096,O16:2048,X1:2048,H1:2048,PW:2048,ALIAS:8192,ATT:8192}
    GPR,sgpr=common_setup(NB); ti,tq=H.G.templates(2048)
    segs=[]
    q_seg(segs,sgpr,ti,CW,ATT,AWK,AWK)
    # second quant uses b0=AWK; need distinct gprs: write manually
    g=sgpr(AWK,ATT,AOUT); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":tq,
                 "buf":{"b0":AWK,"b1":ATT,"b2":AOUT},"gpr":g,"ro_key":("vpu","bin512")})
    segs.append({"dtype":"tae","shape":(16,2048,2048),"buf":{"A":AOUT,"B":WO,"C":CW},
                 "ro_buf":RO,"gpr":{"A":GPR[AOUT],"B":GPR[WO],"C":GPR[CW],"ro":GPR[RO]}})
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":4096,"template_bytes":H.comb_f32_tpl(),
                 "buf":{"b0":CW,"b1":P,"b2":P},"gpr":sgpr(CW,P,P)})
    g=sgpr(ALIAS,P,S); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":H.stage2_tpl(),
                 "buf":{"b0":ALIAS,"b1":P,"b2":S},"gpr":g,"ro_key":("vpu","bin512")})
    g=sgpr(AOUT,S,O16); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":H.scale_to_f16_tpl(2048),
                 "buf":{"b0":AOUT,"b1":S,"b2":O16},"gpr":g,"ro_key":("vpu","bin512")})
    add_tpl=A.Skeleton('bin').words(A.Skeleton('bin').assemble(OAD.gen_body_add()))
    rms_sk=A.Skeleton('bin'); rms_tpl=rms_sk.words(rms_sk.assemble(RG.gen_body_f32_row2(1024)))
    g=sgpr(X,O16,X1); g['ro']=31
    segs.append({"dtype":"vpu","shape_key":"bin512","template_bytes":add_tpl,"buf":{"b0":X,"b1":O16,"b2":X1},"gpr":g,"ro_key":("vpu","bin512")})
    g=sgpr(X1,PW,H1); g['ro']=31
    segs.append({"dtype":"vpu","shape_key":"bin512","template_bytes":rms_tpl,"buf":{"b0":X1,"b1":PW,"b2":H1},"gpr":g,"ro_key":("vpu","bin512")})
    ti1,tq1=H.G.templates(1024)
    q_seg(segs,sgpr,ti1,CW,H1,AWK,AWK)
    g=sgpr(AWK,H1,AOUT); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":tq1,
                 "buf":{"b0":AWK,"b1":H1,"b2":AOUT},"gpr":g,"ro_key":("vpu","bin512")})
    se=SE.SuperEmitter(); ker=se.emit(segs,name="a3_t1"); ker.write(out)
    open(out+'/outs.txt','w').write('\n'.join('out %d'%i for i in [AOUT,X1,H1,O16])+'\n')
    H.patch_meta(out,NB,size); open(out+'/alias.txt','w').write('alias %d %d %d\n'%(ALIAS,CW,16384))
    _write_bufroles(out, [
        ("WO", 4194304, 1), ("RO", 32768, 1), ("X", 8192, 1),
        ("CW", 131072, 2), ("AWK", 8192, 2), ("AOUT", 49152, 2),
        ("P", 4096, 2), ("S", 4096, 2), ("O16", 2048, 2), ("X1", 2048, 2),
        ("H1", 2048, 2), ("PW", 2048, 1), ("ALIAS", 8192, 0), ("ATT", 8192, 1)])
    write_O(out,size,WO,RO,wdir)
    if wdir is not None:
        data_dir = acts if acts is not None else wdir
        af=struct.unpack('<2048f',open(os.path.join(data_dir,'ref_attn.bin'),'rb').read()[:8192]); att=b''.join(struct.pack('<e',x) for x in af)
        open(out+'/in_%d.bin'%ATT,'wb').write(att)
        x=open(os.path.join(data_dir,'f16_ref_x.bin'),'rb').read()[:2048]; open(out+'/in_%d.bin'%X,'wb').write(x)
        pw=open(os.path.join(data_dir,'f16_ref_post.bin'),'rb').read()[:2048]; sizes=PW
        open(out+'/in_%d.bin'%PW,'wb').write(pw)
        for i in [CW,AWK,AOUT,P,S,O16,X1,H1]:
            if not os.path.exists(out+'/in_%d.bin'%i): open(out+'/in_%d.bin'%i,'wb').write(bytes(size[i]))
    print("built T1",out,"nsegs",len(segs),"img",len(ker.image))

def build_t2(out, chunks=(0,1,2), wdir=None, acts=None):
    shutil.rmtree(out,ignore_errors=True); os.makedirs(out)
    GW=[0,1,2]; GR=[6,7,8]; UW=[3,4,5]; UR=[9,10,11]
    AOUT=12; CW=13; ALIAS=14; P=15; S=16
    Gb=[17,18,19]; Ub=[20,21,22]; ACT=[23,24,25]; NB=26
    size={AOUT:49152,CW:131072,ALIAS:16384,P:4096,S:4096}
    for b in GW+UW: size[b]=1024*2048
    for b in GR+UR: size[b]=2048*16
    for b in Gb+Ub+ACT: size[b]=8192
    GPR,sgpr=common_setup(NB)
    segs=[]
    for j in chunks:
        for WB,RB,OB in [(GW[j],GR[j],Gb[j]),(UW[j],UR[j],Ub[j])]:
            segs.append({"dtype":"tae","shape":(16,1024,2048),"buf":{"A":AOUT,"B":WB,"C":CW},
                         "ro_buf":RB,"gpr":{"A":GPR[AOUT],"B":GPR[WB],"C":GPR[CW],"ro":GPR[RB]}})
            segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":4096,"template_bytes":H.comb_f32_tpl(),
                         "buf":{"b0":CW,"b1":P,"b2":P},"gpr":sgpr(CW,P,P)})
            g=sgpr(ALIAS,P,S); g['ro']=31
            segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":H.stage2_tpl(),
                         "buf":{"b0":ALIAS,"b1":P,"b2":S},"gpr":g,"ro_key":("vpu","bin512")})
            g=sgpr(AOUT,S,OB); g['ro']=31
            segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":H.scale_to_f16_tpl(1024),
                         "buf":{"b0":AOUT,"b1":S,"b2":OB},"gpr":g,"ro_key":("vpu","bin512")})
        g=sgpr(Gb[j],Ub[j],ACT[j])
        segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":H.OK.SILU_TPL,
                     "buf":{"b0":Gb[j],"b1":Ub[j],"b2":ACT[j]},"gpr":g,"ro_key":("vpu","bin512")})
    se=SE.SuperEmitter(); ker=se.emit(segs,name="a3_t2"); ker.write(out)
    open(out+'/outs.txt','w').write('\n'.join('out %d'%i for i in Gb+Ub+ACT)+'\n')
    H.patch_meta(out,NB,size)
    open(out+'/alias.txt','w').write('alias %d %d %d\n'%(ALIAS,CW,16384))
    _write_bufroles(out, [
        ("Wg0", 2097152, 1), ("Wg1", 2097152, 1), ("Wg2", 2097152, 1),
        ("Wu0", 2097152, 1), ("Wu1", 2097152, 1), ("Wu2", 2097152, 1),
        ("Rg0", 32768, 1), ("Rg1", 32768, 1), ("Rg2", 32768, 1),
        ("Ru0", 32768, 1), ("Ru1", 32768, 1), ("Ru2", 32768, 1),
        ("AOUT", 49152, 1), ("CW", 131072, 2), ("ALIAS", 16384, 0),
        ("P", 4096, 2), ("S", 4096, 2),
        ("Gb0", 8192, 2), ("Gb1", 8192, 2), ("Gb2", 8192, 2),
        ("Ub0", 8192, 2), ("Ub1", 8192, 2), ("Ub2", 8192, 2),
        ("ACT0", 8192, 2), ("ACT1", 8192, 2), ("ACT2", 8192, 2)])
    S6.gen_gateup_chunks(out,size,'g','w_Wg.bin',GW,GR,wdir)
    S6.gen_gateup_chunks(out,size,'u','w_Wu.bin',UW,UR,wdir)
    if wdir is not None and acts is not None:
        aout=open(os.path.join(acts,'t1_5.bin'),'rb').read(); open(out+'/in_%d.bin'%AOUT,'wb').write(aout)
        for i in [CW,P,S,ALIAS]+Gb+Ub+ACT:
            if not os.path.exists(out+'/in_%d.bin'%i): open(out+'/in_%d.bin'%i,'wb').write(bytes(size[i]))
    print("built T2",out,"chunks",chunks,"nsegs",len(segs),"img",len(ker.image))

def build_t3(out, wdir=None, acts=None):
    shutil.rmtree(out,ignore_errors=True); os.makedirs(out)
    DW=[0,1,2]; ROD=3; AWK=4; AOUT=5; CW=6; ALIAS=7; P=8; S=9
    Qb=[10,11,12]; S01=13; DF=14; D16=15; X1=16; X2=17; NW=18; HN=19; AC=[20,21,22]; NB=23
    size={ROD:2048*16,AWK:8192,AOUT:49152,CW:131072,ALIAS:16384,P:4096,S:4096}
    for b in DW: size[b]=1024*2048
    for b in Qb+[S01,DF]: size[b]=4096
    for b in [D16,X2,NW,HN]: size[b]=2048
    for b in AC: size[b]=8192
    GPR,sgpr=common_setup(NB); ti,tq=H.G.templates(1024)
    segs=[]
    for j in range(3):
        g=sgpr(CW,AC[j],AWK); g['ro']=31
        segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":ti,
                     "buf":{"b0":CW,"b1":AC[j],"b2":AWK},"gpr":g,"ro_key":("vpu","bin512")})
        g=sgpr(AWK,AC[j],AOUT); g['ro']=31
        segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":tq,
                     "buf":{"b0":AWK,"b1":AC[j],"b2":AOUT},"gpr":g,"ro_key":("vpu","bin512")})
        segs.append({"dtype":"tae","shape":(16,1024,2048),"buf":{"A":AOUT,"B":DW[j],"C":CW},
                     "ro_buf":ROD,"gpr":{"A":GPR[AOUT],"B":GPR[DW[j]],"C":GPR[CW],"ro":GPR[ROD]}})
        segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":4096,"template_bytes":H.comb_f32_tpl(),
                     "buf":{"b0":CW,"b1":P,"b2":P},"gpr":sgpr(CW,P,P)})
        g=sgpr(ALIAS,P,S); g['ro']=31
        segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":H.stage2_tpl(),
                     "buf":{"b0":ALIAS,"b1":P,"b2":S},"gpr":g,"ro_key":("vpu","bin512")})
        g=sgpr(AOUT,S,Qb[j]); g['ro']=31
        segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":scale_f32_a3_tpl(1024),
                     "buf":{"b0":AOUT,"b1":S,"b2":Qb[j]},"gpr":g,"ro_key":("vpu","bin512")})
    g=sgpr(Qb[0],Qb[1],S01); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":S6.add_f32_tpl(),
                 "buf":{"b0":Qb[0],"b1":Qb[1],"b2":S01},"gpr":g,"ro_key":("vpu","bin512")})
    g=sgpr(S01,Qb[2],DF); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":S6.add_f32_tpl(),
                 "buf":{"b0":S01,"b1":Qb[2],"b2":DF},"gpr":g,"ro_key":("vpu","bin512")})
    g=sgpr(DF,DF,D16); g['ro']=31
    segs.append({"dtype":"vpu_packed","packed_base":"binary.mul","packed_bucket":2048,"template_bytes":S6.cast_f32_f16_tpl(),
                 "buf":{"b0":DF,"b1":DF,"b2":D16},"gpr":g,"ro_key":("vpu","bin512")})
    add_tpl=A.Skeleton('bin').words(A.Skeleton('bin').assemble(OAD.gen_body_add()))
    rms_sk=A.Skeleton('bin'); rms_tpl=rms_sk.words(rms_sk.assemble(RG.gen_body_f32_row2(1024)))
    g=sgpr(X1,D16,X2); g['ro']=31
    segs.append({"dtype":"vpu","shape_key":"bin512","template_bytes":add_tpl,"buf":{"b0":X1,"b1":D16,"b2":X2},"gpr":g,"ro_key":("vpu","bin512")})
    g=sgpr(X2,NW,HN); g['ro']=31
    segs.append({"dtype":"vpu","shape_key":"bin512","template_bytes":rms_tpl,"buf":{"b0":X2,"b1":NW,"b2":HN},"gpr":g,"ro_key":("vpu","bin512")})
    se=SE.SuperEmitter(); ker=se.emit(segs,name="a3_t3"); ker.write(out)
    open(out+'/outs.txt','w').write('\n'.join('out %d'%i for i in [P,S]+Qb+[S01,DF,D16,X2,HN])+'\n')
    H.patch_meta(out,NB,size)
    open(out+'/alias.txt','w').write('alias %d %d %d\n'%(ALIAS,CW,16384))
    _write_bufroles(out, [
        ("DW0", 2097152, 1), ("DW1", 2097152, 1), ("DW2", 2097152, 1),
        ("ROD", 32768, 1), ("AWK", 8192, 2), ("AOUT", 49152, 2),
        ("CW", 131072, 2), ("ALIAS", 16384, 0), ("P", 4096, 2),
        ("S", 4096, 2), ("Qb0", 4096, 2), ("Qb1", 4096, 2), ("Qb2", 4096, 2),
        ("S01", 4096, 2), ("DF", 4096, 2), ("D16", 2048, 2),
        ("X1", 2048, 1), ("X2", 2048, 2), ("NW", 2048, 1), ("HN", 2048, 2),
        ("AC0", 8192, 1), ("AC1", 8192, 1), ("AC2", 8192, 1)])
    S6.gen_down_chunks(out,size,DW,ROD,wdir)
    if wdir is not None:
        if acts is not None:
            for j in range(3):
                data=open(os.path.join(acts,'t2_%d.bin'%(23+j)),'rb').read(); open(out+'/in_%d.bin'%AC[j],'wb').write(data)
            open(out+'/in_%d.bin'%X1,'wb').write(open(os.path.join(acts,'t1_9.bin'),'rb').read())
        open(out+'/in_%d.bin'%NW,'wb').write(open(os.path.join(wdir,'f16_ref_next.bin'),'rb').read()[:2048])
        for i in [AWK,AOUT,CW,P,S,ALIAS,D16,X2,HN]+Qb+[S01,DF]:
            if not os.path.exists(out+'/in_%d.bin'%i): open(out+'/in_%d.bin'%i,'wb').write(bytes(size[i]))
    print("built T3",out,"nsegs",len(segs),"img",len(ker.image))

def build_models(out_root, models=("t1", "t2", "t3"), wdir=None, acts=None,
                 chunks=(0, 1, 2)):
    os.makedirs(out_root, exist_ok=True)
    for t in models:
        out = os.path.join(out_root, "a3_" + t)
        if t == "t1":
            build_t1(out, wdir, acts)
        elif t == "t2":
            build_t2(out, chunks, wdir, acts)
        elif t == "t3":
            build_t3(out, wdir, acts)
        else:
            raise SystemExit("unknown model %r (expected t1,t2,t3)" % (t,))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # legacy positional form:  mk_a3_full.py t1|t2|t3|all OUTDIR
    if argv and argv[0] in ("t1", "t2", "t3", "all"):
        models = ("t1", "t2", "t3") if argv[0] == "all" else (argv[0],)
        if len(argv) < 2:
            raise SystemExit("usage: mk_a3_full.py t1|t2|t3|all OUTDIR")
        out, rest = argv[1], []
        wdir = _os.environ.get("A3_REAL_DIR") or None
        acts = _os.environ.get("A3_ACT_DIR") or None
        if not wdir: wdir = None
        if not acts: acts = None
        build_models(out, models, wdir, acts)
        return
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="output root (models go to OUT/a3_t1..3)")
    ap.add_argument("--models", default="all", help="t1,t2,t3 or all (default all)")
    ap.add_argument("--weights", default=None,
                    help="dir with w_W*.bin / ref_*.bin (optional: only for in_*.bin fixtures)")
    ap.add_argument("--acts", default=None,
                    help="dir with legacy T2/T3 activation fixtures (optional)")
    ap.add_argument("--chunks", default="0,1,2", help="T2 chunk subset (default 0,1,2)")
    a = ap.parse_args(argv)
    models = ("t1", "t2", "t3") if a.models == "all" else tuple(x.strip() for x in a.models.split(",") if x.strip())
    chunks = tuple(int(x) for x in a.chunks.split(","))
    build_models(a.out, models, a.weights, a.acts, chunks)


if __name__ == "__main__":
    main()
