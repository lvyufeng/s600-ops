#!/usr/bin/env python3
"""taskA_real_ref.py -- real-data inputs + reference check for full Task-A
(QK4 compact 4-term TAE -> combine_qk(4 terms) -> softmax -> pack ->
 PV_c compact TAE(3 terms) -> combine_pv_lo/hi).

Usage (board):
  python3 taskA_real_ref.py gen <real_attn_L24.bin> <layer> <outdir> [probs8_dump]

params_pv is now produced online by the params_pv VPU segment from probs_i8
s_row and the sV layout in buffer 9 ("sv"); no external params_pv prefill.
  sv buffer 9 (bytes): window k=0..3 has 64 copies of sV[2k] at 1024*k and
  64 copies of sV[2k+1] at 1024*k+256.
  python3 taskA_real_ref.py check <real_attn_L24.bin> <layer> <dumpdir>

The 2-term quantization follows s600_attn_i8_ref.h:
  hi = rint(x/(256 s)) clamp +-127 ; lo = rint(x/s - 256 hi) clamp +-127
QK: 4-term product (Qh*Kh)*65536 + (Qh*Kl + Ql*Kh)*256 + (Ql*Kl).
PV: 3-term (Ph*Vh)*65536 + (Ph*Vl + Pl*Vh)*256 (Pl*Vl dropped).
"""
import os, struct, sys, math
import numpy as np

PERM = [0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15]
CMAP = {0: [2, 3, 0], 1: [4, 5, 1], 2: [8, 9, 6], 3: [10, 11, 7],
        4: [14, 15, 12], 5: [16, 17, 13], 6: [20, 21, 18], 7: [22, 23, 19],
        8: [26, 27, 24], 9: [28, 29, 25], 10: [32, 33, 30], 11: [34, 35, 31],
        12: [38, 39, 36], 13: [40, 41, 37], 14: [44, 45, 42], 15: [46, 47, 43]}
H, G, D, NL = 16, 8, 128, 28
SCALE = 1.0 / math.sqrt(D)
LP = 256
L = 24


def q2(x, s):
    x = np.asarray(x, dtype=np.float32)
    s = np.asarray(s, dtype=np.float32)
    y = x / s
    hi = np.rint(y / np.float32(256.0))
    hi = np.clip(hi, -127, 127)
    lo = np.rint(y - np.float32(256.0) * hi)
    lo = np.clip(lo, -127, 127)
    return hi.astype(np.int8), lo.astype(np.int8)


def load_layer(path, lay):
    with open(path, 'rb') as f:
        magic, l_, nl = struct.unpack('<iii', f.read(12))
        assert magic == 0x41543431, hex(magic)
        assert l_ == L, l_
        off = 12 + lay * (H * D + 2 * L * G * D) * 2
        f.seek(off)
        qn = np.frombuffer(f.read(H * D * 2), dtype='<f2').astype(np.float32).reshape(H, D)
        K = np.frombuffer(f.read(L * G * D * 2), dtype='<f2').astype(np.float32).reshape(L, G, D)
        V = np.frombuffer(f.read(L * G * D * 2), dtype='<f2').astype(np.float32).reshape(L, G, D)
    return qn, K, V


def last(values):
    return np.asarray(values, dtype=np.float64).reshape(-1)


def rel(a, b):
    a, b = last(a), last(b)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def quantize(qn, K, V):
    sQ = np.max(np.abs(qn), axis=1) / np.float32(32512.0)
    sK = np.max(np.abs(K), axis=(0, 2)) / np.float32(32512.0)
    sV = np.max(np.abs(V), axis=(0, 2)) / np.float32(32512.0)
    sQ = np.where(sQ > 0, sQ, np.float32(1.0)).astype(np.float32)
    sK = np.where(sK > 0, sK, np.float32(1.0)).astype(np.float32)
    sV = np.where(sV > 0, sV, np.float32(1.0)).astype(np.float32)
    qh, ql = q2(qn, sQ[:, None])
    kh, kl = q2(K, sK[None, :, None])
    vh, vl = q2(V, sV[None, :, None])
    return sQ, sK, sV, qh, ql, kh, kl, vh, vl


def ref_pipeline(qn, K, V, sQ, sK, sV, qh, ql, kh, kl, vh, vl, pscale=None):
    """Exact integer/f32 3-term reference.  pscale from ideal probs unless
    given (e.g. extracted from the kernel's softmax dump)."""
    # scores
    sc = np.zeros((H, L), dtype=np.float64)
    for h in range(H):
        g = h // 2
        hh = kh[:L, g, :].astype(np.int32) @ qh[h].astype(np.int32)
        hl = kl[:L, g, :].astype(np.int32) @ qh[h].astype(np.int32)
        lh = kh[:L, g, :].astype(np.int32) @ ql[h].astype(np.int32)
        ll = kl[:L, g, :].astype(np.int32) @ ql[h].astype(np.int32)
        fac = float(sQ[h]) * float(sK[g]) * SCALE
        sc[h] = (65536.0 * hh + 256.0 * (hl + lh) + ll) * fac
    sc32 = sc.astype(np.float32)
    mx = sc.max(axis=1, keepdims=True)
    ex = np.exp(sc - mx)
    pr = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)
    rowmax = pr.max(axis=1)
    ps = (rowmax / np.float32(32512.0)).astype(np.float32)
    ps = np.where(ps > 0, ps, np.float32(1.0)).astype(np.float32)
    if pscale is not None:
        ps = pscale
    ph = np.zeros((H, L), dtype=np.int8)
    pl = np.zeros((H, L), dtype=np.int8)
    for h in range(H):
        ph[h], pl[h] = q2(pr[h], ps[h])
    # 3-term PV: ph=Phi*Vhi, plterm=Phi*Vlo, lhterm=Plo*Vhi
    out = np.zeros((H, D), dtype=np.float64)
    for h in range(H):
        g = h // 2
        Phi = ph[h].astype(np.int32)
        Plo = pl[h].astype(np.int32)
        Vhi = vh[:L, g, :].astype(np.int32)
        Vlo = vl[:L, g, :].astype(np.int32)
        a = Phi @ Vhi
        b = Phi @ Vlo
        c = Plo @ Vhi
        fac = float(ps[h]) * float(sV[g])
        out[h] = (65536.0 * a + 256.0 * (b + c)) * fac
    return sc32, pr, ps, ph, pl, out.astype(np.float32)


def f16_ref(qn, K, V):
    sc = np.zeros((H, L), dtype=np.float64)
    for h in range(H):
        g = h // 2
        sc[h] = (K[:L, g, :].astype(np.float64) @ qn[h].astype(np.float64)) * SCALE
    pr = np.empty((H, L), dtype=np.float64)
    for h in range(H):
        e = np.exp(sc[h] - sc[h].max())
        pr[h] = e / e.sum()
    out = np.zeros((H, D), dtype=np.float64)
    for h in range(H):
        out[h] = pr[h] @ V[:L, h // 2, :].astype(np.float64)
    return sc.astype(np.float32), pr.astype(np.float32), out.astype(np.float16).astype(np.float32)


def write_params(path, vals, size=16384):
    a = np.zeros(size // 4, dtype=np.float32)
    for h in range(H):
        a[64 * h:64 * h + 64] = vals[h]
    a[1024:1088] = 65536.0
    a[1088:1152] = 256.0
    open(path, 'wb').write(a.tobytes())


def gen(real, lay, outdir, probs8_dir=None):
    os.makedirs(outdir, exist_ok=True)
    qn, K, V = load_layer(real, lay)
    sQ, sK, sV, qh, ql, kh, kl, vh, vl = quantize(qn, K, V)
    sc, pr, ps_est, ph, pl, out = ref_pipeline(qn, K, V, sQ, sK, sV, qh, ql, kh, kl, vh, vl)
    ps = ps_est
    if probs8_dir:
        p8 = load_dump(probs8_dir, 'probs_i8')
        ps2 = np.zeros(H, dtype=np.float32)
        for h in range(H):
            blk = np.frombuffer(p8[h * 1024:(h + 1) * 1024], dtype=np.uint8)
            ps2[h] = np.frombuffer(blk[256:512].tobytes(), dtype=np.float32)[0]
        print('using pscale from kernel probs_i8:', ps2)
        ps = ps2
        # use kernel's actual softmax probs for the P/V reference so small
        # scores differences do not leak into the PV reference.
        pr_act = np.zeros((H, L), dtype=np.float32)
        for h in range(H):
            blk = np.frombuffer(p8[h * 1024:(h + 1) * 1024], dtype=np.uint8)
            hi = blk[0:256].copy().view(np.int8).astype(np.float32)
            lo = blk[512:768].copy().view(np.int8).astype(np.float32)
            pr_act[h] = (hi[:L] * 256.0 + lo[:L]) * ps2[h]
        sc, pr, ps, ph, pl, out = ref_pipeline(qn, K, V, sQ, sK, sV, qh, ql, kh, kl, vh, vl,
                                               pscale=ps)
        out = pv_ref_from_probs(pr_act, ps, sV, vh, vl)

    # QK4 A [32][128]: p=0..15 order h = 2p (p<8) / 2(p-8)+1 (p>=8)
    a = np.zeros((32, D), dtype=np.int8)
    for pslot in range(16):
        h = 2 * pslot if pslot < 8 else 2 * (pslot - 8) + 1
        a[pslot] = qh[h]
        a[16 + pslot] = ql[h]
    open(os.path.join(outdir, 'b_10_qk_a.bin'), 'wb').write(a.tobytes())
    # QK4 B: 20 slots:
    # 0..7 Khi0..7, 8 Khi0, 9 Khi7, 10..17 Klo0..7, 18 Klo0, 19 Klo1
    b = np.zeros((20, D, 64), dtype=np.int8)
    for g in range(G):
        b[g, :, :L] = kh[:L, g, :].T
        b[10 + g, :, :L] = kl[:L, g, :].T
    b[8, :, :L] = kh[:L, 0, :].T
    b[9, :, :L] = kh[:L, 7, :].T
    b[18, :, :L] = kl[:L, 0, :].T
    b[19, :, :L] = kl[:L, 1, :].T
    open(os.path.join(outdir, 'b_12_qk_b.bin'), 'wb').write(b.tobytes())
    # PV B [24][64][128]: per g [Vhi, Vhi, Vlo]
    pv = np.zeros((24, 64, D), dtype=np.int8)
    for g in range(G):
        pv[3 * g + 0, :L, :] = vh[:L, g, :]
        pv[3 * g + 1, :L, :] = vh[:L, g, :]
        pv[3 * g + 2, :L, :] = vl[:L, g, :]
    open(os.path.join(outdir, 'b_13_pv_b.bin'), 'wb').write(pv.tobytes())
    # params_qk stays external (f[h]=sQ*sK*scale); params_pv is online now.
    fq = (sQ * sK[np.arange(H) // 2] * np.float32(SCALE)).astype(np.float32)
    write_params(os.path.join(outdir, 'b_1_params_qk.bin'), fq)
    # sv layout for buffer 9: per-call window k=0..3 has sV[2k], sV[2k+1]
    sv = np.zeros(4096, dtype=np.float32)
    for k in range(4):
        sv[256 * k:256 * k + 64] = sV[2 * k]
        sv[256 * k + 64:256 * k + 128] = sV[2 * k + 1]
    open(os.path.join(outdir, 'b_9_sv.bin'), 'wb').write(sv.tobytes())
    sm = np.zeros(4096, dtype=np.float32)
    hdr = np.uint32(((L - 1) << 16) | (L - 1))
    sm[3840:3904] = hdr.view(np.float32)
    open(os.path.join(outdir, 'b_3_sm_param.bin'), 'wb').write(sm.tobytes())
    print('gen layer %d -> %s  sQ[:4]=%s sK[:2]=%s sV[:2]=%s' % (
        lay, outdir, sQ[:4], sK[:2], sV[:2]))
    # save expected metadata for check
    np.savez(os.path.join(outdir, 'expected.npz'), sc=sc, pr=pr, ps=ps, ph=ph, pl=pl,
             out=out, sQ=sQ, sK=sK, sV=sV)


def pv_ref_from_probs(pr, ps, sV, vh, vl):
    """3-term PV reference given probs rows [H][L] (f32) and pscale/hi/lo."""
    out = np.zeros((H, D), dtype=np.float64)
    for h in range(H):
        g = h // 2
        ph, pl = q2(pr[h], ps[h])
        Phi = ph.astype(np.int32); Plo = pl.astype(np.int32)
        Vhi = vh[:L, g, :].astype(np.int32); Vlo = vl[:L, g, :].astype(np.int32)
        a = Phi @ Vhi; b = Phi @ Vlo; c = Plo @ Vhi
        fac = float(ps[h]) * float(sV[g])
        out[h] = (65536.0 * a + 256.0 * (b + c)) * fac
    return out.astype(np.float32)


def load_dump(d, name):
    for fn in sorted(os.listdir(d)):
        if fn.startswith('b_') and fn.endswith('_' + name + '.bin'):
            return open(os.path.join(d, fn), 'rb').read()
    raise KeyError(name)


def check(real, lay, dumpdir, expected_dir=None):
    qn, K, V = load_layer(real, lay)
    sQ, sK, sV, qh, ql, kh, kl, vh, vl = quantize(qn, K, V)
    # use actual kernel pscale if present, else ideal
    p8 = load_dump(dumpdir, 'probs_i8')
    ps_k = np.zeros(H, dtype=np.float32)
    for h in range(H):
        blk = np.frombuffer(p8[h * 1024:(h + 1) * 1024], dtype=np.uint8)
        ps_k[h] = np.frombuffer(blk[256:512].tobytes(), dtype=np.float32)[0]
    sc_ref, pr_ref, out_ref = f16_ref(qn, K, V)
    sc_hat, pr_hat, ps_hat, ph_hat, pl_hat, out_hat = ref_pipeline(
        qn, K, V, sQ, sK, sV, qh, ql, kh, kl, vh, vl, pscale=ps_k)
    # online params_pv check (no external prefill)
    pp = np.frombuffer(load_dump(dumpdir, 'params_pv'), dtype=np.float32)[:1152]
    exp_pp = np.zeros(1152, dtype=np.float32)
    for h in range(H):
        exp_pp[64 * h:64 * h + 64] = ps_k[h] * sV[h // 2]
    exp_pp[1024:1088] = 65536.0
    exp_pp[1088:1152] = 256.0
    dp = int(np.sum(pp != exp_pp))
    print('  params_pv: online vs expected %d/%d differ, max=%.3e (const ok=%s)' % (
        dp, pp.size, float(np.max(np.abs(pp - exp_pp))),
        bool(np.all(pp[1024:1088] == 65536.0) and np.all(pp[1088:1152] == 256.0))))

    sc = np.frombuffer(load_dump(dumpdir, 'scores'), dtype=np.float32)[:H * LP].reshape(H, LP)[:, :L]
    p8a = np.frombuffer(p8, dtype=np.uint8).reshape(H, 1024)
    # actual probs reconstructed from probs_i8 (hi/lo and s_row)
    pr_act = np.zeros((H, L), dtype=np.float32)
    for h in range(H):
        hi = p8a[h, :256].copy().view(np.int8).astype(np.float32)
        sr = np.frombuffer(p8a[h, 256:512].tobytes(), dtype=np.float32)[0]
        lo = p8a[h, 512:768].copy().view(np.int8).astype(np.float32)
        pr_act[h] = (hi[:L] * 256.0 + lo[:L]) * sr
    a_pv = np.frombuffer(load_dump(dumpdir, 'a_pv'), dtype=np.uint8)[:3072].reshape(48, 64)
    pk = np.zeros((48, 64), dtype=np.uint8)
    for h in range(H):
        for t in range(3):
            src = p8a[h, :64] if t < 2 else p8a[h, 512:576]
            pk[CMAP[h][t]] = src
    bad_pack = int(np.sum(a_pv != pk))

    alo = np.frombuffer(load_dump(dumpdir, 'attn_lo'), dtype='<f2')[:H // 2 * D].reshape(H // 2, D).astype(np.float32)
    ahi = np.frombuffer(load_dump(dumpdir, 'attn_hi'), dtype='<f2')[:H // 2 * D].reshape(H // 2, D).astype(np.float32)
    attn = np.concatenate([alo, ahi], axis=0)
    # compare only first L probabilities in f16 output? attn is D all valid
    d_sr = sc - sc_ref
    d_at = attn - out_ref
    d_at_hat = attn - out_hat
    print('layer %2d  scores: relL2=%.3e max=%.3e  | attn: relL2=%.3e max=%.3e  | attn-vs-qk4hat: relL2=%.3e max=%.3e' % (
        lay, rel(sc, sc_ref), float(np.max(np.abs(d_sr))), rel(attn, out_ref),
        float(np.max(np.abs(d_at))), rel(attn, out_hat), float(np.max(np.abs(d_at_hat)))))
    print('  softmax: relL2(pr_act vs f16ref)=%.3e  max=%.3e ; probs_i8 hi/lo vs ideal: %d / %d differ ; pack diff=%d/3072' % (
        rel(pr_act[:, :L], pr_ref[:, :L]), float(np.max(np.abs(pr_act[:, :L] - pr_ref[:, :L]))),
        int(np.sum(p8a[:, :L].view(np.int8) != ph_hat)), int(np.sum(p8a[:, 512:512 + L].view(np.int8) != pl_hat)),
        bad_pack))
    # per-head relL2 for attn and worst layers
    hr = [rel(attn[h], out_ref[h]) for h in range(H)]
    print('  attn per-head relL2: mean=%.3e max=%.3e (head %d)' % (
        float(np.mean(hr)), float(np.max(hr)), int(np.argmax(hr))))
    return 0


def main():
    if len(sys.argv) < 5:
        print(__doc__); return 2
    mode, real, lay, path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    if mode == 'gen':
        gen(real, lay, path, sys.argv[5] if len(sys.argv) > 5 else None)
    elif mode == 'check':
        check(real, lay, path, sys.argv[5] if len(sys.argv) > 5 else None)
    else:
        print(__doc__); return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
