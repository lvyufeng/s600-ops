#!/usr/bin/env python3
"""Real-data calibration + accuracy analysis for attn-kv-prequant.

Inputs (board ~/attn_fusion/real, produced by dump_real_kv.py):
  kv_k_L{L}.bin / kv_v_L{L}.bin  f16 [28, L, 8, 128]  (L in 8,16,24,32)
  states/layXX_state.bin, lay0_state_in.bin, lay0_attn.bin (FD dump at pos 23)
Model: /home/sunrise/models/Qwen3-0.6B (f16 safetensors).

Outputs: calibration table (per-layer amax over the 24-step run / per snapshot,
prompt-calibrated overflow rate) and per-layer attention accuracy of the
fixed-scale 2-term prequant path vs f16 reference (and vs an adaptive per-row
2-term "baseline-like" simulation).
"""
import math
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

torch.set_num_threads(4)
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/sunrise/attn_fusion/real"
MD = "/home/sunrise/models/Qwen3-0.6B"
H, G, D, NL = 16, 8, 128, 28
EPS = 1e-6
SCALE = 1.0 / math.sqrt(D)
POS = 23
L = POS + 1


def f16(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float16))


def rd(name):
    return np.fromfile(os.path.join(OUT, name), dtype=np.float16)


def load_kv(Lx):
    k = rd("kv_k_L%d.bin" % Lx).reshape(NL, Lx, G, D)
    v = rd("kv_v_L%d.bin" % Lx).reshape(NL, Lx, G, D)
    return k.astype(np.float32), v.astype(np.float32)


def q2(x, s):
    """2-term MR quant+dequant (x f32 tensor)."""
    y = x / s
    hi = torch.round(y / 256.0).clamp(-127, 127)
    lo = torch.round(y - 256.0 * hi).clamp(-127, 127)
    return s * (256.0 * hi + lo)


def q2_hi_lo(x, s):
    y = x / s
    hi = torch.round(y / 256.0).clamp(-127, 127)
    lo = torch.round(y - 256.0 * hi).clamp(-127, 127)
    return hi, lo


def main():
    # ---------------- 1) calibration statistics (real K/V) ----------------
    snap = {Lx: load_kv(Lx) for Lx in (8, 16, 24, 32)}
    print("== 1) real KV amplitude (all 28 layers, prompt 8 + 24 greedy; token=%s)" %
          open(os.path.join(OUT, "toks.txt")).read().strip().split()[-1])
    print("%-4s | %-9s %-9s %-9s %-9s | %-8s %-8s %-9s" %
          ("lay", "Kmax L8", "Kmax L16", "Kmax L24", "Kmax L32", "Vmax L32", "K32/K8", "Q-ovf?"))

    def amax_k(Lx, l):
        return float(np.abs(snap[Lx][0][l]).max())
    def amax_v(Lx, l):
        return float(np.abs(snap[Lx][1][l]).max())

    kmax = {l: {Lx: amax_k(Lx, l) for Lx in snap} for l in range(NL)}
    vmax = {l: {Lx: amax_v(Lx, l) for Lx in snap} for l in range(NL)}
    ratio = []
    for l in range(NL):
        r = kmax[l][32] / max(kmax[l][8], 1e-9)
        ratio.append(r)
        if l in (0, 1, 5, 13, 14, 27):
            print("%-4d | %9.4f %9.4f %9.4f %9.4f | %8.4f %8.3f" %
                  (l, kmax[l][8], kmax[l][16], kmax[l][24], kmax[l][32], vmax[l][32], r))
    print("  K headroom L32/L8: min %.2f  median %.2f  max %.2f  (ratio>1.3 in %d/28 layers)" %
          (min(ratio), float(np.median(ratio)), max(ratio), sum(1 for r in ratio if r > 1.3)))
    print("  abs ranges: Kmax(L32) %.3f..%.3f   Vmax(L32) %.3f..%.3f" %
          (min(kmax[l][32] for l in range(NL)), max(kmax[l][32] for l in range(NL)),
           min(vmax[l][32] for l in range(NL)), max(vmax[l][32] for l in range(NL))))

    # prompt-calibrated scale: amax over first 8 tokens * headroom H -> count overflows
    for hd in (1.0, 1.3, 1.5, 2.0):
        ovf_tok = 0
        tot_tok = 0
        worst = 0.0
        for l in range(NL):
            s = kmax[l][8] * hd / 32512.0
            lim = 32512.0 * s
            k24 = np.abs(snap[24][0][l])
            bad = (k24 > lim)  # [L,G,D]
            nb = int(bad.any(axis=(1, 2)).sum())
            ovf_tok += nb
            tot_tok += L
            worst = max(worst, float(k24.max()) / max(lim, 1e-9))
        print("  prompt(L8)-calibrated K scale, headroom x%.1f: tokens with any clamp %d/%d, worst max/limit %.2f" %
              (hd, ovf_tok, tot_tok, worst))

    # ---------------- 2) real Q reconstruction + accuracy at pos 23 ----------------
    st_dir = os.path.join(OUT, "states")
    if not os.path.isdir(st_dir) or len(os.listdir(st_dir)) == 0:
        print("== 2) SKIP accuracy: no states/ dump (need FLAGOS_S600_SUPER_DUMP at pos 23)")
        return
    print("== 2) accuracy at pos=%d (L=%d), real FD K/V + Q reconstructed from FD state/weights" % (POS, L))
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MD, dtype=torch.float16).eval()
    rotary = model.model.rotary_emb
    torch.manual_seed(0)
    xz = torch.zeros(1, 1, D, dtype=torch.float16)
    pos_t = torch.tensor([[POS]], dtype=torch.long)
    with torch.no_grad():
        c, s = rotary(xz, pos_t)
    cos = c[0, 0].float()
    sin = s[0, 0].float()
    # qknorm+rope table blocks (f16): [w | cos | sin | pad] per 4-row block
    def make_table(w):
        pad = torch.zeros(128, dtype=torch.float16)
        blk = torch.cat([w.to(torch.float16).reshape(128), cos.to(torch.float16),
                         sin.to(torch.float16), pad]).float()
        return blk

    def qknorm_rope(x, w, heads):
        """own.kn qknorm+rope exact f16 semantics; x [heads,128] f16-valued f32."""
        y = torch.zeros_like(x)
        for h in range(heads):
            u = x[h]
            rms = torch.rsqrt((u * u).mean() + EPS)
            y1 = (u * rms * w).to(torch.float16).float()
            out = torch.zeros(D)
            for i in range(D):
                a = (y1[i] * cos[i]).to(torch.float16).float()
                j = (i + 64) & 127
                yr = -y1[j] if i < 64 else y1[j]
                b = (yr * sin[i]).to(torch.float16).float()
                out[i] = (a + b).to(torch.float16).float()
            y[h] = out
        return y

    rows = []
    res_all = []
    for l in range(NL):
        stname = "lay0_state_in.bin" if l == 0 else "lay%02d_state.bin" % (l - 1)
        st = torch.from_numpy(np.fromfile(os.path.join(st_dir, stname), dtype=np.float16))
        x16, h_in = st[:1024].float(), st[1024:].float()
        Wq = model.model.layers[l].self_attn.q_proj.weight.detach().float()
        Wk = model.model.layers[l].self_attn.k_proj.weight.detach().float()
        wq = model.model.layers[l].self_attn.q_norm.weight.detach().float()
        wk = model.model.layers[l].self_attn.k_norm.weight.detach().float()
        # f16 matmul (f32 accumulate, f16 result), like TAE mm f16
        q_pre = (h_in @ Wq.T).to(torch.float16).float().reshape(H, D)
        k_pre = (h_in @ Wk.T).to(torch.float16).float().reshape(G, D)
        q = qknorm_rope(q_pre, wq, H)               # [16,128] f16-valued
        k23 = qknorm_rope(k_pre, wk, G)             # [8,128]
        # validate reconstruction against FD's cached k at pos 23
        kcache = torch.from_numpy(snap[24][0][l][POS].astype(np.float16)).float()  # [8,128]
        kerr = float((k23 - kcache).abs().max())
        # real K/V for this layer, L=24
        K = torch.from_numpy(snap[24][0][l][:L].astype(np.float16)).float()   # [L,8,128]
        V = torch.from_numpy(snap[24][1][l][:L].astype(np.float16)).float()   # [L,8,128]
        # f16 reference: f32 math on f16 inputs
        def attn_f16(qq, KK, VV):
            sc = torch.zeros(H, L)
            for h in range(H):
                g = h // 2
                sc[h] = (qq[h].unsqueeze(0) * KK[:, g, :]).sum(-1) * SCALE
            pr = torch.softmax(sc, dim=-1)
            out = torch.zeros(H, D)
            for h in range(H):
                g = h // 2
                out[h] = pr[h] @ VV[:, g, :]
            return sc, pr, out.to(torch.float16).float()
        sc_ref, pr_ref, out_ref = attn_f16(q, K, V)
        # --- new path: fixed per-tensor 2-term scales ---
        # K/V scales: calibrated over the whole 24-step run (L=32 snapshot amax)
        sK = kmax[l][32] / 32512.0
        sV = vmax[l][32] / 32512.0
        sQ = float(q.abs().max()) / 32512.0  # per-position amax (upper bound quality)
        qh, ql = q2_hi_lo(q, sQ)
        kh, kl = q2_hi_lo(K, sK)
        vh, vl = q2_hi_lo(V, sV)
        q_hat = sQ * (256 * qh + ql)
        k_hat = sK * (256 * kh + kl)
        v_hat = sV * (256 * vh + vl)
        sc = torch.zeros(H, L)
        for h in range(H):
            g = h // 2
            sc[h] = (q_hat[h].unsqueeze(0) * k_hat[:, g, :]).sum(-1) * SCALE
        pr = torch.softmax(sc, dim=-1)
        # probs 2-term per row (rowmax/32512), v already quantized
        p_hat = torch.zeros_like(pr)
        for h in range(H):
            pm = float(pr[h].max())
            sp = pm / 32512.0 if pm > 0 else 1.0
            p_hat[h] = q2(pr[h], sp)
        out = torch.zeros(H, D)
        for h in range(H):
            g = h // 2
            out[h] = p_hat[h] @ v_hat[:, g, :]
        out = out.to(torch.float16).float()
        # --- baseline-like: adaptive per-token/per-row 2-term (current FD-ish) ---
        sQa = q.abs().amax(dim=1, keepdim=True) / 32512.0
        sKa = K.abs().amax(dim=(1, 2), keepdim=True) / 32512.0  # per token
        sVa = V.abs().amax(dim=(1, 2), keepdim=True) / 32512.0
        sQa[sQa == 0] = 1; sKa[sKa == 0] = 1; sVa[sVa == 0] = 1
        qa = q2(q, sQa); ka = q2(K, sKa); va = q2(V, sVa)
        sca = torch.zeros(H, L)
        for h in range(H):
            g = h // 2
            sca[h] = (qa[h].unsqueeze(0) * ka[:, g, :]).sum(-1) * SCALE
        pra = torch.softmax(sca, dim=-1)
        pa = torch.zeros_like(pra)
        for h in range(H):
            pm = float(pra[h].max())
            sp = pm / 32512.0 if pm > 0 else 1.0
            pa[h] = q2(pra[h], sp)
        outa = torch.zeros(H, D)
        for h in range(H):
            g = h // 2
            outa[h] = pa[h] @ va[:, g, :]
        outa = outa.to(torch.float16).float()

        def rel(a, b):
            return float((a - b).norm() / (b.norm() + 1e-12))
        r_new = rel(out, out_ref); r_base = rel(outa, out_ref)
        m_new = float((out - out_ref).abs().max()); m_base = float((outa - out_ref).abs().max())
        sc_new = rel(sc, sc_ref); sc_base = rel(sca, sc_ref)
        res_all.append((l, r_base, r_new, m_base, m_new, sc_base, sc_new, kerr))
        rows.append(l)
        if l in (0, 1, 2, 5, 13, 14, 27):
            print("  lay %2d: Kmax=%.3f Vmax=%.3f Qmax=%.3f | k_recon_err=%.4f | scores relL2 base=%.2e new=%.2e | attn relL2 base=%.2e new=%.2e (max %.2e)" %
                  (l, kmax[l][32], vmax[l][32], float(q.abs().max()), kerr, sc_base, sc_new, r_base, r_new, m_new))
    import statistics as stt
    br = [r[1] for r in res_all]; nr = [r[2] for r in res_all]
    bm = [r[3] for r in res_all]; nm = [r[4] for r in res_all]
    bs = [r[5] for r in res_all]; ns = [r[6] for r in res_all]
    ke = [r[7] for r in res_all]
    print("  ---- summary over 28 layers (pos 23, L=24) ----")
    print("  k_recon maxabs: mean %.5f max %.5f (f16 ulp ~ 5e-4 @0.5)" % (float(np.mean(ke)), max(ke)))
    print("  scores relL2 : base-like mean %.2e max %.2e | new(fixed) mean %.2e max %.2e" %
          (float(np.mean(bs)), max(bs), float(np.mean(ns)), max(ns)))
    print("  attn relL2   : base-like mean %.2e max %.2e | new(fixed) mean %.2e max %.2e" %
          (float(np.mean(br)), max(br), float(np.mean(nr)), max(nr)))
    print("  attn maxabs  : base-like mean %.2e max %.2e | new(fixed) mean %.2e max %.2e" %
          (float(np.mean(bm)), max(bm), float(np.mean(nm)), max(nm)))
    print("  ref: int8 Task2 hidden relL2 ~0.19; f16 1-ulp ~ 1e-3; 28-layer worst-case stack ~ sqrt(28)*max = %.2e" %
          (math.sqrt(28) * max(nr)))

    # ---------------- 3) calibration strategies (headroom / prompt-only) ----------------
    print("== 3) calibration strategies: per-layer attn relL2 vs f16 ref (layers 0,5,13,27)")
    for l in (0, 5, 13, 27):
        stname = "lay0_state_in.bin" if l == 0 else "lay%02d_state.bin" % (l - 1)
        st = torch.from_numpy(np.fromfile(os.path.join(st_dir, stname), dtype=np.float16))
        h_in = st[1024:].float()
        Wq = model.model.layers[l].self_attn.q_proj.weight.detach().float()
        wq = model.model.layers[l].self_attn.q_norm.weight.detach().float()
        q = qknorm_rope((h_in @ Wq.T).to(torch.float16).float().reshape(H, D), wq, H)
        K = torch.from_numpy(snap[24][0][l][:L].astype(np.float16)).float()
        V = torch.from_numpy(snap[24][1][l][:L].astype(np.float16)).float()
        sc_ref = torch.stack([((q[h].unsqueeze(0) * K[:, h // 2, :]).sum(-1)) * SCALE for h in range(H)])
        pr_ref = torch.softmax(sc_ref, -1)
        out_ref = torch.stack([pr_ref[h] @ V[:, h // 2, :] for h in range(H)]).to(torch.float16).float()

        def run(sK, sV, sQ):
            q_hat = q2(q, sQ); k_hat = q2(K, sK); v_hat = q2(V, sV)
            sc = torch.stack([((q_hat[h].unsqueeze(0) * k_hat[:, h // 2, :]).sum(-1)) * SCALE for h in range(H)])
            pr = torch.softmax(sc, -1)
            p_hat = torch.zeros_like(pr)
            for h in range(H):
                pm = float(pr[h].max()); sp = pm / 32512.0 if pm > 0 else 1.0
                p_hat[h] = q2(pr[h], sp)
            out = torch.stack([p_hat[h] @ v_hat[:, h // 2, :] for h in range(H)]).to(torch.float16).float()
            return float((out - out_ref).norm() / (out_ref.norm() + 1e-12))

        aq = float(q.abs().max()); aK = float(K.abs().max()); aV = float(V.abs().max())
        K8 = kmax[l][8]; V8 = vmax[l][8]
        r_full = run(aK / 32512, aV / 32512, aq / 32512)
        r_h2 = run(2 * aK / 32512, 2 * aV / 32512, aq / 32512)
        r_h4 = run(4 * aK / 32512, 4 * aV / 32512, aq / 32512)
        r_p7 = run(7 * K8 / 32512, 7 * V8 / 32512, aq / 32512)
        r_p15 = run(1.5 * K8 / 32512, 1.5 * V8 / 32512, aq / 32512)
        print("  lay %2d: full-run cal %.2e | +headroom x2 %.2e x4 %.2e | prompt-cal x7(no-clamp) %.2e | prompt-cal x1.5(clamps) %.2e" %
              (l, r_full, r_h2, r_h4, r_p7, r_p15))


if __name__ == "__main__":
    main()
