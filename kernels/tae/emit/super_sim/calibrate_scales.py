#!/usr/bin/env python3
"""Calibrate per-layer fixed 2-term scales for the pre-quantized decode attention
(attn-i8-scales artifact, see REPORT_ATTN_FUSION.md §7).

Input: a directory of real KV dumps produced by dump_real_kv.py:
    kv_k_L{L}.bin / kv_v_L{L}.bin  f16 [28, L, 8, 128]  for several L
    (states/ + toks.txt optional; needed only for the --verify accuracy check)

Output: attn_i8_scales.json (per-layer sQ/sK/sV, overflow limits, max observed)
plus an optional C header (--header attn_i8_scales.h).

Calibration formula (validated in §7.2/§7.3):
    sK[l] = HEADROOM * max_L max|K_l| / 32512
    sV[l] = HEADROOM * max_L max|V_l| / 32512
    sQ[l] = HEADROOM * max_pos max|Q_l(pos)| / 32512     (needs --qmax or --states)
Default HEADROOM = 2.0.  Overflow limit for the runtime guard = 32512 * s
(= HEADROOM * max observed; any element beyond that would clamp in 2-term MR).

    q2(x, s): hi = rne(x/(256 s)) clamp +-127 ; lo = rne(x/s - 256 hi) clamp +-127
    x ~= s * (256 hi + lo)   (valid while |x| <= 127*256*s = 32512*s)
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

H, G, D, NL = 16, 8, 128, 28
EPS = 1e-6
SCALE = 1.0 / math.sqrt(D)
HEADROOM = 2.0
QMAX = 32512.0


def q2(x, s):
    y = x / s
    hi = torch.round(y / 256.0).clamp(-127, 127)
    lo = torch.round(y - 256.0 * hi).clamp(-127, 127)
    return s * (256.0 * hi + lo)


def rd(d, name, Lx):
    return np.fromfile(os.path.join(d, name % Lx), dtype=np.float16).reshape(NL, Lx, G, D)


def calibrate(indir, headroom=HEADROOM):
    ls = []
    for fn in os.listdir(indir):
        if fn.startswith("kv_k_L") and fn.endswith(".bin"):
            try:
                ls.append(int(fn[len("kv_k_L"):-len(".bin")]))
            except ValueError:
                pass
    ls = sorted(ls)
    if not ls:
        raise SystemExit("no kv_k_L*.bin in %s" % indir)
    kmax = np.zeros(NL)
    vmax = np.zeros(NL)
    perL = {}
    for Lx in ls:
        k = rd(indir, "kv_k_L%d.bin", Lx).astype(np.float32)
        v = rd(indir, "kv_v_L%d.bin", Lx).astype(np.float32)
        ka = np.abs(k).max(axis=(1, 2, 3))
        va = np.abs(v).max(axis=(1, 2, 3))
        perL[Lx] = (ka, va)
        kmax = np.maximum(kmax, ka)
        vmax = np.maximum(vmax, va)
    return ls, kmax, vmax, perL


def q_amax_from_states(indir):
    """Reconstruct Q per layer at the dumped positions using q_proj + own
    qknorm+rope f16 semantics and return per-layer max|Q| over dumped positions."""
    st_dir = os.path.join(indir, "states")
    if not os.path.isdir(st_dir) or not os.listdir(st_dir):
        return None
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("/home/sunrise/models/Qwen3-0.6B",
                                                 dtype=torch.float16).eval()
    rotary = model.model.rotary_emb
    pos = 23
    try:
        pos = int(os.environ.get("ATTN_Q_POS", "23"))
    except ValueError:
        pass
    xz = torch.zeros(1, 1, D, dtype=torch.float16)
    with torch.no_grad():
        c, s = rotary(xz, torch.tensor([[pos]], dtype=torch.long))
    cos = c[0, 0].float(); sin = s[0, 0].float()

    def qknorm_rope(x, w, heads):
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

    qmax = np.zeros(NL)
    for l in range(NL):
        stname = "lay0_state_in.bin" if l == 0 else "lay%02d_state.bin" % (l - 1)
        st = torch.from_numpy(np.fromfile(os.path.join(st_dir, stname), dtype=np.float16))
        h_in = st[1024:].float()
        Wq = model.model.layers[l].self_attn.q_proj.weight.detach().float()
        wq = model.model.layers[l].self_attn.q_norm.weight.detach().float()
        q = qknorm_rope((h_in @ Wq.T).to(torch.float16).float().reshape(H, D), wq, H)
        qmax[l] = float(q.abs().max())
    return qmax


def verify(indir, scales):
    """Check the artifact on real data: overflow counts + attn relL2 per layer."""
    st_dir = os.path.join(indir, "states")
    if not os.path.isdir(st_dir) or not os.listdir(st_dir):
        print("verify: skipped (no states/)")
        return None
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("/home/sunrise/models/Qwen3-0.6B",
                                                 dtype=torch.float16).eval()
    rotary = model.model.rotary_emb
    ls = sorted(scales["L_dumps"])
    Lmax = max(ls)
    k_np = rd(indir, "kv_k_L%d.bin", Lmax).astype(np.float32)
    v_np = rd(indir, "kv_v_L%d.bin", Lmax).astype(np.float32)
    pos = 23
    with torch.no_grad():
        c, s = rotary(torch.zeros(1, 1, D, dtype=torch.float16),
                      torch.tensor([[pos]], dtype=torch.long))
    cos = c[0, 0].float(); sin = s[0, 0].float()

    def qknorm_rope(x, w, heads):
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

    L = pos + 1
    rels = []
    ovf = 0
    ovf_elem = 0
    for l in range(NL):
        sQ = scales["sQ"][l]; sK = scales["sK"][l]; sV = scales["sV"][l]
        stname = "lay0_state_in.bin" if l == 0 else "lay%02d_state.bin" % (l - 1)
        st = torch.from_numpy(np.fromfile(os.path.join(st_dir, stname), dtype=np.float16))
        h_in = st[1024:].float()
        Wq = model.model.layers[l].self_attn.q_proj.weight.detach().float()
        wq = model.model.layers[l].self_attn.q_norm.weight.detach().float()
        q = qknorm_rope((h_in @ Wq.T).to(torch.float16).float().reshape(H, D), wq, H)
        K = torch.from_numpy(k_np[l, :L].astype(np.float16)).float()
        V = torch.from_numpy(v_np[l, :L].astype(np.float16)).float()
        # overflow check over the whole Lmax dump
        kk = np.abs(k_np[l]); vv = np.abs(v_np[l])
        ovf_elem += int((kk > QMAX * sK).sum() + (vv > QMAX * sV).sum())
        ovf += int(((kk > QMAX * sK).any(axis=(1, 2)) | (vv > QMAX * sV).any(axis=(1, 2))).sum())
        sc_ref = torch.stack([((q[h].unsqueeze(0) * K[:, h // 2, :]).sum(-1)) * SCALE for h in range(H)])
        pr_ref = torch.softmax(sc_ref, -1)
        out_ref = torch.stack([pr_ref[h] @ V[:, h // 2, :] for h in range(H)]).to(torch.float16).float()
        q_hat = q2(q, sQ); k_hat = q2(K, sK); v_hat = q2(V, sV)
        sc = torch.stack([((q_hat[h].unsqueeze(0) * k_hat[:, h // 2, :]).sum(-1)) * SCALE for h in range(H)])
        pr = torch.softmax(sc, -1)
        p_hat = torch.zeros_like(pr)
        for h in range(H):
            pm = float(pr[h].max()); sp = pm / 32512.0 if pm > 0 else 1.0
            p_hat[h] = q2(pr[h], sp)
        out = torch.stack([p_hat[h] @ v_hat[:, h // 2, :] for h in range(H)]).to(torch.float16).float()
        rels.append(float((out - out_ref).norm() / (out_ref.norm() + 1e-12)))
    print("verify: L=%d pos=%d | overflow elements %d, tokens-with-overflow %d (of %d x %d layers)"
          % (L, pos, ovf_elem, ovf, Lmax, NL))
    print("verify: attn relL2 mean %.2e max %.2e (lay0 %.2e lay5 %.2e lay13 %.2e lay27 %.2e)"
          % (float(np.mean(rels)), float(np.max(rels)), rels[0], rels[5], rels[13], rels[27]))
    return rels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", nargs="?", default="/home/sunrise/attn_fusion/real")
    ap.add_argument("--headroom", type=float, default=HEADROOM)
    ap.add_argument("--json", default=None)
    ap.add_argument("--header", default=None)
    ap.add_argument("--qmax", default=None, help="comma list of 28 Q amax values")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    ls, kmax, vmax, perL = calibrate(a.indir, a.headroom)
    if a.qmax:
        qmax = np.array([float(x) for x in a.qmax.split(",")])
        assert qmax.size == NL
        qsrc = "given"
    else:
        qmax = q_amax_from_states(a.indir)
        qsrc = "states(pos23)"
        if qmax is None:
            qmax = kmax.copy()
            qsrc = "placeholder(=Kmax; pass --qmax)"
    sK = a.headroom * kmax / QMAX
    sV = a.headroom * vmax / QMAX
    sQ = a.headroom * qmax / QMAX
    out = {
        "version": 1,
        "desc": "per-layer fixed 2-term int8 scales for pre-quantized decode attention "
                "(attn-kv-prequant). x ~= s*(256*hi+lo); overflow limit = 32512*s.",
        "headroom": a.headroom,
        "formula": "s = headroom * max_observed / 32512; overflow_limit = 32512 * s",
        "L_dumps": ls,
        "q_max_source": qsrc,
        "q_max": [round(float(x), 6) for x in qmax],
        "k_max": [round(float(x), 6) for x in kmax],
        "v_max": [round(float(x), 6) for x in vmax],
        "sQ": [float("%.9g" % x) for x in sQ],
        "sK": [float("%.9g" % x) for x in sK],
        "sV": [float("%.9g" % x) for x in sV],
        "overflow_limit_Q": [float("%.6g" % (QMAX * x)) for x in sQ],
        "overflow_limit_K": [float("%.6g" % (QMAX * x)) for x in sK],
        "overflow_limit_V": [float("%.6g" % (QMAX * x)) for x in sV],
        "note": "runtime guard: in FdKvWrite if |k|>overflow_limit_K[l] or |v|>overflow_limit_V[l] "
                "set overflow[l]=1 and fall back to the f16 path for that layer; Q amax per step "
                "clamped to overflow_limit_Q[l].",
    }
    jp = a.json or os.path.join(a.indir, "attn_i8_scales.json")
    with open(jp, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote %s (headroom x%.1f, qmax from %s)" % (jp, a.headroom, qsrc))
    if a.header:
        with open(a.header, "w") as f:
            f.write("/* generated by calibrate_scales.py -- do not edit */\n")
            f.write("#ifndef S600_ATTN_I8_SCALES_H\n#define S600_ATTN_I8_SCALES_H\n")
            f.write("#define S600_ATTN_I8_LAYERS 28\n")
            f.write("#define S600_ATTN_I8_HEADROOM %.2ff\n" % a.headroom)
            for nm in ("sQ", "sK", "sV", "overflow_limit_Q", "overflow_limit_K", "overflow_limit_V"):
                f.write("static const float s600_attn_i8_%s[28] = {\n" % nm)
                vals = out[nm]
                for i in range(0, 28, 4):
                    toks = []
                    for v in vals[i:i + 4]:
                        t = "%.9g" % v
                        if "." not in t and "e" not in t and "E" not in t:
                            t += ".0"
                        toks.append(t + "f")
                    f.write("    " + ", ".join(toks) + ",\n")
                f.write("};\n")
            f.write("#endif\n")
        print("wrote %s" % a.header)
    if not a.no_verify:
        verify(a.indir, out)


if __name__ == "__main__":
    main()
