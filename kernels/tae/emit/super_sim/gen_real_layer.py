#!/usr/bin/env python3
"""Generate real-weight layer0 probe data for the real-weight superlayer task.

Runs on the board (torch CPU; use THREADS=1, nice -n 19).  Computes the real
Qwen3-0.6B layer-0 activations for the last prompt token (FP32), then:

  * weights: per-output-channel int8 (s_w[n] = amax_row/127), TAE rodata
    records (0, s_w[n], 1, 0) -- one rodata region per projection;
  * activations: per-row dynamic int8 (s_a = max|x|/127 over f16(x));
    x_h / x_attn / x_h2 are written as f16 buffers (the task quantises them
    with the own_quant per-row kernels in-task); A_act (K=3072) is written
    directly because the own_quant K=3072 kernel is a packed kernel not
    exposed in the super-task emitter yet (documented limitation);
  * reference outputs: TAE raw = (q_a @ q_w^T) * s_w ; expected task output
    (after the runtime scale VPU segment) = raw * s_a ; fp32 = act @ W^T.

Buffer map (must match build_super_model.py --case layer_real):
  0 x_h(f16, reused as A_h2)   1 x_attn(f16, reused as D)   2 x_h2(f16)
  3 A_act(int8 3072 + slot)    4 A_h(int8+slot)   5 A_attn(int8+slot)
  6 Q   7 K   8 V   9 O   10 G   11 U
"""
import os, sys, json, math
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
MD = os.environ.get("QWEN_DIR", "/home/sunrise/models/Qwen3-0.6B")
PROMPT = os.environ.get("PROMPT", "The capital of France is")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/real_layer"

tok = Tokenizer.from_file(MD + "/tokenizer.json")
f = safe_open(MD + "/model.safetensors", "pt")
cfg = json.load(open(MD + "/config.json"))
NL = cfg["num_hidden_layers"]; H = cfg["hidden_size"]; NH = cfg["num_attention_heads"]
NKV = cfg["num_key_value_heads"]; HD = cfg["head_dim"]; EPS = cfg["rms_norm_eps"]
RT = float(cfg.get("rope_theta", 1000000.0))


def T(n):
    return f.get_tensor(n).float()


def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    inv = RT ** (-torch.arange(0, HD, 2).float() / HD)
    ang = pos * inv
    cos = torch.cos(ang); sin = torch.sin(ang)
    x1 = x[..., :HD // 2]; x2 = x[..., HD // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


ids = tok.encode(PROMPT).ids
POS = len(ids) - 1
P = {}
for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
    P[name] = T("model.layers.0.self_attn.%s.weight" % name)
for name in ["gate_proj", "up_proj", "down_proj"]:
    P[name] = T("model.layers.0.mlp.%s.weight" % name)
LN_IN = T("model.layers.0.input_layernorm.weight")
LN_POST = T("model.layers.0.post_attention_layernorm.weight")
QN = T("model.layers.0.self_attn.q_norm.weight")
KN = T("model.layers.0.self_attn.k_norm.weight")
EMB = T("model.embed_tokens.weight")

# ---- FP32 layer-0 pass over the prompt, capture last position -------------
with torch.no_grad():
    kc = [None] * (POS + 1); vc = [None] * (POS + 1)
    for p, t in enumerate(ids):
        x = EMB[t].clone()
        h = rmsnorm(x, LN_IN)
        q = (h @ P["q_proj"].t()).view(NH, HD)
        k = (h @ P["k_proj"].t()).view(NKV, HD)
        v = (h @ P["v_proj"].t()).view(NKV, HD)
        q = rmsnorm(q, QN); k = rmsnorm(k, KN)
        q = rope(q, p); k = rope(k, p)
        kc[p] = k; vc[p] = v
        K = torch.stack(kc[:p + 1]); V = torch.stack(vc[:p + 1])
        rep = NH // NKV
        Kx = K.repeat_interleave(rep, dim=1); Vx = V.repeat_interleave(rep, dim=1)
        sc = torch.einsum("hd,shd->hs", q, Kx) / math.sqrt(HD)
        pr = torch.softmax(sc, dim=-1)
        attn = torch.einsum("hs,shd->hd", pr, Vx).flatten()
        o = attn @ P["o_proj"].t()
        x1 = x + o
        h2 = rmsnorm(x1, LN_POST)
        g = h2 @ P["gate_proj"].t()
        u = h2 @ P["up_proj"].t()
        a = (g * torch.sigmoid(g)) * u
        d = a @ P["down_proj"].t()
        if p == POS:
            hn = h; attn_c = attn; h2s = h2; gs = g; us = u; as_ = a

ACT = {"q_proj": hn, "k_proj": hn, "v_proj": hn, "o_proj": attn_c,
       "gate_proj": h2s, "up_proj": h2s, "down_proj": as_}
BUF = {"x_h": 0, "x_attn": 1, "x_h2": 2, "A_act": 3, "A_h": 4, "A_attn": 5,
       "Q": 6, "K": 7, "V": 8, "O": 9, "G": 10, "U": 11, "D": 1, "A_h2": 0}
# projection -> (weight buf handled separately, output buf, activation info)
PROJ = {
    "q_proj": ("Q", "A_h", 0), "k_proj": ("K", "A_h", 0),
    "v_proj": ("V", "A_h", 0), "o_proj": ("O", "A_attn", 1),
    "gate_proj": ("G", "A_h2", 2), "up_proj": ("U", "A_h2", 2),
    "down_proj": ("D", "A_act", 3),
}
WIDX = {"q_proj": 12, "k_proj": 13, "v_proj": 14, "o_proj": 15,
        "gate_proj": 16, "up_proj": 17, "down_proj": 18}
os.makedirs(OUT, exist_ok=True)


def wf(name, data):
    with open(os.path.join(OUT, name), "wb") as fh:
        fh.write(data)


# ---- per-row activation scales (from f16(x), as the kernel sees it) -------
X16 = [hn.to(torch.float16), attn_c.to(torch.float16), h2s.to(torch.float16),
       as_.to(torch.float16)]
S_A = []
QA = []
for x16 in X16:
    xf = x16.float()
    amax = float(xf.abs().amax())
    sa = amax / 127.0 if amax > 0 else 1.0
    S_A.append(sa)
    QA.append(torch.round(xf / sa).clamp(-127, 127).to(torch.int8))
print("[gen] per-row s_a: h=%.6g attn=%.6g h2=%.6g act=%.6g" %
      tuple(S_A))

# ---- input files ----------------------------------------------------------
wf("in_%d.bin" % BUF["x_h"], X16[0].numpy().tobytes())
wf("in_%d.bin" % BUF["x_attn"], X16[1].numpy().tobytes())
wf("in_%d.bin" % BUF["x_h2"], X16[2].numpy().tobytes())
ab = bytearray(4096)
ab[0:3072] = QA[3].numpy().tobytes()
import struct as _st
_st.pack_into("<f", ab, 3072, S_A[3])
wf("in_%d.bin" % BUF["A_act"], bytes(ab))

meta = {"pos": POS, "prompt": PROMPT, "ids": ids, "buf": BUF,
        "s_a": {"h": S_A[0], "attn": S_A[1], "h2": S_A[2], "act": S_A[3]},
        "proj": {}}
ok = True
for p, (ob, abuf, ai) in PROJ.items():
    W = P[p]
    N, K = W.shape
    row_amax = W.abs().amax(dim=1).clamp_min(1e-8)
    sw = row_amax / 127.0
    qw = torch.round(W / sw[:, None]).clamp(-127, 127).to(torch.int8)
    sa = S_A[ai]
    qa = QA[ai]
    raw = (qa.float() @ qw.float().t()) * sw[None, :]
    exp = raw * sa
    fp32 = ACT[p] @ W.t()
    y = s_raw = None
    wf("ref_%d.bin" % BUF[ob], exp.contiguous().float().numpy().tobytes())
    wf("raw_%d.bin" % BUF[ob], raw.contiguous().float().numpy().tobytes())
    wf("fp32_%d.bin" % BUF[ob], fp32.contiguous().float().numpy().tobytes())
    rel_int8 = float((exp - fp32).norm() / (fp32.norm() + 1e-12))
    # rodata for TAE: (0, s_w[n], 1, 0) per channel
    ro = bytearray(N * 16)
    for n in range(N):
        _st.pack_into("<4f", ro, n * 16, 0.0, float(sw[n]), 1.0, 0.0)
    wf("ro_%s.bin" % p, bytes(ro))
    wf("in_%d.bin" % WIDX[p], qw.t().contiguous().numpy().tobytes())  # B[k,n]
    meta["proj"][p] = {"rel_int8_fp32": rel_int8, "sw_min": float(sw.min()),
                       "sw_max": float(sw.max()), "s_a": sa}
    print("[gen] %-9s out buf %2d: relL2(int8 per-row vs fp32) = %.4f" %
          (p, BUF[ob], rel_int8))

# quant reference files (dense int8 + slot) for A_h(4), A_attn(5), A_h2(0)
for buf, ai, dense in ((BUF["A_h"], 0, 1024), (BUF["A_attn"], 1, 2048),
                       (BUF["x_h"], 2, 1024)):
    wf("qref_%d.bin" % buf, QA[ai].contiguous().numpy().tobytes())
# outs for the C probe: outputs + quant buffers
outs = [BUF[k] for k in ["Q", "K", "V", "O", "G", "U", "D"]] + \
       [BUF["A_h"], BUF["A_attn"], BUF["x_h"]]
with open(os.path.join(OUT, "outs.txt"), "w") as fh:
    for b in outs:
        fh.write("out %d\n" % b)
json.dump(meta, open(os.path.join(OUT, "gen_meta.json"), "w"), indent=1)
print("[gen] wrote", OUT)
