#!/usr/bin/env python3
"""Generate real-weight layer0 data for the Task2-MLP chain (case layer2_real).

Runs on the board (torch CPU, THREADS=1, nice -n 19).  Real layer-0 MLP
activations at the last prompt token:
  h2   = rmsnorm(x1, post_attention_layernorm)      (f16 in, per-row quant)
  G16  = f16(gate * s_a3), U16 = f16(up * s_a3)     (silu inputs; s_a3 from h2)
  act  = silu(G16) * U16  -> per-row quant K=3072 (in-task, packed)
  D    = down_proj(act)   -> scale D (in-task)
Buffer map matches build_super_model.py --case layer2_real.
"""
import os, sys, json, math, struct
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
MD = os.environ.get("QWEN_DIR", "/home/sunrise/models/Qwen3-0.6B")
PROMPT = os.environ.get("PROMPT", "The capital of France is")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/real2"
tok = Tokenizer.from_file(MD + "/tokenizer.json")
f = safe_open(MD + "/model.safetensors", "pt")
cfg = json.load(open(MD + "/config.json"))
NPOS = 10
EPS = cfg["rms_norm_eps"]; RT = float(cfg.get("rope_theta", 1000000.0))
NH = cfg["num_attention_heads"]; NKV = cfg["num_key_value_heads"]
HD = cfg["head_dim"]


def T(n):
    return f.get_tensor(n).float()


def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    inv = RT ** (-torch.arange(0, HD, 2).float() / HD)
    ang = pos * inv; cos = torch.cos(ang); sin = torch.sin(ang)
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
        if p == POS:
            h2s, gs, us, as_ = h2, g, u, a

os.makedirs(OUT, exist_ok=True)
BUF = {"x_h2": 0, "A_h2": 1, "G": 2, "U": 3, "D": 4, "G16": 5, "U16": 6,
       "act16": 7, "A_act": 8}
WIDX = {"gate_proj": 9, "up_proj": 10, "down_proj": 11}


def wf(name, data):
    open(os.path.join(OUT, name), "wb").write(data)


x16 = h2s.to(torch.float16)
xf = x16.float()
a3 = float(xf.abs().amax()) / 127.0
qa3 = torch.round(xf / a3).clamp(-127, 127).to(torch.int8)
wf("in_%d.bin" % BUF["x_h2"], x16.numpy().tobytes())
wf("qref_%d.bin" % BUF["A_h2"], qa3.numpy().tobytes())

# silu inputs = TRUE gate/up values in f16 (the scale by s_a3 is applied by
# the runtime scale segment before the cast), padded to 8192 B
G16 = gs.to(torch.float16)
U16 = us.to(torch.float16)
for nm, t in (("G16", G16), ("U16", U16)):
    b = bytearray(8192)
    b[0:6144] = t.numpy().tobytes()
    wf("in_%d.bin" % BUF[nm], bytes(b))
act = (G16.float() * torch.sigmoid(G16.float())) * U16.float()
act16 = torch.zeros(4096, dtype=torch.float16)
act16[:3072] = act.to(torch.float16)
af = act16.float()
a4 = float(af.abs().amax()) / 127.0
qa4 = torch.round(af / a4).clamp(-127, 127)[:3072].to(torch.int8)
wf("ref_%d.bin" % BUF["act16"], act16.float().numpy().tobytes())
wf("qref_%d.bin" % BUF["A_act"], qa4.numpy().tobytes())

meta = {"a3": a3, "a4": a4, "buf": BUF, "proj": {}}
ACT_IN = {"gate_proj": (qa3, a3, gs, BUF["G"]),
          "up_proj": (qa3, a3, us, BUF["U"])}
for name, (qa, sa, fp, obuf) in ACT_IN.items():
    W = P[name]; N, K = W.shape
    sw = W.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    qw = torch.round(W / sw[:, None]).clamp(-127, 127).to(torch.int8)
    y = (qa.float() @ qw.float().t()) * sw[None, :] * sa
    wf("ref_%d.bin" % obuf, y.contiguous().float().numpy().tobytes())
    wf("fp32_%d.bin" % obuf, fp.contiguous().float().numpy().tobytes())
    wf("in_%d.bin" % WIDX[name], qw.t().contiguous().numpy().tobytes())
    ro = bytearray(N * 16)
    for n in range(N):
        struct.pack_into("<4f", ro, n * 16, 0.0, float(sw[n]), 1.0, 0.0)
    wf("ro_%s.bin" % name, bytes(ro))
    rel = float((y - fp).norm() / (fp.norm() + 1e-12))
    meta["proj"][name] = rel
    print("[gen2] %-9s relL2(int8 per-row vs fp32) = %.4f" % (name, rel))
# down
W = P["down_proj"]; N, K = W.shape
sw = W.abs().amax(dim=1).clamp_min(1e-8) / 127.0
qw = torch.round(W / sw[:, None]).clamp(-127, 127).to(torch.int8)
y = (qa4.float() @ qw.float().t()) * sw[None, :] * a4
fp = as_ @ W.t()
wf("ref_%d.bin" % BUF["D"], y.contiguous().float().numpy().tobytes())
wf("fp32_%d.bin" % BUF["D"], fp.contiguous().float().numpy().tobytes())
wf("in_%d.bin" % WIDX["down_proj"], qw.t().contiguous().numpy().tobytes())
ro = bytearray(N * 16)
for n in range(N):
    struct.pack_into("<4f", ro, n * 16, 0.0, float(sw[n]), 1.0, 0.0)
wf("ro_down_proj.bin", bytes(ro))
rel = float((y - fp).norm() / (fp.norm() + 1e-12))
meta["proj"]["down_proj"] = rel
print("[gen2] %-9s relL2(int8 per-row vs fp32) = %.4f" % ("down_proj", rel))
wf("outs.txt", b"".join(b"out %d\n" % BUF[k] for k in
                        ["A_h2", "G", "U", "D", "act16", "A_act"]))
json.dump(meta, open(os.path.join(OUT, "gen2_meta.json"), "w"), indent=1)
print("[gen2] a3=%.6g a4=%.6g" % (a3, a4))
