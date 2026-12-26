#!/usr/bin/env python3
"""Generate real-weight layer0 probe data for the single-task superlayer.

Runs on the board (torch CPU, use THREADS=1 nice -n 19).  Computes the real
Qwen3-0.6B layer-0 activations for the last prompt token (FP32), quantises the
weights/activations with the *shared-g* scheme (single rodata for all TAE mm's)
and writes the buffers + reference outputs for tests/test_tae_real_layer.c.

Scheme (shared-g):
  per projection p:  s_w(p) = max|W_p| / 127           (per-tensor weight i8)
                     g     = max_p s_a_opt(p) * s_w(p)  (one scalar, shared)
                     s_a(p)= g / s_w(p)                 (activation i8 scale)
  A_q = clamp(round(f16(act)/s_a(p)))  int8 ; B_q = clamp(round(W/s_w(p))) int8
  TAE kernel emits y_hat = (A_q @ B_q^T) * g   (rodata records (0, g, 1, 0))
  y_fp   = act @ W^T                            (fp32 reference)
Reference files: ref_<buf>.f32 (y_hat expected = integer-sum * g) and
fp32_<buf>.f32 (fp32 reference).  VPU silu/rmsnorm refs are computed matching
the f16-I/O f32-math kernels (tolerance check).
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
# layer 0 weights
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
    x_last = None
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
        x2 = x1 + d
        if p == POS:
            x_in = x; hn = h; attn_c = attn; x1s = x1; h2s = h2
            gs = g; us = u; as_ = a; x2s = x2

# ---- per-N-class shared per-channel scale scheme --------------------------
# rodata is per output channel: record (0, s, 1, 0) = (bias, scale, 1, 0).
# To keep the GPR budget <= 29 we merge rodata of projections with the same
# output width N into ONE region: the per-channel weight scale is the max over
# the projections of that class, the activation scale is one scalar per class.
#   N=1024: k_proj, v_proj, o_proj, down_proj
#   N=2048: q_proj
#   N=3072: gate_proj, up_proj
ACT = {"q_proj": hn, "k_proj": hn, "v_proj": hn, "o_proj": attn_c,
       "gate_proj": h2s, "up_proj": h2s, "down_proj": as_}
NCLS = {"q_proj": 2048, "k_proj": 1024, "v_proj": 1024, "o_proj": 1024,
        "gate_proj": 3072, "up_proj": 3072, "down_proj": 1024}
ro = {}          # N -> float32 [N] ro-scale (sw * sa) per channel
qa_store = {}    # p -> int8 [K]
qw_store = {}    # p -> int8 [N, K]
y_hat = {}
for N in sorted(set(NCLS.values())):
    ps = [p for p in P if NCLS[p] == N]
    sw = torch.zeros(N)
    for p in ps:                                  # per-channel, shared by class
        row_amax = P[p].abs().amax(dim=1).clamp_min(1e-8) / 127.0
        sw = torch.maximum(sw, row_amax)
    sa = max(float(ACT[p].abs().amax()) / 127.0 for p in ps)   # scalar/class
    ro[N] = sw * sa
    print("[gen] class N=%d projs=%s: s_a=%.5g, s_w range [%.4g, %.4g]" %
          (N, ps, sa, float(sw.min()), float(sw.max())))
    for p in ps:
        W = P[p]
        qw = torch.round(W / sw[:, None]).clamp(-127, 127)      # [N,K]
        act = ACT[p].to(torch.float16).float()
        qa = torch.round(act / sa).clamp(-127, 127)             # [K]
        qa_store[p] = qa
        qw_store[p] = qw
        y_hat[p] = (qa @ qw.t()) * ro[N]                        # per-channel ro
for p in P:
    W = P[p]; y_fp = ACT[p] @ W.t()
    yh = y_hat[p]; rel = float((yh - y_fp).norm() / (y_fp.norm() + 1e-12))
    print("[gen] %-9s relL2(int8 3-class vs fp32) = %.4f" % (p, rel))
    meta_rel[p] = rel

meta_rel = {}
os.makedirs(OUT, exist_ok=True)


def wfile(name, data_u8):
    with open(os.path.join(OUT, name), "wb") as fh:
        fh.write(data_u8)


def write_i8(name, t):
    wfile("in_%d.bin" % BUF[name], t.to(torch.int8).numpy().tobytes())


def write_f16(name, t):
    wfile("in_%d.bin" % BUF[name], t.to(torch.float16).numpy().tobytes())


def write_f32(name, t, prefix):
    wfile("%s_%d.bin" % (prefix, BUF[name]), t.contiguous().float().numpy().tobytes())


meta = {"pos": POS, "prompt": PROMPT, "ids": ids, "buf": BUF,
        "ncls": NCLS}
meta["rel_hat_fp32"] = meta_rel
for N in sorted(ro):
    ro[N].contiguous().float().numpy().tofile(os.path.join(OUT, "ro_%d.bin" % N))
for p in P:
    wb, ob, ab = PROJ_BUF[p]
    W = P[p]
    write_i8(wb, qw_store[p].t().contiguous())   # TAE B layout B[k,n]=W[n,k]
    write_i8(ab, qa_store[p])
    write_f32(ob, y_hat[p], "ref")
    write_f32(ob, ACT[p] @ W.t(), "fp32")

# VPU inputs: silu on first 1024 elements of real gate/up (f16); rmsnorm on
# silu output with real post_ln weights (f16).
gate16 = gs[:1024].to(torch.float16)
up16 = us[:1024].to(torch.float16)
act16_ref = (gate16.float() * torch.sigmoid(gate16.float())) * up16.float()
w16 = LN_POST.to(torch.float16)
y16_ref = act16_ref * torch.rsqrt(act16_ref.pow(2).mean() + 1e-6) * w16.float()
write_f16("gate16", gate16)
write_f16("up16", up16)
write_f16("w16", w16)
write_f32("act16", act16_ref, "ref")
write_f32("y16", y16_ref, "ref")

# outs list for the C probe
outs = [BUF[k] for k in ["Q", "K", "V", "O", "G", "U", "D", "act16", "y16"]]
with open(os.path.join(OUT, "outs.txt"), "w") as fh:
    for b in outs:
        fh.write("out %d\n" % b)
json.dump(meta, open(os.path.join(OUT, "gen_meta.json"), "w"), indent=1)
print("[gen] wrote", OUT, "buffers:", sorted(BUF.values()))
