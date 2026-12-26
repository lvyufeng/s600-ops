#!/usr/bin/env python3
"""Generate real-weight layer0 data for the full Task2 (case task2).

Outputs (buffer map matches build_super_model.py --case task2):
  in_0  attn   f16[2048]  attention output before o_proj (last prompt token)
  in_1  x      f16[1024]  residual stream (layer input)
  in_3  post_ln_w / in_4 next_in_ln_w  (f16[1024]; next = layer1 input_ln)
  in_5..8  Wo/Wg/Wu/Wd int8 B[k][n]      in_9..12 ro_o/ro_g/ro_u/ro_d
  in_15 O16 (oracle, placeholder mode only), in_19 G16, in_20 U16
  refs: ref_x1, ref_G, ref_U, ref_ACT16, ref_Aact, ref_D, ref_x2, ref_hnext
        fp32_G/fp32_U/fp32_D/fp32_x2/fp32_hnext (+ fp32_x1, fp32_h2)
Placeholder mode (PLACEHOLDER_CAST=1): the 4 cast segments are omitted, the
scaled f16 values (O16/G16/U16) are supplied by Python as inputs; D16 is
supplied too (in_15 is reused? no: D16 is only consumed by the final add --
in placeholder mode the final add reads buf15, so O16 and D16 would clash:
instead the generator writes in_15 = O16 and the cmp check uses ref; for the
final state the placeholder build uses O16 for BOTH adds -> documented
limitation).  To keep the placeholder meaningful, the placeholder build is
used only to verify segment order / buffer lifetimes / GPR budget / layout.
"""
import os, sys, json, math, struct
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
MD = os.environ.get("QWEN_DIR", "/home/sunrise/models/Qwen3-0.6B")
PROMPT = os.environ.get("PROMPT", "The capital of France is")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/real_t2"
PH = os.environ.get("PLACEHOLDER_CAST", "") == "1"
tok = Tokenizer.from_file(MD + "/tokenizer.json")
f = safe_open(MD + "/model.safetensors", "pt")
cfg = json.load(open(MD + "/config.json"))
EPS = cfg["rms_norm_eps"]; RT = float(cfg.get("rope_theta", 1000000.0))
NH = cfg["num_attention_heads"]; NKV = cfg["num_key_value_heads"]
HD = cfg["head_dim"]


def T(n):
    return f.get_tensor(n).float()


def f16(t):
    return t.to(torch.float16).float()


def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    inv = RT ** (-torch.arange(0, HD, 2).float() / HD)
    ang = pos * inv; cos = torch.cos(ang); sin = torch.sin(ang)
    x1 = x[..., :HD // 2]; x2 = x[..., HD // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


ids = tok.encode(PROMPT).ids
POS = len(ids) - 1
P = {n: T("model.layers.0.%s.weight" % n) for n in
     ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
      "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]}
LN_IN = T("model.layers.0.input_layernorm.weight")
LN_POST = T("model.layers.0.post_attention_layernorm.weight")
LN_NEXT = T("model.layers.1.input_layernorm.weight")
QN = T("model.layers.0.self_attn.q_norm.weight")
KN = T("model.layers.0.self_attn.k_norm.weight")
EMB = T("model.embed_tokens.weight")
with torch.no_grad():
    kc = [None] * (POS + 1); vc = [None] * (POS + 1)
    for p, t in enumerate(ids):
        x = EMB[t].clone()
        h = rmsnorm(x, LN_IN)
        q = (h @ P["self_attn.q_proj"].t()).view(NH, HD)
        k = (h @ P["self_attn.k_proj"].t()).view(NKV, HD)
        v = (h @ P["self_attn.v_proj"].t()).view(NKV, HD)
        q = rope(rmsnorm(q, QN), p); k = rope(rmsnorm(k, KN), p)
        kc[p] = k; vc[p] = v
        K = torch.stack(kc[:p + 1]); V = torch.stack(vc[:p + 1])
        rep = NH // NKV
        Kx = K.repeat_interleave(rep, dim=1); Vx = V.repeat_interleave(rep, dim=1)
        sc = torch.einsum("hd,shd->hs", q, Kx) / math.sqrt(HD)
        pr = torch.softmax(sc, dim=-1)
        attn = torch.einsum("hs,shd->hd", pr, Vx).flatten()
        o = attn @ P["self_attn.o_proj"].t()
        x1 = x + o
        h2 = rmsnorm(x1, LN_POST)
        g = h2 @ P["mlp.gate_proj"].t()
        u = h2 @ P["mlp.up_proj"].t()
        a = (g * torch.sigmoid(g)) * u
        d = a @ P["mlp.down_proj"].t()
        if p == POS:
            X, ATT, X1F, H2F, GF, UF, AF, DF = x, attn, x1, h2, g, u, a, d
x2f = X1F + DF
hnextf = rmsnorm(x2f, LN_NEXT)

os.makedirs(OUT, exist_ok=True)


def wf(n, t):
    if torch.is_tensor(t):
        t = t.contiguous()
        if t.dtype == torch.float16:
            b = t.numpy().tobytes()
        elif t.dtype == torch.int8:
            b = t.numpy().tobytes()
        else:
            b = t.float().numpy().tobytes()
        open(os.path.join(OUT, n), "wb").write(b)
    else:
        open(os.path.join(OUT, n), "wb").write(t)


NAMES = {"attn": 0, "x": 1, "post_ln_w": 3, "next_in_ln_w": 4, "Wo": 5,
         "Wg": 6, "Wu": 7, "Wd": 8, "ro_o": 9, "ro_g": 10, "ro_u": 11,
         "ro_d": 12, "O16": 15, "X1": 16, "G": 17, "U": 18, "G16": 19,
         "U16": 20, "ACT16": 21, "Aq": 13, "O_f32": 14, "h": 2}
meta = {}

# --- quantize weights (per-output-channel) + rodata -------------------------
def qw(name, W):
    N, K = W.shape
    sw = W.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.round(W / sw[:, None]).clamp(-127, 127).to(torch.int8)
    ro = bytearray(N * 16)
    for n in range(N):
        struct.pack_into("<4f", ro, n * 16, 0.0, float(sw[n]), 1.0, 0.0)
    return q, sw, bytes(ro)


QO, SWO, ROO = qw("wo", P["self_attn.o_proj"])
QG, SWG, ROG = qw("wg", P["mlp.gate_proj"])
QU, SWU, ROU = qw("wu", P["mlp.up_proj"])
QD, SWD, ROD = qw("wd", P["mlp.down_proj"])
for nm, q in (("Wo", QO), ("Wg", QG), ("Wu", QU), ("Wd", QD)):
    wf("in_%d.bin" % NAMES[nm], q.t().contiguous())    # B[k][n]
for nm, r in (("ro_o", ROO), ("ro_g", ROG), ("ro_u", ROU), ("ro_d", ROD)):
    wf("in_%d.bin" % NAMES[nm], r)

# --- f16 inputs -------------------------------------------------------------
attn16 = ATT.to(torch.float16); x16 = X.to(torch.float16)
wf("in_%d.bin" % NAMES["attn"], attn16)
wf("in_%d.bin" % NAMES["x"], x16)
wf("in_%d.bin" % NAMES["post_ln_w"], LN_POST.to(torch.float16))
wf("in_%d.bin" % NAMES["next_in_ln_w"], LN_NEXT.to(torch.float16))
wf("in_%d.bin" % NAMES["h"], torch.zeros(1024, dtype=torch.float16))

# --- reference chain (mimics the kernels) -----------------------------------
af = attn16.float()
sa2 = float(af.abs().amax()) / 127.0
qa2 = torch.round(af / sa2).clamp(-127, 127).to(torch.int8)
O = (qa2.float() @ QO.float().t()) * SWO[None, :] * sa2
O16 = f16(O)
# add kernel: f16 add of the two f16 inputs
x1 = (x16 + O16.to(torch.float16)).float()
h2 = f16(rmsnorm(x1, LN_POST))
sa3 = float(h2.abs().amax()) / 127.0
qa3 = torch.round(h2 / sa3).clamp(-127, 127).to(torch.int8)
G = (qa3.float() @ QG.float().t()) * SWG[None, :] * sa3
U = (qa3.float() @ QU.float().t()) * SWU[None, :] * sa3
G16 = f16(G); U16 = f16(U)
gg = G16.to(torch.float16); uu = U16.to(torch.float16)
act = ((gg * (1.0 / (1.0 + torch.exp(-gg)))) * uu)
act16 = act.to(torch.float16)
af4 = act16.float()
sa4 = float(af4.abs().amax()) / 127.0
qa4 = torch.round(af4 / sa4).clamp(-127, 127).to(torch.int8)
D = (qa4.float() @ QD.float().t()) * SWD[None, :] * sa4
D16 = f16(D)
x2 = (x1 + D16.to(torch.float16)).float()
hnext = f16(rmsnorm(x2, LN_NEXT))

# oracle inputs for placeholder mode (cast outputs)
wf("in_%d.bin" % NAMES["O16"], O16.to(torch.float16))
wf("in_22.bin", D16.to(torch.float16))      # placeholder D16 buffer
for nm in ("G16", "U16"):
    b = bytearray(12288)
    t = (G16 if nm == "G16" else U16).to(torch.float16)
    b[0:6144] = t.numpy().tobytes()
    wf("in_%d.bin" % NAMES[nm], bytes(b))

# refs
wf("ref_x1.bin", x1)
wf("ref_h2.bin", h2)
wf("ref_G.bin", G)
wf("ref_U.bin", U)
wf("ref_ACT16.bin", act16.float())
wf("ref_Aact.bin", qa4)
wf("ref_D.bin", D)
wf("ref_x2.bin", x2)
wf("ref_hnext.bin", hnext)
wf("fp32_G.bin", GF)
wf("fp32_U.bin", UF)
wf("fp32_D.bin", DF)
wf("fp32_x1.bin", X1F)
wf("fp32_h2.bin", H2F)
wf("fp32_x2.bin", x2f)
wf("fp32_hnext.bin", hnextf)
wf("outs.txt", b"".join(b"out %d\n" % NAMES[k] for k in
                        ["x", "h", "Aq", "O_f32", "X1", "G", "U", "ACT16",
                         "O16", "G16", "U16"]))
json.dump({"sa2": sa2, "sa3": sa3, "sa4": sa4}, open(os.path.join(OUT, "gen_t2_meta.json"), "w"))
print("[gen_t2] sa2=%.6g sa3=%.6g sa4=%.6g" % (sa2, sa3, sa4))
