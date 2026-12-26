#!/usr/bin/env python3
"""Qwen3-0.6B decode: FP32 reference vs int8-superlayer simulation.

Env knobs:
  MODE=fixed|row|f16   activation quant: fixed per-tensor | per-row | none(f16)
  ACT_SCALE=0.02       fixed activation scale (symmetric int8, [-127,127])
  PPL=0|1              weight scale: 0 = per-tensor (one scale per matrix),
                       1 = per-output-channel (per-row)
  W2=0|1               weights 2-term (hi+lo int8, TAE 2-pass equivalent)
  A2=0|1               activations 2-term (hi+lo int8)
  ONLY=g1,g2           restrict int8 simulation to projection groups
                       (qkv,o,gateup,down,lm) ; others stay fp32
  PROMPT=... STEPS=24 TAG=...
Reports: free-running tokens/match, teacher-forced logits relL2 and argmax
agreement, per-layer hidden relL2 (teacher-forced).
"""
import os, sys, json, math, statistics
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
MD = os.environ.get("QWEN_DIR", "/home/sunrise/models/Qwen3-0.6B")
PROMPT = os.environ.get("PROMPT", "The capital of France is")
STEPS = int(os.environ.get("STEPS", "24"))
MODE = os.environ.get("MODE", "fixed")
ACT_SCALE = float(os.environ.get("ACT_SCALE", "0.02"))
PPL = int(os.environ.get("PER_ROW_W", os.environ.get("PPL", "0")))
W2 = int(os.environ.get("W2", "0"))
A2 = int(os.environ.get("A2", "0"))
ONLY = set(x for x in os.environ.get("ONLY", "").strip().split(",") if x)
GSHARE = int(os.environ.get("GSHARE", "0"))
LMQ = int(os.environ.get("LMQ", "0"))
REF = True
CAL = {}

DEBUG = os.environ.get("DEBUG", "0") == "1"
TAG = os.environ.get("TAG", "sim")

tok = Tokenizer.from_file(MD + "/tokenizer.json")
f = safe_open(MD + "/model.safetensors", "pt")
cfg = json.load(open(MD + "/config.json"))
NL = cfg["num_hidden_layers"]; H = cfg["hidden_size"]; NH = cfg["num_attention_heads"]
NKV = cfg["num_key_value_heads"]; HD = cfg["head_dim"]; EPS = cfg["rms_norm_eps"]
ROPE_THETA = float(cfg.get("rope_theta", 1000000.0))


def T(n):
    return f.get_tensor(n).float()


PROJ = [("q_proj", "qkv", "self_attn"), ("k_proj", "qkv", "self_attn"),
        ("v_proj", "qkv", "self_attn"), ("o_proj", "o", "self_attn"),
        ("gate_proj", "gateup", "mlp"), ("up_proj", "gateup", "mlp"),
        ("down_proj", "down", "mlp")]
W = {i: {} for i in range(NL)}
for i in range(NL):
    for p, grp, sub in PROJ:
        W[i][p] = T("model.layers.%d.%s.%s.weight" % (i, sub, p))
    W[i]["in_ln"] = T("model.layers.%d.input_layernorm.weight" % i)
    W[i]["post_ln"] = T("model.layers.%d.post_attention_layernorm.weight" % i)
    W[i]["q_norm"] = T("model.layers.%d.self_attn.q_norm.weight" % i)
    W[i]["k_norm"] = T("model.layers.%d.self_attn.k_norm.weight" % i)
EMB = T("model.embed_tokens.weight")
LMH = T("lm_head.weight") if "lm_head.weight" in f.keys() else EMB
NORM = T("model.norm.weight")
_LM_amax = LMH.abs().amax(dim=1, keepdim=True) if False else None
if LMQ:
    _sw_lm = (LMH.abs().amax(dim=1, keepdim=True) if LMQ in (1, 2) else LMH.abs().amax())
    _sw_lm = _sw_lm.clamp_min(1e-8) / 127.0
    LMQ_W = (torch.round(LMH / _sw_lm).clamp(-127, 127), _sw_lm)


def lm_logits(x):
    hn = rmsnorm(x, NORM)
    if not LMQ or REF:
        return hn @ LMH.t()
    xf = hn.to(torch.float16).float()
    qW, swl = LMQ_W
    if LMQ == 1:                       # per-row activation, per-row weight
        s = xf.abs().amax().clamp_min(1e-8) / 127.0
        q = torch.round(xf / s).clamp(-127, 127)
        return (q @ qW.t()) * (s * swl.reshape(-1))
    if LMQ == 2:                       # per-row activation, per-tensor weight
        return None
    if LMQ == 3:                       # per-tensor activation (cal), per-row w
        return None
    return hn @ LMH.t()


def qmat(w, per_row, two_term):
    """Return list of (q_int8, scale) terms whose sum approximates w."""
    def amax_of(t):
        return t.abs().amax(dim=1, keepdim=True) if per_row else t.abs().amax()

    sw = amax_of(w).clamp_min(1e-8) / 127.0
    terms = []
    res = w
    for _ in range(2 if two_term else 1):
        q = torch.round(res / sw).clamp(-127, 127)
        terms.append((q, sw.reshape(-1) if per_row else sw))
        res = res - q * sw
        sw = amax_of(res).clamp_min(1e-8) / 127.0
    return terms


WQ = {i: {} for i in range(NL)}
for i in range(NL):
    for p, grp, sub in PROJ:
        two = bool(W2) and (not ONLY or grp in ONLY)
        WQ[i][p] = qmat(W[i][p], bool(PPL), two)


CUR = {"p": None}


def qact(x):
    """Quantise activation -> list of (q_int8, scale) terms."""
    xf = x.to(torch.float16).float()
    if MODE == "f16":
        return [(xf, None)]
    if MODE == "row":
        s = xf.abs().amax().clamp_min(1e-8) / 127.0
    else:
        s = ACT_SCALE
        if isinstance(s, (int, float)):
            s = torch.tensor(float(s), dtype=torch.float32)
    q = torch.round(xf / s).clamp(-127, 127)
    if not A2:
        return [(q, s)]
    res = xf - q * s
    s2 = res.abs().amax().clamp_min(1e-8) / 127.0
    q2 = torch.round(res / s2).clamp(-127, 127)
    return [(q, s), (q2, s2)]


def linear(x, i, p, grp):
    if REF:
        return x @ W[i][p].t()
    if grp == "lmq":
        return x @ LMH.t()
    if not ONLY or grp in ONLY:
        y = None
        if MODE == "fixed" and CAL is not None and CAL.get("_on"):
            ACT_SCALE_ = CAL[(i, p)] if not GSHARE else CAL[("g", i, p)]
            # override local scale via closure trick
            ax = qact_fixed(x, ACT_SCALE_)
        else:
            ax = qact(x)
        for (q, s) in WQ[i][p]:
            for (aq, as_) in ax:
                yy = aq @ q.t()
                yy = yy * (s if as_ is None else (as_ * s))
                y = yy if y is None else (y + yy)
        return y
    return x @ W[i][p].t()


def qact_fixed(x, s):
    xf = x.to(torch.float16).float()
    q = torch.round(xf / s).clamp(-127, 127)
    if not A2:
        return [(q, s)]
    res = xf - q * s
    s2 = res.abs().amax().clamp_min(1e-8) / 127.0
    q2 = torch.round(res / s2).clamp(-127, 127)
    return [(q, s), (q2, s2)]


def rmsnorm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    inv = ROPE_THETA ** (-torch.arange(0, HD, 2).float() / HD)
    ang = pos * inv
    cos = torch.cos(ang); sin = torch.sin(ang)
    x1 = x[..., :HD // 2]; x2 = x[..., HD // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def layer(i, x, kc, vc, pos):
    h = rmsnorm(x, W[i]["in_ln"])
    q = linear(h, i, "q_proj", "qkv").view(NH, HD)
    k = linear(h, i, "k_proj", "qkv").view(NKV, HD)
    v = linear(h, i, "v_proj", "qkv").view(NKV, HD)
    q = rmsnorm(q, W[i]["q_norm"]); k = rmsnorm(k, W[i]["k_norm"])
    q = rope(q, pos); k = rope(k, pos)
    kc[i][pos] = k; vc[i][pos] = v
    K = torch.stack(kc[i][:pos + 1]); V = torch.stack(vc[i][:pos + 1])
    rep = NH // NKV
    Kx = K.repeat_interleave(rep, dim=1); Vx = V.repeat_interleave(rep, dim=1)
    sc = torch.einsum("hd,shd->hs", q, Kx) / math.sqrt(HD)
    p = torch.softmax(sc, dim=-1)
    o = torch.einsum("hs,shd->hd", p, Vx).flatten()
    o = linear(o, i, "o_proj", "o")
    x = x + o
    h = rmsnorm(x, W[i]["post_ln"])
    g = linear(h, i, "gate_proj", "gateup")
    u = linear(h, i, "up_proj", "gateup")
    a = (g * torch.sigmoid(g)) * u
    d = linear(a, i, "down_proj", "down")
    return x + d


def run_path(ids, forced=None, capture=False):
    """Decode STEPS tokens.  forced: tokens fed at steps 1..S-1 (None=greedy).

    Step 0 logits come from the prompt prefill (token predicted for position
    len(ids)); step s>=1 feeds the token chosen at step s-1 at position
    len(ids)+s-1.
    """
    kc = [[None] * 200 for _ in range(NL)]
    vc = [[None] * 200 for _ in range(NL)]
    x = None
    for p, t in enumerate(ids):
        x = EMB[t].clone()
        for i in range(NL):
            x = layer(i, x, kc, vc, p)
    caps = []
    lg = lm_logits(x)
    logits = [lg]
    toks = [int(lg.argmax()) if forced is None else forced[0]]
    cur = toks[-1]
    if capture:
        caps.append(x.clone())
    for s in range(1, STEPS):
        p = len(ids) + s - 1
        x = EMB[cur].clone()
        for i in range(NL):
            x = layer(i, x, kc, vc, p)
        lg = lm_logits(x)
        logits.append(lg)
        if capture:
            caps.append(x.clone())
        cur = int(lg.argmax()) if forced is None else forced[s - 1]
        toks.append(cur)
    return toks, logits, caps


def _run_path_layers(ids, forced):
    kc = [[None] * 200 for _ in range(NL)]
    vc = [[None] * 200 for _ in range(NL)]
    x = None
    out = []
    for p, t in enumerate(ids):
        x = EMB[t].clone()
        row = []
        for i in range(NL):
            x = layer(i, x, kc, vc, p)
            row.append(x.clone())
        if p == len(ids) - 1:
            out.append(row)
    lg = lm_logits(x)
    cur = int(lg.argmax()) if forced is None else forced[0]
    for s_ in range(1, STEPS):
        p = len(ids) + s_ - 1
        x = EMB[cur].clone()
        row = []
        for i in range(NL):
            x = layer(i, x, kc, vc, p)
            row.append(x.clone())
        out.append(row)
        lg = lm_logits(x)
        cur = int(lg.argmax()) if forced is None else forced[s_ - 1]
    return out


def run_path_layers(ids, forced, pure=False):
    if pure:
        global REF
        sv = REF
        REF = True
        out = _run_path_layers(ids, forced)
        REF = sv
        return out
    return _run_path_layers(ids, forced)


ids = tok.encode(PROMPT).ids


def fp32_ref():
    global REF, MODE, ONLY
    sv = (REF, MODE, ONLY)
    REF, MODE, ONLY = True, "f16", set()
    out = run_path(ids)
    REF, MODE, ONLY = sv
    return out


def calibrate():
    """Run FP32 over prompt+steps, record amax of every GEMM input."""
    global REF, MODE, ONLY
    sv = (REF, MODE, ONLY)
    REF, MODE, ONLY = True, "fixed", set()
    CAL.clear()
    CAL["_on"] = False
    amax = {}

    # monkeypatch qact to record
    orig = qact

    def rec_qact(x):
        return orig(x)
    # simpler: run dedicated hook in linear
    global _CAL_RECORD
    _CAL_RECORD = {}
    REF = False
    # our linear() with ONLY empty and MODE=row records nothing; do manual pass:
    REF, MODE, ONLY = True, "f16", set()
    # manual forward with recording
    kc = [[None] * 200 for _ in range(NL)]
    vc = [[None] * 200 for _ in range(NL)]
    x = None

    def rec(x, i, p):
        a = float(x.abs().amax())
        k = (i, p)
        if a > _CAL_RECORD.get(k, 0.0):
            _CAL_RECORD[k] = a
        return x

    for p_, t in enumerate(ids):
        x = EMB[t].clone()
        for i in range(NL):
            x = layer_cal(i, x, kc, vc, p_, rec)
    lg = lm_logits(x)
    tok1 = int(lg.argmax())
    cur = tok1
    for s_ in range(STEPS):
        x = EMB[cur].clone()
        for i in range(NL):
            x = layer_cal(i, x, kc, vc, len(ids) + s_, rec)
        if s_ + 1 < STEPS:
            rec(rmsnorm(x, NORM), 0, "lm_head")
            lg = lm_logits(x)
            cur = int(lg.argmax())
    rec(torch.zeros(1), 0, "lm_head")
    CAL["_on"] = True
    # per-projection scales: s_a = amax/127 (clipped to a floor)
    for (i, p) in _CAL_RECORD:
        CAL[(i, p)] = torch.tensor(max(_CAL_RECORD[(i, p)], 1e-6) / 127.0,
                                   dtype=torch.float32)
    if GSHARE:
        # g = max over (i,p) of s_a_opt(i,p) * s_w(p) with per-tensor weight
        # scales; then s_a(i,p) = g / s_w(p) and rodata is shared (0,g,1,0).
        gmax = 0.0
        proj_keys = [(i, p) for (i, p) in _CAL_RECORD if p in P[i]]
        for (i, p) in proj_keys:
            sw_ = float(W[i][p].abs().amax()) / 127.0
            gmax = max(gmax, float(CAL[(i, p)]) * sw_)
        for (i, p) in proj_keys:
            sw_ = float(W[i][p].abs().amax()) / 127.0
            CAL[("g", i, p)] = torch.tensor(gmax / sw_, dtype=torch.float32)
        CAL["g"] = gmax
    REF, MODE, ONLY = sv


_CAL_RECORD = {}
_CAL_FN = {"rec": None}


def layer_cal(i, x, kc, vc, pos, rec):
    h = rmsnorm(x, W[i]["in_ln"])
    rec(h, i, "q_proj"); rec(h, i, "k_proj"); rec(h, i, "v_proj")
    q = (h @ W[i]["q_proj"].t()).view(NH, HD)
    k = (h @ W[i]["k_proj"].t()).view(NKV, HD)
    v = (h @ W[i]["v_proj"].t()).view(NKV, HD)
    q = rmsnorm(q, W[i]["q_norm"]); k = rmsnorm(k, W[i]["k_norm"])
    q = rope(q, pos); k = rope(k, pos)
    kc[i][pos] = k; vc[i][pos] = v
    K = torch.stack(kc[i][:pos + 1]); V = torch.stack(vc[i][:pos + 1])
    rep = NH // NKV
    Kx = K.repeat_interleave(rep, dim=1); Vx = V.repeat_interleave(rep, dim=1)
    sc = torch.einsum("hd,shd->hs", q, Kx) / math.sqrt(HD)
    p = torch.softmax(sc, dim=-1)
    o = torch.einsum("hs,shd->hd", p, Vx).flatten()
    rec(o, i, "o_proj")
    o = o @ W[i]["o_proj"].t()
    x = x + o
    h = rmsnorm(x, W[i]["post_ln"])
    rec(h, i, "gate_proj"); rec(h, i, "up_proj")
    g = h @ W[i]["gate_proj"].t(); u = h @ W[i]["up_proj"].t()
    a = (g * torch.sigmoid(g)) * u
    rec(a, i, "down_proj")
    d = a @ W[i]["down_proj"].t()
    x = x + d
    rec(x, i, "final")
    return x


# ---- FP32 reference (always pure fp32) ----------------------------------
REF = True
ref_toks, _, _ = run_path(ids)
_, tf_ref_logits, _ = run_path(ids, forced=ref_toks[1:])
# lm_head quant reference (if enabled): per-channel weights + fixed scale
if LMQ:
    pass
ref_layers = run_path_layers(ids, ref_toks[1:], pure=True) if DEBUG else None

# ---- calibration ---------------------------------------------------------
if os.environ.get("MODE", "fixed") == "fixed":
    calibrate()
    # activation scale for lm_head input (final norm output)
    # compute amax on ref path
    if LMQ:
        pass

# ---- simulated path ------------------------------------------------------
REF = False
MODE = os.environ.get("MODE", "fixed")
ONLY = set(x for x in os.environ.get("ONLY", "").strip().split(",") if x)
if CAL.get("_on") and MODE == "fixed":
    pass
sim_toks, _, _ = run_path(ids)
tf_sim_toks, tf_sim_logits, _ = run_path(ids, forced=ref_toks[1:])
sim_layers = run_path_layers(ids, ref_toks[1:]) if DEBUG else None

match = sum(1 for a, b in zip(ref_toks, sim_toks) if a == b)
lrel = []
am = 0
for a, b in zip(tf_ref_logits, tf_sim_logits):
    lrel.append(float((a - b).norm() / (a.norm() + 1e-12)))
    am += int(int(a.argmax()) == int(b.argmax()))

print("[%s] MODE=%s PPL=%d W2=%d A2=%d GSHARE=%d LMQ=%d ONLY=%s" %
      (TAG, MODE, PPL, W2, A2, GSHARE, LMQ, sorted(ONLY)))
print("[%s] ref_toks=%s" % (TAG, ref_toks))
print("[%s] sim_toks=%s" % (TAG, sim_toks))
print("[%s] token_match=%d/%d tf_argmax_match=%d/%d "
      "tf_logits_relL2(mean/max/first/last)=%.4f/%.4f/%.4f/%.4f "
      "ref_text=%r sim_text=%r" %
      (TAG, match, STEPS, am, STEPS, sum(lrel) / len(lrel), max(lrel),
       lrel[0], lrel[-1], tok.decode(ref_toks), tok.decode(sim_toks)))
if DEBUG:
    mean_by_layer = []
    for i in range(NL):
        vv = []
        for s_ in range(STEPS):
            a = ref_layers[s_][i]; b = sim_layers[s_][i]
            vv.append(float((b - a).norm() / (a.norm() + 1e-12)))
        mean_by_layer.append(statistics.mean(vv))
    worst = sorted(range(NL), key=lambda i: -mean_by_layer[i])[:6]
    print("[%s] per-layer hidden relL2 mean (worst6): %s" %
          (TAG, " ".join("L%d=%.4f" % (i, mean_by_layer[i]) for i in worst)))
    print("[%s] per-layer hidden relL2 mean (L0..L5): %s" %
          (TAG, " ".join("L%d=%.4f" % (i, mean_by_layer[i]) for i in range(6))))
    print("[%s] per-layer hidden relL2 mean (last4): %s" %
          (TAG, " ".join("L%d=%.4f" % (i, mean_by_layer[i])
                          for i in range(NL - 4, NL))))
