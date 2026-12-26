#!/usr/bin/env python3
"""Export per-layer Task2 weight/rodata files for FD (Qwen3-0.6B).

Layout (one shared task image for all layers):
  OUT/image.bin  blob.bin  meta.txt  bufnames.json
  OUT/layer_<i>/Wo.bin  Wg.bin  Wu.bin  Wd.bin
                ro_o.bin ro_g.bin ro_u.bin ro_d.bin
int8 weights are B[k][n] (byte = k*N + n); ro_* are N x 16 B records
(0.0f, s_w[n], 1.0f, 0.0f) with s_w[n] = amax_row(W[n,:]) / 127.

Usage (on the board):
  nice -n 19 python3 export_task2_layers.py --model MD --out OUT --shared SHARED
"""
import argparse, json, os, struct, time
import torch
from safetensors import safe_open

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/home/sunrise/models/Qwen3-0.6B")
ap.add_argument("--out", required=True)
ap.add_argument("--shared", required=True,
                help="dir with image.bin/blob.bin/meta.txt/bufnames.json")
ap.add_argument("--layers", default="")
args = ap.parse_args()
f = safe_open(os.path.join(args.model, "model.safetensors"), "pt")
cfg = json.load(open(os.path.join(args.model, "config.json")))
nl = cfg.get("num_hidden_layers", cfg.get("num_layers", 28))
layers = ([int(x) for x in args.layers.split(",")] if args.layers
          else list(range(nl)))
os.makedirs(args.out, exist_ok=True)
for fn in ("image.bin", "blob.bin", "meta.txt", "bufnames.json"):
    src = os.path.join(args.shared, fn)
    with open(src, "rb") as fi, open(os.path.join(args.out, fn), "wb") as fo:
        fo.write(fi.read())
FILES = {"Wo": "self_attn.o_proj.weight", "Wg": "mlp.gate_proj.weight",
         "Wu": "mlp.up_proj.weight", "Wd": "mlp.down_proj.weight"}
RO = {"Wo": "ro_o.bin", "Wg": "ro_g.bin", "Wu": "ro_u.bin", "Wd": "ro_d.bin"}
t0 = time.time()
for l in layers:
    d = os.path.join(args.out, "layer_%d" % l)
    os.makedirs(d, exist_ok=True)
    for nm, wname in FILES.items():
        W = f.get_tensor("model.layers.%d.%s" % (l, wname)).float()
        N, K = W.shape
        sw = W.abs().amax(dim=1).clamp_min(1e-8) / 127.0
        q = torch.round(W / sw[:, None]).clamp(-127, 127).to(torch.int8)
        q.t().contiguous().numpy().tofile(os.path.join(d, nm + ".bin"))
        ro = bytearray(N * 16)
        for n in range(N):
            struct.pack_into("<4f", ro, n * 16, 0.0, float(sw[n]), 1.0, 0.0)
        open(os.path.join(d, RO[nm]), "wb").write(bytes(ro))
    print("[export] layer %2d done (%.1fs)" % (l, time.time() - t0), flush=True)
print("[export] wrote %d layers to %s (%.1fs)" % (len(layers), args.out,
                                                  time.time() - t0))
