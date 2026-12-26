#!/usr/bin/env python3
"""Dump real FD decode K/V caches + layer states for attn-kv-prequant calibration.

Runs the exact dec_split.py sequence (Qwen3-0.6B, prompt 576 x8 warmup, 24 greedy
steps -> token 389) and dumps:
  kv_k_L{L}.bin / kv_v_L{L}.bin  (f16 [28, L, 8, 128]) after L in {8,16,24,32}
plus, when FLAGOS_S600_SUPER_DUMP is set (e.g. DPOS=23), FD's own dumps
  layXX_state.bin, lay0_attn.bin, lay0_state_in.bin, logits.bin
"""
import os
import sys
import time

import torch
import torch_fl  # noqa: F401
from transformers import AutoModelForCausalLM
from torch_fl.accelerator.bpu.s600_exec import Qwen3DecodeExecutor

D = "flagos"
MP = "/home/sunrise/models/Qwen3-0.6B"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/sunrise/attn_fusion/real"
os.makedirs(OUT, exist_ok=True)
SAVE_LS = {8, 16, 24, 32}


def main():
    m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float16).eval()
    m.to(D)
    ex = Qwen3DecodeExecutor(m, max_seq=320)
    ex.build_full_device()

    def dump_kv(L):
        if L not in SAVE_LS:
            return
        k = ex.fd_kv_k[:, :L].detach()
        v = ex.fd_kv_v[:, :L].detach()
        k = k.cpu().numpy().astype("float16")
        v = v.cpu().numpy().astype("float16")
        k.tofile(os.path.join(OUT, "kv_k_L%d.bin" % L))
        v.tofile(os.path.join(OUT, "kv_v_L%d.bin" % L))
        print("dumped L=%d k=%s v=%s" % (L, k.shape, v.shape), flush=True)

    toks = []
    for i in range(8):
        ex.step_fd_token(576)          # warmup: same as dec_split.py (return ignored)
        dump_kv(i + 1)
    c = 576
    t0 = time.perf_counter()
    for i in range(24):
        c = ex.step_fd_token(c)
        toks.append(c)
        dump_kv(8 + i + 1)
    ms = (time.perf_counter() - t0) * 1000.0 / 24.0
    print("DEC24 tok", c, "ok", c == 389, "ms", round(ms, 2), flush=True)
    print("TOKS", toks, flush=True)
    with open(os.path.join(OUT, "toks.txt"), "w") as f:
        f.write(" ".join(str(t) for t in toks) + "\n")


if __name__ == "__main__":
    main()
