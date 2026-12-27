#!/usr/bin/env python3
"""ref for split A1 (QK4 qk_a): usage:
   a3_a1q4_ref.py synth <out> <seed>
   a3_a1q4_ref.py real <realfile> <lay> <out>
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import taskA_real_ref_qk4 as T

SCALE = np.float32(1.0 / np.sqrt(128.0))
H, D = 16, 128


def qk_a_ref(qn, inv):
    qn = np.asarray(qn, dtype=np.float16).reshape(H, D)
    A = np.zeros((32, D), dtype=np.int8)
    for h in range(H):
        y = qn[h].astype(np.float32) * inv[h]
        y2 = y * np.float32(2.0 ** -8)
        hi = np.clip(np.rint(y2), -128, 127).astype(np.int8)
        hi256 = np.rint(y2) * np.float32(256.0)
        lo = np.clip(np.rint(y - hi256), -127, 127).astype(np.int8)
        p = h // 2 if (h % 2 == 0) else 8 + (h - 1) // 2
        A[p] = hi
        A[16 + p] = lo
    return A


def qknorm_ref(x, tab):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    tab = np.asarray(tab, dtype=np.float32).reshape(-1)
    nblk = len(tab) // 512
    nh = len(x) // 128
    out = np.zeros(len(x), dtype=np.float32)
    for h in range(nh):
        blk = tab[((h // 4) % nblk) * 512:(((h // 4) % nblk) + 1) * 512]
        w, cs, sn = blk[0:128], blk[128:256], blk[256:384]
        xh = x[h * 128:(h + 1) * 128]
        rms = np.float32(np.sqrt(np.float32((xh * xh).mean()) + np.float32(1e-6)))
        hh = (xh / rms * w).astype(np.float16).astype(np.float32)
        rot = np.concatenate([-hh[64:], hh[:64]]).astype(np.float32)
        out[h * 128:(h + 1) * 128] = ((hh * cs).astype(np.float16).astype(np.float32) +
                                     (rot * sn).astype(np.float16).astype(np.float32)
                                     ).astype(np.float16).astype(np.float32)
    return out.astype(np.float16)


def write_exp(out, qn16, kn16, sK):
    qnf = qn16.astype(np.float32)
    amax = np.max(np.abs(qnf), axis=1)
    sQ = (amax / np.float32(32512.0)).astype(np.float32)
    sQ = np.where(sQ > 0, sQ, np.float32(1.0)).astype(np.float32)
    inv = (np.float32(1.0) / sQ).astype(np.float32)
    A = qk_a_ref(qn16, inv)
    fq = (sQ * sK[np.arange(H) // 2] * SCALE).astype(np.float32)
    open(os.path.join(out, "exp_qk_a.bin"), "wb").write(A.tobytes())
    open(os.path.join(out, "exp_qn.bin"), "wb").write(qn16.tobytes())
    open(os.path.join(out, "exp_kn.bin"), "wb").write(kn16.tobytes())
    np.save(os.path.join(out, "exp_inv.npy"), inv)
    np.save(os.path.join(out, "exp_fq.npy"), fq)


def write_sk(out, sK):
    sk = np.zeros(1024, dtype=np.float32)
    sk[0:512] = np.repeat(sK.astype(np.float32), 64)
    sk[512:576] = SCALE
    open(os.path.join(out, "sk.bin"), "wb").write(sk.tobytes())


def ident_tab():
    t = np.zeros((2, 512), dtype=np.float16)
    t[:, 0:128] = np.float16(1.0)
    t[:, 128:256] = np.float16(1.0)
    return t


def mode_synth(out, seed):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    q = (rng.standard_normal((16, 128)) * 1.2).astype(np.float16)
    k = (rng.standard_normal((8, 128)) * 1.2).astype(np.float16)

    def tab(nb):
        t = np.zeros((nb, 512), dtype=np.float16)
        t[:, 0:128] = rng.uniform(0.5, 1.5, (nb, 128)).astype(np.float16)
        t[:, 128:256] = rng.uniform(-1, 1, (nb, 128)).astype(np.float16)
        t[:, 256:384] = rng.uniform(-1, 1, (nb, 128)).astype(np.float16)
        return t
    qt = tab(2); kt = tab(2)
    sK = rng.uniform(0.001, 0.05, 8).astype(np.float32)
    open(os.path.join(out, "q0.bin"), "wb").write(q[:8].tobytes())
    open(os.path.join(out, "q1.bin"), "wb").write(q[8:].tobytes())
    open(os.path.join(out, "k.bin"), "wb").write(k.tobytes())
    open(os.path.join(out, "qtab.bin"), "wb").write(qt.tobytes())
    open(os.path.join(out, "ktab.bin"), "wb").write(kt.tobytes())
    write_sk(out, sK)
    qn = qknorm_ref(q, qt.astype(np.float32).reshape(-1)).reshape(16, 128)
    kn = qknorm_ref(k, kt.astype(np.float32).reshape(-1)).reshape(8, 128)
    write_exp(out, qn, kn, sK)
    print("synth seed %d" % seed)


def mode_real(real, lay, out):
    os.makedirs(out, exist_ok=True)
    qn_r, K, V = T.load_layer(real, lay)
    sK = T.quantize(qn_r.astype(np.float16).astype(np.float32) if False else
                    qn_r, K, V)[1].astype(np.float32)
    q = qn_r.astype(np.float16)
    k = K[0].astype(np.float16)      # position 0 for the k path
    qt = ident_tab(); kt = ident_tab()
    open(os.path.join(out, "q0.bin"), "wb").write(q[:8].tobytes())
    open(os.path.join(out, "q1.bin"), "wb").write(q[8:].tobytes())
    open(os.path.join(out, "k.bin"), "wb").write(k.tobytes())
    open(os.path.join(out, "qtab.bin"), "wb").write(qt.tobytes())
    open(os.path.join(out, "ktab.bin"), "wb").write(kt.tobytes())
    write_sk(out, sK)
    qn = qknorm_ref(q, qt.astype(np.float32).reshape(-1)).reshape(16, 128)
    kn = qknorm_ref(k, kt.astype(np.float32).reshape(-1)).reshape(8, 128)
    write_exp(out, qn, kn, sK)
    print("real layer %d sK[:3]=%s" % (lay, sK[:3]))


if __name__ == "__main__":
    if sys.argv[1] == "synth":
        mode_synth(sys.argv[2], int(sys.argv[3]))
    else:
        mode_real(sys.argv[2], int(sys.argv[3]), sys.argv[4])
