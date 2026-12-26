#!/usr/bin/env python3
"""Shape / tiling model for Qwen3 i8 TAE (ACU-only) kernels -- stage 2.

This module turns the 12 captured Qwen i8 shapes + the 29-shape sweep into an
*extrapolating* tiling model.  It is imported by ``acu_emit.py`` through the
``shape_tiling.tiling(M, K, N, terms=...)`` hook (a non-exact shape is handed
to us; we return ``ops``/``imms``/``layout`` or ``None``).

What is closed-form (board-verified, relL2 == 0)
------------------------------------------------
N direction (M in {1,16}, K=1024, uniform Nt=256 tiling, T = N/256,
T even >= 2)
    The i8 ACU program is a straight-line concatenation of per-N-tile bodies:

        [ header + tile 0 ]     924 instructions (H)
        [ tile 1 .. T-2 ]       (T-2) x 332 instructions (interior body)
        [ tile T-1 ]            292 instructions (final body)

    The final body is the interior body with the second setup pair removed
    (instructions [80:120] of the 332-instruction template).

    The instruction *opcodes* are identical for every interior tile; only a
    small set of ``imm`` slots change:

      * 28 imm slots depend on the tile index ``j`` and/or its parity:
          - 8 address slots alternate between two local-buffer sets (odd/even)
          - 4 setup CMD slots   = 0x80*j + {0, 0x20, 0x40, 0x60}
          - 4 setup CMD slots   = 0x8*j  + 0x10
          - 8 pointer/R14 slots alternate between two sets (odd/even)
          - 4 step slots        = 0x20*j + {0, 0x600, 0xc00, 0x1200}
      * 14 imm slots depend on T (total N):
          - 4 setup DIM slots   = 8*T
          - 3 large DIM slots   = {0x800, 0x1000, 0x1800}*T + 8*j + 8
          - 4 setup DIM slots   = 0x20*T
          - 3 large DIM slots   = {0x80, 0x100, 0x180}*T + 0x20*j
      * The header + tile 0 body has 21 imm slots that are linear in T with
        slopes that are multiples of 8 (the remaining fields are constant).

    The model is validated byte-for-byte against 16x1024x1024 (T=4) and
    16x1024x3072 (T=12) and board-verified for the new shapes
    16x1024x512 (T=2), 16x1024x2048 (T=8, our own 256-wide tiling instead of
    hbdk's 640x3+128), 16x1024x4096 (T=16) and 16x1024x6144 (T=24).

    M=1 (GEMV) uses the same anatomy with shorter bodies:
        header 332 + tile0 438 + (T-2) x interior 302 + final 258
    (final = interior[0:76] + interior[116:296] + [interior[296], 1 S flag]).
    Validated byte-for-byte for 1x1024x1024 and 1x1024x3072 and board-verified
    for 1x1024x4096 (0.269 ms) and 1x1024x6144 (0.297 ms), relL2 == 0.

M direction (M > 16)
    A *single-kernel* big-M schedule is NOT closed-form yet.  Board experiments
    show that patching only the MAC/P M fields renders the first 16 rows
    correct and leaves the rest untouched, while patching the preamble A-load
    DIMs without the matching schedule corrupts the output; the tiler changes
    the preamble layout groups for M > 16.  See REPORT_SHAPE.md.

    What *is* verified is the multi-launch composition: the M=16 kernel is
    row-block agnostic, so ``chain_plan(M, K, N)`` returns ceil(M/16) launch
    descriptors, each time advancing the A base by row*K bytes and the C base
    by row*N*4 bytes.  Board-verified M=32/64/128/256 (N=1024) and M=64,N=4096
    all at relL2 == 0.

``terms``
    The int8 ACU program is *term agnostic*: 1-term (w8), 2-term and 3-term
    hi/lo all execute the same TAE program; ``terms`` only selects the caller's
    weight slab layout (number of int8 terms / b_cat).  We accept it so the
    API is stable, and record it in the returned metadata.

API
    tiling(M, K, N, terms=1)      -> dict | None   (acu_emit hook)
    chain_plan(M, K, N, terms=1)  -> list[dict]    (M > 16 multi-launch)
    build_program(model, T)       -> (ops, imms)   (N-tile program)
    describe(M, K, N)             -> dict          (human-readable schedule)
    supported(M, K, N)            -> bool
"""
import base64
import hashlib
import json
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "shape_tiling_model.json")
QWEN_MODEL_PATH = os.path.join(HERE, "qwen_i8_model.json")

# ---------------------------------------------------------------------------
# N-tile rule tables (derived from 16x1024x1024 / 16x1024x3072).
# All indices are relative to the start of the 332-instruction interior body.
# ---------------------------------------------------------------------------
N_TILE = 256          # N tile width of the uniform tiling model
T_REF = 12            # header template was recorded at T = 12 (N = 3072)
T_FIN_REF = 4         # final-body template was recorded at T = 4 (N = 1024)

# 4 x 4 byte local-buffer addresses of the 0x11000 / 0x600003 / MAC groups that
# alternate between two buffer sets on odd/even tile indices.
J_BUF = (8, 16, 24, 32, 81, 91, 101, 111)
# 4 setup CMD slots = 0x80*j + {0, 0x20, 0x40, 0x60}
J_LIN = (45, 55, 65, 75)
# setup CMD slot = 0x8*j + 8  (99/109/119 add their T term below)
J_SMALL = (89,)
# 4 + 4 pointer / R14 address slots that alternate on odd/even tile indices
J_ALT2 = (125, 133, 141, 149)
J_R14 = (169, 183, 197, 211)
# 4 step slots = 0x20*j + {0, 0x600, 0xc00, 0x1200}
J_STEP = (300, 309, 318, 327)

# T-dependent imm slots of the interior body.
T_SMALL = (86, 96, 106, 116)        # 8*T
T_BIG = ((99, 0x800), (109, 0x1000), (119, 0x1800))  # c*T + 8*j + 8
T_CONST = (298, 307, 316, 325)      # 0x20*T
T_J = ((309, 0x80), (318, 0x100), (327, 0x180))      # c*T + 0x20*j

# Final body: the interior body with instructions [80:120] removed (the second
# setup pair).  Slots >= 120 shift down by 40.  The final body's two address
# sets are fixed (T even => final tile index T-1 is odd).
FIN_DROP = (80, 120)
FIN_ADDR = (85, 93, 101, 109, 129, 143, 157, 171)
FIN_CONST = (258, 267, 276, 285)    # 0x20*T
FIN_J = ((269, 0x80), (278, 0x100), (287, 0x180))    # c*T + 0x20*j
FIN_STEP = 260                      # 0x20*j

# ---------------------------------------------------------------------------
# M=1 (GEMV) N-tile rules.  The M=1 program has the same tile anatomy with
# shorter bodies and no second setup pair in the final body:
#   header 332 + tile0 438 + (T-2) x interior 302 + final 258
#   final = interior[0:76] + interior[116:296] + [interior[296], one S flag]
# Indices below are relative to each body.
# ---------------------------------------------------------------------------
M1_HDR_T = ((176, 8), (224, 8), (227, 0x800), (272, 8), (275, 0x1000),
            (320, 8), (323, 0x1800))
M1_B0_T = ((82, 8), (92, 8), (95, 0x800), (102, 8), (105, 0x1000),
           (112, 8), (115, 0x1800))
M1_J_BUF = (4, 12, 20, 28, 77, 87, 97, 107)
M1_J_LIN = (41, 51, 61, 71)
M1_J_ALT2 = (121, 129, 137, 145)
M1_J_R14 = (165, 179, 193, 207)
M1_J_SMALL = 85                     # 0x8*j + 8
M1_J_STEP = 296                     # 0x20*j
M1_T_SMALL = (82, 92, 102, 112)     # 8*T
M1_T_BIG = ((95, 0x800), (105, 0x1000), (115, 0x1800))  # c*T + 8*j + 8
M1_FIN_LIN = (41, 51, 61, 71)
M1_FIN_STEP = 256                   # 0x20*j
M1_DROP = (76, 116)                 # removed from interior to form final
M1_TRIM = (297, 302)                # trailing flags trimmed to one 0x400 flag


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _b64_words(vals):
    return base64.b64encode(
        struct.pack("<%dI" % len(vals), *[v & 0xFFFFFFFF for v in vals])
    ).decode("ascii")


def _words(b64):
    raw = base64.b64decode(b64)
    return list(struct.unpack("<%dI" % (len(raw) // 4), raw))


def _decode_model(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k.endswith("_b64"):
                out[k[:-4]] = _words(v)
            elif k.endswith("_indices") and isinstance(v, list):
                out[k] = [tuple(x) for x in v]
            else:
                out[k] = _decode_model(v)
        return out
    return obj


def load_model(path=MODEL_PATH):
    """Load the JSON model and decode its base64 word lists and index pairs."""
    with open(path) as f:
        m = json.load(f)
    return _decode_model(m)


def _qwen_program(M, K, N):
    """Exact Qwen i8 program from the stage-1 table (used as a fallback for
    shapes the tiling model does not cover, e.g. N=151936)."""
    if not os.path.exists(QWEN_MODEL_PATH):
        return None
    with open(QWEN_MODEL_PATH) as f:
        q = json.load(f)
    s = q.get("shapes", {}).get("%dx%dx%d" % (M, K, N))
    if s is None:
        return None
    return {"ops": _words(s["ops_b64"]), "imms": _words(s["imms_b64"]),
            "exact": True}


# ---------------------------------------------------------------------------
# N-tile generator
# ---------------------------------------------------------------------------
def build_program(model, T):
    """Build the complete (ops, imms) program for T = N/N_TILE uniform tiles.

    ``model`` is the dict loaded from ``shape_tiling_model.json`` (see
    ``build_shape_model.py``).  T must be even and >= 2.
    """
    if T < 2 or (T & 1):
        raise ValueError("N-tile model needs an even number of %d-wide tiles "
                         "(got T=%d)" % (N_TILE, T))
    # ---- header + tile 0 (template recorded at T_REF) ---------------------
    ops0 = list(model["ops0"])
    imms0 = list(model["imms0"])
    for idx, slope in model["hdr_t_indices"]:
        imms0[idx] = (imms0[idx] + slope * (T - T_REF)) & 0xFFFFFFFF
    out_ops = list(ops0)
    out_imms = list(imms0)

    # ---- interior bodies j = 1 .. T-2 -------------------------------------
    ops_int = model["ops_int"]
    j1 = model["imms_int_j1"]      # template at j = 1 (odd)
    j2 = model["imms_int_j2"]      # template at j = 2 (even)
    for j in range(1, T - 1):
        blk = list(j1)
        alt = j1 if (j & 1) else j2
        for i in J_BUF:
            blk[i] = alt[i]
        for i in J_ALT2:
            blk[i] = alt[i]
        for i in J_R14:
            blk[i] = alt[i]
        for k, i in enumerate(J_LIN):
            blk[i] = (0x80 * j + 0x20 * k) & 0xFFFFFFFF
        for i in J_SMALL:
            blk[i] = (0x8 * j + 8) & 0xFFFFFFFF
        for k, i in enumerate(J_STEP):
            blk[i] = (0x20 * j + 0x600 * k) & 0xFFFFFFFF
        for i in T_SMALL:
            blk[i] = (8 * T) & 0xFFFFFFFF
        for i, c in T_BIG:
            blk[i] = (c * T + 8 * j + 8) & 0xFFFFFFFF
        for i in T_CONST:
            blk[i] = (0x20 * T) & 0xFFFFFFFF
        for i, c in T_J:
            blk[i] = (c * T + 0x20 * j) & 0xFFFFFFFF
        out_ops.extend(ops_int)
        out_imms.extend(blk)

    # ---- final body (template recorded at T_FIN_REF, j = T-1 odd) ---------
    ops_fin = model["ops_fin"]
    j = T - 1
    fin = list(model["imms_fin"])
    for k, i in enumerate(J_LIN):
        fin[i] = (0x80 * j + 0x20 * k) & 0xFFFFFFFF
    for i in FIN_ADDR:
        # fixed address set of the final body; template already holds it
        pass
    for i in FIN_CONST:
        fin[i] = (0x20 * T) & 0xFFFFFFFF
    for i, c in FIN_J:
        fin[i] = (c * T + 0x20 * j) & 0xFFFFFFFF
    fin[FIN_STEP] = (0x20 * j) & 0xFFFFFFFF
    out_ops.extend(ops_fin)
    out_imms.extend(fin)
    return out_ops, out_imms


def build_m1_program(m1, T):
    """Build the complete (ops, imms) program for M=1, T uniform 256 tiles.

    ``m1`` is the decoded ``model["m1"]`` sub-dict.  T must be even and >= 2.
    """
    if T < 2 or (T & 1):
        raise ValueError("M=1 N-tile model needs an even number of %d-wide "
                         "tiles (got T=%d)" % (N_TILE, T))
    # header (template recorded at T_REF=12)
    hdr = list(m1["imms_hdr"])
    for i, c in m1["hdr_t_indices"]:
        hdr[i] = (hdr[i] + c * (T - T_REF)) & 0xFFFFFFFF
    out_ops = list(m1["ops_hdr"])
    out_imms = list(hdr)
    # tile 0 (template recorded at T_REF=12)
    b0 = list(m1["imms_b0"])
    for i, c in m1["b0_t_indices"]:
        b0[i] = (b0[i] + c * (T - T_REF)) & 0xFFFFFFFF
    out_ops.extend(m1["ops_b0"])
    out_imms.extend(b0)
    # interior bodies j = 1 .. T-2
    ops_int = m1["ops_int"]
    j1 = m1["imms_int_j1"]
    j2 = m1["imms_int_j2"]
    for j in range(1, T - 1):
        blk = list(j1)
        alt = j1 if (j & 1) else j2
        for i in M1_J_BUF:
            blk[i] = alt[i]
        for i in M1_J_ALT2:
            blk[i] = alt[i]
        for i in M1_J_R14:
            blk[i] = alt[i]
        for k, i in enumerate(M1_J_LIN):
            blk[i] = (0x80 * j + 0x20 * k) & 0xFFFFFFFF
        blk[M1_J_SMALL] = (8 * j + 8) & 0xFFFFFFFF
        blk[M1_J_STEP] = (0x20 * j) & 0xFFFFFFFF
        for i in M1_T_SMALL:
            blk[i] = (8 * T) & 0xFFFFFFFF
        for i, c in M1_T_BIG:
            blk[i] = (c * T + 8 * j + 8) & 0xFFFFFFFF
        out_ops.extend(ops_int)
        out_imms.extend(blk)
    # final body (template recorded at T_FIN_REF=4, j=T-1 odd)
    fin = list(m1["imms_fin"])
    j = T - 1
    for k, i in enumerate(M1_FIN_LIN):
        fin[i] = (0x80 * j + 0x20 * k) & 0xFFFFFFFF
    fin[M1_FIN_STEP] = (0x20 * j) & 0xFFFFFFFF
    out_ops.extend(m1["ops_fin"])
    out_imms.extend(fin)
    return out_ops, out_imms


def _n_tile_supported(M, K, N, terms):
    if (K, N % N_TILE) != (1024, 0):
        return False
    if M not in (1, 16):
        return False
    if N % N_TILE:
        return False
    T = N // N_TILE
    return T >= 2 and (T % 2 == 0)


def _k_tile_supported(M, K, N, terms):
    """K>=2048 (K-loop schedule) N-tiling: K in {2048,3072}, N multiple of
    256, T=N/256 >= 4 even.  Derived from the exact K=2048/3072 N=1024
    programs (T=4): header+tile0 grows to 1040 insns, interior/final keep
    332/292 insns; only the K-scale dependent big slots are rescaled."""
    if M != 16 or K not in (2048, 3072):
        return False
    if N % N_TILE:
        return False
    T = N // N_TILE
    return T >= 4 and (T % 2 == 0)


def _k_tile_program(K, N):
    """Build (ops, imms) for M=16, K in {2048,3072}, N=T*256."""
    import difflib
    T = N // N_TILE
    if not _k_tile_supported(16, K, N, 1):
        raise ValueError("unsupported k-tile shape K=%d N=%d" % (K, N))
    qwen = json.load(open(QWEN_MODEL_PATH))
    s1 = qwen["shapes"]["16x1024x1024"]
    sk = qwen["shapes"]["16x%dx1024" % K]
    o1, i1 = _words(s1["ops_b64"]), _words(s1["imms_b64"])
    ok, ik = _words(sk["ops_b64"]), _words(sk["imms_b64"])
    H1 = o1[:924]
    Hk = ok[:1040]
    sm = difflib.SequenceMatcher(None, H1, Hk, autojunk=False)
    mp = {}
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if tag in ("equal", "replace") and (a2 - a1) == (b2 - b1):
            for t in range(a2 - a1):
                mp[a1 + t] = b1 + t
    scale = K // 1024
    hdr = list(ik[:1040])
    for idx, slope in _load_model_cached()["hdr_t_indices"]:
        j = mp[idx]
        sl = slope * scale if slope >= 2048 else slope
        hdr[j] = (hdr[j] + sl * (T - 4)) & 0xffffffff
    ops = list(ok[:1040])
    imms = list(hdr)
    ops_int = ok[1040:1372]
    j1 = ik[1040:1372]
    j2 = ik[1372:1704]
    for j in range(1, T - 1):
        blk = list(j1)
        alt = j1 if (j & 1) else j2
        for i in J_BUF:
            blk[i] = alt[i]
        for i in J_ALT2:
            blk[i] = alt[i]
        for i in J_R14:
            blk[i] = alt[i]
        for k, i in enumerate(J_LIN):
            blk[i] = (0x80 * j + 0x20 * k) & 0xffffffff
        for i in J_SMALL:
            blk[i] = (0x8 * j + 8) & 0xffffffff
        for k, i in enumerate(J_STEP):
            blk[i] = (0x20 * j + 0x600 * k) & 0xffffffff
        for i in T_SMALL:
            blk[i] = (8 * T) & 0xffffffff
        for i, c in T_BIG:
            blk[i] = (c * scale * T + 8 * j + 8) & 0xffffffff
        for i in T_CONST:
            blk[i] = (0x20 * T) & 0xffffffff
        for i, c in T_J:
            blk[i] = (c * T + 0x20 * j) & 0xffffffff
        ops.extend(ops_int)
        imms.extend(blk)
    j = T - 1
    fin = list(ik[1704:1996])
    for k, i in enumerate(J_LIN):
        fin[i] = (0x80 * j + 0x20 * k) & 0xffffffff
    for i in FIN_CONST:
        fin[i] = (0x20 * T) & 0xffffffff
    for i, c in FIN_J:
        fin[i] = (c * T + 0x20 * j) & 0xffffffff
    fin[FIN_STEP] = (0x20 * j) & 0xffffffff
    ops.extend(ok[1704:1996])
    imms.extend(fin)
    return ops, imms


def _load_model_cached():
    global _MODEL_CACHE
    try:
        return _MODEL_CACHE
    except NameError:
        pass
    _MODEL_CACHE = load_model() if os.path.exists(MODEL_PATH) else None
    return _MODEL_CACHE


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def supported(M, K, N):
    """True if ``tiling(M, K, N)`` emits a program (new or stage-1 exact)."""
    if _k_tile_supported(M, K, N, 1):
        return True
    if _n_tile_supported(M, K, N, 1):
        return True
    return _qwen_program(M, K, N) is not None


def tiling(M, K, N, terms=1):
    """Return the emitted program for (M, K, N), or None if unsupported.

    Returned dict follows the hook contract consumed by ``acu_emit.py``::

        {"ops": [...], "imms": [...], "family": "...", "name": "..."}

    ``layout``/``bufs``/``patches`` are left to the emitter defaults (they
    were validated to work for all new shapes).
    """
    if terms not in (1, 2, 3):
        raise ValueError("terms must be 1, 2 or 3 (got %r)" % (terms,))
    if _k_tile_supported(M, K, N, terms):
        T = N // N_TILE
        ops, imms = _k_tile_program(K, N)
        return {
            "ops": ops, "imms": imms,
            "family": "qwen_i8_m16_k_tile_256",
            "name": "tae_i8_m16_k%d_n%d_kt%d" % (K, N, T),
        }
    if _n_tile_supported(M, K, N, terms):
        model = _load_model_cached()
        if model is not None:
            T = N // N_TILE
            if M == 1:
                ops, imms = build_m1_program(model["m1"], T)
                fam = "qwen_i8_m1_n_tile_256"
            else:
                ops, imms = build_program(model, T)
                fam = "qwen_i8_n_tile_256"
            return {
                "ops": ops,
                "imms": imms,
                "family": fam,
                "name": "tae_i8_m%d_k%d_n%d_nt%d" % (M, K, N, T),
                "schedule": describe(M, K, N),
            }
    prog = _qwen_program(M, K, N)
    if prog is not None:
        return {
            "ops": prog["ops"],
            "imms": prog["imms"],
            "family": "qwen_i8_exact",
            "name": "tae_i8_m%d_k%d_n%d" % (M, K, N),
        }
    return None


def chain_plan(M, K, N, terms=1):
    """Decompose M > 16 into M=16 row-block launches (one image, many runs).

    Returns a list of descriptors, each::

        {"index": k, "m_tile": 16, "m_off": row, "a_row_off": row,
         "c_row_off": row, "a_byte_off": row*K, "c_byte_off": row*N*4,
         "sub_shape": (16, K, N)}

    The caller runs the M=16 kernel once per descriptor in the same task
    context with the A and C device pointers advanced by ``a_byte_off`` and
    ``c_byte_off``.  Verified on the board for M=32/64/128/256 at N=1024 and
    M=64 at N=4096 (relL2 == 0).

    For M <= 16 a single descriptor with offset 0 is returned.
    """
    if terms not in (1, 2, 3):
        raise ValueError("terms must be 1, 2 or 3 (got %r)" % (terms,))
    if M <= 16:
        return [{
            "index": 0, "m_tile": M, "m_off": 0, "a_row_off": 0,
            "c_row_off": 0, "a_byte_off": 0, "c_byte_off": 0,
            "sub_shape": (M, K, N),
        }]
    if M % 16:
        raise ValueError("M composition needs M a positive multiple of 16 "
                         "(got %d)" % M)
    plan = []
    for idx, row in enumerate(range(0, M, 16)):
        plan.append({
            "index": idx,
            "m_tile": 16,
            "m_off": row,
            "a_row_off": row,
            "c_row_off": row,
            "a_byte_off": row * K,
            "c_byte_off": row * N * 4,
            "sub_shape": (16, K, N),
        })
    return plan


def sub_kernel(M, K, N, terms=1):
    """Return the single-kernel program that ``chain_plan`` launches."""
    m_tile = 16 if M > 16 else M
    return tiling(m_tile, K, N, terms=terms)


def describe(M, K, N):
    """Return a human-readable schedule description for (M, K, N)."""
    if _n_tile_supported(M, K, N, 1):
        T = N // N_TILE
        if M == 1:
            return {
                "model": "qwen_i8_m1_n_tile_256",
                "M": 1, "K": K, "N": N,
                "N_tile": N_TILE,
                "tiles": T,
                "interior_bodies": max(0, T - 2),
                "final_body": True,
                "tile_widths": [N_TILE] * T,
                "instructions": 332 + 438 + 302 * (T - 2) + 258,
                "notes": "M=1 GEMV: final body = interior[0:76]+interior[116:296]"
                         "+[interior[296], one S flag]",
            }
        return {
            "model": "qwen_i8_n_tile_256",
            "M": M, "K": K, "N": N,
            "N_tile": N_TILE,
            "tiles": T,
            "interior_bodies": max(0, T - 2),
            "final_body": True,
            "tile_widths": [N_TILE] * T,
            "instructions": 924 + 332 * (T - 2) + 292,
            "notes": "final body = interior body minus instructions [80:120]; "
                     "M>16 uses chain_plan() (see REPORT_SHAPE.md)",
        }
    prog = _qwen_program(M, K, N)
    if prog is not None:
        return {
            "model": "qwen_i8_exact",
            "M": M, "K": K, "N": N,
            "instructions": len(prog["ops"]),
        }
    if M > 16 and M % 16 == 0 and supported(16, K, N):
        return {
            "model": "m16_rowblock_chain",
            "M": M, "K": K, "N": N,
            "launches": M // 16,
            "sub_shape": (16, K, N),
            "a_stride_bytes": K,
            "c_row_bytes": N * 4,
            "notes": "single big-M kernel is not closed-form; use "
                     "chain_plan() to launch the M=16 kernel M/16 times",
        }
    return {"model": None, "M": M, "K": K, "N": N,
            "notes": "unsupported shape"}


def report(M, K, N):
    d = describe(M, K, N)
    for k in sorted(d):
        print("%-16s %s" % (k, d[k]))
    if M > 16:
        print("chain_plan:")
        for e in chain_plan(M, K, N):
            print("  #%d rows %d..%d  A+%d B  C+%d B" % (
                e["index"], e["m_off"], e["m_off"] + 15,
                e["a_byte_off"], e["c_byte_off"]))


def _main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", nargs=3, type=int, metavar=("M", "K", "N"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.report:
        report(*args.report)
        return 0
    if args.self_test:
        model = load_model()
        ok = True
        for key, T in (("16x1024x1024", 4), ("16x1024x3072", 12)):
            ops, imms = build_program(model, T)
            with open(QWEN_MODEL_PATH) as f:
                q = json.load(f)["shapes"][key]
            eo, ei = _words(q["ops_b64"]), _words(q["imms_b64"])
            same = (ops == eo and imms == ei)
            md5 = hashlib.md5(
                struct.pack("<%dI" % len(ops), *ops) +
                struct.pack("<%dI" % len(imms), *imms)).hexdigest()
            print("%s T=%d: %s (ins=%d md5=%s)" % (
                key, T, "OK" if same else "FAIL", len(ops), md5[:12]))
            ok = ok and same
        print("self-test:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
