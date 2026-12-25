#!/usr/bin/env python3
"""own_quant.py -- device f16 -> int8 activation quantize kernels (S600 own VPU).

A: device f16 [rows, K] (row-major, contiguous) -> A_i8 dense int8 [rows, K]
   + a_scale f32 [rows]  (per-row symmetric: scale = max|row| / 127)
   or fixed scalar scale mode (scale supplied by caller).

Device path (no host read of x):
  1) absmax pass: f16x2 abs + max over the whole row (one ACU call = one row;
     inactive calls are masked).
  2) scale = amax / 127 (amax==0 -> scale=1), inv = 127/amax (amax==0 -> 1)
     in f32 (rec + 1 Newton step).
  3) quantize pass: f16 -> f32 (CVT16 even/odd), * inv, clamp [-127,127]
     (fixed mode; per-row mode relies on |x*inv|<=127), CVT_FP32_S8_RNI
     (RN, saturating), PRMT[0,4]/[0,1,4]/[0,1,2,4] dense pack, ST 256B dense.
  Stride-2 per-lane BYTE address vector (vstr2 = 8*lane) puts the two adjacent
  f16 words of a 4-element group in the same lane of two registers, so PRMT
  can merge them into one dense 32-bit word (4 int8).

Output buffer layout (device memory, size = out_bytes):
    [0, rows*K)                              A_i8 dense [rows, K]
    per task group g (rows share a task):
        group dense bytes = g_rows*K, followed by one 256 B slot per row
        holding a_scale (only word0 valid).
  Guard bytes are required because the VPU task writes whole 8/16 KB chunks.

U-register patches (unused by the captured shape template prologue):
    U[6]=10 (>>10 / <<10), U[8]=16 (<<16 / >>16), U[9]=8 (<<8),
    fixed mode additionally U[0]=inv_scale bits (shape U[0] is 0).
"""
import argparse, os, sys, struct
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import own_asm as A
import own_multiadd as M
from own_multiadd import (B, I, IC, SH, LD, ST, CVT16, CVT32, f32op, f32un,
                          U_ZERO, U_S7, U_S3F, U_S2, U_M1, U_S80, U_S1,
                          IADD, ISUB, ISHL, ISHR, IASHR, IAND, IOR, IXOR)
from rmsnorm_gen import build_const_pair

SCR = 0x3000            # word offset scratch (abs L1 byte 0xC000)
SCALE_SLOT = 256        # bytes per row scale slot
U_4000 = 10

# (K, shape_or_packed, bucket_bytes, rows_per_task, out_guard)
CONFIGS = [
    # Only single-row tasks are exposed: multi-call shapes execute with
    # overlapping/out-of-order L1 access on this HW, so any layout whose
    # dense output aliases another row's input is unsafe.  The wrapper
    # processes M>1 as M one-row tasks (dense output is still contiguous).
    (1024, 'bin512',  2048, 1),
    (2048, 'bin1024', 4096, 1),
    (3072, 'packed',  8192, 1),
]
# packed bucket key for build_packed_kernel_ext is in 32-bit words
def packed_bucket_words(bb):
    return bb // 4

def shl(e, reg, n, gap=2, slot=0):
    """reg <<= n using patched U[6]=10, U[2]=7, U[3]=2, U[7]=1."""
    while n:
        if n >= 7:
            e.em(IC(ISHL, reg, reg, U_S7, slot), gap); n -= 7
        elif n >= 2:
            e.em(IC(ISHL, reg, reg, U_S2, slot), gap); n -= 2
        else:
            e.em(IC(ISHL, reg, reg, U_S1, slot), gap); n -= 1

def shr(e, reg, n, gap=2, slot=0):
    while n:
        if n >= 7:
            e.em(IC(ISHR, reg, reg, U_S7, slot), gap); n -= 7
        elif n >= 2:
            e.em(IC(ISHR, reg, reg, U_S2, slot), gap); n -= 2
        else:
            e.em(IC(ISHR, reg, reg, U_S1, slot), gap); n -= 1

def shr16(e, reg, gap=2):
    e.em(IC(ISHR, reg, reg, U_S7, 0), gap)
    e.em(IC(ISHR, reg, reg, U_S7, 0), gap)
    e.em(IC(ISHR, reg, reg, U_S2, 0), gap)

def shl16(e, reg, gap=2):
    e.em(IC(ISHL, reg, reg, U_S7, 0), gap)
    e.em(IC(ISHL, reg, reg, U_S7, 0), gap)
    e.em(IC(ISHL, reg, reg, U_S2, 0), gap)

def add_small_const(e, dst, val, gap=2):
    """dst = val (small non-negative <= 65535) from zero reg v20."""
    # build bits using 1 from U[7], shifts by patched U[6]=10, U[3]=2, U[1]=7, U[7]=1
    e.em(A.mov3(dst, 20, 0), 2)
    if val == 0:
        return
    # powers via shifts of 1: use U[7]=1 -> 2,4,8 ; U[6]=10 -> 1024 etc.
    # simple: decompose into 0x4000 (U[10]), 0x80 (U[12]), 0xf00 (U[4]), then bits 0..7
    rem = val
    for uv, v in ((U_4000, 0x4000), (4, 0xF00), (U_S80, 0x80)):
        while rem >= v:
            e.em(IC(IADD, dst, dst, uv, 0), gap); rem -= v
    # remaining < 0x80: build from U[7]=1 shifted (2..64) added
    b = 0
    while rem:
        if rem & 1:
            if b == 0:
                e.em(IC(IADD, dst, dst, U_S1, 0), gap)
            else:
                t = 19 if dst != 19 else 18
                e.em(A.mov3(t, 20, 0), 2)
                e.em(IC(IADD, t, t, U_S1, 0), 2)
                shl(e, t, b, gap=2)
                e.em(I(IADD, dst, dst, t, 0), gap)
        rem >>= 1; b += 1

def build_body(K, rows_per_task, bucket_bytes, fixed=False, debug=False):
    assert K % 256 == 0 and K in (1024, 2048, 3072)
    dense = rows_per_task * K
    twoK_shift = {1024: 11, 2048: 12, 3072: None}[K]
    K_shift = {1024: 10, 2048: 11, 3072: None}[K]
    e = B()
    # ---------------- setup zeros & constants -----------------------------
    e.em(I(ISUB, 20, 6, 6), 4)                # v20 = 0
    build_const_pair(e, 8, 0x3800, [10, 11, 12, 13, 14, 15, 16, 17, 18])
    e.gap(6)
    e.em((CVT16 | 8, 0x200 | 8), 6)           # v8 = 0.5f
    f32op(e, 'add', 9, 8, 8, gap=6)           # v9 = 1.0f
    f32op(e, 'add', 22, 9, 9, gap=6)          # v22 = 2.0f
    e.em(A.mov3(10, 9, 0), 4)
    for _ in range(7):
        f32op(e, 'add', 10, 10, 10, gap=6)    # 128.0
    f32op(e, 'sub', 23, 10, 9, gap=8)         # v23 = 127.0
    f32op(e, 'sub', 24, 20, 23, gap=8)        # v24 = -127.0
    f32un(e, 'rec', 25, 23, gap=16)           # v25 = 1/127
    # v21 = 0x7fff7fff f16 abs mask
    e.em(IC(IADD, 21, 20, U_S80, 0), 4)       # 0x80
    shl(e, 21, 8, gap=2)                      # 0x8000
    e.em(IC(ISUB, 21, 21, U_S1, 0), 4)        # 0x7fff
    e.em(A.mov3(10, 21, 0), 2)
    shl(e, 10, 16, gap=2)
    e.em(I(IOR, 21, 21, 10, 0), 6)            # 0x7fff7fff
    # ---------------- call_base / call index from v1 ----------------------
    # call_base = v1 & ~0x3FF (v1 = call_base + 4*lane, 4*lane < 0x400);
    # this is already broadcast to all lanes, no scratch ST/LD needed.
    e.em(IC(IADD, 17, 20, U_M1, 0), 4)        # -1
    shl(e, 17, 10, gap=2)                     # 0xFFFFFC00
    e.em(I(IAND, 30, 1, 17, 0), 4)            # v30 = call_base (all lanes)
    e.em(A.mov3(16, 1, 0), 2)
    shr(e, 16, 10, gap=2)                     # v16 = c = call_base>>10
    e.em(I(ISUB, 31, 1, 30, 0), 6)            # v31 = 4*lane byte addr
    # Shape calls execute in DESCENDING call-index order (c = n-1 .. 0).
    # Map call c to row = (rpt-1) - c so rows are processed in ascending
    # order 0..rpt-1; this is required because later dense output rows
    # overlap earlier input rows in L1.
    add_small_const(e, 8, rows_per_task - 1)
    e.em(I(ISUB, 8, 8, 16, 0), 4)             # v8 = rpt-1-c (row candidate)
    e.em(A.mov3(10, 8, 0), 2)                 # v10 = row candidate
    e.em(IC(IASHR, 8, 8, U_S3F, 0), 4)
    e.em(IC(IXOR, 8, 8, U_M1, 0), 4)          # v8 = mask (-1 active)
    e.em(A.mov3(19, 8, 0), 2)                 # v19 = saved mask
    e.em(I(IAND, 10, 10, 8, 0), 4)            # v10 = row_eff (0 inactive)
    e.em(A.mov3(18, 10, 0), 2)                # v18 = saved row_eff
    # row input base = c_eff * 2K -> v17
    if K == 1024:
        e.em(A.mov3(17, 10, 0), 2); shl(e, 17, 11, gap=2)
    elif K == 2048:
        e.em(A.mov3(17, 10, 0), 2); shl(e, 17, 12, gap=2)
    else:
        # c*3072 = c*3 << 10
        e.em(I(IADD, 17, 10, 10, 0), 4)
        e.em(I(IADD, 17, 17, 10, 0), 4)
        shl(e, 17, 10, gap=2)
    e.em(I(IADD, 29, 31, 17, 0), 6)           # v29 = v_in_base
    e.em(I(IADD, 28, 29, 31, 0), 6)           # v28 = v_in2
    # output base = c*K ; active ? that : scratch (v31 + 0xC000) -> v26
    if K == 1024:
        e.em(A.mov3(11, 10, 0), 2); shl(e, 11, 10, gap=2)
    elif K == 2048:
        e.em(A.mov3(11, 10, 0), 2); shl(e, 11, 11, gap=2)
    else:
        e.em(I(IADD, 11, 10, 10, 0), 4)
        e.em(I(IADD, 11, 11, 10, 0), 4)
        shl(e, 11, 10, gap=2)
    e.em(I(IADD, 26, 31, 11, 0), 6)           # v26 = active out addr
    # v15 = scratch addr = v31 + 0xC000
    add_small_const(e, 15, 0xC000)
    e.em(I(IADD, 15, 15, 31, 0), 4)
    e.em(IC(IXOR, 14, 8, U_M1, 0), 4)         # ~mask (v14 free here)
    e.em(I(IAND, 26, 26, 8, 0), 4)
    e.em(I(IAND, 15, 15, 14, 0), 4)
    e.em(I(IOR, 26, 26, 15, 0), 6)            # v26 guarded out addr
    # ---------------- absmax (per-row only) -------------------------------
    if not fixed:
        e.em(A.mov3(14, 20, 0), 2)            # v14 running max
        for i in range(K // 128):
            e.em(LD(0, 8, 29, 64 * i), 6)
            e.em(I(IAND, 8, 8, 21, 0), 4)
            e.em(A.binop('max', 14, 14, 8, f16=True), 6)
        for code in (0x80, 0x40, 0x20, 0x10, 0x08):
            e.em(SH(15, 14, code, 0), 6)
            e.em(A.binop('max', 14, 14, 15, f16=True), 6)
        e.em(SH(15, 14, 0x00, 1), 6)
        e.em(A.binop('max', 14, 14, 15, f16=True), 6)
        e.em(A.mov3(15, 14, 0), 2); shr16(e, 15, gap=2)
        e.em(A.mov3(16, 14, 0), 2); shl16(e, 16, gap=2)
        e.em(I(IOR, 15, 15, 16, 0), 6)
        e.em(A.binop('max', 14, 14, 15, f16=True), 6)
        e.em((CVT16 | 14, 0x200 | 8), 8)      # v8 = amax (word0 f32)
        # inv = 127*rec(amax), 1 Newton; scale = amax * (1/127)
        f32un(e, 'rec', 10, 8, gap=16)
        f32op(e, 'mul', 11, 8, 10, gap=6)
        f32op(e, 'sub', 11, 22, 11, gap=8)
        f32op(e, 'mul', 10, 10, 11, gap=6)
        f32op(e, 'mul', 10, 10, 23, gap=6)
        f32op(e, 'mul', 11, 8, 25, gap=6)
        # zero-row mask from amax bits
        e.em(IC(ISUB, 12, 8, U_S1, 0), 4)
        e.em(IC(IASHR, 12, 12, U_S3F, 0), 4)
        e.em(IC(IXOR, 12, 12, U_M1, 0), 4)    # masknz
        e.em(IC(IXOR, 13, 12, U_M1, 0), 4)
        e.em(A.mov3(14, 9, 0), 2)
        e.em(I(IAND, 10, 10, 12, 0), 4)
        e.em(I(IAND, 14, 14, 13, 0), 4)
        e.em(I(IOR, 10, 10, 14, 0), 6)        # inv (zero->1)
        e.em(A.mov3(14, 9, 0), 2)
        e.em(I(IAND, 11, 11, 12, 0), 4)
        e.em(I(IAND, 14, 14, 13, 0), 4)
        e.em(I(IOR, 11, 11, 14, 0), 6)        # scale (zero->1)
        if rows_per_task == 1:
            # r=1: scale slot at v31 + dense (=K), after the quant loop so
            # it only clobbers the same row's already-read input half.
            add_small_const(e, 14, dense)
            e.em(I(IADD, 14, 14, 31, 0), 4)       # v14 = active slot addr
            add_small_const(e, 15, 0xC000)
            e.em(I(IADD, 15, 15, 31, 0), 4)       # scratch addr
            e.em(IC(IXOR, 8, 19, U_M1, 0), 4)     # ~mask (v19 saved)
            e.em(I(IAND, 14, 14, 19, 0), 4)
            e.em(I(IAND, 15, 15, 8, 0), 4)
            e.em(I(IOR, 16, 14, 15, 0), 6)        # v16 = scale slot addr
        else:
            # r>1: each call writes its scale to common L1 scratch slot
            # 0x8000 + row*256 (v31 has no call_base, so calls get distinct
            # slots).  The last EXECUTED active call is c=0 == row r-1; only
            # it copies all r slots to the output tail.
            e.em(A.mov3(16, 18, 0), 2)            # row_eff
            shl(e, 16, 8, gap=2)                  # row*256
            add_small_const(e, 14, 0x8000)
            e.em(I(IADD, 14, 14, 31, 0), 4)       # slot base
            e.em(I(IADD, 16, 16, 14, 0), 4)       # v16 = own slot addr
            # lastmask = ((row_eff - (r-1)) >> 31) ^ -1 (all ones iff row=r-1)
            e.em(A.mov3(14, 20, 0), 2)
            for _ in range(rows_per_task - 1):
                e.em(IC(IADD, 14, 14, U_S1, 0), 2)
            e.em(I(ISUB, 15, 18, 14, 0), 4)
            e.em(IC(IASHR, 15, 15, U_S3F, 0), 4)
            e.em(IC(IXOR, 15, 15, U_M1, 0), 4)    # lastmask
            e.em(I(IAND, 8, 15, 19, 0), 4)        # v8 = active & last
            # v18 = (active&last) ? (v31+dense) : (v31+0x9000)
            add_small_const(e, 14, dense)
            e.em(I(IADD, 14, 14, 31, 0), 4)       # real out slot base
            add_small_const(e, 15, 0x9000)
            e.em(I(IADD, 15, 15, 31, 0), 4)       # dummy base
            e.em(IC(IXOR, 19, 8, U_M1, 0), 4)     # ~(active&last)
            e.em(I(IAND, 14, 14, 8, 0), 4)
            e.em(I(IAND, 15, 15, 19, 0), 4)
            e.em(I(IOR, 18, 14, 15, 0), 6)        # v18 = out copy base guarded
        e.em(A.mov3(17, 11, 0), 2)            # v17 = scale value
        # broadcast inv (v10) -> v27 (temp v14)
        e.em(ST(0, 1, 10, SCR + 63), 32)
        e.em(LD(0, 27, 1, SCR), 8)
        e.em(SH(14, 27, 0x80, 1), 6)
        e.em(SH(27, 14, 0x80, 1), 8)
    else:
        # fixed scale: B buffer (buf1) word63 holds inv_scale f32; every call
        # reads B base (v5 - call_base = B_base + 4*lane), then broadcasts
        # word63 with the standard two half-shuffles.
        e.em(I(ISUB, 17, 5, 30, 0), 4)        # v17 = B base + 4*lane
        e.em(LD(0, 8, 17, 0), 8)              # word63 = inv_scale
        e.em(SH(16, 8, 0x80, 1), 6)
        e.em(SH(27, 16, 0x80, 1), 8)
    # ---------------- quantize pass ---------------------------------------
    for b in range(K // 256):
        e.em(LD(0, 8, 28, 128 * b), 4)
        e.em(LD(1, 9, 28, 128 * b + 1), 6)
        e.em((CVT16 | 8, 0x200 | 10), 6)      # E0
        e.em(A.mov3(11, 8, 0), 2)
        shr16(e, 11, gap=2)
        e.em((CVT16 | 11, 0x200 | 11), 6)     # O0
        e.em((CVT16 | 9, 0x200 | 12), 6)      # E1
        e.em(A.mov3(13, 9, 0), 2)
        shr16(e, 13, gap=2)
        e.em((CVT16 | 13, 0x200 | 13), 6)     # O1
        e.gap(4)
        for r in (10, 11, 12, 13):
            f32op(e, 'mul', r, r, 27, gap=6)
        if fixed:
            for r in (10, 11, 12, 13):
                f32op(e, 'max', r, r, 24, gap=6)
            for r in (10, 11, 12, 13):
                f32op(e, 'min', r, r, 23, gap=6)
        for r in (10, 11, 12, 13):
            e.em(((0x07000000 | r) & 0xffffffff,
                  (0x00000200 | r) & 0xffffffff), 6)
        e.em(((0x08000000 | (11 << 11) | 10) & 0xffffffff,
               (0x00000600 | 14) & 0xffffffff), 6)   # [0,4]
        e.em(((0x42000000 | (12 << 11) | 14) & 0xffffffff,
               (0x00000600 | 15) & 0xffffffff), 6)   # [0,1,4]
        e.em(((0x22000000 | (13 << 11) | 15) & 0xffffffff,
               (0x00080600 | 14) & 0xffffffff), 6)   # [0,1,2,4]
        e.em(ST(0, 26, 14, 64 * b), 8)
    if not fixed:
        e.em(ST(0, 16, 17, 0), 8)            # own scale -> slot (or direct r=1)
        if rows_per_task > 1:
            # Per-call handshake on the L1 slot: after this call stores its
            # scale, each call waits (NOP-ish SH on a register it owns) until
            # all r slots hold non-zero values (or timeout counter), then the
            # last active call copies all r slots to the output tail.
            # Give ST time to land first.
            for _ in range(12):
                e.gap(1)
            # v15 = slot base; v16 = own slot
            add_small_const(e, 15, 0x8000)
            e.em(I(IADD, 15, 15, 31, 0), 4)
            # wait loop (unrolled): up to r+2 polls
            for _poll in range(rows_per_task + 3):
                e.em(LD(0, 14, 15, 0), 6)
                for k in range(1, rows_per_task):
                    e.em(LD(0, 11, 15, 64 * k), 8)
                    e.em(A.binop('max', 14, 14, 11, f16=False), 6)
                e.em(IC(IASHR, 14, 14, U_S3F, 0), 4)   # sign bit -> 0 or -1
                e.em(IC(IXOR, 14, 14, U_M1, 0), 4)     # all ones iff any zero
                e.em(I(IAND, 11, 14, 20, 0), 4)
                e.em(I(IOR, 14, 14, 20, 0), 4)         # keep
                # if not ready, NOP gap (loop is fixed-length, cheap)
                e.gap(2)
            # copy all r slots to out tail (only active&last call has real addr)
            for k in range(rows_per_task):
                e.em(LD(0, 14, 15, 64 * k), 8)
                e.em(ST(0, 18, 14, 64 * k), 10)
    return e.b

def patch_uregs(img, fixed_scale=None):
    img = bytearray(img)
    vals = {}
    if fixed_scale is not None:
        vals[0] = struct.unpack('<I', struct.pack('<f', 1.0 / fixed_scale))[0]
    for uidx, val in vals.items():
        pat = struct.pack('<II', 0xf0016000 + 4 * uidx, 0)
        idx = bytes(img).find(pat)
        if idx < 0:
            # U[6]/U[8]/U[9] have non-zero defaults; search reg only in cmd region
            pass
        # search pair with reg at any 4-byte aligned? cmd is 8-byte aligned
        found = False
        for off in range(0, len(img) - 8, 8):
            if struct.unpack_from('<I', img, off)[0] == 0xf0016000 + 4 * uidx:
                struct.pack_into('<I', img, off + 4, val)
                found = True
                break
        assert found, 'U%d not found in image' % uidx
    return bytes(img)

def build_kernel(K, rows_per_task, shape_or_packed, bucket_bytes, fixed=False,
                 fixed_scale=None, debug=False):
    body = build_body(K, rows_per_task, bucket_bytes, fixed=fixed, debug=debug)
    sk = A.Skeleton('bin')
    tpl = sk.words(sk.assemble(body))
    if shape_or_packed in ('bin256', 'bin512', 'bin1024'):
        import rmsnorm_gen as R
        k = R.build_kernel_big(shape_or_packed, tpl)
    else:
        k = M.build_packed_kernel_ext(packed_bucket_words(bucket_bytes), tpl)
    if fixed or True:
        k['image'] = patch_uregs(k['image'], fixed_scale if fixed else None)
    k.update(K=K, rows_per_task=rows_per_task, bucket_bytes=bucket_bytes,
             fixed=fixed, body_len=len(body), tpl_len=len(tpl))
    return k


# ===========================================================================
# C emission
# ===========================================================================
def carr(L, ctype, name, items, fmt):
    L.append("static const %s %s[%d] = {" % (ctype, name, len(items)))
    line = "    "
    for it in items:
        s = fmt(it) + ", "
        if len(line) + len(s) > 84:
            L.append(line.rstrip()); line = "    "
        line += s
    if line.strip():
        L.append(line.rstrip())
    L.append("};")

def emit_c(path):
    progs = []
    for K, shape, bb, r in CONFIGS:
        for fixed in (False, True):
            tag = "K%d_r%d_%s" % (K, r, "fix" if fixed else "dyn")
            k = build_kernel(K, r, shape, bb, fixed)
            k["tag"] = tag
            k["K"] = K
            k["rows_per_task"] = r
            k["bucket_bytes"] = bb
            k["fixed"] = 1 if fixed else 0
            progs.append(k)
    L = []
    L.append("/* Generated by kernels/own/own_quant.py -- do not edit by hand.")
    L.append(" * S600 own VPU device f16 -> dense int8 activation quantizer.")
    L.append(" * Per-row dynamic scale (absmax/127) or fixed scalar scale (inv in")
    L.append(" * B buffer word63).  Self-reversed encoding; no hbdk/x86 data. */")
    L.append('#include "s600own_quant.h"')
    L.append('#include "s600ops.h"')
    L.append('#include "s600vpu.h"')
    L.append('#include <string.h>')
    L.append('#include <stdlib.h>')
    L.append("")
    for k in progs:
        tag = k["tag"]
        carr(L, "uint8_t", "own_q_img_%s" % tag, list(k["image"]),
             lambda x: "0x%02x" % x)
        carr(L, "uint8_t", "own_q_blob_%s" % tag, list(k["blob"]),
             lambda x: "0x%02x" % x)
        L.append("static const s600_buf_desc_t own_q_bufs_%s[%d] = {" %
                 (tag, len(k["bufs"])))
        for (idx, size, usage) in k["bufs"]:
            L.append("    { %du, %du, %d }," % (idx, size, usage))
        L.append("};")
        if k["patches"]:
            L.append("static const s600_patch_t own_q_patches_%s[%d] = {" %
                     (tag, len(k["patches"])))
            for (kind, off, buf, delta) in k["patches"]:
                L.append("    { %du, %du, %d, %du }," % (kind, off, buf, delta))
            L.append("};")
        else:
            L.append("#define own_q_patches_%s NULL" % tag)
        if k["reloc"]:
            L.append("static const s600_reloc_t own_q_reloc_%s[%d] = {" %
                     (tag, len(k["reloc"])))
            for (off, kind) in k["reloc"]:
                L.append("    { %du, %du }," % (off, kind))
            L.append("};")
        else:
            L.append("#define own_q_reloc_%s NULL" % tag)
        L.append("")
    L.append("typedef struct {")
    L.append("    int K;")
    L.append("    int rows_per_task;")
    L.append("    int bucket_bytes;")
    L.append("    int fixed;")
    L.append("    const char *name;")
    L.append("    const uint8_t *image;")
    L.append("    size_t image_len;")
    L.append("    const uint8_t *blob;")
    L.append("    size_t blob_len;")
    L.append("    const s600_buf_desc_t *bufs;")
    L.append("    size_t nbufs;")
    L.append("    const s600_patch_t *patches;")
    L.append("    size_t npatches;")
    L.append("    const s600_reloc_t *reloc;")
    L.append("    size_t nreloc;")
    L.append("} own_q_prog_t;")
    L.append("")
    L.append("static const own_q_prog_t own_q_progs[] = {")
    for k in progs:
        tag = k["tag"]
        L.append('    { %d, %d, %d, %d, "%s",' %
                 (k["K"], k["rows_per_task"], k["bucket_bytes"], k["fixed"],
                  "own.quant." + tag))
        L.append("      own_q_img_%s, %du, own_q_blob_%s, %du," %
                 (tag, len(k["image"]), tag, len(k["blob"])))
        L.append("      own_q_bufs_%s, %du, own_q_patches_%s, %du, own_q_reloc_%s, %du }," %
                 (tag, len(k["bufs"]), tag, len(k["patches"]), tag,
                  len(k["reloc"])))
    L.append("};")
    L.append("")
    L.append("static const own_q_prog_t *own_q_pick(int K, int rows, int fixed)")
    L.append("{")
    L.append("    size_t i;")
    L.append("    for (i = 0; i < sizeof(own_q_progs) / sizeof(own_q_progs[0]); ++i)")
    L.append("        if (own_q_progs[i].K == K &&")
    L.append("            own_q_progs[i].rows_per_task == rows &&")
    L.append("            own_q_progs[i].fixed == (fixed ? 1 : 0))")
    L.append("            return &own_q_progs[i];")
    L.append("    return NULL;")
    L.append("}")
    L.append("")
    L.append("int s600_own_quant_make(int K, int rows_per_task, int fixed,")
    L.append("                         s600_kernel_t *out, uint8_t *img)")
    L.append("{")
    L.append("    const own_q_prog_t *p = own_q_pick(K, rows_per_task, fixed);")
    L.append("    if (!p || !out || !img) return -1;")
    L.append("    memset(img, 0, S600_VPU_IMAGE_LEN);")
    L.append("    memcpy(img, p->image, p->image_len);")
    L.append("    memset(out, 0, sizeof(*out));")
    L.append("    out->name = p->name;")
    L.append("    out->blob = p->blob;")
    L.append("    out->blob_len = p->blob_len;")
    L.append("    out->image = img;")
    L.append("    out->image_len = p->image_len;")
    L.append("    out->bufs = p->bufs;")
    L.append("    out->nbufs = p->nbufs;")
    L.append("    out->patches = p->patches;")
    L.append("    out->npatches = p->npatches;")
    L.append("    out->reloc = p->reloc;")
    L.append("    out->nreloc = p->nreloc;")
    L.append("    return 0;")
    L.append("}")
    L.append("")
    # plan helpers
    L.append("static int own_q_rows_for(int K, int maxr)")
    L.append("{")
    L.append("    int best = 0; size_t i;")
    L.append("    for (i = 0; i < sizeof(own_q_progs) / sizeof(own_q_progs[0]); ++i) {")
    L.append("        const own_q_prog_t *p = &own_q_progs[i];")
    L.append("        if (p->K != K || p->fixed) continue;")
    L.append("        if (p->rows_per_task <= maxr && p->rows_per_task > best)")
    L.append("            best = p->rows_per_task;")
    L.append("    }")
    L.append("    return best;")
    L.append("}")
    L.append("")
    L.append("static int own_q_bucket(int K, int r)")
    L.append("{")
    L.append("    const own_q_prog_t *p = own_q_pick(K, r, 0);")
    L.append("    return p ? p->bucket_bytes : 0;")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_quant_out_bytes(int M, int K)")
    L.append("{")
    L.append("    size_t b;")
    L.append("    if (M <= 0 || (K != 1024 && K != 2048 && K != 3072)) return 0;")
    L.append("    b = (size_t)own_q_bucket(K, 1);")
    L.append("    /* Dense [M*K] plus the last task's bucket tail (scale slot at")
    L.append("     * M*K for the last row). */")
    L.append("    return (size_t)M * (size_t)K + (b - (size_t)K);")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_quant_in_bytes(int M, int K)")
    L.append("{")
    L.append("    size_t b;")
    L.append("    if (M <= 0 || (K != 1024 && K != 2048 && K != 3072)) return 0;")
    L.append("    b = (size_t)own_q_bucket(K, 1);")
    L.append("    /* Last row's task reads b bytes starting at row M-1. */")
    L.append("    {")
    L.append("        size_t need = (size_t)(M - 1) * 2u * (size_t)K + b;")
    L.append("        return need > (size_t)M * 2u * (size_t)K ? need :")
    L.append("               (size_t)M * 2u * (size_t)K;")
    L.append("    }")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_quant_group_bytes(int K, int rows_per_task)")
    L.append("{")
    L.append("    return (size_t)own_q_bucket(K, rows_per_task);")
    L.append("}")
    L.append("")
    L.append("size_t s600_own_quant_scale_offset(int M, int K, int row)")
    L.append("{")
    L.append("    (void)M;")
    L.append("    if (row < 0 || (K != 1024 && K != 2048 && K != 3072))")
    L.append("        return (size_t)-1;")
    L.append("    /* r=1: task row's chunk starts at row*K; scale at +K.  With")
    L.append("     * a_scale_dev=NULL only the last row's slot survives (next task")
    L.append("     * overwrites it), i.e. at M*K. */")
    L.append("    return (size_t)row * (size_t)K + (size_t)K;")
    L.append("}")
    L.append("")
    L.append("")
    # high level runner
    L.append("int s600_own_quant_f16(s600_ctx *ctx, int M, int K, int fixed,")
    L.append("                       float fixed_scale, const void *x_dev,")
    L.append("                       void *a_i8_dev, void *a_scale_dev, double *us)")
    L.append("{")
    L.append("    uint8_t *img = NULL;")
    L.append("    s600_kernel_t k;")
    L.append("    s600_stream *st = NULL;")
    L.append("    void *bscratch = NULL;")
    L.append("    int rem = M, row0 = 0, rc = 0;")
    L.append("    double total = 0.0;")
    L.append("    if (!ctx || M <= 0 || !x_dev || !a_i8_dev) return -1;")
    L.append("    if (K != 1024 && K != 2048 && K != 3072) return -1;")
    L.append("    if (fixed && !(fixed_scale > 0.0f)) return -1;")
    L.append("    img = (uint8_t *)malloc(S600_VPU_IMAGE_LEN);")
    L.append("    if (!img) return -1;")
    L.append("    if (fixed) {")
    L.append("        bscratch = s600_mem_alloc(16384u, 0u, S600_MEM_CAT_SCRATCH);")
    L.append("        if (!bscratch) { free(img); return -1; }")
    L.append("        memset(bscratch, 0, 16384u);")
    L.append("        {")
    L.append("            float inv = 1.0f / fixed_scale;")
    L.append("            memcpy((uint8_t *)bscratch + 63u * 4u, &inv, 4u);")
    L.append("        }")
    L.append("    }")
    L.append("    if (!fixed && a_scale_dev) {")
    L.append("        st = s600_stream_create(ctx);")
    L.append("        if (!st) { rc = -1; goto out; }")
    L.append("    }")
    L.append("    while (rem > 0 && rc == 0) {")
    L.append("        int r = own_q_rows_for(K, rem);")
    L.append("        const uint8_t *xg;")
    L.append("        void *og;")
    L.append("        void *bufs[3];")
    L.append("        double ug = 0.0;")
    L.append("        if (r <= 0) { rc = -1; break; }")
    L.append("        if (s600_own_quant_make(K, r, fixed, &k, img) != 0) { rc = -1; break; }")
    L.append("        xg = (const uint8_t *)x_dev + (size_t)row0 * (size_t)K * 2u;")
    L.append("        og = (uint8_t *)a_i8_dev + (size_t)row0 * (size_t)K;")
    L.append("        bufs[0] = (void *)xg;")
    L.append("        bufs[1] = fixed ? bscratch : (void *)xg;")
    L.append("        bufs[2] = og;")
    L.append("        rc = s600_run_ext(ctx, &k, bufs, 3u, &ug);")
    L.append("        if (rc != 0) break;")
    L.append("        total += ug;")
    L.append("        if (!fixed && a_scale_dev) {")
    L.append("            s600_copy_seg_t seg;")
    L.append("            seg.dst = (uint8_t *)a_scale_dev + (size_t)row0 * 4u;")
    L.append("            seg.src = og + (size_t)K;")
    L.append("            seg.bytes = 4u;")
    L.append("            rc = s600_copy_segs_async(st, &seg, 1u);")
    L.append("            if (rc == 0) rc = s600_stream_sync(st);")
    L.append("            if (rc != 0) break;")
    L.append("        }")
    L.append("        row0 += r; rem -= r;")
    L.append("    }")
    L.append("out:")
    L.append("    if (st) s600_stream_destroy(st);")
    L.append("    if (bscratch) s600_mem_free(bscratch);")
    L.append("    free(img);")
    L.append("    if (us) *us = total;")
    L.append("    return rc;")
    L.append("}")
    L.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(L))
    return progs

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--emit-c',
                    default=os.path.normpath(os.path.join(HERE, '..', '..',
                                                          'src', 'own', 'own_quant.c')))
    a = ap.parse_args()
    ps = emit_c(a.emit_c)
    print('emitted %d quant kernels -> %s' % (len(ps), a.emit_c))
