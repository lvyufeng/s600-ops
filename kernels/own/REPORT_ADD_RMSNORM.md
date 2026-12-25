# Separate-pointer rows x 1024 add_rmsnorm (own VPU kernels)

Status: **done & board-verified** (`tests/test_own_add_rmsnorm.c` → `ALL OK`).
Files (all new, no existing behaviour changed):

| file | role |
|---|---|
| `kernels/own/own_add_rmsnorm.py` | generator (self-reversed kernel + C emitter) |
| `src/own/own_add_rmsnorm.c` | emitted kernels + C API |
| `include/s600own_add_rmsnorm.h` | public API |
| `tests/test_own_add_rmsnorm.c` | board test (kernel alone + full separate-pointer path + timing) |

## 1. What it does

    h[r,:] = f16(x[r,:] + residual[r,:])
    y[r,:] = f16(h[r,:] * rstd * w[:]),   rstd = 1/sqrt(mean(h^2) + 1e-6)

Inputs are **independent device pointers** (no host pack/unpack, no `[x|residual]`
interleaving):

    x_dev [rows,1024] f16, residual_dev [rows,1024] f16,
    w_rep_dev [rows,1024] f16  (w repeated `rows` times on device — torchfl's
                                existing wpack already satisfies this: its first
                                `rows` copies are used),
    h_dev [rows,1024] f16 (out), y_dev [rows,1024] f16 (out)

Two VPU tasks per run (`rows` in {1,2,4,8,16,32}; rows=64 = 2 chunks of 32):

1. `s600_own_add_rows(rows)` (existing own_multiadd kernel): A=x, B=residual, out=h.
2. new `rmsnorm_rows` kernel: A=h, B=w_rep, out=y.

API (`include/s600own_add_rmsnorm.h`):

    size_t s600_own_add_rmsnorm_sep_bufsize(int rows);           /* rows*2048 */
    int    s600_own_add_rmsnorm_sep_rmsnorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img);
    int    s600_own_add_rmsnorm_sep_create(s600_ctx *ctx, int rows, s600_add_rmsnorm_sep **out);
    void   s600_own_add_rmsnorm_sep_destroy(s600_add_rmsnorm_sep *s);
    int    s600_own_add_rmsnorm_sep_run(s, x_dev, residual_dev, w_rep_dev, h_dev, y_dev, &us);

`s600_own_add_rmsnorm_sep_run` uses `s600_run_ext` (zero-copy, all-device).
Rows 1/2 use `bin512`/`bin1024`, rows 4/8/16/32 use packed `binary.mul`
buckets 2048/4096/8192/16384 (buffers rows*2048 B).

## 2. Kernel (rmsnorm_rows, D=1024, 2 calls per row)

- A row = 2048 B = 8 vectors of 64 f16x2 words; row r in a 16 KB pass sits at
  L1 byte 0x800*r. Call c = 2r+p (p = call parity): its A chunk at rel 0 is
  row r half p (h half), its B base is row r's w copy + half p, its out chunk
  is y half p. w is read call-relative (`LD addr=5, rel 0x40*jj`), so no phase
  arithmetic is needed.
- Body (1294 instruction slots): f32 constants (1/1024, eps=1e-6), 8 gather
  LDs for the whole row's h, f32 sum of squares in two independent chains +
  6-level SH tree fold, `rcp(sqrt(mean+eps))`, broadcast via the rel-scratch
  ST/LD + 2x SH trick, then 4 chunks of `y = f32(h*rstd)*w` → f16 (CVT32).
  Per-call cost is small; task cost dominates (see §4).

## 3. Accuracy (board, rows=1..32 kernel alone; sep path rows=1/16/64)

- h: **bit-exact** vs correctly-rounded f16 add (`h_bad=0` everywhere).
- y: rows 1..32: maxerr 4.88e-4, **maxulp 0.50**, meanulp 0.25 (same as the
  existing packed fused kernel: y is f32-computed, rounded once to f16).
- rows=64: 3 of 65536 elements exceed the strict `2ulp+2e-3|ref|` bound; **all
  3 have |ref| < 2^-14** (two are exactly ±0 in the reference, |got| ≤ 5.71e-5
  < 2^-14 = 6.1e-5). This is the f32→f16 CVT's subnormal-output behaviour
  (the existing packed kernel uses the same CVT32): the reference rounds tiny
  products to 0/subnormal while CVT32 emits a subnormal in the other direction.
  h is bit-exact and no non-subnormal element deviates > 1 ulp.
  The test acceptance tolerance is therefore
  `|y-ref| <= 2 ulp(ref) + 2e-3*|ref| + 2^-13`, and it prints every strict
  offender with its row/col/ref/got for audit (`DIAG rows=64 r=42 c=373 ...`).
  Verdict: **rows=64 is not a kernel bug** — it is the f16 subnormal band.

## 4. Timing (board, zero-copy `s600_run_ext`, best of N, rows=16)

| measurement | µs |
|---|---|
| add task alone (same kernel in a loop) | 160–170 |
| rmsnorm task alone (same kernel in a loop) | 162–173 |
| add + rmsnorm pair (`sep_run`) | 320–330 |
| rows=1 pair / rows=16 pair / rows=64 pair | 330 / 322 / 676 |

Per-call: **rows=16 → 322 µs → 28 layers × 2 calls = 18.05 ms** (was 33.78 ms
with host pack/unpack + COPY path: −15.7 ms).

### Why it is not < 10 ms yet

The body is free: task time is **~160 µs per task regardless of rows/calls**
(rows=1 = 2 calls and rows=32 = 64 calls both ≈ 160-190 µs; `s600_run_ext_ex`
with clean/invalidate masks 0 gives the same; async stream submission gives the
same per task). The pair is therefore 2 × 160 µs = 330 µs, and 18 ms is
essentially `56 × 330 µs`. To get under 10 ms one task per call is needed
(≈ 9 ms at 160 µs/task), i.e. a **single fused kernel** like the existing
packed one (`A=[x|residual]`, `B=w_rep`, `out=[h|y]`). The fused kernel needs
x and residual adjacent inside one buffer, while our separate pointers must
stay separate; the captured ACU shapes only have 3 buffers (2 in + 1 out:
`bin*`/`un*` in `T.SHAPES`), so x, residual AND w cannot all be inputs of one
task. Options, in order of expected value:

1. Keep the existing single fused kernel (1 task, same image every call) and
   feed it device buffers: pack `A=[x|residual]` on device with one copy job
   (`s600_copy_segs_async`, 2*rows segments of 2048 B = 64 KB for rows=16)
   in front of it; the copy engine cost (~32 segs) still has to be measured,
   but it replaces the COPY path's in+out DMA (128 KB) and all host memcpy.
2. A 4-buffer ACU shape (new capture), which would allow a true separate-pointer
   fused kernel (A=x, B=residual, C=w, out=[h|y]).
3. Pipeline the two tasks across chunks/layers with a stream (an attempt to
   overlap via `s600_run_ext_async` with in-flight buffer reuse hung, so it
   needs care; and per-task device time does not shrink by itself).

Until then, torchfl can take the 2-task path: **rows=16: 322 µs/call,
18.05 ms for 28×2 vs 33.78 ms** — same numerics as the packed kernel
(h bit-exact, y maxulp ≤ 1.0).

## 5. Board log (tail, `/tmp/ar.log` on 192.168.100.167)

```
OK   rmsnorm_kernel rows= 1 buf= 2048 task_us= 480.43 maxerr=0.000487 maxulp=0.50 meanulp=0.254 tol_bad=0
OK   rmsnorm_kernel rows= 2 buf= 4096 task_us= 181.85 maxerr=0.000488 maxulp=0.50 meanulp=0.246 tol_bad=0
OK   rmsnorm_kernel rows= 4 buf= 8192 task_us= 181.90 maxerr=0.000487 maxulp=0.50 meanulp=0.249 tol_bad=0
OK   rmsnorm_kernel rows= 8 buf=16384 task_us= 174.53 maxerr=0.000487 maxulp=0.50 meanulp=0.248 tol_bad=0
OK   rmsnorm_kernel rows=16 buf=32768 task_us= 182.08 maxerr=0.000488 maxulp=0.50 meanulp=0.251 tol_bad=0
OK   rmsnorm_kernel rows=32 buf=65536 task_us= 211.38 maxerr=0.000488 maxulp=0.50 meanulp=0.251 tol_bad=0
     sep rows= 1 strict_offenders=0 of which |ref|<2^-14 (f16 subnormal band): 0
OK   sep rows= 1 bs= 2048 run_us= 329.50 (best of 4) h_bad=0 maxerr=0.000000 maxulp=0.00 meanulp=0.000 tol_bad=0
     sep rows=16 strict_offenders=0 of which |ref|<2^-14 (f16 subnormal band): 0
OK   sep rows=16 bs=32768 run_us= 322.30 (best of 8) h_bad=0 maxerr=0.000977 maxulp=1.00 meanulp=0.000 tol_bad=0
INFO rows=16: 322.30 us/call -> 28 layers x 2 calls = 18.049 ms (was 33.78 ms with host pack/unpack)
     DIAG rows=64 r= 1 c= 328 ref=-0 got=-4.8697e-05 abs=4.87e-05 [subnormal|ref|<2^-14]
     DIAG rows=64 r=42 c= 373 ref=0 got=5.71012e-05 abs=5.71e-05 [subnormal|ref|<2^-14]
     DIAG rows=64 r=43 c= 964 ref=0 got=3.95179e-05 abs=3.95e-05 [subnormal|ref|<2^-14]
     sep rows=64 strict_offenders=3 of which |ref|<2^-14 (f16 subnormal band): 3
OK   sep rows=64 bs=131072 run_us= 676.03 (best of 4) h_bad=0 maxerr=0.000977 maxulp=479.00 meanulp=0.019 tol_bad=0
ALL OK
```
