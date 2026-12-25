# Device argmax (`own_argmax`) — final

Status: **accepted**.  Code: `include/s600own_argmax.h`,
`kernels/own/own_argmax.py`, `src/own/own_argmax.c`,
`tests/test_own_argmax.c`.  Earlier ISA notes and the failed first
prototype are kept in `REPORT_EMBED_ARGMAX.md` for history.

## API

```c
s600_argmax *am;
s600_own_argmax_create(ctx, vocab, &am);
s600_own_argmax_f16(am, logits_dev, vocab, token_dev, &tok, &us);
s600_own_argmax_destroy(am);
```

- `logits_dev`: contiguous f16 in device memory, exactly `vocab * 2` bytes
  read (partial tail uses a padded scratch copy; masked with -inf).
- `token_dev`: device int32; the host only reads the final 4 bytes.
- Semantics: first maximum; ties keep the smallest index; NaN compares
  larger than +inf (first NaN wins); -inf is the minimum; -0.0 == +0.0.
- 1 <= vocab <= 262144; same vocab for the lifetime of the handle.

## Pipeline (no cross-call state, no L1 scratch, no host reduction)

1. **scan**: up to 6 VPU tasks on packed `binary.mul` buckets (window
   <= 49152 f16 = 96 KiB).  Each ACU call processes one 1 KiB chunk
   (512 f16 = 4 x 64-word vectors) and stores a monotonic packed score
   `(key16 << 9) | (511 - local)` at that chunk's output word0 (1 KiB
   stride).  The per-chunk key is a monotonic mapping of the f16 bits
   (`h ^ sign-extend(sign)`), so NaN sorts above +inf and -0.0 equals
   +0.0.
2. **copy** (`s600_copy_segs_async`, <=2 jobs): optional tail-pad copy
   when `n` is not a multiple of the window, then compact the chunk
   scores (4 B each) into a dense array.
3. **combine**: one VPU task (bin512, 2 calls): global max key and the
   smallest token index among chunks with that key; out word0 = token.

Total: <= 7 VPU tasks (1 for n<=4096, 2 for n<=49152, 4 for 151936,
7 for 262144) + up to 2 copy jobs per call.

## Board results (`test_own_argmax`, clean HEAD + files)

```
vocab=17     wall avg 342.8us best 336.5us  tasks<=7 copies=2  ALL OK
vocab=1000   wall avg 346.0us best 333.3us  tasks<=7 copies=2  ALL OK
vocab=151936 wall avg 1010.0us best 1000.6us tasks<=7 copies=2 ALL OK
```

Covers random / tie / all-equal / all-neginf / inf-last / inf-tie /
pnan / nnan / nan-first / negzero / first / last / boundary and timing
cases for each vocab.  Phase breakdown for 151936 (4 scan calls):
~4x165us scan + ~170us copy + ~162us combine.

## Known limits / future work

- For 151936 the ~1.01ms wall consists of 4 scan tasks + combine; a
  larger scan bucket or head-fused combine would be needed for the
  decode 19ms budget (~0.3ms).  The single-task scan floor is ~160us
  (per-task fixed cost).
- f16 logits only (matches the pipeline); f32 would need a cast.
