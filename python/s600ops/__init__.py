"""s600ops — ctypes binding to libs600ops (board-native, no hbdk/hbm).

The C library never reads files.  This Python layer only reads files in the
convenience constructors (``Kernel.from_files``) and parses the textual patch
spec, then hands raw bytes to the runtime.

Typical use::

    import s600ops

    k = s600ops.Kernel.from_files(
        "/tmp/cap_before.bin", "/tmp/cap_img.bin", "/tmp/cap_spec.txt")
    out, t_us = s600ops.run(k, [in0_bytes, in1_bytes], out_size=4096)
    out, avg_us = s600ops.bench(k, [in0_bytes, in1_bytes], out_size=4096,
                                iters=200)
    s600ops.close()

or with an explicit context::

    with s600ops.open() as ctx:
        out, t_us = ctx.run(k, [in0_bytes, in1_bytes], out_size=4096)
"""

import ctypes
import os
from pathlib import Path

__all__ = [
    "S600Error",
    "BufDesc",
    "PatchDesc",
    "RelocDesc",
    "KernelStruct",
    "CacheStats",
    "Kernel",
    "Context",
    "open",
    "close",
    "reset",
    "run",
    "bench",
    "parse_spec",
]

# ---------------------------------------------------------------------------
# C ABI mirrors (include/s600ops.h)
# ---------------------------------------------------------------------------

S600_USAGE_IN = 1
S600_USAGE_OUT = 2
S600_USAGE_WORKSPACE = 4

S600_PATCH_CORE = 0
S600_PATCH_ADDR = 1
S600_PATCH_DEV = 2
S600_PATCH_HOST = 3
S600_PATCH_IMGDEV = 4
S600_PATCH_IMGHOST = 5
S600_PATCH_IMGADDR = 6


class BufDesc(ctypes.Structure):
    _fields_ = [
        ("idx", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
        ("usage", ctypes.c_int),
    ]


class PatchDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("off", ctypes.c_uint32),
        ("buf", ctypes.c_int32),
        ("delta", ctypes.c_uint64),
    ]


class RelocDesc(ctypes.Structure):
    _fields_ = [
        ("off", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
    ]


class KernelStruct(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("blob", ctypes.POINTER(ctypes.c_uint8)),
        ("blob_len", ctypes.c_size_t),
        ("image", ctypes.POINTER(ctypes.c_uint8)),
        ("image_len", ctypes.c_size_t),
        ("bufs", ctypes.POINTER(BufDesc)),
        ("nbufs", ctypes.c_size_t),
        ("patches", ctypes.POINTER(PatchDesc)),
        ("npatches", ctypes.c_size_t),
        ("reloc", ctypes.POINTER(RelocDesc)),
        ("nreloc", ctypes.c_size_t),
    ]


class CacheStats(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("builds", ctypes.c_uint64),
        ("binding_builds", ctypes.c_uint64),
        ("rebinds", ctypes.c_uint64),
        ("task_evictions", ctypes.c_uint64),
        ("ntasks", ctypes.c_uint64),
        ("nsessions", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# library loading
# ---------------------------------------------------------------------------

_lib_cache = {}


def _lib_candidates():
    env = os.environ.get("S600OPS_LIB")
    if env:
        yield Path(env)
    here = Path(__file__).resolve()
    # <repo>/python/s600ops/__init__.py -> <repo>/libs600ops.so
    yield here.parents[2] / "libs600ops.so"
    yield here.parents[1] / "libs600ops.so"
    yield Path.cwd() / "libs600ops.so"
    yield Path("libs600ops.so")


def _load_lib(path=None):
    global _lib_cache
    if path is not None:
        key = str(Path(path).resolve())
        if key in _lib_cache:
            return _lib_cache[key]
        cands = [Path(path)]
    else:
        cands = list(_lib_candidates())
    for cand in cands:
        if not cand.is_file():
            continue
        key = str(cand.resolve())
        lib = _lib_cache.get(key)
        if lib is None:
            lib = ctypes.CDLL(key)
            lib.s600_open.argtypes = []
            lib.s600_open.restype = ctypes.c_void_p
            lib.s600_close.argtypes = [ctypes.c_void_p]
            lib.s600_close.restype = None
            lib.s600_reset.argtypes = [ctypes.c_void_p]
            lib.s600_reset.restype = None
            lib.s600_run.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(KernelStruct),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.s600_run.restype = ctypes.c_int
            lib.s600_bench.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(KernelStruct),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.s600_bench.restype = ctypes.c_int
            lib.s600_run_ext.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(KernelStruct),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.s600_run_ext.restype = ctypes.c_int
            lib.s600_run_ext_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(KernelStruct),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.s600_run_ext_ex.restype = ctypes.c_int
            lib.s600_get_cache_stats.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(CacheStats),
            ]
            lib.s600_get_cache_stats.restype = ctypes.c_int
            _lib_cache[key] = lib
        return lib
    raise OSError(
        "cannot find libs600ops.so (set S600OPS_LIB or build it with `make`; "
        "searched: %s)"
        % ", ".join(str(c) for c in _lib_candidates())
    )


class S600Error(RuntimeError):
    """Raised when the C runtime returns a non-zero status."""


# ---------------------------------------------------------------------------
# spec parsing (same grammar as the research repo's spec/mk_run.cpp)
# ---------------------------------------------------------------------------

def parse_spec(spec):
    """Parse spec text into (bufs, patches, meta).

    bufs:    list of (idx, size, usage)
    patches: list of (kind, off, buf, delta)
    meta:    dict with img_size / n / nbuf
    """
    if isinstance(spec, bytes):
        spec = spec.decode("utf-8")
    toks = spec.split()
    bufs = []
    patches = []
    meta = {"img_size": 0, "n": 0, "nbuf": 0}
    i = 0
    ntok = len(toks)

    def need(k):
        if i + k > ntok:
            raise ValueError("malformed spec: truncated near token %d" % i)

    while i < ntok:
        key = toks[i]
        i += 1
        if key in ("img_size", "n", "nbuf"):
            need(1)
            meta[key] = int(toks[i])
            i += 1
        elif key == "buf":
            need(3)
            bufs.append((int(toks[i]), int(toks[i + 1]), int(toks[i + 2])))
            i += 3
        elif key == "core":
            need(1)
            patches.append((S600_PATCH_CORE, int(toks[i]), 0, 0))
            i += 1
        elif key in ("addr", "dev", "host"):
            need(2)
            kind = {
                "addr": S600_PATCH_ADDR,
                "dev": S600_PATCH_DEV,
                "host": S600_PATCH_HOST,
            }[key]
            patches.append((kind, int(toks[i]), int(toks[i + 1]), 0))
            i += 2
        elif key in ("imgdev", "imghost", "imgaddr"):
            need(2)
            kind = {"imgdev": S600_PATCH_IMGDEV, "imghost": S600_PATCH_IMGHOST, "imgaddr": S600_PATCH_IMGADDR}[key]
            patches.append((kind, int(toks[i]), 0, int(toks[i + 1])))
            i += 2
        else:
            # unknown keyword: skip two tokens, like mk_run.cpp
            i += 2
    return bufs, patches, meta


# ---------------------------------------------------------------------------
# Kernel wrapper
# ---------------------------------------------------------------------------

def _u8_array(data):
    if data is None:
        return None
    data = bytes(data)
    if not data:
        return None
    return (ctypes.c_uint8 * len(data)).from_buffer_copy(data)


def _u8_ptr(arr):
    if arr is None:
        return None
    return ctypes.cast(arr, ctypes.POINTER(ctypes.c_uint8))


class Kernel:
    """Owns the byte buffers backing an ``s600_kernel_t``.

    ``blob`` and ``image`` are copied into ctypes arrays so the C runtime can
    use them for the whole lifetime of this object.  The C runtime itself
    deep-copies the blob and never modifies these buffers.
    """

    def __init__(self, blob, image=b"", bufs=(), patches=(), name="kernel"):
        blob = bytes(blob)
        image = bytes(image)
        self.name = str(name)

        self._blob_arr = _u8_array(blob)
        self._image_arr = _u8_array(image)
        self._name_buf = self.name.encode("utf-8")

        self._bufs_arr = None
        if bufs:
            descs = [
                BufDesc(int(b[0]), int(b[1]), int(b[2]))
                if not isinstance(b, BufDesc)
                else b
                for b in bufs
            ]
            self._bufs_arr = (BufDesc * len(descs))(*descs)

        self._patches_arr = None
        if patches:
            descs = [
                PatchDesc(int(p[0]), int(p[1]), int(p[2]), int(p[3]))
                if not isinstance(p, PatchDesc)
                else p
                for p in patches
            ]
            self._patches_arr = (PatchDesc * len(descs))(*descs)

        self.struct = KernelStruct(
            self._name_buf,
            _u8_ptr(self._blob_arr),
            len(blob),
            _u8_ptr(self._image_arr),
            len(image),
            self._bufs_arr if self._bufs_arr is not None else None,
            len(bufs),
            self._patches_arr if self._patches_arr is not None else None,
            len(patches),
            None,
            0,
        )

    @classmethod
    def from_spec(cls, blob, image, spec, name="kernel"):
        """Build a kernel from raw blob/image bytes plus a textual spec."""
        bufs, patches, meta = parse_spec(spec)
        image = bytes(image)
        img_size = meta.get("img_size", 0)
        if img_size:
            if len(image) < img_size:
                raise ValueError(
                    "image is %d bytes, spec says img_size=%d"
                    % (len(image), img_size)
                )
            image = image[:img_size]
        return cls(blob, image, bufs, patches, name=name)

    @classmethod
    def from_files(cls, blob_path, image_path, spec_path, name=None):
        """Read blob/image/spec from disk and build a kernel."""
        blob = Path(blob_path).read_bytes()
        image = Path(image_path).read_bytes()
        spec = Path(spec_path).read_text()
        if name is None:
            name = Path(blob_path).stem
        return cls.from_spec(blob, image, spec, name=name)

    def input_count(self):
        return sum(1 for b in self.struct.bufs[: self.struct.nbufs]
                   if b.usage == S600_USAGE_IN) if self.struct.nbufs else 0

    def output_size(self):
        descs = self.struct.bufs[: self.struct.nbufs] if self.struct.nbufs else []
        for b in sorted(descs, key=lambda d: d.idx):
            if b.usage == S600_USAGE_OUT:
                return int(b.size)
        return 0


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

class Context:
    """Handle for ``s600_open`` / ``s600_close``."""

    def __init__(self, lib=None):
        self._lib = _load_lib(lib) if lib is not None else _load_lib()
        self._ctx = self._lib.s600_open()
        if not self._ctx:
            raise S600Error("s600_open failed")

    def _require(self):
        if not self._ctx:
            raise S600Error("context is closed")
        return self._ctx

    def close(self):
        ctx, self._ctx = self._ctx, None
        if ctx:
            self._lib.s600_close(ctx)

    def reset(self):
        """Drop the cached task/image/buffers (the BPU core stays open)."""
        self._lib.s600_reset(self._require())

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _prepare_inputs(inputs):
        arrays = []
        ptrs = []
        for x in inputs:
            if x is None:
                arr = None
            else:
                b = bytes(x)
                arr = ctypes.create_string_buffer(b, len(b)) if b else None
            arrays.append(arr)
            ptrs.append(ctypes.cast(arr, ctypes.c_void_p) if arr is not None else None)
        if arrays:
            ptr_arr = (ctypes.c_void_p * len(arrays))(*ptrs)
        else:
            ptr_arr = None
        return arrays, ptr_arr

    def run(self, kernel, inputs, out_size):
        """Run once. Returns (output_bytes, time_us)."""
        return self._exec(kernel, inputs, out_size, 1, False)

    def bench(self, kernel, inputs, out_size, iters=100):
        """Run ``iters`` times on one task. Returns (output_bytes, avg_us)."""
        if iters < 1:
            raise ValueError("iters must be >= 1")
        return self._exec(kernel, inputs, out_size, int(iters), True)

    def run_ext(self, kernel, bufs):
        """Zero-copy run on caller-provided BPU buffer addresses.

        ``bufs`` is a sequence indexed by buffer idx (ints or ctypes
        pointers).  Returns the ``time_us`` reported by the runtime.
        """
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be an s600ops.Kernel")
        ctx = self._require()
        addrs = []
        for b in bufs:
            if b is None:
                addrs.append(None)
            elif isinstance(b, int):
                addrs.append(b)
            else:
                try:
                    addrs.append(ctypes.cast(b, ctypes.c_void_p).value)
                except Exception:
                    addrs.append(int(b))
        if addrs:
            bufs_arr = (ctypes.c_void_p * len(addrs))(*addrs)
        else:
            bufs_arr = None
        t = ctypes.c_double(0.0)
        rc = self._lib.s600_run_ext(
            ctx,
            ctypes.byref(kernel.struct),
            bufs_arr,
            len(addrs),
            ctypes.byref(t),
        )
        if rc != 0:
            raise S600Error("s600_run_ext failed (rc=%d)" % rc)
        return float(t.value)

    def run_ext_ex(self, kernel, bufs, clean_mask, invalidate_mask):
        """Zero-copy run with explicit CLEAN / INVALIDATE bitmasks.

        ``bufs`` is a sequence indexed by buffer idx.  Returns time_us.
        """
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be an s600ops.Kernel")
        ctx = self._require()
        addrs = []
        for b in bufs:
            if b is None:
                addrs.append(None)
            elif isinstance(b, int):
                addrs.append(b)
            else:
                try:
                    addrs.append(ctypes.cast(b, ctypes.c_void_p).value)
                except Exception:
                    addrs.append(int(b))
        if addrs:
            bufs_arr = (ctypes.c_void_p * len(addrs))(*addrs)
        else:
            bufs_arr = None
        t = ctypes.c_double(0.0)
        rc = self._lib.s600_run_ext_ex(
            ctx,
            ctypes.byref(kernel.struct),
            bufs_arr,
            len(addrs),
            ctypes.c_uint64(int(clean_mask)),
            ctypes.c_uint64(int(invalidate_mask)),
            ctypes.byref(t),
        )
        if rc != 0:
            raise S600Error("s600_run_ext_ex failed (rc=%d)" % rc)
        return float(t.value)

    def cache_stats(self):
        """Return cache counters as a dict (cumulative since s600_open)."""
        ctx = self._require()
        st = CacheStats()
        rc = self._lib.s600_get_cache_stats(ctx, ctypes.byref(st))
        if rc != 0:
            raise S600Error("s600_get_cache_stats failed (rc=%d)" % rc)
        return {
            "hits": int(st.hits),
            "misses": int(st.misses),
            "evictions": int(st.evictions),
            "rebinds": int(st.rebinds),
            "task_evictions": int(st.task_evictions),
            "ntasks": int(st.ntasks),
            "builds": int(st.builds),
            "binding_builds": int(st.binding_builds),
            "nsessions": int(st.nsessions),
        }

    def _exec(self, kernel, inputs, out_size, iters, is_bench):
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must be an s600ops.Kernel")
        ctx = self._require()
        out_size = int(out_size)
        if out_size < 0:
            raise ValueError("out_size must be >= 0")

        keep, in_ptrs = self._prepare_inputs(list(inputs))
        if out_size:
            outbuf = ctypes.create_string_buffer(out_size)
            out_ptr = ctypes.cast(outbuf, ctypes.c_void_p)
        else:
            outbuf = None
            out_ptr = None

        t = ctypes.c_double(0.0)
        if is_bench:
            rc = self._lib.s600_bench(
                ctx,
                ctypes.byref(kernel.struct),
                in_ptrs,
                len(keep),
                out_ptr,
                out_size,
                iters,
                ctypes.byref(t),
            )
        else:
            rc = self._lib.s600_run(
                ctx,
                ctypes.byref(kernel.struct),
                in_ptrs,
                len(keep),
                out_ptr,
                out_size,
                ctypes.byref(t),
            )
        # keep input buffers alive until after the call
        del keep
        if rc != 0:
            fn = "s600_bench" if is_bench else "s600_run"
            raise S600Error("%s failed (rc=%d)" % (fn, rc))
        data = outbuf.raw[:out_size] if outbuf is not None else b""
        return data, float(t.value)


# ---------------------------------------------------------------------------
# module-level convenience API (default context)
# ---------------------------------------------------------------------------

_default_ctx = None


def open(lib=None):  # noqa: A001 - intentionally mirrors the C API name
    """Open a runtime context and make it the module default."""
    global _default_ctx
    ctx = Context(lib=lib)
    _default_ctx = ctx
    return ctx


def close():
    """Close the module default context (no-op if none)."""
    global _default_ctx
    ctx, _default_ctx = _default_ctx, None
    if ctx is not None:
        ctx.close()


def reset():
    """Drop the cached task/buffers of the module default context."""
    if _default_ctx is not None and _default_ctx._ctx is not None:
        _default_ctx.reset()


def _get_default():
    global _default_ctx
    if _default_ctx is None or _default_ctx._ctx is None:
        _default_ctx = Context()
    return _default_ctx


def run(kernel, inputs, out_size):
    """Run once using the default context. Returns (output_bytes, time_us)."""
    return _get_default().run(kernel, inputs, out_size)


def bench(kernel, inputs, out_size, iters=100):
    """Benchmark using the default context. Returns (output_bytes, avg_us)."""
    return _get_default().bench(kernel, inputs, out_size, iters=iters)
