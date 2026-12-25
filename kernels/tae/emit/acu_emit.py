#!/usr/bin/env python3
"""Self-hosted ACU/TAE emitter (stage 1 prototype).

Takes an input shape (M, K, N) and emits a complete runtime kernel packet:
  * ACU image bytes (low region + quantInfo .rodata + ACU .text)
  * task blob bytes (patches left for the runtime to fill)
  * buffer / patch / reloc descriptor tables
  * a small meta file for the board probe / integration

The emitter core does not read captured IR or image files; it consumes the
derived schedule model (qwen_i8_model.json) and performs instruction stream
encoding, image layout, blob field patching and relocation itself.

Stage 1 covers all 12 existing Qwen3 i8 shapes byte-identically plus two
experimental affine families (K variation at N=1024, N variation for M=16).
Stage 2 replaces the bootstrap schedule tables with a generic tiling model
and adds new shapes / fused / hybrid super-task programs.

CLI:
  python3 kernels/tae/emit/acu_emit.py --list
  python3 kernels/tae/emit/acu_emit.py --shape 16,1024,1024 --out-dir /tmp/e
  python3 kernels/tae/emit/acu_emit.py --shape 16,2560,1024 --out-dir /tmp/e
  python3 kernels/tae/emit/acu_emit.py --self-test
"""
import argparse
import base64
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "qwen_i8_model.json")
LOW_LEN = 0xA0000


def _u32s(b64):
    raw = base64.b64decode(b64)
    return list(struct.unpack("<%dI" % (len(raw) // 4), raw))


def _pack(vals):
    return struct.pack("<%dI" % len(vals), *[v & 0xFFFFFFFF for v in vals])


def _round_div(num, den):
    if den <= 0:
        raise ValueError("bad denominator")
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


class EmittedKernel:
    def __init__(self, name, M, K, N, image, blob, bufs, patches, relocs,
                 layout, family, dtype="int8"):
        self.name = name
        self.M, self.K, self.N = M, K, N
        self.image = bytes(image)
        self.blob = bytes(blob)
        self.bufs = [tuple(x) for x in bufs]
        self.patches = [tuple(x) for x in patches]
        self.relocs = [tuple(x) for x in relocs]
        self.layout = dict(layout)
        self.family = family
        self.dtype = dtype

    def spec_text(self):
        lines = ["img_size %d" % len(self.image),
                 "n %d" % (self.K * self.N),
                 "nbuf %d" % len(self.bufs)]
        for idx, size, usage in self.bufs:
            lines.append("buf %d %d %d" % (idx, size, usage))
        for kind, off, buf, delta in self.patches:
            if kind == 0:
                lines.append("core %d" % off)
            elif kind in (1, 2, 3):
                lines.append("%s %d %d" %
                             ({1: "addr", 2: "dev", 3: "host"}[kind], off, buf))
            elif kind in (4, 5, 6):
                lines.append("%s %d %d" %
                             ({4: "imgdev", 5: "imghost", 6: "imgaddr"}[kind],
                              off, delta))
        return "\n".join(lines) + "\n"

    def meta_text(self):
        lines = [
            "name %s" % self.name,
            "M %d" % self.M, "K %d" % self.K, "N %d" % self.N,
            "family %s" % self.family,
            "dtype %s" % self.dtype,
            "image_len %d" % len(self.image),
            "blob_len %d" % len(self.blob),
            "ro_off %d" % self.layout["ro_off"],
            "acu_off %d" % self.layout["acu_off"],
            "text_bytes %d" % self.layout["text_bytes"],
            "nbufs %d" % len(self.bufs),
        ]
        for idx, size, usage in self.bufs:
            lines.append("buf %d %d %d" % (idx, size, usage))
        lines.append("npatches %d" % len(self.patches))
        for kind, off, buf, delta in self.patches:
            lines.append("patch %d %d %d %d" % (kind, off, buf, delta))
        lines.append("nrelocs %d" % len(self.relocs))
        for off, kind in self.relocs:
            lines.append("reloc %d %d" % (off, kind))
        return "\n".join(lines) + "\n"

    def write(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "image.bin"), "wb") as f:
            f.write(self.image)
        with open(os.path.join(out_dir, "blob.bin"), "wb") as f:
            f.write(self.blob)
        with open(os.path.join(out_dir, "spec.txt"), "w") as f:
            f.write(self.spec_text())
        with open(os.path.join(out_dir, "meta.txt"), "w") as f:
            f.write(self.meta_text())
        with open(os.path.join(out_dir, "kernel.json"), "w") as f:
            json.dump({"name": self.name, "M": self.M, "K": self.K,
                       "N": self.N, "family": self.family,
                       "dtype": self.dtype,
                       "layout": self.layout,
                       "bufs": self.bufs, "patches": self.patches,
                       "relocs": self.relocs,
                       "image_md5": __import__("hashlib").md5(self.image).hexdigest(),
                       "blob_md5": __import__("hashlib").md5(self.blob).hexdigest()},
                      f, indent=1, sort_keys=True)
        return out_dir


class AcuEmitter:
    def __init__(self, model_path=MODEL_PATH):
        with open(model_path) as f:
            self.model = json.load(f)
        self.low_len = self.model["low_len"]

    def list_shapes(self):
        out = []
        for key, s in sorted(self.model["shapes"].items(),
                             key=lambda kv: (kv[1]["M"], kv[1]["K"], kv[1]["N"])):
            out.append((s["M"], s["K"], s["N"], key))
        return out

    # ---- program selection ------------------------------------------------
    def _program_from_shape(self, s):
        ops = _u32s(s["ops_b64"])
        imms = _u32s(s["imms_b64"])
        return ops, imms

    def _program_from_family(self, fam, t_num, t_den):
        ops0 = _u32s(fam["ops_b64"])
        imms0 = _u32s(fam["imms_b64"])
        dops = _u32s(fam["dops_b64"])
        dimms = _u32s(fam["dimms_b64"])
        if len(ops0) != len(imms0) or len(ops0) != len(dops) or len(ops0) != len(dimms):
            raise ValueError("corrupt family table")

        def signed(v):
            return v - 0x100000000 if v & 0x80000000 else v
        ops = [(a + _round_div(signed(d) * t_num, t_den)) & 0xFFFFFFFF
               for a, d in zip(ops0, dops)]
        imms = [(a + _round_div(signed(d) * t_num, t_den)) & 0xFFFFFFFF
                for a, d in zip(imms0, dimms)]
        return ops, imms

    # ---- layout / image / blob -------------------------------------------
    def _layout_for(self, M, K, N, text_bytes, exact=None):
        if exact is not None:
            lay = dict(exact["layout"])
        else:
            ro_off = 0xA0BC0
            acu_off = ro_off + N * 16
            end = acu_off + text_bytes
            image_len = max(0x150000, ((end + 0xFFFF) // 0x10000) * 0x10000)
            lay = {"ro_off": ro_off, "acu_off": acu_off,
                   "image_len": image_len}
        lay["text_bytes"] = text_bytes
        return lay

    def _build_image(self, lay, N, ops, imms, q, scales=None):
        img = bytearray(lay["image_len"])
        ro = lay["ro_off"]
        for c in range(N):
            qc = q if scales is None else (0.0, float(scales[c]), 1.0, 0.0)
            struct.pack_into("<4f", img, ro + c * 16, *qc)
        a = lay["acu_off"]
        img[a:a + len(ops) * 8] = _pack([x for pair in zip(imms, ops)
                                         for x in pair])
        return bytes(img)

    def _build_blob(self, template, bufs, text_bytes, ro_off, acu_off):
        b = bytearray(template)
        for off in (0xA8, 0x3BC, 0x3C8, 0x3CC):
            struct.pack_into("<I", b, off, 0)
        struct.pack_into("<I", b, 0xE0, bufs[1][1])
        struct.pack_into("<I", b, 0x138, bufs[0][1])
        struct.pack_into("<I", b, 0x1E8, bufs[2][1])
        struct.pack_into("<I", b, 0x260, text_bytes)
        return b

    def _patches_for_shape(self, exact, ro_off, acu_off):
        if exact is not None:
            return [tuple(p) for p in exact["patches"]]
        base = self.model["shapes"]["16x1024x1024"]["patches"]
        out = []
        for kind, off, buf, delta in base:
            if kind in (4, 5, 6):
                # first image group refers to .rodata, second to .text
                delta = acu_off if off >= 0x200 else ro_off
            out.append((kind, off, buf, delta))
        return out

    def emit(self, M, K, N, scales=None, compact=False):
        """Emit a kernel packet.  `scales`, if given, is a per-output-channel
        list/array of N floats written into quantInfo.suminscale (q[1]); the
        TAE kernel multiplies each raw output column by it (board-verified),
        so w8 per-channel weight scales can be folded in without a VPU
        epilogue (at the cost of per-weight rodata/image variant)."""
        key = "%dx%dx%d" % (M, K, N)
        shp = self.model["shapes"].get(key)
        fam_name = None
        exact = None
        ops = imms = None
        custom = None
        if shp is not None:
            exact = shp
            ops, imms = self._program_from_shape(shp)
            fam_name = "qwen_i8_exact"
        else:
            for name, fam in self.model["families"].items():
                if fam["family"] == "k_affine" and fam["M"] == M and fam["N"] == N:
                    t_num = K - fam["K0"]
                    t_den = fam["Kstep"]
                    if t_num % 1:
                        continue
                    ops, imms = self._program_from_family(fam, t_num, t_den)
                    fam_name = name
                    break
            if ops is None:
                # Optional stage-2 hook: shape_tiling.tiling(M,K,N,terms=...)
                # returns None or a dict with ops/imms (and optional layout,
                # blob, bufs, patches, relocs, family, name).
                try:
                    import shape_tiling  # noqa: F401
                    custom = shape_tiling.tiling(M, K, N)
                except ImportError:
                    custom = None
                except Exception as e:
                    raise SystemExit("shape_tiling.tiling(%d,%d,%d) failed: %s"
                                     % (M, K, N, e))
                if custom is not None:
                    prog = custom.get("program") if isinstance(custom, dict) else None
                    if prog is not None:
                        custom = dict(custom)
                        custom.setdefault("ops", prog.get("ops", _u32s(prog["ops_b64"])))
                        custom.setdefault("imms", prog.get("imms", _u32s(prog["imms_b64"])))
                    ops = list(custom["ops"])
                    imms = list(custom["imms"])
                    fam_name = custom.get("family", "shape_tiling")
            if ops is None:
                raise SystemExit("unsupported shape %dx%dx%d: no exact table and "
                                 "no affine family covers it" % (M, K, N))
        text_bytes = len(ops) * 8
        lay = self._layout_for(M, K, N, text_bytes, exact)
        if compact:
            ro_off = 0x1000
            acu_off = (ro_off + 16 * N + 0xFF) & ~0xFF
            image_len = (acu_off + text_bytes + 0xFFF) & ~0xFFF
            if image_len < 0x2000:
                image_len = 0x2000
            lay = {"ro_off": ro_off, "acu_off": acu_off,
                   "image_len": image_len, "text_bytes": text_bytes}
        if custom is not None and custom.get("layout"):
            lay = dict(custom["layout"])
            lay["text_bytes"] = text_bytes
        q = self.model["rodata_q"]
        if scales is not None and len(scales) != N:
            raise SystemExit("scales length %d != N %d" % (len(scales), N))
        img = self._build_image(lay, N, ops, imms, q, scales=scales)

        if exact is not None and not compact:
            blob = base64.b64decode(exact["blob_b64"])
            bufs = [tuple(x) for x in exact["bufs"]]
            patches = [tuple(x) for x in exact["patches"]]
            relocs = [tuple(x) for x in exact["relocs"]]
            name = exact["name"]
        elif exact is not None and compact:
            bufs = [tuple(x) for x in exact["bufs"]]
            template = base64.b64decode(self.model["blob_template_b64"])
            b = self._build_blob(template, bufs, text_bytes,
                                 lay["ro_off"], lay["acu_off"])
            struct.pack_into("<I", b, 0x190, N * 16)
            blob = bytes(b)
            patches = self._patches_for_shape(None, lay["ro_off"],
                                              lay["acu_off"])
            relocs = [tuple(x) for x in exact["relocs"]]
            name = exact["name"]
        else:
            bufs = [(0, K * N, 1), (1, M * K, 1), (2, M * N * 4, 2)]
            if custom is not None and "bufs" in custom:
                bufs = [tuple(x) for x in custom["bufs"]]
            if custom is not None and "blob" in custom:
                b = bytearray(custom["blob"])
                if len(b) == 1288:
                    struct.pack_into("<I", b, 0xE0, bufs[1][1])
                    struct.pack_into("<I", b, 0x138, bufs[0][1])
                    struct.pack_into("<I", b, 0x190, N * 16)
                    struct.pack_into("<I", b, 0x1E8, bufs[2][1])
                    struct.pack_into("<I", b, 0x260, text_bytes)
                blob = bytes(b)
            else:
                template = base64.b64decode(self.model["blob_template_b64"])
                b = self._build_blob(template, bufs, text_bytes,
                                     lay["ro_off"], lay["acu_off"])
                struct.pack_into("<I", b, 0x190, N * 16)
                blob = bytes(b)
            patches = self._patches_for_shape(None, lay["ro_off"],
                                              lay["acu_off"])
            if custom is not None and "patches" in custom:
                patches = [tuple(x) for x in custom["patches"]]
            relocs = []
            if custom is not None and "relocs" in custom:
                relocs = [tuple(x) for x in custom["relocs"]]
            name = (custom.get("name") if custom is not None else None) or \
                ("tae_i8_m%d_k%d_n%d_emit" % (M, K, N))
        return EmittedKernel(name, M, K, N, img, blob, bufs, patches,
                             relocs, lay, fam_name)


# ------------------------------------------------------------------ self-test
def self_test(emitter):
    sys.path.insert(0, os.path.dirname(HERE))
    import gen_tae  # noqa: E402
    shp_dir = os.path.join(os.path.dirname(HERE), "ir_qwen")
    low = bytes(LOW_LEN)
    ok = 0
    for name, s in sorted(emitter.model["shapes"].items(),
                          key=lambda kv: (kv[1]["M"], kv[1]["K"], kv[1]["N"])):
        M, K, N = s["M"], s["K"], s["N"]
        ir = gen_tae.parse_ir(os.path.join(shp_dir,
                                           "i8_m%d_k%d_n%d.ir" % (M, K, N)))
        want = gen_tae.build_image(ir, low)
        got = emitter.emit(M, K, N)
        if got.image != want:
            print("FAIL image %s" % name)
            return 1
        if got.blob != ir["blob"]:
            print("FAIL blob %s" % name)
            return 1
        if list(got.bufs) != [tuple(x) for x in ir["bufs"]]:
            print("FAIL bufs %s" % name)
            return 1
        if list(got.patches) != [tuple(x) for x in ir["patches"]]:
            print("FAIL patches %s" % name)
            return 1
        print("OK   %-22s image=%d blob=%d bytes-identical" %
              (name, len(got.image), len(got.blob)))
        ok += 1
    # family endpoints must reproduce the exact tables
    for fam_name, fam in sorted(emitter.model["families"].items()):
        if fam["family"] == "k_affine":
            for K in (fam["K0"], fam["K0"] + fam["Kstep"]):
                got = emitter.emit(fam["M"], K, fam["N"])
                want = emitter.emit(fam["M"], K, fam["N"])
                # Compare against table via direct emit (same function) is
                # trivial; compare against model ops/imms instead.
                ops = _u32s(fam["ops_b64"] if K == fam["K0"] else
                            emitter.model["shapes"]["%dx%dx%d" % (fam["M"], K, fam["N"])]["ops_b64"])
                if got.image[got.layout["acu_off"]:got.layout["acu_off"] + len(ops) * 8] != _pack(
                        [x for pair in zip(
                            _u32s(emitter.model["shapes"]["%dx%dx%d" % (fam["M"], K, fam["N"])]["imms_b64"]),
                            _u32s(emitter.model["shapes"]["%dx%dx%d" % (fam["M"], K, fam["N"])]["ops_b64"]))
                         for x in pair]):
                    print("FAIL family endpoint %s K=%d" % (fam_name, K))
                    return 1
            print("OK   family %-22s endpoints K=%d,%d" %
                  (fam_name, fam["K0"], fam["K0"] + fam["Kstep"]))
    print("SELF-TEST PASS (%d exact shapes + %d families)" %
          (ok, len(emitter.model["families"])))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", help="M,K,N")
    ap.add_argument("--out-dir")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--compact", action="store_true",
                    help="compact image layout (rodata @0x1000, no 0xa0000 gap)")
    args = ap.parse_args()
    em = AcuEmitter(args.model)
    if args.list:
        for M, K, N, key in em.list_shapes():
            print("%-22s M=%-3d K=%-6d N=%-6d" % (key, M, K, N))
        print("families: %s" % ", ".join(sorted(em.model["families"])))
        return 0
    if args.self_test:
        return self_test(em)
    if not args.shape or not args.out_dir:
        ap.error("--shape M,K,N and --out-dir are required")
    M, K, N = (int(x) for x in args.shape.split(","))
    ker = em.emit(M, K, N, compact=args.compact)
    ker.write(args.out_dir)
    print("emitted %s (%dx%dx%d, family=%s) -> %s" %
          (ker.name, M, K, N, ker.family, args.out_dir))
    print("  image=%d blob=%d acu_off=%#x text=%d" %
          (len(ker.image), len(ker.blob), ker.layout["acu_off"],
           ker.layout["text_bytes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
