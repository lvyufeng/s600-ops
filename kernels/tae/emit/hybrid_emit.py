#!/usr/bin/env python3
"""Self-hosted hybrid ACU+VPU image emitter (stage 1: reproduce mm*_si8).

`HybridEmitter` emits the full "five-piece" runtime packet:
  * image (shared_low + quantInfo/const + ACU .text + VPU task commands +
    VPU templates)
  * blob + bufs + patches
  * relocs for both ACU text and VPU task-command token words
    (@VCMD4/@VTEXT4 -> kind 0, @VTEXT8 -> kind 1)
and can reproduce the captured mm32/mm64/mm128 si8 images byte-for-byte.

For super-tasks the instruction/token tables are symbolic: every image-relative
token carries (kind, target_off), so the emitter can shift VPU sections and
rewrite relocs when sections are composed at new addresses (see
`relocate_tokens` in `emit`).
"""
import argparse
import base64
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from acu_emit import EmittedKernel  # noqa: E402

MODEL_PATH = os.path.join(HERE, "hybrid_model.json")
LOW_LZ4 = os.path.join(os.path.dirname(HERE), "shared_low.lz4")
LOW_LEN = 0xA0000
LOW_UNUSED_HEAD = 0x7000


def lz4_decompress(src, dlen):
    ip = op = 0
    out = bytearray(dlen)
    n = len(src)
    while ip < n:
        token = src[ip]
        ip += 1
        ll = token >> 4
        if ll == 15:
            while True:
                b = src[ip]
                ip += 1
                ll += b
                if b != 255:
                    break
        out[op:op + ll] = src[ip:ip + ll]
        ip += ll
        op += ll
        if ip >= n:
            break
        off = src[ip] | (src[ip + 1] << 8)
        ip += 2
        assert 0 < off <= op
        ml = (token & 15) + 4
        if (token & 15) == 15:
            while True:
                b = src[ip]
                ip += 1
                ml += b
                if b != 255:
                    break
        for i in range(ml):
            out[op + i] = out[op - off + i]
        op += ml
    assert op == dlen, (op, dlen)
    return bytes(out)


def _u32s(b64):
    raw = base64.b64decode(b64)
    return list(struct.unpack("<%dI" % (len(raw) // 4), raw))


def encode_token(kind, addr):
    if kind == 0:      # @VCMD4 / @VTEXT4
        return 0x10000000 | (addr >> 4)
    if kind == 1:      # @VTEXT8
        return 0x01000000 | (addr >> 8)
    raise ValueError("bad reloc kind %r" % (kind,))


class HybridEmitter:
    def __init__(self, model_path=MODEL_PATH, low_path=LOW_LZ4):
        with open(model_path) as f:
            self.model = json.load(f)
        raw = open(low_path, "rb").read()
        self.shared_low = lz4_decompress(raw, LOW_LEN)
        assert self.model.get("family") == "hybrid_mm_si8"

    def list_names(self):
        return sorted(self.model["programs"])

    def emit(self, name, addr_map=None):
        """Emit one hybrid program (may be a custom program added by
        add_vpu_call() or compose())."""
        p = self.model["programs"][name]
        return self._emit_program(p, name, addr_map)

    def _emit_program(self, p, name, addr_map=None):
        amap = addr_map or {}

        def remap(off):
            return amap.get(off, off)

        img = bytearray(p["image_len"])
        low = bytearray(self.shared_low)
        low[0:LOW_UNUSED_HEAD] = bytes(LOW_UNUSED_HEAD)
        img[0:LOW_LEN] = low

        ro = p["rodata"]
        q = ro["q"]
        for c in range(ro["channels"]):
            struct.pack_into("<4f", img, ro["addr"] + c * 16, *q)
        if "const_pre" in ro:
            off, count, value = ro["const_pre"]
            for i in range(count):
                struct.pack_into("<f", img, off + i * 4, value)
        if "const0" in ro:
            off = ro["const0"]
            for i in range(ro["count0"]):
                struct.pack_into("<f", img, off + i * 4, ro["value0"])

        lay = p["layout"]
        acu_off = lay["acu_off"]
        ops = _u32s(p["acu_ops_b64"])
        imms = _u32s(p["acu_imms_b64"])
        acu_tokens = p.get("acu_tokens", {})
        relocs = []
        for i, (imm, op) in enumerate(zip(imms, ops)):
            tok = acu_tokens.get(str(i))
            if tok is not None:
                kind, target = tok
                val = encode_token(kind, remap(target))
                relocs.append((acu_off + i * 8, kind))
            else:
                val = imm
            struct.pack_into("<II", img, acu_off + i * 8, val, op)

        for blk in p["vpu_cmd"]:
            base = blk["addr"]
            for off, reg, val, tok in blk["pairs"]:
                if tok is not None:
                    kind, target = tok
                    val = encode_token(kind, remap(target))
                    relocs.append((base + off + 4, kind))
                struct.pack_into("<II", img, base + off, reg, val)

        vt_off = lay["vpu_text_off"]
        vt_packed = _u32s(p["vpu_text_b64"])
        for j in range(0, len(vt_packed), 4):
            # pack_pairs layout: (off, imm, op, tok)
            imm, op = vt_packed[j + 1], vt_packed[j + 2]
            struct.pack_into("<II", img, vt_off + (j // 4) * 8, imm, op)

        relocs.sort()
        model_relocs = p.get("relocs")
        if model_relocs is not None:
            model_relocs = [tuple(x) for x in model_relocs]
            if relocs != model_relocs:
                raise AssertionError("reloc table mismatch for %s: %r != %r" %
                                     (name, relocs, model_relocs))

        blob = base64.b64decode(p["blob_b64"])
        bufs = [tuple(x) for x in p["bufs"]]
        patches = [tuple(x) for x in p["patches"]]
        layout = {
            "ro_off": ro["addr"], "acu_off": acu_off,
            "text_bytes": len(ops) * 8,
            "vpu_cmd": lay["vpu_cmd"], "vpu_text_off": vt_off,
            "vpu_text_len": lay["vpu_text_len"],
        }
        return EmittedKernel(name, p["shape"][0], p["shape"][2],
                             p["shape"][1], bytes(img), blob, bufs, patches,
                             relocs, layout, "hybrid_si8", dtype="f32")


    def add_segments(self, base_name, inserts, new_name=None):
        """Return a copy of `base_name` with extra VPU calls inserted.

        `inserts` is a list of dicts:
            {"after_idx": int, "src_block": 3, "slot": 0,
             "new_block_addr": None}
        Positions refer to the original program; insertions are applied from
        the highest position downward.  Each inserted VPU call is the 4-insn
        sequence (VPU_SIZE / VPU_PTR / VPU_GO / VPU_COMMIT) described in
        docs/acu_isa.md §5; the source command block is copied to a fresh
        address, and the emitter updates @VCMD4/@VTEXT token relocations,
        the ACU token map and blob 0x260 (ACU text bytes).  Slot should match
        the surrounding program's sync context (in-program positions between
        TAE batches are verified on board; do NOT insert after the final
        FIN/init/S4 tail).  Returns the EmittedKernel; the new program is
        also stored in self.model["programs"][new_name].
        """
        import copy
        p = copy.deepcopy(self.model["programs"][base_name])
        ops = _u32s(p["acu_ops_b64"])
        imms = _u32s(p["acu_imms_b64"])
        toks = {int(k): list(v) for k, v in p.get("acu_tokens", {}).items()}
        blocks = [dict(b) for b in p["vpu_cmd"]]
        lay0 = p["layout"]
        vt_end = lay0.get("vpu_text_off", 0) + lay0.get("vpu_text_len", 0)
        max_end = max(
            [vt_end] + [b["addr"] + b["size"] for b in blocks])
        next_addr = (max_end + 0xFF) & ~0xFF
        # Apply highest positions first so lower original indices stay valid.
        todo = sorted(inserts, key=lambda d: -int(d["after_idx"]))
        S1 = [0x1, 0x4, 0x4000, 0x10000]
        for spec in todo:
            src_block = int(spec.get("src_block", 3))
            pos = int(spec["after_idx"]) + 1
            blk = copy.deepcopy(blocks[src_block])
            addr = spec.get("new_block_addr")
            if addr is None:
                addr = next_addr
                next_addr += 0x100
            blk["addr"] = int(addr)
            blocks.append(blk)
            slot = int(spec.get("slot", 0))
            base = 0x10 if slot else 0x00
            ctrl = 0x00010000 | (blk["size"] // 16)
            call_ops = [0xF8C10000 | base, 0xF8C10001 | base,
                        0xF8C10003 | base, 0xF8C10040 | (base >> 4)]
            call_imms = [ctrl, encode_token(0, blk["addr"]), 1, 1]
            add_ops = list(call_ops)
            add_imms = list(call_imms)
            toks_add = [(1, [0, blk["addr"]])]
            sync = spec.get("sync")
            if sync in (True, "S1") or spec.get("sync_after"):
                for bit in S1:
                    add_ops.append(0xfc000000)
                    add_imms.append(bit)
            nadd = len(add_ops)
            new_toks = {}
            for i, v in toks.items():
                new_toks[i + (nadd if i >= pos else 0)] = v
            for rel, tok in toks_add:
                new_toks[pos + rel] = tok
            toks = new_toks
            ops = ops[:pos] + add_ops + ops[pos:]
            imms = imms[:pos] + add_imms + imms[pos:]
        # The TAE hardware/runtime requires ACU text length to be a multiple
        # of 16 bytes (i.e. an even number of 8-byte instructions).  Odd
        # lengths take ~23.7 ms and may corrupt results (llc-isa board probe).
        # Pad with FLAG(0) before the trailing S4 flags when needed.
        if len(ops) & 1:
            pad_op = 0xfc000000
            pad_imm = 0
            s4 = [0x400, 0x800, 0x4000000, 0x8000000]
            at = len(ops)
            if (len(ops) >= 4 and
                    all(ops[-4 + k] == 0xfc000000 and
                        imms[-4 + k] == s4[k] for k in range(4))):
                at = len(ops) - 4
            # shift tokens after padding point
            toks = {i + (1 if i >= at else 0): v for i, v in toks.items()}
            ops = ops[:at] + [pad_op] + ops[at:]
            imms = imms[:at] + [pad_imm] + imms[at:]
        p["vpu_cmd"] = blocks
        p["acu_ops_b64"] = base64.b64encode(
            struct.pack("<%dI" % len(ops), *ops)).decode("ascii")
        p["acu_imms_b64"] = base64.b64encode(
            struct.pack("<%dI" % len(imms), *imms)).decode("ascii")
        p["acu_tokens"] = {str(k): v for k, v in toks.items()}
        blob = bytearray(base64.b64decode(p["blob_b64"]))
        struct.pack_into("<I", blob, 0x260, len(ops) * 8)
        p["blob_b64"] = base64.b64encode(bytes(blob)).decode("ascii")
        p["relocs"] = None
        nm = new_name or (base_name + "_plus%d" % len(inserts))
        self.model["programs"][nm] = p
        return self._emit_program(p, nm)

    def add_segment(self, base_name, after_idx, src_block=3, slot=0,
                    new_block_addr=None, new_name=None):
        """Insert one VPU segment after ACU instruction `after_idx` in an
        active program (between TAE batches; see add_segments)."""
        return self.add_segments(
            base_name,
            [{"after_idx": after_idx, "src_block": src_block, "slot": slot,
              "new_block_addr": new_block_addr}],
            new_name=new_name)

    def add_vpu_call(self, base_name, after_idx, src_block=3, slot=0,
                     new_block_addr=0xA9400, new_name=None):
        """Backward-compatible alias of add_segment()."""
        return self.add_segment(base_name, after_idx, src_block, slot,
                                new_block_addr, new_name)

def self_test(em):
    sys.path.insert(0, os.path.dirname(HERE))
    import gen_tae  # noqa: E402
    ir_dir = os.path.join(os.path.dirname(HERE), "ir")
    ok = 0
    for name in em.list_names():
        p = em.model["programs"][name]
        base = {"tae_mm32_si8": "mm32_8", "tae_mm64_si8": "mm64_8",
                "tae_mm128_si8": "mm128_8"}[name]
        ir = gen_tae.parse_ir(os.path.join(ir_dir, base + ".ir"))
        want = gen_tae.build_image(ir, em.shared_low)
        got = em.emit(name)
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
        if list(got.relocs) != [tuple(x) for x in gen_tae.relocs_from_ir(ir)]:
            print("FAIL relocs %s" % name)
            return 1
        print("OK   %-16s image=%d blob=%d relocs=%d bytes-identical" %
              (name, len(got.image), len(got.blob), len(got.relocs)))
        ok += 1
    print("HYBRID SELF-TEST PASS (%d kernels)" % ok)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="e.g. tae_mm64_si8")
    ap.add_argument("--out-dir")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--add-vpu-call", type=int, default=0,
                    help="insert N extra VPU calls before the end of --name")
    ap.add_argument("--out-name", default=None)
    args = ap.parse_args()
    em = HybridEmitter()
    if args.list:
        for n in em.list_names():
            print(n)
        return 0
    if args.self_test:
        return self_test(em)
    if not args.name or not args.out_dir:
        ap.error("--name and --out-dir required")
    if args.add_vpu_call:
        k = em.emit(args.name)
        # Insert before the final S4 flag group (last 4 instructions).
        nins = len(_u32s(em.model["programs"][args.name]["acu_ops_b64"]))
        after = nins - 5
        for i in range(args.add_vpu_call):
            k = em.add_vpu_call(args.name, after, src_block=3, slot=i & 1,
                                new_block_addr=0xA9400 + 0x100 * i,
                                new_name=(args.out_name or args.name) +
                                         ("_plus%d" % (i + 1)))
            # keep model entry for further insertions
            em.model["programs"][args.name] = em.model["programs"][
                (args.out_name or args.name) + ("_plus%d" % (i + 1))]
            after += 4
        if args.out_name:
            k.name = args.out_name
    else:
        k = em.emit(args.name)
    k.write(args.out_dir)
    print("emitted %s (%dx%dx%d, %s) -> %s" %
          (k.name, k.M, k.K, k.N, k.family, args.out_dir))
    print("  image=%d blob=%d acu_off=%#x text=%d vpu_text=%d relocs=%d" %
          (len(k.image), len(k.blob), k.layout["acu_off"],
           k.layout["text_bytes"], k.layout["vpu_text_len"], len(k.relocs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
