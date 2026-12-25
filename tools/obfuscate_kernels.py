#!/usr/bin/env python3
"""Prototype kernel-bytes masking for a release SDK build.

The embedded BPU kernel images/blobs live in read-only data sections of the
linked shared library under recognisable local symbols (``s600__*``,
``own_*``, ``blob_*``, ``high_*``, ...).  This tool:

  --emit-c  writes a small C file containing a list of masked ranges plus an
            ELF constructor; the constructor finds the library load base with
            dladdr(), temporarily mprotects the affected pages, XORs the
            ranges back with a per-range xorshift64* keystream, and restores
            the original page protections.
  --mask    returns a copy of the library with those ranges XORed, so the
            released .so does not contain plaintext kernel images.

The keystream is obfuscation, not cryptography: anyone able to run the
library can recover the bytes.  It only raises the bar for casual `strings`
/ binary-diff extraction of images.  The real sensitive asset (ISA encoders
and generators) never ships in the SDK at all.

The tool needs the *unstripped* link (`dist/build/libs600ops.unstripped.so`)
so that local kernel-data symbols are still visible to `nm`.
"""
import argparse
import hashlib
import re
import struct
import subprocess
import sys
from pathlib import Path

# Page size used for mprotect alignment.  The board uses 64 KiB pages and the
# linker's PT_LOAD p_align reflects that (0x10000); set from the ELF below.
PAGE = 0x10000

# Kernel data symbols in .rodata (pure bytes / integer tables, no pointers).
# Exported kernel descriptors are in .data.rel.ro and are deliberately left
# untouched.  Keep this list in sync with the generator naming conventions.
SYMBOL_RE = re.compile(
    r"^(?:"
    r"own_[A-Za-z0-9_]+"          # own fused kernels: img/blob/bufs/patches
    r"|blob_[A-Za-z0-9_]+"        # TAE int8 blobs
    r"|high_[A-Za-z0-9_]+"        # TAE fp16/lo blobs
    r"|bufs_[A-Za-z0-9_]+"        # TAE buffer descriptor tables
    r"|patches_[A-Za-z0-9_]+"     # TAE patch tables
    r"|reloc_[A-Za-z0-9_]+"       # TAE relocation tables
    r"|s600__[A-Za-z0-9_]+"       # VPU generated tables/images
    r"|shared_[A-Za-z0-9_]+"      # TAE shared constant regions (LZ4)
    r")$"
)


def read_elf64(path: Path):
    data = path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2:
        raise SystemExit(f"{path}: not a 64-bit ELF")
    e_phoff = struct.unpack_from("<Q", data, 0x20)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 0x36)
    segs = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, \
            p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", data, off)
        if p_type == 1:  # PT_LOAD
            segs.append({
                "flags": p_flags, "offset": p_offset, "vaddr": p_vaddr,
                "filesz": p_filesz, "memsz": p_memsz, "align": p_align,
            })
    return data, segs


def elf_page_size(segs) -> int:
    """mprotect must be aligned to the runtime page size; the linker's
    PT_LOAD p_align (64 KiB on the S600 board) is the safest target value."""
    page = 0x1000
    for s in segs:
        a = s.get("align", 0)
        if a > page and (a & (a - 1)) == 0:
            page = a
    return page


def vaddr_to_off(segs, vaddr, size):
    for s in segs:
        if s["vaddr"] <= vaddr and vaddr + size <= s["vaddr"] + s["filesz"]:
            return s["offset"] + (vaddr - s["vaddr"])
    raise SystemExit(f"vaddr 0x{vaddr:x}+0x{size:x} not in a file-backed PT_LOAD")


def page_prot(segs, page_off):
    prot = 0
    for s in segs:
        lo = s["vaddr"] & ~(PAGE - 1)
        hi = (s["vaddr"] + s["memsz"] + PAGE - 1) & ~(PAGE - 1)
        if lo <= page_off < hi:
            if s["flags"] & 4:
                prot |= 1  # PROT_READ
            if s["flags"] & 2:
                prot |= 2  # PROT_WRITE
            if s["flags"] & 1:
                prot |= 4  # PROT_EXEC
    return prot


def collect_ranges(so: Path):
    out = subprocess.check_output(
        ["nm", "-S", "--defined-only", "-P", str(so)], text=True)
    ranges = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        name, typ, value, size = parts
        if typ not in ("r", "R"):
            continue
        if not SYMBOL_RE.match(name):
            continue
        # GNU nm -P prints both value and size as bare hex.
        sz = int(size, 16)
        if sz == 0:
            continue
        ranges.append({
            "name": name,
            "vaddr": int(value, 16),
            "size": sz,
            "seed": seed_for(name),
        })
    ranges.sort(key=lambda r: r["vaddr"])
    for a, b in zip(ranges, ranges[1:]):
        if a["vaddr"] + a["size"] > b["vaddr"]:
            raise SystemExit(f"overlapping ranges: {a['name']} / {b['name']}")
    return ranges


def seed_for(name: str) -> int:
    h = hashlib.sha256(("s600-ops-sdk-kernel-obf-v1|" + name).encode()).digest()
    s = int.from_bytes(h[:8], "little")
    return s or 1


def keystream(seed: int, n: int) -> bytes:
    mask = 0xFFFFFFFFFFFFFFFF
    s = seed & mask
    out = bytearray(n)
    for i in range(n):
        s ^= (s << 13) & mask
        s ^= s >> 7
        s ^= (s << 17) & mask
        out[i] = (s >> 24) & 0xFF
    return bytes(out)


def xor_bytes(buf: bytes, seed: int, off: int, size: int) -> None:
    ks = keystream(seed, size)
    out = bytearray(size)
    for i in range(size):
        out[i] = buf[off + i] ^ ks[i]
    buf[off:off + size] = out


def split_ranges_by_page(ranges, segs):
    """Return page-aligned mprotect groups and per-page original prot."""
    pages = {}
    for r in ranges:
        lo = r["vaddr"] & ~(PAGE - 1)
        hi = (r["vaddr"] + r["size"] + PAGE - 1) & ~(PAGE - 1)
        for p in range(lo, hi, PAGE):
            pages.setdefault(p, page_prot(segs, p))
    # Merge contiguous pages with identical prot.
    groups = []
    for p in sorted(pages):
        prot = pages[p]
        if groups and groups[-1]["prot"] == prot and \
                groups[-1]["off"] + groups[-1]["len"] == p:
            groups[-1]["len"] += PAGE
        else:
            groups.append({"off": p, "len": PAGE, "prot": prot})
    return groups


def emit_c(so: Path, out: Path) -> int:
    global PAGE
    data, segs = read_elf64(so)
    PAGE = elf_page_size(segs)
    ranges = collect_ranges(so)
    if not ranges:
        raise SystemExit("no kernel data symbols matched")
    pages = split_ranges_by_page(ranges, segs)
    total = sum(r["size"] for r in ranges)
    offs = []
    for r in ranges:
        r["off"] = vaddr_to_off(segs, r["vaddr"], r["size"])
        offs.append(r)

    lines = []
    lines.append("/* Generated by tools/obfuscate_kernels.py -- do not edit. */")
    lines.append("#define _GNU_SOURCE")
    lines.append("#include <dlfcn.h>")
    lines.append("#include <stdint.h>")
    lines.append("#include <stddef.h>")
    lines.append("#include <stdio.h>")
    lines.append("#include <stdlib.h>")
    lines.append("#include <sys/mman.h>")
    lines.append("")
    lines.append("struct s600_unmask_range {")
    lines.append("    uint32_t off, size;")
    lines.append("    uint64_t seed;")
    lines.append("};")
    lines.append("struct s600_unmask_page {")
    lines.append("    uint32_t off, len, prot;")
    lines.append("};")
    lines.append("static const struct s600_unmask_range s600_unmask_ranges[] = {")
    for r in offs:
        lines.append("    { 0x%xu, 0x%xu, 0x%xULL }, /* %s */"
                     % (r["off"], r["size"], r["seed"], r["name"]))
    lines.append("};")
    lines.append("static const struct s600_unmask_page s600_unmask_pages[] = {")
    for p in pages:
        lines.append("    { 0x%xu, 0x%xu, %du },"
                     % (p["off"], p["len"], p["prot"]))
    lines.append("};")
    lines.append("static const char s600_unmask_anchor = 0;")
    lines.append("")
    # Priority 101 runs before the default-priority constructors in
    # vpu_data.c / tae_data.c that decode images at load time.
    lines.append("__attribute__((constructor(101)))")
    lines.append("static void s600_unmask_kernels(void)")
    lines.append("{")
    lines.append("    Dl_info info;")
    lines.append("    uintptr_t base;")
    lines.append("    size_t i;")
    lines.append("    if (!dladdr((const void *)&s600_unmask_anchor, &info) ||")
    lines.append("        !info.dli_fbase)")
    lines.append("        return;")
    lines.append("    base = (uintptr_t)info.dli_fbase;")
    lines.append("    if (getenv(\"S600_SDK_UNMASK_DEBUG\"))")
    lines.append("        fprintf(stderr, \"[s600 unmask] base=%p\\n\","
                 " (void *)base);")
    lines.append("    for (i = 0; i < sizeof(s600_unmask_pages) /")
    lines.append("                    sizeof(s600_unmask_pages[0]); ++i) {")
    lines.append("        void *p = (void *)(base + s600_unmask_pages[i].off);")
    lines.append("        if (mprotect(p, s600_unmask_pages[i].len,")
    lines.append("                     PROT_READ | PROT_WRITE) != 0)")
    lines.append("        {")
    lines.append("            if (getenv(\"S600_SDK_UNMASK_DEBUG\"))")
    lines.append("                fprintf(stderr, \"[s600 unmask] mprotect"
                 " failed page=%p\\n\", p);")
    lines.append("            return;")
    lines.append("        }")
    lines.append("    }")
    lines.append("    for (i = 0; i < sizeof(s600_unmask_ranges) /")
    lines.append("                    sizeof(s600_unmask_ranges[0]); ++i) {")
    lines.append("        uint8_t *p = (uint8_t *)(base + s600_unmask_ranges[i].off);")
    lines.append("        uint32_t n = s600_unmask_ranges[i].size, j;")
    lines.append("        uint64_t s = s600_unmask_ranges[i].seed;")
    lines.append("        for (j = 0; j < n; ++j) {")
    lines.append("            s ^= s << 13;")
    lines.append("            s ^= s >> 7;")
    lines.append("            s ^= s << 17;")
    lines.append("            p[j] ^= (uint8_t)(s >> 24);")
    lines.append("        }")
    lines.append("    }")
    lines.append("    for (i = 0; i < sizeof(s600_unmask_pages) /")
    lines.append("                    sizeof(s600_unmask_pages[0]); ++i) {")
    lines.append("        void *p = (void *)(base + s600_unmask_pages[i].off);")
    lines.append("        mprotect(p, s600_unmask_pages[i].len,")
    lines.append("                 s600_unmask_pages[i].prot);")
    lines.append("    if (getenv(\"S600_SDK_UNMASK_DEBUG\"))")
    lines.append("        fprintf(stderr, \"[s600 unmask] done\\n\");")
    lines.append("    }")
    lines.append("}")
    lines.append("")
    out.write_text("\n".join(lines))
    print("obfuscate: %d kernel-data ranges, %d bytes, %d page groups"
          % (len(ranges), total, len(pages)))
    return 0


def mask(so: Path, out: Path) -> int:
    data, segs = read_elf64(so)
    ranges = collect_ranges(so)
    if not ranges:
        raise SystemExit("no kernel data symbols matched")
    buf = bytearray(data)
    total = 0
    for r in ranges:
        off = vaddr_to_off(segs, r["vaddr"], r["size"])
        xor_bytes(buf, r["seed"], off, r["size"])
        total += r["size"]
    out.write_bytes(bytes(buf))
    out.chmod(0o755)
    print("obfuscate: masked %d ranges, %d bytes -> %s"
          % (len(ranges), total, out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--so", required=True, type=Path,
                    help="unstripped linked shared library")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--emit-c", type=Path,
                   help="write the runtime unmask constructor C source")
    g.add_argument("--mask", type=Path,
                   help="write a copy of the library with kernel data XORed")
    args = ap.parse_args()
    if args.emit_c:
        return emit_c(args.so, args.emit_c)
    return mask(args.so, args.mask)


if __name__ == "__main__":
    raise SystemExit(main())
