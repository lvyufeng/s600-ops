#!/usr/bin/env python3
"""Generate the linker version script (export whitelist) for the SDK build.

The whitelist is derived from the public headers only:

  * function declarations in include/s600*.h (``int s600_foo(...)``),
  * ``extern`` data declarations in those headers and in local ``.inc``
    files they ``#include`` (e.g. the prebuilt ``s600_kernel_*`` tables),
  * one-token-pasting declaration macros such as ``S600_VPU_OP_DECL(op)``
    that expand to ``s600_vpu_<op>_make[_n]``.

Comments and preprocessor directives are stripped first, so a name that
only appears in a comment (e.g. a mention of an internal helper) is never
exported.  Everything not listed becomes local via ``local: *;``.

Usage:
  gen_symmap.py            print the linker version script
  gen_symmap.py --list     print one exported symbol per line
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ROOT / "include"
HEADERS = ["s600ops.h", "s600vpu.h", "s600tae.h", "s600own.h",
           "s600own_multiadd.h", "s600own_qknorm_big.h",
           "s600own_embed.h", "s600own_mask.h", "s600own_kvwrite.h",
           "s600own_qknorm_compact.h", "s600own_add_rmsnorm.h",
           "s600own_softmax.h", "s600own_argmax.h", "s600own_quant.h", "s600own_quant_mr.h", "s600own_quant_mr2.h", "s600own_pack_v_pv.h", "s600own_pack_probs_pv.h"]


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def strip_static_inline(text: str) -> str:
    """Drop static inline function bodies: they are header-only helpers and
    are never exported from the shared library."""
    pat = re.compile(r"\bstatic\s+inline\b")
    out = []
    last = 0
    while True:
        m = pat.search(text, last)
        if not m:
            break
        out.append(text[last:m.start()])
        j = text.find("{", m.end())
        if j < 0:
            return "".join(out)
        depth = 0
        k = j
        while k < len(text):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    k += 1
                    break
            k += 1
        last = k
    out.append(text[last:])
    return "".join(out)


def expand_includes(text: str, seen: set[str]) -> str:
    """Inline local #include "..." files (headers and .inc), once each."""
    def repl(m: re.Match) -> str:
        name = m.group(1)
        if name in seen:
            return " "
        p = INCLUDE / name
        if not p.exists():
            return " "
        seen.add(name)
        return expand_includes(p.read_text(), seen)

    return re.sub(r'^\s*#\s*include\s+"([^"]+)"\s*$', repl, text,
                  flags=re.M)


def collect_decl_macros(text: str) -> dict[str, tuple[list[str], str]]:
    """Find function-like macros whose body declares s600_* functions."""
    macros: dict[str, tuple[list[str], str]] = {}
    # Join backslash-newline continuations first.
    joined = text.replace("\\\n", " ")
    for m in re.finditer(r"^\s*#\s*define\s+([A-Za-z_]\w*)\(([^)]*)\)\s*(.*)$",
                         joined, flags=re.M):
        name, params, body = m.group(1), m.group(2), m.group(3)
        if "s600_" not in body or "##" not in body:
            continue
        plist = [p.strip() for p in params.split(",") if p.strip()]
        macros[name] = (plist, body)
    return macros


def expand_decl_macros(text: str, macros: dict[str, tuple[list[str], str]]) -> str:
    """Expand invocations of the collected declaration macros."""
    if not macros:
        return text
    names = "|".join(re.escape(n) for n in macros)

    def repl(m: re.Match) -> str:
        name = m.group(1)
        plist, body = macros[name]
        args = [a.strip() for a in m.group(2).split(",")] if m.group(2) else []
        out = body
        for p, a in zip(plist, args):
            out = re.sub(r"\b%s\b" % re.escape(p), a, out)
        out = out.replace("##", "")
        return " " + out + " "

    return re.sub(r"\b(%s)\s*\(([^)]*)\)" % names, repl, text)


def extract_symbols() -> list[str]:
    syms: set[str] = set()
    seen: set[str] = set()
    for name in HEADERS:
        p = INCLUDE / name
        if not p.exists():
            continue
        seen.add(name)
        text = strip_comments(p.read_text())
        text = strip_static_inline(text)
        text = expand_includes(text, seen)
        macros = collect_decl_macros(text)
        text = expand_decl_macros(text, macros)
        # Drop remaining preprocessor directives (macro bodies, #ifdef, ...).
        text = re.sub(r"^\s*#.*$", " ", text, flags=re.M)
        for m in re.finditer(r"\b(s600_[A-Za-z0-9_]+)\s*\(", text):
            syms.add(m.group(1))
        for m in re.finditer(
                r"\bextern\b[^;{}]*?\b(s600_[A-Za-z0-9_]+)\s*"
                r"(?:\[[^\]]*\])?\s*;", text):
            syms.add(m.group(1))
    return sorted(syms)


def main() -> int:
    syms = extract_symbols()
    if "--list" in sys.argv:
        for s in syms:
            print(s)
    else:
        print("{")
        print("  global:")
        for s in syms:
            print(f"    {s};")
        print("  local: *;")
        print("};")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
