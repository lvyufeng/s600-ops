#!/usr/bin/env bash
# Build the stripped SDK shared library and package it as a tarball.
# Run on the S600 board (aarch64, libbpu in /usr/hobot/lib):
#   bash tools/make_dist.sh
#   S600_SDK_OBFUSCATE=1 bash tools/make_dist.sh   # optional kernel-byte masking
# Outputs:
#   dist/libs600ops.so
#   dist/s600ops-sdk-<ver>-aarch64.tar.gz (+ .sha256)
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$PWD
VER=$(sed -n 's/^#define S600_OPS_VERSION "\(.*\)"/\1/p' include/s600ops.h)
[ -n "$VER" ] || { echo "cannot read S600_OPS_VERSION" >&2; exit 1; }
ABI=$(grep -E '^#define S600_OPS_ABI_VERSION' include/s600ops.h |
      grep -oE '0x[0-9a-fA-F]+' | head -1)
[ -n "$ABI" ] || { echo "cannot read S600_OPS_ABI_VERSION" >&2; exit 1; }

CC=${CC:-gcc}
# Release build: no -g, no unwind tables, reproducible path strings, no
# compiler identification, no build-id, no PLT/GOT lazy binding.
REL_CFLAGS="-O2 -DNDEBUG -fno-asynchronous-unwind-tables -fno-unwind-tables \
-fno-ident -ffile-prefix-map=$ROOT=. -fmacro-prefix-map=$ROOT=. -Iinclude -pthread"
REL_LDFLAGS="-shared -Wl,--build-id=none -Wl,--gc-sections \
-Wl,-z,relro,-z,now -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread"

rm -rf dist
mkdir -p dist/build

python3 tools/gen_symmap.py > dist/s600.map
python3 tools/gen_symmap.py --list > dist/ABI.txt
echo "exported ABI symbols: $(wc -l < dist/ABI.txt)"

objs=()
while IFS= read -r src; do
    obj="dist/build/${src//\//_}.o"
    $CC $REL_CFLAGS -fPIC -c "$src" -o "$obj"
    objs+=("$obj")
done < <(find src -name '*.c' | sort)

$CC -o dist/build/libs600ops.unstripped.so "${objs[@]}" \
    -Wl,--version-script=dist/s600.map $REL_LDFLAGS

if [ "${S600_SDK_OBFUSCATE:-0}" = "1" ]; then
    # Opt-in kernel-bytes masking.  Link a load-time unmask constructor into
    # the library (no changes to src/), iterate until the generated range
    # table matches the final layout, then XOR the kernel data in place.
    echo "kernel obfuscation: enabled"
    python3 tools/obfuscate_kernels.py --so dist/build/libs600ops.unstripped.so \
        --emit-c dist/build/sdk_unmask.c
    $CC $REL_CFLAGS -fPIC -c dist/build/sdk_unmask.c \
        -o dist/build/sdk_unmask.o
    prev=$(sha256sum dist/build/sdk_unmask.c | awk '{print $1}')
    for i in 1 2 3 4; do
        $CC -o dist/build/libs600ops.stage.so "${objs[@]}" \
            dist/build/sdk_unmask.o \
            -Wl,--version-script=dist/s600.map $REL_LDFLAGS
        python3 tools/obfuscate_kernels.py --so dist/build/libs600ops.stage.so \
            --emit-c dist/build/sdk_unmask.c
        cur=$(sha256sum dist/build/sdk_unmask.c | awk '{print $1}')
        if [ "$cur" = "$prev" ]; then
            echo "kernel obfuscation: layout converged after $i pass(es)"
            break
        fi
        prev=$cur
        $CC $REL_CFLAGS -fPIC -c dist/build/sdk_unmask.c \
            -o dist/build/sdk_unmask.o
        if [ "$i" = "4" ]; then
            echo "ERROR: obfuscation layout did not converge" >&2
            exit 1
        fi
    done
    python3 tools/obfuscate_kernels.py --so dist/build/libs600ops.stage.so \
        --mask dist/libs600ops.so
else
    cp dist/build/libs600ops.unstripped.so dist/libs600ops.so
fi

strip --strip-all dist/libs600ops.so
# -fno-ident removes the objects' own .comment, but the gcc driver still
# links crt/libgcc objects that carry one; drop the merged section.
objcopy --remove-section=.comment dist/libs600ops.so
chmod 0755 dist/libs600ops.so

# Verify the dynamic export table is exactly the public ABI list (both ways).
nm -D --defined-only dist/libs600ops.so | awk '{print $3}' | sed 's/@.*//' | LC_ALL=C sort -u > dist/exported.txt
LC_ALL=C sort -u dist/ABI.txt -o dist/ABI.sorted.txt
missing=$(comm -23 dist/ABI.sorted.txt dist/exported.txt || true)
unexpected=$(comm -13 dist/ABI.sorted.txt dist/exported.txt || true)
if [ -n "$missing" ] || [ -n "$unexpected" ]; then
    echo "export check FAILED" >&2
    [ -z "$missing" ] || { echo "  declared in headers but not exported:" >&2; echo "$missing" >&2; }
    [ -z "$unexpected" ] || { echo "  exported but not in headers:" >&2; echo "$unexpected" >&2; }
    exit 1
fi
echo "export check: OK ($(wc -l < dist/exported.txt) symbols)"

# Release hygiene checks: no debug sections, no build-id, no .comment.
if readelf -SW dist/libs600ops.so | grep -qE '\.(debug|zdebug)|\.symtab'; then
    echo "WARNING: debug/symtab sections present in dist/libs600ops.so" >&2
fi
if readelf -SW dist/libs600ops.so | grep -q '\.comment'; then
    echo "WARNING: .comment section present in dist/libs600ops.so" >&2
fi
if readelf -n dist/libs600ops.so | grep -q 'NT_GNU_BUILD_ID'; then
    echo "WARNING: build-id present in dist/libs600ops.so" >&2
fi
if ! nm -D --defined-only dist/libs600ops.so | grep -q ' s600_abi_version$'; then
    echo "ERROR: s600_abi_version not exported" >&2; exit 1
fi

PKG="s600ops-sdk-${VER}-aarch64"
rm -rf "dist/$PKG"
mkdir -p "dist/$PKG"
cp dist/libs600ops.so "dist/$PKG/libs600ops.so"
cp dist/ABI.txt "dist/$PKG/ABI.txt"
printf '%s\n' "$VER" > "dist/$PKG/VERSION"
cat > "dist/$PKG/README.txt" <<EOF
s600-ops runtime SDK $VER (aarch64)

Contents:
  libs600ops.so   stripped shared library (requires /usr/hobot/lib/libbpu.so)
  ABI.txt         exported C symbols (dlsym/direct link)
  VERSION         SDK version

Compatibility:
  s600_abi_version() == $ABI
  s600_version()     == "$VER"
  Only the symbols in ABI.txt are exported; everything else is local and
  may change without notice.

Usage:
  - Torch-FL: point S600OPS_LIB at libs600ops.so (or S600OPS_ROOT at this
    directory), or let the Torch-FL loader download/extract this SDK into its
    cache automatically (S600OPS_SDK_URL / pinned sha256).
  - C/C++: dlopen("libs600ops.so"), or link with -L<dir> -ls600ops.
  - Kernel tables (s600_kernel_vpu_* / s600_kernel_tae_*) are exported as
    const data; functions return the kernel handle or fill the caller's
    s600_kernel_t via s600_*_make[_n]() helpers.
  - Requires the S600 BPU runtime (/usr/hobot/lib/libbpu.so) at load time.
EOF
tar czf "dist/$PKG.tar.gz" -C dist "$PKG"
sha256sum "dist/$PKG.tar.gz" | sed 's#dist/##' > "dist/$PKG.tar.gz.sha256"
ls -l dist/libs600ops.so "dist/$PKG.tar.gz"
cat "dist/$PKG.tar.gz.sha256"
