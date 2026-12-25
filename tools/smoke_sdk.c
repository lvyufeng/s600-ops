/* smoke_sdk.c -- ABI smoke test for the stripped s600-ops SDK shared library.
 *
 * Usage: smoke_sdk <path/to/libs600ops.so> [path/to/ABI.txt]
 *
 * Loads the library with dlopen(), checks the version/ABI entry points,
 * resolves the key public symbols (including kernel data tables), optionally
 * resolves every symbol listed in ABI.txt, and does one open/close cycle.
 * Needs the BPU device: run under ~/bpu_lock.sh on the board.
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail;

#define CHECK(cond, ...) do { \
    if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); g_fail++; } \
} while (0)

static const char *const KEY_SYMS[] = {
    "s600_open",
    "s600_close",
    "s600_run",
    "s600_abi_version",
    "s600_version",
    "s600_tae_mm_f16",
    "s600_tae_bmm_f32",
    "s600_tae_bmm_f16_qk",
    "s600_own_rmsnorm_make_rows",
    "s600_own_rope_make_rows",
    "s600_own_silu_mul_make",
    "s600_own_add_make",
    "s600_own_add_rows_make",
    "s600_own_add_rmsnorm_make_rows",
    "s600_own_qknorm_make_rows",
    "s600_own_qknorm_big_make_rows",
    "s600_vpu_tanh_make",
    "s600_tae_bmm_f32_multi",
    "s600_kernel_vpu_add",
    "s600_kernel_tae_mm64_si8",
};

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <libs600ops.so> [ABI.txt]\n", argv[0]);
        return 2;
    }
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "FAIL: dlopen(%s): %s\n", argv[1], dlerror());
        return 1;
    }

    size_t nkey = sizeof(KEY_SYMS) / sizeof(KEY_SYMS[0]);
    for (size_t i = 0; i < nkey; ++i) {
        dlerror();
        void *p = dlsym(h, KEY_SYMS[i]);
        CHECK(p != NULL, "dlsym(%s): %s", KEY_SYMS[i],
              p ? "" : (dlerror() ? dlerror() : "not found"));
    }

    uint32_t (*abi_version)(void) = (uint32_t (*)(void))dlsym(h, "s600_abi_version");
    const char *(*version)(void) = (const char *(*)(void))dlsym(h, "s600_version");
    if (!abi_version || !version) {
        fprintf(stderr, "FAIL: missing version entry points\n");
        dlclose(h);
        return 1;
    }
    uint32_t abi = abi_version();
    const char *ver = version();
    printf("s600_abi_version() = 0x%06x\n", abi);
    printf("s600_version()     = \"%s\"\n", ver);
    CHECK(abi == 0x000200u, "ABI version 0x%06x != 0x000200", abi);
    CHECK(ver && ver[0] != '\0', "empty version string");

    if (argc >= 3) {
        FILE *f = fopen(argv[2], "r");
        if (!f) {
            fprintf(stderr, "FAIL: cannot open %s\n", argv[2]);
            dlclose(h);
            return 1;
        }
        char line[512];
        int total = 0, missing = 0;
        while (fgets(line, sizeof(line), f)) {
            size_t n = strlen(line);
            while (n && (line[n - 1] == '\n' || line[n - 1] == '\r'))
                line[--n] = '\0';
            if (!n || line[0] == '#')
                continue;
            total++;
            dlerror();
            if (!dlsym(h, line)) {
                fprintf(stderr, "FAIL: ABI symbol missing: %s\n", line);
                missing++;
            }
        }
        fclose(f);
        printf("ABI.txt symbols resolved: %d/%d\n", total - missing, total);
        CHECK(missing == 0 && total > 0, "%d ABI symbols missing", missing);
    }

    /* Real open/close cycle (needs the BPU runtime and device). */
    void *(*op)(void) = (void *(*)(void))dlsym(h, "s600_open");
    void (*cl)(void *) = (void (*)(void *))dlsym(h, "s600_close");
    CHECK(op && cl, "open/close not resolvable");
    if (op && cl) {
        void *ctx = op();
        CHECK(ctx != NULL, "s600_open() returned NULL");
        if (ctx) {
            cl(ctx);
            printf("s600_open()/s600_close() OK\n");
        }
    }

    dlclose(h);
    if (g_fail) {
        fprintf(stderr, "smoke FAILED (%d checks)\n", g_fail);
        return 1;
    }
    printf("smoke SDK: PASS\n");
    return 0;
}
