# s600-ops — 板端原生 (aarch64) 构建；不依赖 hbdk / hbm / x86。
CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -Iinclude -pthread
LDFLAGS ?= -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib -lm -pthread

SRCS := $(wildcard src/*.c) $(wildcard src/*/*.c)
OBJS := $(SRCS:.c=.o)
DEPS := $(OBJS:.o=.d)

.PHONY: all lib dist dist-obf clean
all: lib

lib: libs600ops.a libs600ops.so

dist:
	bash tools/make_dist.sh

# Optional: same release build with the prototype kernel-bytes masking
# constructor linked in (see docs/sdk.md).
dist-obf:
	S600_SDK_OBFUSCATE=1 bash tools/make_dist.sh

libs600ops.a: $(OBJS)
	ar rcs $@ $^

libs600ops.so: $(OBJS)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -fPIC -MMD -MP -c $< -o $@

# 单独程序：make bin/<path-without-ext>  例如 make bin/tests/test_runtime
bin/%: %.c libs600ops.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $< libs600ops.a $(LDFLAGS)

clean:
	rm -f $(OBJS) $(DEPS) libs600ops.a libs600ops.so
	rm -rf bin
	rm -rf dist

-include $(DEPS)
