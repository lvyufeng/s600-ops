# s600-ops — 板端原生 (aarch64) 构建；不依赖 hbdk / hbm / x86。
CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -Iinclude
LDFLAGS ?= -L/usr/hobot/lib -lbpu -Wl,-rpath,/usr/hobot/lib

SRCS := $(wildcard src/*.c) $(wildcard src/*/*.c)
OBJS := $(SRCS:.c=.o)

.PHONY: all lib clean
all: lib

lib: libs600ops.a

libs600ops.a: $(OBJS)
	ar rcs $@ $^

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# 单独程序：make bin/<path-without-ext>  例如 make bin/tests/test_runtime
bin/%: %.c libs600ops.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -o $@ $< libs600ops.a $(LDFLAGS)

clean:
	rm -f $(OBJS) libs600ops.a
	rm -rf bin
