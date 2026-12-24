# s600-ops

Horizon S600 (J6P / BPU `b30p`) 的**板端原生算子库**：

- **不走 hbm**、**不经过 x86 交叉编译 / hbdk / hbrt4**；
- 在板子上用 aarch64 `gcc` 直接编译，链接 `libbpu`；
- 内核以「blob + image + 补丁表」静态内嵌，运行期在内存里拼装后直接下发任务。

## 目录

```
include/s600ops.h     C API（s600_open / s600_run / s600_bench）
src/                  运行期（runtime / blob 拼装）
src/vpu/              VPU 内核模板（指令编码 + 模板族）
src/tae/              TAE/ACU 矩阵引擎内核模板
kernels/              静态内核模板字节（VPU / TAE）
python/s600ops/       ctypes Python 绑定
tests/  examples/  docs/
```

## 构建（在板子上）

```bash
make            # -> libs600ops.a
make bin/tests/test_runtime && ./bin/tests/test_runtime
```

编译依赖：板端 `gcc`、`/usr/hobot/lib/libbpu`（`-lbpu`）、`/usr/hobot/include` 头文件。

## 状态

- [ ] 运行期 runtime（直发 / 计时 / Python 绑定）
- [ ] VPU 模板族（672/560/528/736、softmax、f16 matmul 模板）
- [ ] TAE/ACU int8 matmul 模板（si8 64³ / hi-lo 3-term / int8 IO）

逆向笔记与探针在上级目录（研究仓）。
