# S600 自研 VPU：prefill 多行 add 与融合 add+RMSNorm 交付报告

日期: 2026-12-25 ｜ 作者: agent `extra`（与 `isa` 并行，仅新增文件）｜
工作树: `s600-ops`（HEAD `6ee7bfa`，未 commit / 未 push）

## 0. 结论

- **多行 f16 add（rows = 1/2/4/8/16/32，D=1024）已交付并板上验证**：
  `s600_own_add_rows_bufsize(rows)` / `s600_own_add_rows_make(rows, &k, img)`
  （别名 `s600_own_add_rows`）。所有 rows **bit-exact**（`bit_mismatch=0` 对
  正确舍入的 f16 加法），稳态 `task_us ≈ 175–185 µs`（与单行同量级）。
  每缓冲 `rows*2048 B`；rows=1/2 用 bin512/bin1024，rows=4/8/16/32 用打包
  `binary.mul` 桶 2048/4096/8192/16384（缓冲 8/16/32/64 KB），**突破了旧
  bin shape 每缓冲 4096 B 的上限**。prefill 16 tokens 的 hidden add 从
  16 task/层 降到 **1 task/层**（rows=16），28 层约 ~5 ms/chunk（按
  0.18 ms/task 估算；相比 16 task/层 ≈ 76 ms/chunk）。
- **融合 add + RMSNorm（rows=1/2，D=1024，f32 eps=1e-6）已交付并板上验证**：
  `s600_own_add_rmsnorm_rows_bufsize(rows)` /
  `s600_own_add_rmsnorm_make_rows(rows, &k, img)`。一次 task 同时输出 `h` 与
  `y`；`h` **bit-exact**，`y` 对 f64 参考 `maxulp=0.50`（meanulp≈0.25），
  `rows=1 task_us≈300`、`rows=2 task_us≈182`。
  **完全避开了 `isa` 遇到的跨 call 多字 L1 scratch handoff**：每次 ACU call
  都用绝对 L1 地址重新读取整行 `x/r` 并重算 rstd，不保存/读取任何跨 call
  状态；每 call 只写自己那 1024 B 输出块。rows=2 用打包 `binary.mul` 桶
  2048 + **镜像尾部追加模板**（`image_len=36096`）。

## 1. 交付文件（全部为新增文件，未改任何现有文件）

| 文件 | 说明 |
|---|---|
| `include/s600own_multiadd.h` | 新 C API（add_rows / add_rmsnorm_rows）与 buffer 填充 inline helper |
| `kernels/own/own_multiadd.py` | 自包含生成器（仅 import `own_asm`）+ `--emit-c` |
| `src/own/own_multiadd.c` | 由上述脚本生成，Makefile `src/*/*.c` 自动编入 `libs600ops.a` |
| `tests/test_own_multiadd.c` | 板上自测：6 个 add_rows 桶 + add_rmsnorm rows=1/2，打印 OK/FAIL、bit_mismatch、maxerr/maxulp、task_us |
| `kernels/own/REPORT_MULTIADD.md` | 本报告 |

## 2. API 与缓冲布局

### 2.1 多行 add（`s600own_multiadd.h`）

```c
size_t s600_own_add_rows_bufsize(int rows);      /* rows*2048; 不支持返回 0 */
int    s600_own_add_rows_make(int rows, s600_kernel_t *out, uint8_t *img);
int    s600_own_add_rows(int rows, s600_kernel_t *out, uint8_t *img); /* 别名 */
```

- `h[r][i] = f16(x[r][i] + residual[r][i])`，D=1024，rows∈{1,2,4,8,16,32}。
- 缓冲（每个 `rows*2048` B，256B 对齐，out 不能 alias 输入）：
  `buf0 = x`，`buf1 = residual`，`buf2 = h`。
- 调用方式沿用 `s600_run(ctx, &k, ins, 2, out, bufsize, &us)`（`ins={x,residual}`）。
- 形状映射：
  | rows | buffer | 基础程序 |
  |---:|---:|---|
  | 1 | 2048 B | `bin512`（2 call） |
  | 2 | 4096 B | `bin1024`（4 call） |
  | 4 | 8192 B | packed `binary.mul` bucket 2048 |
  | 8 | 16384 B | packed `binary.mul` bucket 4096 |
  | 16 | 32768 B | packed `binary.mul` bucket 8192 |
  | 32 | 65536 B | packed `binary.mul` bucket 16384 |
- 模板 body 每次迭代处理 4×64 字 = 1024 B（4 个 slot 并行 LD/ADD/ST），对
  bin shape 与 packed 桶通用。packed 桶的模板放在捕获镜像原有空闲区（均
  ≥1536 B，模板 896 B），不需要扩镜像。

### 2.2 融合 add+RMSNorm（rows=1/2）

```c
size_t s600_own_add_rmsnorm_rows_bufsize(int rows);   /* rows*4096 */
int    s600_own_add_rmsnorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img);
/* inline helpers */
void s600_own_add_rmsnorm_fill_in(uint8_t *buf0, int rows,
                                  const uint16_t *x, const uint16_t *residual);
void s600_own_add_rmsnorm_fill_w(uint8_t *buf1, int rows, const uint16_t w[1024]);
```

- 语义：
  ```
  h[i]  = f16(x[i] + residual[i])          (f16 加法，bit-exact)
  rstd  = 1/sqrt(mean(h^2) + 1e-6)         (f32 累加，h 取 f16 舍入后的值)
  y[i]  = f16(h[i] * rstd * w[i])          (f32，输出一次 f16 舍入)
  ```
- 缓冲（每行 4096 B 布局，总大小 `rows*4096`）：
  ```
  buf0: 每行 [ x_row(2048 B) | residual_row(2048 B) ]，rows 行依次排列
  buf1: w(2048 B) 重复 2*rows 次
        rows=1 -> 2 份(4096 B)；rows=2 -> 4 份(8192 B)
        （ACU call 之间 B 流基址每次 +1024 B，故 call k 的 B 基址恰好
         指向 w_lo / w_hi 交替）
  buf2: 每行 [ h_row(2048 B) | y_row(2048 B) ]，rows 行依次排列
  ```
- 调用：`ins[0]=buf0, ins[1]=buf1, out=buf2`，长度各自 `s600_own_add_rmsnorm_rows_bufsize(rows)`。
- 形状：rows=1 用 `bin1024`（4 call，`image_len=0xC000`，rodata 放到
  `0x9000`，因为模板 15 KB > 默认 `0x8000-0x3100`）；rows=2 用 packed
  `binary.mul` bucket 2048（8192 B/缓冲）+ **镜像尾部追加模板**（见 §4）。

## 3. 板上验证（2026-12-25 18:50，`~/bpu_lock.sh` + `timeout`）

构建/同步：

```bash
# 本地
tar czf - --exclude=.git --exclude=__pycache__ --exclude='*.o' \
  --exclude='*.a' --exclude='*.so' . | sshpass -p sunrise ssh ... \
  'rm -rf ~/s600-ops-verify && mkdir -p ~/s600-ops-verify && tar xzf - -C ~/s600-ops-verify'
# 板上
cd ~/s600-ops-verify && make -j8 bin/tests/test_own_multiadd
timeout 240 ~/bpu_lock.sh ./bin/tests/test_own_multiadd
```

日志（原始输出）：

```
[BPU][[BPU_MONITOR]][...][INFO]BPULib verison(2, 2, 15)[f21ee84]!
OK   add_rows rows= 1 buf= 2048 task_us= 478.18 bit_mismatch=0
OK   add_rows rows= 2 buf= 4096 task_us= 178.80 bit_mismatch=0
OK   add_rows rows= 4 buf= 8192 task_us= 184.23 bit_mismatch=0
OK   add_rows rows= 8 buf=16384 task_us= 175.03 bit_mismatch=0
OK   add_rows rows=16 buf=32768 task_us= 179.08 bit_mismatch=0
OK   add_rows rows=32 buf=65536 task_us= 184.43 bit_mismatch=0
OK   add_rmsnorm rows=1 buf=4096 task_us= 300.33 h_bit_mismatch=0 maxerr=0.000805 maxulp=0.50 meanulp=0.249
OK   add_rmsnorm rows=2 buf=8192 task_us= 182.13 h_bit_mismatch=0 maxerr=0.000958 maxulp=0.50 meanulp=0.251
ALL OK
```

注：`add_rows rows=1` 的 478 µs 是该进程内第一个 kernel 的首次 open/绑定
暖机；稳态与其余行同量级（~175–185 µs）。每次运行都检查了输入缓冲未被修改
（`INPUT_MODIFIED` 未出现）和参考精度（h bit-exact、y maxulp≤1）。
`test_own_multiadd.c` 也验证了非法 rows（add rows=3/0、add_rmsnorm rows=4）
返回 0 / make 返回非 0。

## 4. 实现要点与坑

### 4.1 融合 add+RMSNorm 为什么没有跨 call handoff

`isa` 的尝试是在 call1 把 rstd/部分和 用 64 字 ST 写到高 L1、call2/3 读回，
结果出现 word0..62 正确、word63 过期。本实现的方案是**每个 ACU call 完全
自包含**：

- 输入 `x/r` 全部驻留在 A 区（行内偏移 0/0x100/0x200/0x300 字 = x0/x1/r0/r1）。
- 每次 call 用**绝对 L1 地址**读整行 `x/r`（不是 call 相对的 v1 偏移），
  重新算 `h0=x0+r0`、`h1=x1+r1`、整行平方和、rstd；不依赖任何前一次 call
  留下的 L1 数据。
- call 只通过 call 编号（v1 word0 = `0x400*call` 的 bit10/11/12）选：
  - bit11 `phase`：call<2 写 `h`，call≥2 写 `y`；
  - bit10 `odd`：偶数 call 取 `h0/w0`，奇数 call 取 `h1/w1`；
  - bit12 `row`（rows=2）：给绝对地址向量加 `0x1000` B 偏移选 row0/row1。
- 每 call 写回自己那 1024 B A 块（`ST` 仍用原 v1 流基址 + 相对偏移），
  因此 out 区自然拼成 `[h_row0|y_row0|h_row1|y_row1]`。

绝对地址向量的构造：模板里 `v1`（A 流基址）的 64 个字是 `call_base + 4*j`
（半区掩码 `(v1>>7)&1 = [0x32,1x32]` 可证）。把 `v1` word0 用
“ST 到 W+63 → LD W → 两次 SH”广播后做 `v17 = v1 - broadcast(v1.w0)`，得到
`v17[j] = 4*j`；之后 `LD(..., addr=17, word_off)` 就是绝对 L1 地址 `4*word_off`。
rows=2 再把 call≥4 的 `0x1000` 加到 `v17` 上。该技巧在 bin1024 和 packed
bucket 2048 上都经板上验证（h bit-exact 证明数据读对）。

### 4.2 镜像尾部追加模板（rows=2）

fused add_rmsnorm 模板约 15 KB，而 packed `binary.mul` bucket 2048 的捕获
镜像（0x5000）里只剩 1536 B 空闲。利用“cmd 里模板 PC 是镜像内相对偏移、
runtime 按 `k->image_len` 拷贝镜像”这一事实，把模板追加到捕获镜像末尾
（`new_off=0x5000`，`image_len=0x8D00=36096`），并把 command 的
`f0003048/f000401c` 两个 PC 字段重指到 `0x5000`。板上 rows=2 一次通过，
说明镜像可以超捕获长度、runtime/arena 对 `image_len=36096` 工作正常。
（`add_rows` 的 4..32 桶模板只有 896 B，直接放原空闲区，未用扩镜像。）

### 4.3 坑：低地址 L1 scratch 不可靠

第一版把广播 scratch 放在 A/B 区之间的低地址空隙 `0x2000..0x3FFF`
（rows=1: SCRV=0x800/WB=0x880），板上一次运行出现 **h 完全 bit-exact 但
rstd/y 全错**（maxerr≈2.19, maxulp≈2042；rows=1/2 都是同样症状）。换回
已在高地址区（bin1024 用 `0x3A00/0x3A80` → 绝对 0xE800/0xEA00；rows=2 用
`0x3000/0x3080` → 绝对 0xC000/0xC200）后 rows=1/2 均通过。结论：该大模板
里不要把广播 scratch 放 `0x2000..0x3FFF`，用高 L1（≥0xC000）并保证各 call
槽位互不重叠。失败时 `h` 仍 bit-exact，说明数据读取和 v17 绝对寻址正常，
问题只在 rstd 广播读回（疑似该地址段被 ACU/模板占用或被覆盖，未进一步定位）。

### 4.4 其它注意点

- packed 桶 2048 的 cmd 中 L1 配置 `f00167fc=0, f00167f8=0x4000,
  f00167f4=0xa000` 与 bin1024 同构（A=0, B=0x4000），所以 rows=2 仍可用
  A 区绝对寻址（A 区 0..0x1FFF，B 区 0x4000..0x5FFF，scratch 0xC000+）。
- 更大的 packed 桶（4096/8192/16384）cmd 的 `f00167f4/f8/fc` 变为
  `buf_size/0/2*buf_size` 一类布局，**A/B 的 L1 基址未标定**；因此
  add_rmsnorm 目前只承诺 rows=1/2，要扩到 rows=4+ 需先探明这些桶的 A/B
  基址并把行偏移/scratch 重新映射。
- `add_rows` 的 rows=4..32 只做逐元素加法，不依赖 A/B 具体基址，因此
  packed 大桶可直接复用（模板每次迭代 1024 B，流基址自动推进）。
- 板上测试统一套 `~/bpu_lock.sh`；期间观察到其他 agent 的
  benchmark/torchfl 测试也在用锁，偶发错误值应先复跑并确认无并发后再判定。

## 5. 文件绝对路径

- `/home/lvyufeng/Project/s600/s600-ops/include/s600own_multiadd.h`
- `/home/lvyufeng/Project/s600/s600-ops/kernels/own/own_multiadd.py`
- `/home/lvyufeng/Project/s600/s600-ops/src/own/own_multiadd.c`
- `/home/lvyufeng/Project/s600/s600-ops/tests/test_own_multiadd.c`
- `/home/lvyufeng/Project/s600/s600-ops/kernels/own/REPORT_MULTIADD.md`
