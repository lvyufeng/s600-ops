# S600 自研 VPU：prefill 多行 add 与融合 add+RMSNorm 交付报告

日期: 2026-12-25 ｜ 作者: agent `extra`（与 `isa` 并行，只改自己文件）｜
工作树: `s600-ops`（基础提交 `3d676f1`；本轮未 commit / 未 push）

## 0. 结论

- **多行 f16 add（rows = 1/2/4/8/16/32，D=1024）**：
  `s600_own_add_rows_bufsize(rows)` / `s600_own_add_rows_make(rows, &k, img)`
  （别名 `s600_own_add_rows`）。所有 rows **bit-exact**（`bit_mismatch=0` 对
  正确舍入的 f16 加法），稳态 `task_us ≈ 180–200 µs`。每缓冲 `rows*2048 B`；
  rows=1/2 用 bin512/bin1024，rows=4/8/16/32 用打包 `binary.mul` 桶
  2048/4096/8192/16384（8/16/32/64 KB/缓冲），突破旧 bin shape 的
  4096 B/task 上限。prefill 16 tokens 的 hidden add 1 task/层。
- **融合 add + RMSNorm（rows=1/2/4/8/16，D=1024，f32 eps=1e-6）已交付并板上验证**：
  `s600_own_add_rmsnorm_rows_bufsize(rows)` /
  `s600_own_add_rmsnorm_make_rows(rows, &k, img)`。一次 task 同时输出 `h` 与
  `y`；`h` **bit-exact**，`y` 对 f64 参考 `maxulp=0.50`（meanulp≈0.25）。
  板上实测（最终干净树一次运行，同一进程、非首次暖机）：
  | rows | buffer | task_us | 每层处理 16 tokens 所需 task |
  |---:|---:|---:|---:|
  | 1 | 4096 B | 359 | 16 |
  | 2 | 8192 B | 168 | 8 |
  | 4 | 16384 B | 169 | 4 |
  | 8 | 32768 B | 370 | 2 |
  | 16 | 65536 B | 552 | **1** |
  prefill 16 tokens 的 hidden add+rmsnorm 从 rows=2 的 8 task/层降到
  **rows=16 的 1 task/层**；按 28 层 ×2 个 add_rmsnorm 点估算：
  56 task ×0.552 ms ≈ **30.9 ms/chunk**，而 rows=2 是 448 task ×0.168 ms
  ≈ **75.3 ms/chunk**（省 ~44 ms/chunk；另一次运行 rows=16 为 511 µs、
  rows=2 为 182 µs，估值相近，见 §3 的波动说明）。
- **完全避开跨 call 多字 L1 scratch handoff**：每次 ACU call 都用绝对 L1
  地址重新读取整行 `x/r` 并重算 `h` 与 rstd，不保存/读取任何跨 call 状态；
  每 call 只写自己那 1024 B 输出块。
- **本轮新标定 packed 桶 L1**：packed 4096/8192/16384 桶均为 **A 基址 = 0、
  B 基址 = 0x4000**，`v1[j] = call_base + 4j`、`v5[j] = 0x4000 + call_base + 4j`；
  缓冲 >16 KB 的桶由 ACU 按 **16 KB 一组 pass** 处理，每个 pass 内 `v1/v5`
  重置（v1 0..0x3C00，v5 0x4000..0x7C00），输出按 pass 分段回写。因此每个
  pass 固定 4 行（4×4096 B），行内偏移始终是 `v1_word0 & 0xF000`，同一套
  body 直接支持 rows=1/2/4/8/16，无需知道全局 pass 号。

## 1. 交付/修改文件

只修改本 task 自己的文件；未碰 `isa` 的 `own_qknorm/own_rmsnorm/own_rope` 等，
也未碰工作树里其他 agent 正在改的 `include/s600ops.h`、`src/runtime.c`、
`src/tae/*` 等。

| 文件 | 状态 | 说明 |
|---|---|---|
| `include/s600own_multiadd.h` | 修改 | add_rows / add_rmsnorm_rows API（rows=1/2/4/8/16）+ fill helpers |
| `kernels/own/own_multiadd.py` | 修改 | 自包含生成器（仅 import `own_asm`）+ `--emit-c` |
| `src/own/own_multiadd.c` | 重新生成 | 11 个 kernel（6 add_rows + 5 add_rmsnorm） |
| `tests/test_own_multiadd.c` | 修改 | 6 个 add_rows + add_rmsnorm rows=1/2/4/8/16 |
| `kernels/own/REPORT_MULTIADD.md` | 修改 | 本报告 |

注意：本轮为标定 L1 临时创建过 `kernels/own/_l1probe.py`、
`src/own/own_l1probe.c`、`tests/test_own_l1probe.c`，标定完成后已全部删除，
不在交付树中。

## 2. API 与缓冲布局

### 2.1 多行 add

```c
size_t s600_own_add_rows_bufsize(int rows);      /* rows*2048; 不支持返回 0 */
int    s600_own_add_rows_make(int rows, s600_kernel_t *out, uint8_t *img);
int    s600_own_add_rows(int rows, s600_kernel_t *out, uint8_t *img); /* 别名 */
```

- `h[r][i] = f16(x[r][i] + residual[r][i])`，D=1024，rows∈{1,2,4,8,16,32}。
- 缓冲（每个 `rows*2048` B，256B 对齐，out 不能 alias 输入）：
  `buf0 = x`，`buf1 = residual`，`buf2 = h`。
- 调用：`ins={x,residual}`，`s600_run(ctx,&k,ins,2,out,bufsize,&us)`。
- 形状：rows=1 `bin512`；2 `bin1024`；4/8/16/32 用 packed `binary.mul`
  桶 2048/4096/8192/16384（模板 896 B 放原空闲区，无需扩镜像）。

### 2.2 融合 add+RMSNorm（rows=1/2/4/8/16）

```c
size_t s600_own_add_rmsnorm_rows_bufsize(int rows);   /* rows*4096 */
int    s600_own_add_rmsnorm_make_rows(int rows, s600_kernel_t *out, uint8_t *img);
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
- 缓冲（总大小 `rows*4096` B，256B 对齐）：
  ```
  buf0: 每行 [ x_row(2048 B) | residual_row(2048 B) ]，rows 行依次排列
  buf1: w(2048 B) 重复 2*rows 次
        rows=1 -> 2 份(4096 B) ... rows=16 -> 32 份(65536 B)
  buf2: 每行 [ h_row(2048 B) | y_row(2048 B) ]，rows 行依次排列
  ```
- 形状映射：
  | rows | buffer | ACU 结构 |
  |---:|---:|---|
  | 1 | 4096 B | `bin1024`，4 call（1 pass） |
  | 2 | 8192 B | packed `binary.mul` bucket 2048，8 chunk（1 pass） |
  | 4 | 16384 B | packed 4096，16 chunk（1 pass） |
  | 8 | 32768 B | packed 8192，32 chunk（2 passes ×16 chunk） |
  | 16 | 65536 B | packed 16384，64 chunk（4 passes ×16 chunk） |
- rows=2/4/8/16 的模板 15.3 KB 放不进捕获镜像空闲区，统一用**镜像尾部追加
  模板**（见 §4.3）。
- 调用：`ins[0]=buf0, ins[1]=buf1, out=buf2`。

## 3. 板上验证（2026-12-25 19:17，最终干净树；`~/bpu_lock.sh` + `timeout`）

构建/同步（临时探针已删后的最终树）：

```bash
# 本地
tar czf - --exclude=.git --exclude=__pycache__ --exclude='*.o' \
  --exclude='*.a' --exclude='*.so' . | sshpass -p sunrise ssh ... \
  'rm -rf ~/s600-ops-verify && mkdir -p ~/s600-ops-verify && tar xzf - -C ~/s600-ops-verify'
# 板上
cd ~/s600-ops-verify && make -j8 bin/tests/test_own_multiadd
timeout 600 ~/bpu_lock.sh timeout 60 ./bin/tests/test_own_multiadd
```

日志（原始输出）：

```
[BPU][[BPU_MONITOR]][...][INFO]BPULib verison(2, 2, 15)[f21ee84]!
OK   add_rows rows= 1 buf= 2048 task_us= 481.20 bit_mismatch=0
OK   add_rows rows= 2 buf= 4096 task_us= 188.53 bit_mismatch=0
OK   add_rows rows= 4 buf= 8192 task_us= 178.78 bit_mismatch=0
OK   add_rows rows= 8 buf=16384 task_us= 179.05 bit_mismatch=0
OK   add_rows rows=16 buf=32768 task_us= 179.25 bit_mismatch=0
OK   add_rows rows=32 buf=65536 task_us= 185.05 bit_mismatch=0
OK   add_rmsnorm rows=1 buf=4096 task_us= 358.83 h_bit_mismatch=0 maxerr=0.000805 maxulp=0.50 meanulp=0.249
OK   add_rmsnorm rows=2 buf=8192 task_us= 167.80 h_bit_mismatch=0 maxerr=0.000958 maxulp=0.50 meanulp=0.251
OK   add_rmsnorm rows=4 buf=16384 task_us= 168.63 h_bit_mismatch=0 maxerr=0.000954 maxulp=0.50 meanulp=0.253
OK   add_rmsnorm rows=8 buf=32768 task_us= 370.33 h_bit_mismatch=0 maxerr=0.000897 maxulp=0.50 meanulp=0.245
OK   add_rmsnorm rows=16 buf=65536 task_us= 551.86 h_bit_mismatch=0 maxerr=0.000973 maxulp=0.50 meanulp=0.250
ALL OK
```

注：`add_rows rows=1` 的 ~480 µs 是该进程内第一个 kernel 的首次暖机；
其余与稳态同量级。测试同时检查输入缓冲未被修改（`INPUT_MODIFIED` 未出现）、
h bit-exact、y maxulp≤1；非法 rows（add rows=3/0、add_rmsnorm rows=3/32）
返回 0 / make 返回非 0。
跨运行 task_us 有波动：较早一次同代码运行（含临时探针文件时）为
rows=2/4/8/16 = 182/382/414/511 µs，正确性结果逐字一致；推测与板上其他
agent 任务/频率状态有关，但 h bit-exact 与 y maxulp=0.50 稳定复现。

## 4. 实现要点与坑

### 4.1 无跨 call handoff 的每 call 自包含 body

`isa` 的失败尝试是跨 ACU call 用 64 字 ST/LD 传 rstd，出现 word63 过期。
本实现：

- 每 call 用绝对 L1 地址读整行四块 `x0/x1/r0/r1`（行内偏移 0/0x100/0x200/
  0x300 字），重新算 `h0=x0+r0`、`h1=x1+r1`、f32 平方和、rstd。
- 每 call 只写自己的 1024 B A 块（`ST` 用 v1 相对偏移）；输出按 `[h_row|y_row]`
  自然拼接。
- call 编号来自 **pass 内** `v1_word0`（每 pass 重置为 0..0x3C00）的位：
  - bit11 `phase`：call<2 写 `h`，call≥2 写 `y`；
  - bit10 `odd`：偶数 call 取 `h0/w0`，奇数 call 取 `h1/w1`；
  - 行偏移：`v1_word0 & 0xF000`（0/0x1000/0x2000/0x3000），对应 16 KB pass
    内的 4 行；对 rows=1/2/4/8/16 统一生效（pass 重置恰好保证每 pass 都是
    这 4 个偏移）。
- 绝对地址向量：`v1[j] = A_base + call_base + 4j`，把 v1 word0 广播后
  `v17 = v1 - broadcast(v1.w0) = 4j`，再 `v17 += (broadcast & 0xF000)`（行偏移），
  `LD(..., addr=17, word_off)` 即绝对 L1 地址 `row_base + 4*word_off`。
- B 流（w）用 `v5` 相对偏移：每 pass `v5_base=0x4000+0x400*m`，buf1 中 w 按
  `w_lo,w_hi` 交替重复，故偶数 call 读到 w_lo、奇数 call 读到 w_hi。

### 4.2 packed 4096/8192/16384 的 L1 标定（本轮新做）

临时探针：用 `build_packed_kernel_ext` 把“只把 v1/v5 的 64 字存到当前 A chunk
开头”的模板追加到各桶镜像，跑 `s600_run` 后逐 1 KB chunk 读输出（板端 19:00）。
结果：

| bucket | buffer | chunk 数 | pass 数 | `v1[0]` 序列 | `v5[0]` 序列 |
|---:|---:|---:|---:|---|---|
| 2048 | 8192 | 8 | 1 | 0..0x1C00 | 0x4000..0x5C00 |
| 4096 | 16384 | 16 | 1 | 0..0x3C00 | 0x4000..0x7C00 |
| 8192 | 32768 | 32 | 2 | 每 pass 0..0x3C00 | 每 pass 0x4000..0x7C00 |
| 16384 | 65536 | 64 | 4 | 每 pass 0..0x3C00 | 每 pass 0x4000..0x7C00 |

并且每个 chunk 内 `v1[1..3] = v1[0]+4,+8,+12`、`v5[1..3] = v5[0]+4,+8,+12`。
结论：**A 基址均为 0、B 基址均为 0x4000**；大桶按 16 KB pass 分段，pass 之间
L1 A/B 区被重新使用（v1/v5 重置），ACU 负责把每个 pass 的结果回写到输出缓冲
对应切片。因此每 pass 只有 4 行，行偏移 `v1 & 0xF000` 对所有 rows 通用。
（这也解释了为什么 rows=8/16 的输出仍然正确，而 body 完全不需要 pass 索引。）

### 4.3 镜像尾部追加模板（rows=2/4/8/16）

模板 15.3 KB，捕获镜像（bucket 2048: 0x5000；4096/8192/16384: 0x3000）的
空闲区装不下。利用 cmd 模板 PC 是镜像内相对偏移、runtime 按 `k->image_len`
拷贝镜像：把模板追加到 `new_off = align(base_img_len,256)`（2048 桶 0x5000，
其余 0x3000），重指所有 cmd 的 `f0003048/f000401c` PC 字段，并设置
`image_len`（最终：rows=2 为 35840=0x8C00；rows=4/8/16 为 27648=0x6C00）。
板上 rows=2/4/8/16 全部通过；`add_rows` 的 4..32 桶模板只有 896 B，仍放原
空闲区，不扩镜像。

### 4.4 坑：低地址 L1 scratch 不可靠

第一版把广播 scratch 放在 `0x2000..0x3FFF`（SCRV=0x800/WB=0x880），板上出现
**h 完全 bit-exact 但 rstd/y 全错**（maxerr≈2.19, maxulp≈2042）。换到高 L1：
scratch 用 `SCRV=0x3000`（call 相对，绝对 0xC000..0xFDF8 按 chunk 错开）和
`WB=0x3080`（行相对，绝对 0xC200..0xF3F8，与 SCRV 槽位不重叠）后，
rows=1/2/4/8/16 全部通过。结论：该大模板的广播 scratch 不要放
`0x2000..0x3FFF`；用 ≥0xC000 且保证各 call/行槽位互不重叠。失败时 h 仍
bit-exact，说明数据寻址正常，问题只在 rstd 广播读回（疑似该低地址段被
ACU/模板占用或覆盖，未进一步定位）。

### 4.5 其它注意点 / 上限

- 可用 packed 桶最大为 16384（65536 B/缓冲），因此单 task 的融合
  add_rmsnorm 上限是 **rows=16**（16×4096=65536 B）。rows=32 需要 131072 B/缓冲，
  仓库里没有对应 packed 桶；如将来需要可拆成两个 rows=16 task（2 task/层）
  或等新桶/新 shape。
- `add_rows` 的 rows=4..32 只做逐元素加法，不依赖 A/B 基址；模板每迭代
  1024 B，流基址自动推进，所以大桶可直接复用（已板上 bit-exact）。
- 板上锁竞争较重（`bench_prefill` 等长任务会持锁 1000s+）；一次 240s
  `timeout` 曾因等锁超时被 TERM（RC=124，只初始化了 BPU 还没跑第一个 kernel），
  改为 `timeout 600 ~/bpu_lock.sh timeout 60 ./bin/tests/test_own_multiadd`
  后正常跑完。建议后续用“外层长超时等锁 + 内层短超时跑程序”的方式。

## 5. 文件绝对路径

- `/home/lvyufeng/Project/s600/s600-ops/include/s600own_multiadd.h`
- `/home/lvyufeng/Project/s600/s600-ops/kernels/own/own_multiadd.py`
- `/home/lvyufeng/Project/s600/s600-ops/src/own/own_multiadd.c`
- `/home/lvyufeng/Project/s600/s600-ops/tests/test_own_multiadd.c`
- `/home/lvyufeng/Project/s600/s600-ops/kernels/own/REPORT_MULTIADD.md`
