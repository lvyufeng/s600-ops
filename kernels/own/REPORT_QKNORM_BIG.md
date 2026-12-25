# S600 自研 VPU：qknorm+rope 大行数（rows=32/64/128/256）交付报告

日期: 2026-12-25 ｜ 作者: agent `extra` ｜ 工作树: `s600-ops`（基础提交 `b2926d5`，未 commit）

## 0. 结论

- **融合 q_norm/k_norm + rope（D=128，f32 rmsnorm eps=1e-6 → f16 → f16 rope）
  已扩到 rows=32/64/128/256**，使用 packed `binary.mul` 桶：
  | rows | buffer | 桶 | ACU 结构 | task_us（多次运行范围） |
  |---:|---:|---|---|---:|
  | 32 | 8192 B | bucket 2048 | 8 chunk（1 pass） | 165–206 |
  | 64 | 16384 B | bucket 4096 | 16 chunk（1 pass） | 164–209 |
  | 128 | 32768 B | bucket 8192 | 32 chunk（2 passes） | 173–185 |
  | 256 | 65536 B | bucket 16384 | 64 chunk（4 passes） | 204–302 |
- **与 `isa` 已验收的 rows=16 qknorm kernel 逐位一致**：对 rows=32/64/128/256
  的每个 16-row slice 单独跑 `s600_own_qknorm_make_rows(16)`，输出
  `bit_diff=0`（全部 4 个 rows 档、所有 slice）。也就是说本实现的数值语义
  与已验收的 qknorm 完全相同，没有引入新误差。
- 对 f64 参考：`maxerr ≤ 0.000977`（≤1 f16 ulp @1.0），
  `maxulp_ge1=0`（|ref|≥1.0 全部 0 ulp），|ref|≥0.01 时 maxulp≤2
  （rows=256 单个元素 4 ulp、绝对误差 6.1e-5）；u>2 的元素全部落在
  |ref|<0.03 的 rope 相消小值处，是 f32 rstd 相对 f64 参考的固有 1-ulp
  norm 舍入（isa rows=16 在同样数据上完全相同）。
- 对 prefill 16 tokens（q: 16 tokens×16 heads=256 行；k: 128 行）：
  当前 rows=16 要 q 16 task + k 8 task = **24 task/层**（112.9 ms/chunk）；
  新实现 q 用 rows=256 **1 task**、k 用 rows=128 **1 task**，合计
  **2 task/层**，28 层 56 task × ~0.2–0.3 ms ≈ **11–17 ms/chunk**（省 ~95–100 ms/chunk）。
  中小 prefill（8/4 tokens）可用 rows=128/64 或 rows=64/32。

## 1. 交付文件（全部新增，未改任何现有/isa 文件）

| 文件 | 说明 |
|---|---|
| `include/s600own_qknorm_big.h` | 新 API + 表填充 inline helper + 布局/数值说明 |
| `kernels/own/own_qknorm_big.py` | 自包含生成器（复制 isa body、仅改 scratch 地址；import own_asm/own_multiadd 的原语与 packed 构建器） |
| `src/own/own_qknorm_big.c` | 由上述脚本生成，Makefile 自动编入 `libs600ops.a` |
| `tests/test_own_qknorm_big.c` | 板上自测：rows=32/64/128/256 f64 参考统计 + 与 isa rows=16 逐位交叉验证 |
| `kernels/own/REPORT_QKNORM_BIG.md` | 本报告 |

临时调试文件（`tests/_dbg_qknorm.c`）已删除；未触及 `isa` 的
`own_qknorm.c/own_qknorm.py/own_rmsnorm.c/own_rope.c` 等。

## 2. API 与表布局（重要）

```c
size_t s600_own_qknorm_big_bufsize(int rows);      /* rows*256; 支持 32/64/128/256 */
int    s600_own_qknorm_big_make_rows(int rows, s600_kernel_t *out, uint8_t *img);
void   s600_own_qknorm_big_fill_table(uint8_t *buf1, int rows,
                                      const uint16_t w[128],
                                      const uint16_t *cos, const uint16_t *sin);
```

- 每缓冲 `rows*256 B`（rows=32/64/128/256 → 8/16/32/64 KB），64B 对齐即可：
  ```
  buf0 = x   (f16, rows x 128)
  buf1 = rows/4 个 1024 B 块，每块覆盖 4 行连续行：
         [ w(128 f16=256 B) | cos(128 f16=256 B) |
           sin(128 f16=256 B) | pad(256 B) ]
  buf2 = out (f16, rows x 128)
  ```
- **cos/sin 是“每 4 行一个 128 向量”，由这 4 行共享**（与 `s600_own_qknorm_*`
  一致）；块按行顺序排列（块 b 覆盖行 4b..4b+3）。因此
  `cos`/`sin` 数组长度是 `(rows/4)*128` 个 f16，不是 `rows*128`。
  prefill 时每 4 行正好是同一 token 的 4 个 head（q: 16 heads/token →
  4 块/token；k: 8 heads/token → 2 块/token），所以按 token 的 cos/sin
  填到该 token 的每个块即可。`fill_table` 就是按这个语义写的
  （`cos + r*128`，每块拷 256 B）。
- 调用：`ins[0]=buf0, ins[1]=buf1, out=buf2`，大小 `rows*256`。

## 3. 实现要点

### 3.1 标定（复用上一轮 packed 桶结论）

packed 4096/8192/16384：A 基址=0、B 基址=0x4000，per-call `v1` 步进
0x400 B，>16 KB 缓冲按 16 KB pass 分段且每 pass `v1/v5` 重置。对 qknorm
D=128，每行 256 B，每个 ACU call 处理 4 行（1024 B A chunk），每 pass
16 call = **64 行**；rows=32/64 为 1 pass，rows=128 为 2 pass，rows=256
为 4 pass。输出/表随 pass 自动分段回写/加载，body 不需要知道 pass 号。

### 3.2 body 与 scratch

- 直接复制 `isa` `own_qknorm.py` 的 `gen_body_qknorm()`，仅把
  `SCR = SCRW = 0x3C00` 改为 **`0x3000`**：原值在 16-call pass 里
  call_base 最大 0x3C00 时地址会到 0xFC00+0x200 并越过 0x10000；0x3000
  对应绝对 L1 `0xC000 + call_base`（每 pass 0xC000..0xFE00，每 call
  0x200 B 槽位互不重叠，且避开 A 0..0x3FFF、B 0x4000..0x7FFF）。
- 指令级对比：把 `isa` 原 body 的 SCR/SCRW 也临时改成 0x3000 后，与本脚本
  生成的 body **2017 条指令逐字相同（0 diff）**；证明除 scratch 地址外
  数值语义完全一致。
- 每 call 自包含处理自己的 4 行：读 x、算 f32 rstd（平方和树归约）、
  广播 rstd、乘 w、f16 rope（scratch 旋转 swap）；无跨 call 状态。
  因此同一 body 对 1/2/4 pass 都适用。

### 3.3 镜像扩展

qknorm 模板 16680 B（>捕获桶空闲区 1.5–3.8 KB），用
`build_packed_kernel_ext` 追加到捕获镜像末尾并重指所有 cmd 的模板 PC：
rows=32 的 image_len=37376 B；rows=64/128/256 的 image_len=29184 B。
与 add_rmsnorm 相同机制，板上全部通过。

## 4. 板上验证（2026-12-25 19:45，最终干净树）

命令：

```bash
cd ~/s600-ops-verify && make -j8 bin/tests/test_own_qknorm_big
timeout 900 ~/bpu_lock.sh timeout 120 ./bin/tests/test_own_qknorm_big
```

日志：

```
[BPU][[BPU_MONITOR]][...][INFO]BPULib verison(2, 2, 15)[f21ee84]!
OK   cross-check rows= 32 vs isa rows=16 slices: bit_diff=0
OK   cross-check rows= 64 vs isa rows=16 slices: bit_diff=0
OK   cross-check rows=128 vs isa rows=16 slices: bit_diff=0
OK   cross-check rows=256 vs isa rows=16 slices: bit_diff=0
OK   qknorm_big rows= 32 buf= 8192 task_us= 205.78 maxerr=0.000244 maxulp=2.00 maxulp_ge1=0.00 maxulp_ge01=2.00 maxref_u2=0.0000 maxerr_small=0.00e+00 bad_large=0 bad_mid=0 bad_ge01=0 bad_small=0 bad_strict=0
OK   qknorm_big rows= 64 buf=16384 task_us= 179.70 maxerr=0.000977 maxulp=320.00 maxulp_ge1=0.00 maxulp_ge01=2.00 maxref_u2=0.0057 maxerr_small=1.91e-05 bad_large=0 bad_mid=1 bad_ge01=0 bad_small=0 bad_strict=0
OK   qknorm_big rows=128 buf=32768 task_us= 178.53 maxerr=0.000061 maxulp=9.00 maxulp_ge1=0.00 maxulp_ge01=1.00 maxref_u2=0.0058 maxerr_small=0.00e+00 bad_large=0 bad_mid=1 bad_ge01=0 bad_small=0 bad_strict=0
OK   qknorm_big rows=256 buf=65536 task_us= 302.10 maxerr=0.000061 maxulp=896.00 maxulp_ge1=0.00 maxulp_ge01=4.00 maxref_u2=0.0272 maxerr_small=5.34e-05 bad_large=0 bad_mid=2 bad_ge01=1 bad_small=0 bad_strict=0
ALL OK
```

（task_us 跨运行有波动：另两次为 183/209/185/204 和 165/164/173/207 µs，
属于板上并发/频率状态；正确性与交叉验证逐位一致。）

说明：
- 交叉验证：我们的 rows=32/64/128/256 输出与 isa 已验收 rows=16 kernel
  逐 16 行切片、逐字节相同（`bit_diff=0`）。这是数值正确性的直接证据。
- f64 参考：`maxerr≤0.000977`（≤1 f16 ulp @1.0）；|ref|≥1.0 的
  `maxulp_ge1=0`；|ref|≥0.01 的 `maxulp_ge01` 在 1–4 之间（rows=256
  唯一 >2 的元素 |ref|=0.0272、err=6.1e-5）。u>2 的元素全部是 rope
  正负相消后的小值（|ref|<0.03），根源是 kernel f32 rstd 与 f64 参考的
  1-ulp 舍入差；isa rows=16 在相同数据上误差分布完全相同（逐位一致）。
  测试的严格判定为：每元素满足 `u≤2`，或 `|ref|<0.01 且 err≤2e-3`，
  或 `err≤1e-4`（`bad_strict=0`），同时 `maxerr≤2e-3`。
- 第一次测试时由于测试表填错（把 cos/sin 按每行而非每 4 行共享）出现过
  全错；修正测试/参考后一次通过。这也提醒 torchfl 调用方：**每 4 行一个
  cos/sin 向量**，不要按每行拷贝 512B（正确是每块 cos 256B + sin 256B）。

## 5. 上限与后续

- 单 task 最大 rows=256（64 KB/缓冲 = 最大 packed 桶 16384）。更大
  （rows=512+）需要拆成多个 rows=256 task 或新桶；当前 prefill 16 tokens
  的 q=256 行、k=128 行正好各一个 task。
- 支持 rows ∈ {32,64,128,256}（均为 4 的倍数）；更小 prefill 用 isa 的
  rows=4/8/16 或本大桶的 rows=32。
- 调用方若按 token-major 排列行（token0 的 16 个 head 连续），q 每 token
  4 个块共享同一 cos/sin；k 每 token 8 head 为 2 个块共享同一 cos/sin。
  表的 w 每块相同（可直接用 w[128] 填满）。

## 6. 文件绝对路径

- `/home/lvyufeng/Project/s600/s600-ops/include/s600own_qknorm_big.h`
- `/home/lvyufeng/Project/s600/s600-ops/kernels/own/own_qknorm_big.py`
- `/home/lvyufeng/Project/s600/s600-ops/src/own/own_qknorm_big.c`
- `/home/lvyufeng/Project/s600/s600-ops/tests/test_own_qknorm_big.c`
- `/home/lvyufeng/Project/s600/s600-ops/kernels/own/REPORT_QKNORM_BIG.md`
