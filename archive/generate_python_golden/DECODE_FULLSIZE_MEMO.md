# Decode small-size → full-size 技术备忘录（two-pass 版本）

> 当前实现：**两次 7-head pass**，每次复用原 small-size 的 7-head / 4-slice 布局。
>
> 之前考虑过“4 slice 两个 head、block-diagonal B”的方案，但由于硬件 `gemv_local` 的 M 维最低支持 16，且 op30 需要跨 head 合并，最终改为两次 7-head pass。
>
> 目的：方便换用其他 AI 模型时恢复上下文，也方便把同一套思路迁移到 Prefill。

---

## 1. 当前架构结论

### 1.1 为什么用两次 7-head pass

硬件：

```text
28 slices
small-size 7 Q heads × 4 slices/head = 28
```

真实 1.5B 模型有 12 个 Q head。为了复用已经验证过的 7-head 计算路径：

```text
Pass A: Q head 0..6
Pass B: Q head 7..13   # 7..11 真实，12..13 padding 为 0
```

每个 pass 内部完全使用 small-size 布局：

```text
heads = 7
slice_per_head = 4
used_slices = 28
每个 slice = 一个 head 的 32 维 chunk
```

### 1.2 哪些部分复制两遍

只复制 **per-head 计算**：

```text
Q projection
Q residual / RoPE
QK^T
softmax
SV
output projection partial
```

共享部分只算一次：

```text
Attention RMSNorm
KV RMSNorm / K-V projection / cache
residual
FFN
```

### 1.3 输出如何合并

Output projection 是线性的：

```text
out = W^T · [context_A ; context_B]
    = W_A^T · context_A + W_B^T · context_B
```

所以：

```text
out_A = out_gemv_A
out_B = out_gemv_B

t = residual + out_A
y = t + out_B
```

两次都用现有算子：

```text
decode_add_fp32N_fp16N_fp32N
```

residual 只加一次，不需要新的硬件机制。

---

## 2. Config 与尺寸

### 2.1 full-size 配置

```json
{
  "hidden_size": 1536,
  "hidden_size_padded": 1792,
  "intermediate_size": 8960,
  "num_attention_heads": 12,
  "num_attention_heads_padded": 14,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "slice_per_head": 4,
  "heads_per_group": 1,
  "attention_passes": 2,
  "heads_per_pass": 7,
  "used_slices": 28,
  "kv_slice_count": 4,
  "kv_padding_a": 512,
  "kv_padding_b": 2048,
  "decode_attention_length": 32
}
```

### 2.2 small-size 配置

`config_small.json` 保持原 small-size：

```json
{
  "hidden_size": 896,
  "num_attention_heads": 7,
  "num_key_value_heads": 1,
  "slice_per_head": 4,
  "used_slices": 28,
  "kv_padding_a": 256,
  "kv_padding_b": 1024
}
```

small 配置中 `attention_passes` 默认 1，`heads_per_pass` 默认等于 `num_attention_heads_padded`。

### 2.3 关键尺寸

| 项 | small | full |
|---|---:|---:|
| `hidden_size` | 896 | 1536 |
| `hidden_size_padded` | 896 | 1792 |
| `intermediate_size` | 1792 | 8960 |
| `num_attention_heads` | 7 | 12 |
| `num_attention_heads_padded` | 7 | 14 |
| `attention_passes` | 1 | 2 |
| `heads_per_pass` | 7 | 7 |
| `slice_per_head` | 4 | 4 |
| `used_slices` | 28 | 28 |
| 每 pass hidden | 896 | 896 |
| 每 slice 数据（pass） | 32 | 32 |
| `kv_dim` | 128 | 256 |
| `kv_slice_count` | 4 | 4 |

### 2.4 校验关系

`decode_ops.validate_decode_config()`：

```text
heads_per_pass * attention_passes == heads_padded
heads_per_pass * slice_per_head == used_slices
attention_passes * heads_per_pass * head_dim == hidden_padded
hidden_padded % used_slices == 0
intermediate_size % used_slices == 0
head_dim % slice_per_head == 0
kv_dim % kv_slice_count == 0
```

full 校验：

```text
7 * 2 = 14
7 * 4 = 28
2 * 7 * 128 = 1792
1792 / 28 = 64
8960 / 28 = 320
```

---

## 3. Head 分布与 padding

### 3.1 Pass A

```text
Q head 0..6
logical slice = local_head * 4 + local_slice
local_head ∈ [0,7)
local_slice ∈ [0,4)
```

每个 slice 32 维：

```text
slice 4h+s = head h 的 [32s : 32s+32]
```

### 3.2 Pass B

```text
Q head 7..13
local head 0 -> global head 7
...
local head 4 -> global head 11
local head 5 -> global head 12 (padding, Q 权重/偏置为 0)
local head 6 -> global head 13 (padding, Q 权重/偏置为 0)
```

同一个 pass 内 slice 布局仍然是：

```text
local slice = local_head * 4 + local_slice
```

### 3.3 GQA

真实模型：

```text
12 Q head, 2 KV head
Q head 0..5  -> kv0
Q head 6..11 -> kv1
padding head 12/13：Q 为 0，使用哪个 KV head 不影响结果
```

`q_to_kv()`：

```text
head < 12: min(head // 6, 1)
head >= 12: head % 2
```

### 3.4 padding 如何保证不影响结果

- Pass B 的 Q weight 列、q bias 对 head12/13 全 0；
- Pass B 的 attention mask 对 head12/13 设 0；
- Pass B 的 out_weight K 行对 head12/13 全 0；
- FFN / hidden 尾部 256 维保持 0；
- RMSNorm 使用真实 `hidden_size=1536` 作为除法长度。

---

## 4. 数据排布原则

### 4.1 F-order

golden / install / relayout 全部使用 F-order。

### 4.2 Pass 内部布局

Pass 内部就是原 small-size 布局：

```text
Q/attention 向量长度 = 7 * 128 = 896
每个 slice 32 维
28 slices
```

### 4.3 Shared hidden 布局

RMSNorm、residual、FFN、hidden 使用 full hidden：

```text
hidden_padded = 1792
每个 slice 64 维
尾部 256 维为 0
```

### 4.4 KV projection/cache 路径

op15～op26 仍然使用原 KV 路径：

```text
kv_dim = 256
kv_slice_count = 4
每个 KV chunk 64 维
KV install targets: 4×7
```

Attention 通过外部 KV cache 读取 K/V，不消费 op24/op26。

### 4.5 Physical slice mapping

Pass 内部 attention/Q 使用 BASE physical mapping：

```text
physical = BASE_PHYSICAL_MAPPING[logical_slice]
```

原 small-size 已验证的映射保持不变。

---

## 5. 当前 two-pass 逐算子

full-size 共 **58 个 layer instance**。

### 5.1 共享 Attention RMSNorm（op0～op4）

| op | 行为 |
|---|---|
| op0 | hidden 1792 上 8 PE 平方和 |
| op1 | 8 partial 求和 |
| op2 | `mac_SFU`，除以真实 1536 |
| op3 | hidden × RMS scale |
| op4 | × 真实 `attn_norm`，cast fp16 |

#### remote_summac 的 PE 分组（op0 / op15 / op47）

不能把整个 hidden 直接切成 8 段来算 8 个 PE partial。  
硬件每个 slice 的 A 布局是：

```text
[1, 8, n_per_pe]   # PE 维最快
```

每个 slice 64 个值（KV 4-slice 时是 `kv_padding_a` 个值）按：

```text
slice_position = j * 8 + pe
```

分给 8 个 PE。PE `pe` 在该 slice 内取：

```text
pe, pe+8, pe+16, ...
```

因此 golden 的计算顺序是：

```text
for pe in 0..7:
    local[slice] = square_sum(该 slice 中 pe 对应的 n_per_pe 个值)
    partial[pe]  = remote_sum(local[0..L-1])
```

注意 **external A 和 source-op A 的输入流不同**：

- **op0 / op15（A 来自 external）**  
  安装的 A 是：
  ```python
  a_flat = data.reshape(8, hidden_padded // 8).ravel(order="F")
  ```
  即 PE 维最快的交错布局。

- **op47（A 来自 op46，source operator）**  
  硬件直接读 op46 的 D 输出，也就是 **natural hidden 向量**，不是重新 reshape 成 `[8, n/8]` 的交错布局。  
  所以 op47 的 PE 分组必须直接作用在：
  ```python
  a_stream = ffn_src          # natural hidden vector
  ```
  上，而不是 `ffn_src.reshape(8, n/8).ravel(F)`。

28-slice attention/FFN remote_summac：

```text
logical_slices = 28
per_slice = hidden_padded / 28 = 64
```

KV 4-slice remote_summac：

```text
logical_slices = 4
per_slice = kv_padding_a
```

这就是 op47 golden partial 之前对不上、但 op48 的 sum 仍然对得上的原因：  
旧实现按“全局连续 8 段”分组，且没有区分 external A 和 source-op A 的输入流；  
PE partial 的内容不对，但 8 个 partial 的总和不变，所以 op48 的 sum 仍然正确。

### 5.2 Pass A Q（op5～op9）

| op | 行为 |
|---|---|
| op5 | Q projection，K=1792，N=896（head0..6） |
| op6 | + q bias（head0..6） |
| op7 | RoPE cos（当前透传 ×1） |
| op8 | RoPE sin（当前 ×0） |
| op9 | RoPE merge（op7 + op8） |

### 5.3 Pass B Q（op10～op14）

同 op5～op9，但 Q 权重/偏置取 head7..13，其中 head12/13 为 0。

### 5.4 共享 KV RMSNorm（op15～op19）

| op | 行为 |
|---|---|
| op15 | KV `remote_summac`，hidden 1792，4-slice 路径 |
| op16 | `decode_sum` |
| op17 | `mac_SFU`，除以真实 1536 |
| op18 | × RMS scale |
| op19 | × 真实 `attn_norm`，cast fp16 |

### 5.5 共享 K/V projection + cache（op20～op26）

| op | 行为 |
|---|---|
| op20 | K projection，K=1792，N=256 |
| op21 | K + bias |
| op22 | K RoPE cos（透传） |
| op23 | K RoPE sin（×0） |
| op24 | K RoPE merge |
| op25 | V projection，K=1792，N=256 |
| op26 | V + bias |

KV 路径使用原 4×64 KV chunk 和原 4×7 install targets。

### 5.6 Pass A attention（op27～op35）

| op | 行为 |
|---|---|
| op27 | QK^T，7 heads，每 head 4 个 partial |
| op28 | `prefill_remote_sum_qkt_4slice`，4 slice 求和 |
| op29 | `scores * scale + mask` |
| op30 | per-head max |
| op31 | `(scores - max)` → exp |
| op32 | per-head sum reciprocal |
| op33 | exp × reciprocal → fp16 |
| op34 | SV，7 heads × 4 slices |
| op35 | output projection partial A，K=896，N=1792 |

### 5.7 Pass B attention（op36～op44）

同 op27～op35，但 Q 使用 head7..13，head12/13 为 padding。

### 5.8 合并输出（op45～op46）

| op | 行为 |
|---|---|
| op45 | `residual + out_A` → fp32 |
| op46 | `op45 + out_B` → fp32 |

使用现有 `decode_add_fp32N_fp16N_fp32N`，residual 只加一次。

### 5.9 共享 FFN（op47～op57）

| op | 行为 |
|---|---|
| op47 | FFN `remote_summac` |
| op48 | `decode_sum` |
| op49 | `mac_SFU`，除以真实 1536 |
| op50 | × RMS scale |
| op51 | × 真实 `ffn_norm`，cast fp16 |
| op52 | gate GEMV |
| op53 | up GEMV |
| op54 | SiLU |
| op55 | silu(gate) × up |
| op56 | down GEMV |
| op57 | FFN residual |

---

## 6. 代码修改清单

### 6.1 Config / 校验

| 文件 | 修改 |
|---|---|
| `config.json` / `config_full.json` | full-size 配置；`attention_passes=2`、`heads_per_pass=7`、`heads_per_group=1` |
| `config_small.json` | 保留 small-size |
| `decode_ops.py` | `decode_padded_dims()` 增加 pass 字段；校验 two-pass 关系；`load_decode_config()` 补默认值 |

### 6.2 Golden

| 文件 | 修改 |
|---|---|
| `decode_ops_full.py` | 重写为 two-pass builder：共享 RMS/KV/FFN，复制 Q + attention + out partial；op45/op46 合并 |
| `deepseek1.5b_decode_golden_optimized.py` | 自动选择 small/full 输出目录；真实权重加载 |

### 6.3 Program JSON

| 文件 | 修改 |
|---|---|
| `generate_decode_program_json.py` | 新增 `_build_two_pass_layout()`，58-op 图；`attention_passes>1` 时选择 two-pass layout；跳过原 grouped/block-diagonal 特殊逻辑 |

### 6.4 Install

| 文件 | 修改 |
|---|---|
| `run_single_op_decode_optimized.py` | 对 `_A/_B` pass 指标使用 7-head pass config；共享 op 使用 full config |
| `single_op_data/decode_passthrough.py` | pass 内部沿用原 small-size slice policy |
| `single_op_data/relayout_gemv.py` | pass Q/attention/out gemv 使用原 small-size relayout；KV 路径保持原 4×7 targets |
| `single_op_data/relayout_gemm.py` | `kv_install_targets_for_config()` 在 `attention_passes>1` 时返回原 KV targets |
| `validate_decode_outputs.py` | per-entry pass config 校验 |
| `test_decode_pipeline.py` | 更新 full-size shape 断言 |

---

## 7. 验证结果

当前 full-size：

```text
58 个 layer instance
full install: 4928 个 tensor 校验通过
small install: 3612 个 tensor 校验通过
model_execplan Generated commands: 4912
unresolved_control_names: ''
test_decode_pipeline: 16 tests OK
```

关键 shape：

```text
op5/op10 Q gemv:       A (1792,1,1), B (1792,896,1), D (896,1,1)
op27/op36 QK^T:        A (128,7,1), B (128,32,7), D (32,4,7)
op28/op37 remote_sum:  A (32,4,7), D (32,7,1)
op35/op44 out_gemv:    A (896,1,1), B (896,1792,1), D (1792,1,1)
op45/op46 combine:     A/B/D (1792,1,1)
```

必须验证的性质：

1. Pass B `q_gemv` 输出尾部 256 维为 0；
2. op45/op46 合并后 residual 只加一次；
3. FFN 输出尾部 256 维为 0；
4. 每个 pass 内部 7 heads × 4 slices = 28；
5. KV 路径保持原 4×64 chunk；
6. `unresolved_control_names` 为空。

---

## 8. 生成命令

```powershell
cd generate_python_golden

# small-size
python deepseek1.5b_decode_golden_optimized.py --config config_small.json
python run_single_op_decode_optimized.py --config config_small.json
python generate_decode_program_json.py --optimized --config config_small.json
python split_gemv_banks_optimized.py

# full-size
python deepseek1.5b_decode_golden_optimized.py
python run_single_op_decode_optimized.py
python generate_decode_program_json.py --optimized
python split_gemv_banks_optimized.py `
  --bank-json model_execplan/examples/layer0_decode_optimized_full.json `
  --install-dir single_op_data/install_decode_optimized_full
```

execplan：

```powershell
python model_execplan/main.py generate_python_golden/model_execplan/examples/layer0_decode_optimized_full.json
```

---

## 9. Prefill 迁移 Checklist

### 9.1 核心思路

Prefill 可以采用同样的 two-pass 思路：

```text
Pass A: Q head 0..6
Pass B: Q head 7..13
共享 RMSNorm / KV / FFN
output projection 拆成两个 partial 再相加
```

### 9.2 Prefill 与 Decode 的区别

| Decode | Prefill |
|---|---|
| Q 是单 token 向量 | Q 是 `(query_len, hidden)` |
| QK^T 是 per-head 向量 | QK^T 是 per-head `(Lq, Lk)` 矩阵 |
| softmax 是向量 | softmax 是矩阵 |
| SV 是 `V_slice @ softmax` | SV 是 `softmax @ V_slice` |

因此：

1. 每个 pass 内部仍然是 7 heads × 4 slices；
2. Q/K/V projection 的 K 维仍是 hidden padded；
3. Prefill 的 attention 矩阵 M/N/L 轴要按原 prefill relayout 规则；
4. output projection 也拆成两个 partial，再 add；
5. RMSNorm、KV cache、FFN、residual 共享。

### 9.3 需要修改的 Prefill 脚本

| 脚本 | 迁移动作 |
|---|---|
| `single_op_data/relayout_gemm.py` / `relayout_gemm_local.py` | 按 pass 7-head 子集切分 Q/attention 权重；保持原 M/N/K 规则 |
| `single_op_data/relayout_rmsnorm.py` | hidden 1792，除法长度 1536，尾部 0 |
| `single_op_data/relayout_rope.py` | 每个 pass 7 heads；当前 prefill 仍使用 `rope_slice_xor2`，如要取消需按 sin 表重排 + A half-swap |
| `single_op_data/relayout_softmax.py` | 每个 pass 7 heads；矩阵 M/N 方向不要套 decode 的向量 shape |
| `single_op_data/relayout_remote_sum.py` | 每个 pass 内部 4-slice 求和 |
| `relayout_layer0.py` | 拼接两个 pass 的 58-op 图；共享 op 只保留一份 |

### 9.4 Prefill 的坑

1. Prefill 的 M 维是 query 长度，不要和 `heads_per_pass` 混淆；
2. Prefill 的 QK^T/SV 是矩阵，不是 decode 向量；
3. Prefill 的 softmax max/sum 方向是 key 维度；
4. Prefill 如果保留位置相关 RoPE，仍然需要 `rope_slice_xor2` 或等价的 half 数据重排；
5. output projection 的两个 partial 相加仍是线性恒等，不需要新硬件机制。

---

## 10. 一句话总结

> 当前 full-size Decode 不再使用“4 slice 两个 head + block-diagonal”，而是把已验证的 7-head small-size 计算路径复制两次：Pass A 算 head0..6，Pass B 算 head7..13（12/13 padding 为 0）。Q/attention/输出投影 partial 复制两遍，RMSNorm/KV/residual/FFN 共享一次；两个 output projection partial 用现有 add 算子串行相加（residual + out_A + out_B），因此不需要新的硬件机制，也不会重复计算 residual 或 FFN。

---

## 11. RoPE table 版本（`full_rope`）

旧版 full 输出使用位置无关 RoPE 透传，保留在：

```text
python_golden_decode_optimized_full/
single_op_data/install_decode_optimized_full/
model_execplan/examples/layer0_decode_optimized_full.json
model_execplan/output/layer0_decode_optimized_full/
```

新增的 rope table 版本使用独立命名，互不覆盖：

```text
config_full_rope.json
python_golden_decode_optimized_full_rope/
single_op_data/install_decode_optimized_full_rope/
model_execplan/examples/layer0_decode_optimized_full_rope.json
model_execplan/output/layer0_decode_optimized_full_rope/
kv_cache/layer0_kv_cache_h1536_hd128_kv2_a32_rope.npz
```

### 11.1 配置

```json
{
  "rope_mode": "table",
  "rope_query_position": 32,
  "rope_table_dir": "rope_fp32"
}
```

- `rope_mode=table`：使用真实位置相关 RoPE；
- `rope_query_position=32`：当前 decode token 的位置（prefill 已占 0..31）；
- `rope_table_dir=rope_fp32`：`rope_neox_cos/sin_float32_ne2_512.bin`。

### 11.2 Q RoPE

每个 7-head pass 内部：

```text
cos_head = [cos[0:64, pos] | cos[0:64, pos]]
sin_head = [sin[0:64, pos] | -sin[0:64, pos]]
```

- op7：`q * cos_head`；
- op8：`q * sin_head`；
- op9：`op7 + half_swap_per_head(op8)`。

程序 JSON 中：

```text
op8.output.type  = "rope_slice_xor2"    # Pass A Q sin
op13.output.type = "rope_slice_xor2"    # Pass B Q sin
```

只对 sin-mul 输出做 slice 路由，op7/op9（以及 Pass B 的对应 cos/merge）不交换数据。

### 11.3 K RoPE

同样使用每个 KV head 的 cos/sin 表：

```text
op22: K * cos_head
op23: K * sin_head
op24: op22 + half_swap_per_kv_head(op23)
```

程序 JSON 中：

```text
op23.output.type = "rope_slice_xor2"
```

### 11.4 KV cache

`generate_kv_cache()` 在 table 模式下：

```text
位置 t 使用 cos[:, t], sin[:, t]
t = 0 .. attention_length-1
```

因此 cache 是 **位置相关的 roped K**，golden 不再做 `_rope_inverse_rot()`。  
Q 使用位置 `rope_query_position`，与 cache 的每个 key 位置分别做 RoPE 后的点积。

### 11.5 生成命令

```powershell
cd generate_python_golden

python deepseek1.5b_decode_golden_optimized.py --config config_full_rope.json --output-dir python_golden_decode_optimized_full_rope
python run_single_op_decode_optimized.py --config config_full_rope.json --manifest python_golden_decode_optimized_full_rope/manifest.json --install-dir single_op_data/install_decode_optimized_full_rope
python generate_decode_program_json.py --optimized --config config_full_rope.json --manifest python_golden_decode_optimized_full_rope/manifest.json --output model_execplan/examples/layer0_decode_full_rope.json --optimized-output model_execplan/examples/layer0_decode_optimized_full_rope.json
python split_gemv_banks_optimized.py --bank-json model_execplan/examples/layer0_decode_optimized_full_rope.json --install-dir single_op_data/install_decode_optimized_full_rope
```

然后：

```powershell
python model_execplan/main.py generate_python_golden/model_execplan/examples/layer0_decode_optimized_full_rope.json
```

### 11.6 验证

- Q RoPE 与查找表手算结果逐元素一致（max error 0.0，fp16）；
- `op8` / `op23` 的 program JSON 输出 type 为 `rope_slice_xor2`；
- full_rope install：4928 个 tensor 校验通过；
- `model_execplan` 生成成功，`unresolved_control_names` 为空；
- 旧版 full 输出目录完全保留。
