# llamacpp_cgraph_parse — 基于 llama.cpp 计算图的 Golden 生成 / Oplist 生成 / 数据重排流水线

> 本目录由 `llamacpp-cgraph` 分支合并进入 main（merge 提交 `d0b7fa3`，分支头 `9735fd9`），
> 是对既有"手写 Python 模型"流水线（`deepseek1.5b_3_time_golden_smallsize.py` 等）的替代方案。

## 1. 这个分支做了什么

一句话概括：**不再手写 Transformer 推理代码，而是直接读取 llama.cpp 导出的计算图（`cgraph.json`），
用它驱动三件事——①逐算子生成 Python Golden 数据；②把计算图翻译成硬件执行计划（oplist）；
③把 Golden 数据按硬件 slice 拓扑切片重排（relayout）。**

合并的 4 个提交：

| 提交 | 内容 |
|------|------|
| `2d997b2` | 新增 cgraph 解析框架，初步实现 Golden 与 oplist 生成 |
| `046b2d2` | 同步 origin/main |
| `81137dd` | 完成 Golden 与 oplist 生成（golden_ops 算子库、模板合并、op 映射） |
| `9735fd9` | 尝试实现算子数据 relayout（6 个重排脚本 + 一键调度脚本） |

新模型规模对齐 `DeepSeek-R1-Distill-Qwen-1.5B-f16.gguf`（当前仅支持该模型、仅生成第 0 层）：
`config.json` 中 `hidden_size=1536`（padding 到 1792）、12 个 Q head（padding 到 14）、2 个 KV head、`head_dim=128`、`sequence_length=6`。

## 2. 与旧流水线的关系

| | 旧流水线（Prefill/Decode，见上级 README） | 本流水线（llamacpp_cgraph_parse） |
|------|------|------|
| 模型来源 | 手写 numpy Transformer 脚本 | llama.cpp 导出的 `cgraph.json` + 权重/输入 `.bin` |
| 一致性 | 需人工保证与 llama.cpp 行为一致 | 直接复用 llama.cpp 的节点拓扑、算子顺序、权重数据 |
| dtype/数值 | 脚本内约定 | 按 cgraph 节点 dtype 与节点名前缀规则自动决定 |
| 产出 | `python_golden/` + `single_op_data/install/` | `python_golden/`（同名复用）+ `model_execplan/data/` |

两套流水线相互独立、可并存；`llamacpp_cgraph/` 导出数据目录已加入 `.gitignore`，不入库。

## 3. 目录结构

```
generate_python_golden/
├── config.json                          # 模型/硬件参数（新规模：1536 hidden / 12+2 heads）
├── rope_fp32/                           # RoPE cos/sin 预计算表（复用）
│
├── llamacpp_cgraph_parse/               # ★ 本分支新增
│   ├── README.md                        # 本文件
│   ├── golden_ops.py                    # oplib：numpy 算子库（含硬件对齐数值语义 + sub-op 追踪）
│   ├── generate_golden_smallsize.py     # ① Golden 生成入口：解析 cgraph 并逐节点执行
│   ├── generate_layer0_oplist.py        # ② Oplist 生成入口：cgraph 节点 → 硬件算子模板合并
│   ├── relayout.sh                      # ③ Relayout 一键调度（Linux bash，使用 ../.venv）
│   └── relayout/
│       ├── relayout_softmax.py          #   Softmax（含 sub-op：max / sub_SFU / sum_SFU / mul）
│       ├── relayout_rope.py             #   RoPE（mul_cos / mul_sin / add_final）
│       ├── relayout_rmsnorm.py          #   RMS Norm（sum_mac / remote_sum / mac_SFU / mul_MN_M）
│       ├── relayout_remote_sum.py       #   跨片归约
│       ├── relayout_regular.py          #   通用逐元素（Add / Mul / SiLU）
│       └── relayout_gemm_local.py       #   Local GEMM（QK^T / SV）
│
└── model_execplan/
    ├── op_json/*.json                   # 硬件算子模板（softmax.json、gemm_ring.json …，复用）
    └── data/                            # ★ relayout 产出目录
```

## 4. 整体流水线

```mermaid
flowchart TD
    subgraph SRC["输入源（不入库）"]
        A0["llama.cpp 推理<br/>DeepSeek-R1-Distill-Qwen-1.5B-f16.gguf"]
        A1["llamacpp_cgraph/<br/>cgraph.json + 权重/输入 .bin（列优先）"]
        A0 -->|导出计算图| A1
    end

    subgraph GOLDEN["① Golden 数据生成 generate_golden_smallsize.py + golden_ops.py"]
        B1["TensorStore<br/>按 F 序(列优先)加载全部 leaf 张量"]
        B2["run_transformer<br/>遍历 cgraph nodes 逐节点执行<br/>(ADD/MUL/MUL_MAT/RMS_NORM/ROPE/<br/>SOFT_MAX/GLU/GET_ROWS/…)"]
        B3["python_golden/<br/>每个算子 in0/in1/out 的 .bin<br/>+ sub_ops/ 复杂算子中间张量"]
        B1 --> B2 --> B3
    end

    subgraph OPLIST["② Oplist 生成 generate_layer0_oplist.py"]
        C1["get_oplist<br/>节点 op+名字前缀 → 硬件算子别名<br/>(按硬件约束插入拆分算子)"]
        C2["merge_templates<br/>算子模板全局重编号<br/>+ 重写 source 引用(含 op-N 负偏移)"]
        C3["执行计划 JSON<br/>+ *_op_listing.json 来源映射"]
        C1 --> C2 --> C3
    end

    subgraph RELAYOUT["③ Relayout 切片重排 relayout.sh"]
        D1[relayout_softmax.py]
        D2[relayout_rope.py]
        D3[relayout_rmsnorm.py]
        D4[relayout_remote_sum.py]
        D5[relayout_regular.py]
        D6[relayout_gemm_local.py]
    end

    A1 -->|leaf 权重/输入| B1
    A1 -->|nodes 拓扑| C1
    A2["config.json"] --> B2
    A2 --> C2
    A3["rope_fp32/ cos·sin 表"] --> B2
    T1["model_execplan/op_json/*.json<br/>算子模板"] --> C2

    B3 --> D1 & D2 & D3 & D4 & D5 & D6
    A2 --> D1 & D2 & D3 & D4 & D5 & D6

    D1 & D2 & D3 & D4 & D5 & D6 --> E["model_execplan/data/按类别分目录<br/>opN/sliceNN/<br/>matrix_ABCD_linearized_128bit.bin<br/>+ *_decimal*.txt"]

    F0["model_execplan/main.py<br/>(已有指令生成器)"] --> E0["硬件仿真指令"]
    C3 --> F0
    E -.可级联.-> F0
```

三个子流程说明：

1. **Golden 生成**（`generate_golden_smallsize.py`）：按 cgraph 的 `n_leafs` 把权重/输入以 Fortran 列优先
   加载进 `TensorStore`，再按 `nodes` 拓扑序逐节点调用 `golden_ops.oplib` 执行，每执行一个节点就把
   该算子的输入/输出张量落盘，形成后续重排与硬件对比的黄金数据。
2. **Oplist 生成**（`generate_layer0_oplist.py`）：把 llama.cpp 的每个节点翻译成硬件算子模板别名，
   并为适配硬件在适当位置插入拆分算子；再把模板 JSON 合并成一张总执行计划图。
3. **Relayout**（`relayout.sh`）：按算子类别分别把 Golden `.bin` 切片、重排、转成硬件安装格式。

## 5. 组件详解

### 5.1 `generate_golden_smallsize.py` + `golden_ops.py` — Golden 生成

**输入**：`-i <path>/cgraph.json`（同目录下需有 cgraph 引用的张量 `.bin`）、`-o` 输出目录。

**关键设计**：

- **列优先 everywhere**：所有张量按 `order='F'` 读写，与 llama.cpp/ggml 内存布局一致。
- **dtype 由节点前缀决定**（硬件输出精度约定）：

  | 节点 | 输出 dtype |
  |------|-----------|
  | `Vcur-` 的 ADD、`attn_norm-`/`ffn_norm-` 的 MUL | fp16 |
  | `Qcur-/Kcur-/Vcur-/kqv-/node_/ffn_gate-/ffn_up-/ffn_out-` 的 MUL_MAT | fp16 |
  | `ROPE`、`SOFT_MAX`、SWIGLU 的门控乘 | fp16 |
  | `kq-` 的 MUL_MAT（QK^T）及其余默认 | fp32 |

- **硬件对齐数值语义**：MUL_MAT 使用高精度累加器模拟硬件 SUMMAC；RMS Norm 的平方和按
  `fp32 fma(a, b, acc)` 逐元素累加（`fp32_fma_accumulate`，优先 `math.fma`），保证与硬件 bit-exact。
- **sub-op 追踪**：RMS Norm（`sum_mac`→`remote_sum`→`mac_SFU`→`mul_MN_M`）、
  Softmax（`add_MN_MN`→`max`→`sub_SFU`→`sum_SFU`→`mul_MN_M`）、
  RoPE（`mul_cos`/`mul_sin`/`add_final`）的每一步中间张量单独存入 `python_golden/sub_ops/`，
  供硬件分步验证。
- **特殊节点处理**：`RESHAPE/VIEW/CONT` 做视图重塑、`PERMUTE` 做转置；
  `SET_ROWS` 目前透传（KV cache 写回路径，层内无消费者）；遇到 `norm-1` 即停止（只生成第 0 层）。

**产出**：`python_golden/blk.0_<节点名>_op-<op>_in0/in1/out_shape<WxHxCxN>_dtype_*.bin`
及 `sub_ops/` 下的中间张量，全部 F 序展平。

### 5.2 `generate_layer0_oplist.py` — Oplist / 执行计划生成

**输入**：`-i cgraph.json`、`--template <算子模板目录>`（通常 `model_execplan/op_json/`）、
`--config config.json`、`-o` 输出执行计划路径。

**节点 → 硬件算子映射**（含为适配硬件而插入的拆分算子）：

| llama.cpp 节点 op | 节点名前缀 | 产出的硬件算子别名 |
|------|------|------|
| MUL | `attn_norm-` | `mul_fp32MN_fp32N_fp16MN` + **`rmsnorm_kv`** + `mul_fp32MN_fp32N_fp16MN_kv`（拆两段适配硬件） |
| MUL | `ffn_norm-` | `mul_fp32MN_fp32N_fp16MN` |
| ADD | `Qcur-` / `Kcur-` / `Vcur-` | `add_fp16MN_fp32N_fp32MN` / `…_k` / `add_V_fp16MN_fp32N_fp16MN` |
| ADD | `ffn_inp-` / `l_out-` | `add_fp32MN_fp16MN_fp32MN_residual` / `…_out` |
| MUL_MAT | `Qcur-` / `Kcur-` / `Vcur-` | `gemm_ring` / `gemm_ring_k` / `gemm_ring_v` |
| MUL_MAT | `kq-` | `gemm_local_qkt` + **`remote_sum_fp32MN_fp32MN`**（partial 求和拆出） |
| MUL_MAT | `kqv-` | `gemm_local_sv` |
| MUL_MAT | `node_`（attn 输出） | `gemm_ring` |
| MUL_MAT | `ffn_gate-` / `ffn_up-` / `ffn_out-` | `gemm_ring_ffn_gate` / `…_up` / `…_out` |
| RMS_NORM | — | `rmsnorm` |
| ROPE | `Qcur-` / `Kcur-` | `rope` / `rope_k` |
| SOFT_MAX | — | `softmax` |
| GLU(SWIGLU) | — | **拆为** `silu` + `mul_fp32MN_fp16MN_fp16MN` |
| SET_ROWS / GET_ROWS | — | 忽略 |
| RESHAPE / PERMUTE / CONT / VIEW | — | 忽略 |

**模板合并机制**（`merge_templates`）：

1. 读取 `config.json` 作为整体 `params`，并统计所有模板的最大 `used_slices`；
2. 依 oplist 顺序逐个加载模板 JSON，为其中每个算子分配全局新 ID（`op0, op1, …`）；
3. 重写模板内的 `source` 引用：内部引用（`op0`…）映射到新 ID；
   跨模板的负偏移引用（`op-1`、`op-2`…）指向全局列表倒数第 N 个算子，越界则标为 `external`；
4. 生成 `{"params", "used_slices", "operators"}` 单文件执行计划，另存
   `<输出名>_op_listing.json`（新 op ID → `模板名::旧ID` 来源映射，便于回溯定位）。

### 5.3 `relayout.sh` + `relayout/*.py` — 数据切片重排

**输入**：`-i <golden 目录>`（默认 `../python_golden`）、`-o <输出目录>`（默认 `../../model_execplan/data`）、
`--config ../config.json`。`relayout.sh` 一键按顺序执行 6 类重排（需 Linux/bash + `../../.venv`）：

| 脚本 | 处理对象 | 备注 |
|------|---------|------|
| `relayout_softmax.py` | `*_op-soft_max_subop-*.bin` | 输入 A 端口乘 `√128` scale；mask 走 op0 的 C 端口；输出 `install/` + `install_beforerelayout/` |
| `relayout_rope.py` | RoPE 的 mul_cos/mul_sin/add_final sub-op | sin 表/输入半区交换，消除跨 slice 路由 |
| `relayout_rmsnorm.py` | RMS Norm 主算子 + 4 个 sub-op | 按 (M=行, N=28 slice) 二维切分 |
| `relayout_remote_sum.py` | QK^T partial 跨片归约 | 4-slice remote_sum 布局 |
| `relayout_regular.py` | Add / Mul / SiLU 主算子 | 通用逐元素切分 |
| `relayout_gemm_local.py` | `op-mul_mat`（QK^T / SV）local GEMM | 输出至 `data/gemm_local/` |

**产出格式**（每类脚本一致）：按 `<算子实例>/op<N>/slice<NN>/` 组织，
每 slice 生成 `matrix_<A|B|C|D>_linearized_128bit.bin`（硬件加载格式，端口名由 `in0/in1/out` 映射），
另附 `*_decimal_1d.txt`（重排后）与 `*_decimal_<R>x<C>.txt`（重排前矩阵视图）十进制可读文件。

> `relayout_gemm_ring.py` 尚未实现，`relayout.sh` 中以注释占位（对应 oplist 里的 7 个 `gemm_ring*`）。

## 6. 使用方法

前置：llama.cpp 侧导出计算图到 `generate_python_golden/llamacpp_cgraph/`（`cgraph.json` + 张量 `.bin`，该目录已被 gitignore）。

```bash
cd generate_python_golden/llamacpp_cgraph_parse

# ① Golden 生成（python_golden/ + sub_ops/）
python3 generate_golden_smallsize.py \
    -i ../llamacpp_cgraph/cgraph.json \
    -o ../python_golden

# ② Oplist / 执行计划生成
python3 generate_layer0_oplist.py \
    -i ../llamacpp_cgraph/cgraph.json \
    -o ../../model_execplan/examples/layer0.json \
    --template ../../model_execplan/op_json \
    --config ../config.json

# ③ Relayout（Linux/bash，一键执行 6 类重排）
bash relayout.sh
```

步骤 ② 会同时输出 `layer0_op_listing.json`（op 来源映射）到同目录。
执行计划 JSON 可直接交给既有 `model_execplan/main.py` 生成硬件指令。

## 7. 已知限制与 TODO

- 目前**只支持 `DeepSeek-R1-Distill-Qwen-1.5B-f16.gguf`** 的节点命名，且**只生成第 0 层**（遇到 `norm-1` 停止）。
- `SET_ROWS` 暂为透传（KV cache 写回，层内无消费者）；`GET_ROWS` 的 golden 数据暂不落盘。
- ROPE 的 cos/sin 表硬编码指向 `../rope_fp32`（ne2=512 表）。
- `relayout_gemm_ring` 未实现（ring GEMM 共 7 个算子暂无法重排）。
- `cgraph.json` 中 ROPE 节点的部分字段（leaf 6、param）尚未消费，见代码 TODO 注释。

## 8. 本次合并涉及的目录外改动

| 文件 | 改动 |
|------|------|
| `.gitignore` | 新增忽略 `llamacpp_cgraph/`（llama.cpp 导出数据不入库） |
| `config.json` | 合并冲突解决：保留 main 侧的 `hidden_size_padded` / `num_attention_heads_padded` 字段（新规模 1536/1792、12/14 heads） |
| `../gen_layer0_oplist.py` | 小重构：`merge_templates()` 返回值改为 `tuple[dict, dict]`（新增 op→模板来源映射），与本目录同名脚本逻辑对齐 |
