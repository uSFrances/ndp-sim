# NDP-Sim

面向 **DRAM 挂载近存计算（Near-Data Processing, NDP）芯片** 的统一前端、程序 JSON / Golden 数据生成器、硬件合约审计器、执行计划（ExecPlan）编译器与指令/算子打包仿真仓库。

> **架构状态声明**：当前仓库已完成 **Prefill + Decode 泛化工具链** 与 **一键 HuggingFace 入口** 构建；以下所有模型验证、编译与打包指标均在**软件/编译器侧完成（`RTL_executed: false`）**，尚未经过实际硬件/RTL 仿真运行。

---

## 一、项目简介与硬件架构概览

NDP 芯片挂载于 DRAM 之上，Host 负责与芯片协同完成有限层的 Prefill 计算及 KV Cache 写回后的 Decode 计算。本仓库按以下核心硬件约束统一建模与生成标准接口（`program.json` + Golden/Install 打包数据 + `ExecPlan` 指令流）：

- **计算阵列与片间拓扑**：共 `28` 个物理 slice（分为 `7` 组 × 每头 `4` slices，对应多 pass 均匀头调度 `heads_per_pass = 7`）；片间 N2N 环路固定支持 **4-slice 环** 与 **28-slice 环**，通过离线 Q head 聚合实现按组本地化 **`k_local`** KV 调度（减少跨 slice 访问并避免 7B MHA `replicate` 模式容量溢出）。
- **片内存储与恒定行机制**：单 slice 共 `4` Banks，每 Bank 物理容量为 `6144` 行（行 `0..6143`）× `64` 列 × `16 B`（`1024 B/row`，总计 `24 MiB/slice`）；当地址 row `>= 6144`（`6144..6153`）时，AG（地址生成器）不访问 DRAM，而是直接返回对应数据类型的内置 `128-bit` 全 `1` / 全 `0` 常量。
- **全 Bank 并发与大 FFN 分块**：保留 `bank_interleave = 2` 双 Bank 并发通道与 AG 26-bit 位重排（`remapping`）；当 padded `intermediate_size > 16383`（如 Qwen2.5-7B 对齐至 `19712`）时，Prefill 自动触发 FFN K-tiling 分片以严格满足 Ring GEMM `b_k <= 16383` 寄存器上限。

---

## 二、仓库目录结构

仓库当前采用统一分层的长期工程架构（配置见 [pyproject.toml](pyproject.toml)）：

```text
ndp-sim/
├── pyproject.toml                   # 包管理与 ndp-run 入口配置（Python >= 3.10）
├── .gitignore                       # 按目录隔离运行时数据、产物、示例与文档目录
├── frontend/                        # 统一前端与泛化生成链路
│   ├── cli.py                       # 一键 HF/NDP CLI（python -m frontend.cli / ndp-run）
│   ├── paths.py                     # 统一仓库路径常量与 sys.path 管理
│   ├── layout_plan.py               # 维度对齐、k_local KV 分组与 RoPE/Pass 规划
│   ├── tensor_io.py                 # .bin / 128-bit 文本与 Fortran 序张量 I/O
│   ├── adapters/
│   │   ├── hf.py                    # HuggingFace config.json / SafeTensors 适配器
│   │   └── cgraph/                  # llama.cpp cgraph 解析与 relayout 垫片
│   ├── program_gen/
│   │   ├── prefill.py               # 通用 Prefill program.json 生成（含 FFN K-tiling）
│   │   ├── decode.py                # 通用 Decode program.json 生成（bank_interleave=2）
│   │   ├── contract_audit.py        # 静态 ISA、26-bit AG remapping 位级模拟与 6144 行审计
│   │   └── decode_single_op.py      # Decode 单算子程序生成工具
│   └── data_gen/
│       ├── data_loader.py           # 权重、KV cache 与动态/表查 RoPE 加载/合成
│       ├── prefill_golden.py        # Prefill 参考数值执行与切片导出（v9 / numpy 后端）
│       ├── prefill_installer.py     # Prefill Golden 数据打包与 sca_cfg 绑定
│       ├── decode_golden.py         # Decode 优化版 Golden 数据生成
│       ├── decode_ops*.py           # Decode 全算子参考实现
│       ├── decode_installer.py      # Decode 物理切片/Bank 数据安装
│       ├── split_banks.py           # Multi-bank 交织数据拆分（split_install_banks）
│       ├── decode_package.py        # 自包含运行包组装
│       ├── decode_validator.py      # Decode 安装与 ExecPlan 产物一致性校验
│       ├── golden_runtime_v9/       # v9 运行时算子精度查表实现
│       └── relayout/                # 统一硬件内存重排库
├── compiler/
│   ├── execplan/                    # 执行计划与控制寄存器编译器（支持 --output-dir）
│   └── remapping/                   # 地址重排求解与性能分析工具
├── oplib/                           # 硬件算子 JSON 模板、bitstream 与寄存器/SFU 配置
├── configs/
│   ├── models/                      # NDP 标准模型 config*.json 样例
│   ├── hf_presets/                  # 4 个边界 A 类模型 HuggingFace config.json 预设
│   └── prefill_layer0_bank2_fused_v2.json
├── data/                            # 权重 / KV cache 目录（gitignored，仅保留 rope_fp32/*.bin）
├── artifacts/                       # golden / install / execplan / perf 默认输出（gitignored）
├── examples/                        # 验证示例与边界战役输出（gitignored）
├── tests/                           # 完整 unittest 回归套件（42 项测试）
├── scripts/                         # 吞吐估算、读回分析与 slice 运行辅助脚本
├── doc/                             # 方案设计与进度文档（gitignored）
└── archive/                         # 早期 smallsize / 历史脚本留档
```

---

## 三、环境要求与安装

- **Python**：`>= 3.10`
- **基础依赖**：`numpy`（及用于 SafeTensors/HF 权重导出和单测的标准库）

可通过可编辑模式安装包以启用 `ndp-run` 命令，或直接通过 `python -m` 调用：

```bash
pip install -e .
```

如暂不安装，在仓库根目录直接使用 Python 解释器运行 `python -m frontend.cli ...` 即可，前端与编译器模块均通过 [frontend/paths.py](frontend/paths.py) 自动维护路径解析。

---

## 四、快速开始

### 1. 一键运行 HuggingFace 模型目录或预设

针对 **仅含 HF `config.json` 的架构验证**（自动使用确定性合成权重，完成审计、Golden、稠密参考对比、ExecPlan 编译与打包校验）：

```bash
python -m frontend.cli \
  --hf-dir configs/hf_presets/qwen2_5_0_5b \
  --output-dir examples/a_class_campaigns/qwen2_5_0_5b \
  --mode both \
  --kv-mode k_local \
  --layers 1 \
  --synthetic-weights \
  --compile \
  --pack \
  --audit \
  --overwrite
```

如果 `--hf-dir` 目录内包含真实的 `.safetensors`（单文件或分片）权重且未指定 `--synthetic-weights`，流水线会自动先执行 `export_hf_checkpoint` 将权重导出为 NDP `.bin` 格式并推断 `has_qkv_bias` / `has_o_bias`，再跑完后续全流程。

### 2. 一键运行已有 NDP `config.json`（自动关联 `data/` 下真实权重）

```bash
python -m frontend.cli \
  --config examples/deepseek_1.5b_klocal/config_deepseek1.5b_klocal.json \
  --output-dir examples/a_class_campaigns/deepseek_1_5b_real_check \
  --mode both \
  --kv-mode k_local \
  --layers 1 \
  --audit \
  --overwrite
```

每次运行都会在 `<output-dir>/pipeline_report.json` 输出完整的 JSON 报告（包含模型几何、合约审计、稠密参考余弦相似度、`k_local` vs `replicate` 数值一致性、编译指令数与打包状态，并标注 `"RTL_executed": false`）。

### 3. 核心 CLI 参数说明（[frontend/cli.py](frontend/cli.py)）

| 参数 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `--hf-dir` / `--config` | 二选一必填：HF 模型目录（或 `config.json`）或 NDP `config.json` | — |
| `--output-dir` | 战役输出根目录 | 必填 |
| `--mode` | 运行阶段：`prefill` \| `decode` \| `both` | `both` |
| `--kv-mode` | KV 策略：`k_local` \| `replicate` \| `auto` | `k_local` |
| `--layers` | 层数（如 `'1'`、`'2'`）或 HF 层范围（如 `'0'`、`'0-1'`、`'all'`） | `'1'` |
| `--seq-len` | Prefill 序列长度（必须为 `32` 的正整数倍） | `32`（HF） |
| `--decode-attention-length` | Decode 注意力长度（默认与 `--seq-len` 一致） | `seq_len` |
| `--ffn-align` | FFN `intermediate_size` 对齐粒度 | `896` |
| `--backend` | Prefill Golden 计算后端：`v9` \| `numpy` | `v9` |
| `--synthetic-weights` | 强制使用确定性合成权重（忽略磁盘权重/SafeTensors） | `False` |
| `--compile` | 调用 `ExecutionPlanPipeline` 生成编译指令与 `sca_cfg.json` | `False` |
| `--pack` | 生成并校验硬件自包含安装包（自动启用 `--compile`） | `False` |
| `--audit` / `--no-audit` | 执行静态 ISA、AG `remapping` 位级模拟与 6144 行 DRAM 审计 | `--audit` |
| `--check-parity` / `--no-check-parity` | 校验 Prefill 稠密 FP32 参考与 `k_local` vs `replicate` 余弦相似度 | `--check-parity` |
| `--threads` / `--seed` / `--overwrite` | Golden 并行线程数、随机种子与覆盖输出目录标志 | `4` / `0` / `False` |

### 4. 分步模块入口

如需单独调用某一阶段，可直接使用各子模块：

- **HF 权重导出**：`python -m frontend.adapters.hf --help`
- **Prefill 程序 JSON 生成**：`python -m frontend.program_gen.prefill --help`
- **Decode 程序 JSON 生成**：`python -m frontend.program_gen.decode --help`
- **ExecPlan 编译**：`python compiler/execplan/main.py <program.json> --output-dir <dir>`

---

## 五、硬件合约审计与已知边界

[frontend/program_gen/contract_audit.py](frontend/program_gen/contract_audit.py) 在编译与打包前对 Prefill / Decode `program.json` 执行统一静态检查（`audit_prefill_program` / `audit_decode_program` / `audit_program`）：

1. **图连接与 Bank 交织一致性**：无重复 `id`、前向拓扑合法、`B'` 端口声明 `fp16`、`slice_byte_offsets` 16B 对齐且长度为 `28`、非广播边生产/消费端 `bank_interleave` 严格一致。
2. **26-bit AG `remapping` 位级模拟（`phys_bit[p] = log_bit[remap[p]]`）**：校验所有非空 `remapping` 为 `0..25` 严格双射；针对 `k_rope_merge`、`v_bias`（`V_NATIVE_REMAP`）、`ffn_gate` / `ffn_up`（`ffn_gemm_out_remap`）、`ffn_glu`（`ffn_glu_out_remap`）及 `ffn_residual_add.in.B`（`n32_blocks_to_m8n_remap`）执行位级地址映射检验，可直接拦截正逆置换混淆。
3. **寄存器与整除约束**：依据 [control_registers.py](compiler/execplan/src/execution_plan_generator/control_registers.py) 校验证实 Ring GEMM 比例为 `4` 或 `28`、Prefill `b_k <= 16383`、Decode `b_k <= 131071`、`prefill_remote_sum_qkt_4slice` 的 `a_n == 4` 及各 `M/N/K` 硬件分块整除条件。
4. **DRAM 6144 行容量审计**：调用编译器 `AddressPlanner` 并按 `bank_interleave` 正确分摊各 Bank 占用，确认峰值物理行号 `< 6144`（保留 `6144..6153` 常量行空间）。

> **已知非 2 次幂边界提示**：当 `hidden_size = 4096`（如 LLaMA-3.1-8B、LLaMA-2-7B）按 `used_slices = 28, align = 32` 向上对齐到 `4480`（`h_slice = 160 = 5 × 32`，即 `num_n32 = 5`）时，AG 无法在非 2 次幂块数上构建严格 2 次幂双射，审计器会在 `ffn_residual_add.in.B` 上记录 `non-pow2 block counts (num_m8=4, num_n32=5); bit-level bijection bypassed` 告警；如需面向真机 RTL 对 `H = 4096` 做严格 2 次幂位重排，可在 `build_prefill_program(..., pow2_hidden_slice=True)` 切换至按 2 次幂 slice 对齐。

---

## 六、已验证边界 A 类模型与实测基准（`RTL_executed: false`）

基于 [configs/hf_presets/](configs/hf_presets) 与仓内 1.5B 真实权重，实测 1 层全链路结果（`seq_len = 32`，`k_local`）：

| 模型预设 / 校验项目 | 几何与特性 | Prefill (`k_local`) | Decode (`k_local`) | 数值一致性（余弦相似度） |
| :--- | :--- | :--- | :--- | :--- |
| `qwen2_5_0_5b`<br>（`--compile --pack`） | `H=896`, `I=4864→5376`, `Q=14, KV=2`<br>`head_dim=64→128`, 2 passes | `62` ops · `668/6144` 行 (10.89%)<br>指令 `5866` · 打包通过 | `65` ops · `378/6144` 行 (6.17%)<br>指令 `5547` · `validate` `2674` 文件 | Prefill dense `0.999997`<br>k_local vs rep `0.9999997` / `0.9999998` |
| `qwen2_5_7b`<br>（`--compile`） | `H=3584`, `I=18944→19712`, `Q=28, KV=4`<br>4 passes · FFN K-tiling `[10752, 8960]` | `98` ops · `5532/6144` 行 (90.06%)<br>指令 `9133`（`b_k <= 16383`） | `95` ops · `4418/6144` 行 (71.92%)<br>指令 `8265`（`b_k <= 131071`） | Prefill dense `0.999992`<br>k_local vs rep `0.9999997` / `0.9999998` |
| `llama3_1_8b`<br>（`--compile`） | `H=4096→4480`, `I=14336`, `Q=32, KV=8`<br>5 passes · 无 QKV bias · Llama3 scaling | `107` ops · `5021/6144` 行 (81.74%)<br>指令 `9883`（带 `num_n32=5` 告警） | `108` ops · `4336/6144` 行 (70.59%)<br>指令 `9458` | Prefill dense `0.999986`<br>k_local vs rep `0.9999997` / `0.9999998` |
| `llama2_7b`<br>（`--compile`） | `H=4096→4480`, `I=11008→11648`, MHA `Q=KV=32`<br>5 passes · `replicate` 在双模式均溢出 DRAM | `128` ops · `4814/6144` 行 (78.37%)<br>指令 `12136` | `126` ops · `4090/6144` 行 (66.59%)<br>指令 `11114` | Prefill dense `0.999986`<br>k_local vs rep `1.0` / `1.0` |
| `DeepSeek-R1-Distill-Qwen-1.5B`<br>（真实权重 + KV + RoPE） | `H=1536→1792`, `I=8960`, `Q=12, KV=2`<br>自动加载 `data/` 下实权权重与 KV | `55` ops · `1616/6144` 行 (26.32%) | `58` ops · `1025/6144` 行 (16.70%) | Prefill dense `0.999995`<br>k_local vs rep `0.99999998` / `0.99999997` |

---

## 七、测试与更多文档

### 运行单元测试

在仓库根目录执行全量回归测试（最新实测 `42` 项测试全部通过）：

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

各测试模块职责：
- [tests/test_decode_pipeline.py](tests/test_decode_pipeline.py)：Decode Golden、切片逻辑、ExecPlan 寄存器写回与打包幂等性测试。
- [tests/test_layout_and_generic_decode.py](tests/test_layout_and_generic_decode.py)：`LayoutPlan`、`k_local` 调度与通用 Decode 多 pass 编译/打包回归。
- [tests/test_generic_prefill_and_export.py](tests/test_generic_prefill_and_export.py)：HF 权重导出垫片、Prefill 40-op 基线一致性、FFN K-tiling 与 ExecPlan 编译测试。
- [tests/test_hf_oneclick_and_a_class.py](tests/test_hf_oneclick_and_a_class.py)：4 个边界 HF 预设解析、`k_local`/`replicate` 容量边界、合约审计负向用例及 SafeTensors 一键 `--compile --pack --audit` 端到端测试。

### 子模块详细文档

- ExecPlan 编译器与 `control_registers` 说明：[compiler/execplan/README.md](compiler/execplan/README.md)
- 程序 JSON 算子描述规范：[compiler/execplan/README_op_json.md](compiler/execplan/README_op_json.md)
- 地址重排（Address Remapping）求解与性能模型：[compiler/remapping/README.md](compiler/remapping/README.md)
