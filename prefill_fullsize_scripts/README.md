# 单层 Fullsize Prefill 配置包生成说明

本套脚本以 40 算子的 `layer0_bank2_fused_v2` 单层配置为起点，生成 55 算子的 Fullsize Prefill 配置。目标尺寸为 32 个 token、28 个 slice、hidden 1536（物理补齐到 1792）、FFN 8960、12 个有效 Q head、2 个 KV head，head dim 为 128。Attention 分两路，每路为 7 个 Q head 分配空间。

## 生成脚本

| 文件 | 输入、作用和产物 |
| --- | --- |
| `build_study.py` | 读取 `baseline_program.json`，将 40 算子图扩展为 55 算子图。生成符号尺寸图、尺寸已展开的 `prefill_fullsize.resolved.draft.json`、`config_full.json` 和 `head_routes.json`。 |
| `prepare_package_graph.py` | 将逻辑图转成编译入口 `package_src/model_execplan/prefill_fullsize_v1.json`。补齐 QKT/SV 的逐 slice KV head 偏移、RMSNorm 和残差读写映射、K RoPE 重排，以及 op21 的 V 写回映射。 |
| `package_src/model_execplan/main.py` | 原编译器的工程副本。使用对应算子模板和寄存器映射生成各算子的配置位流、配置 JSON 和初始地址计划。这份编译器支持逐 slice 的 KV 子视图字节偏移。 |
| `rebuild_plan.py` | 基于已生成的配置位流重新计算地址与寄存器写入，生成执行计划、安装清单和 `runtime_stream_bases.json`。最后一份文件通过回放指令记录各 slice 生效的读写 stream 基址。 |
| `generate_golden.py` | 读取 `blk.0` 权重、FP32 hidden、RoPE 表与有效 token 数，按 SA 双 MAC、FP16 FTZ、FP32 归约和 SFU LUT 的数值规则生成 55 个算子的逻辑 golden 和 1,540 份重排前的 slice 参考。另行导出 K/V cache 和最终 hidden。 |
| `install_fullsize.py` | 将编译产物复制到新的配置包目录，按 slice、bank 和数据布局打包外部输入与 D 参考，写出两份 SCA JSON 及其本地路径版本。运行时使用外部输入和 QKT 未计算尾区的零初始化，D golden 用于输出比对。 |
| `sv_v_layout.py` | `prepare_package_graph.py` 和 `install_fullsize.py` 共用的 V 布局模块。把 op21 的 V 输出按 SV 原生 `SA_N8_K2_N4_per_head32` 布局打包，保持各 KV head 的 32 通道块连续。 |

`validate_reference.py` 提供权重读取和 NumPy 数学参考，供 `generate_golden.py` 调用。`analyze_readback.py` 提供 D 回读解析与误差比较，供 v9 发布脚本使用。两套 `golden_runtime*` 目录附有对应的 Windows x64 SA 数值核、SFU 实现和系数快照。v9 的 SA 数值核增加了精确抵消结果为零时的处理。

## 本地生成顺序

解压后从 `prefill_fullsize_20261110/` 执行下列命令。编译使用 Python、NumPy 和 Matplotlib。随附的 golden DLL 适用于 Windows x64。脚本的生成命令在本地执行。

### 1. 生成算子图、配置位流和执行计划

```powershell
python -B build_study.py
python -B prepare_package_graph.py
python -B package_src/model_execplan/main.py package_src/model_execplan/prefill_fullsize_v1.json
python -B rebuild_plan.py
```

编译结果位于 `package_src/model_execplan/output/prefill_fullsize_v1/`。当前默认使用 v8 修正后的 V 写回布局。`prepare_package_graph.py --legacy-v7-v-layout` 供历史问题复现。

### 2. 生成 v9 数值参考

运行前需具备以下输入。

- `--weights` 指向原模型的逐 tensor BIN 权重目录，包含 `blk.0` 的 attention、FFN 和 RMSNorm 权重及对应投影 bias。脚本按 `blk.0.<tensor>_shape<rows>x<cols>` 前缀查找。
- `--rope` 指向包含 `rope_neox_cos_float32_ne2_512.bin` 和 `rope_neox_sin_float32_ne2_512.bin` 的目录。
- 包内 `reference_input.npy` 是原测试使用的 FP32 `[1536,32]` hidden。可通过 `--input` 指定同格式输入。
- 数值参考生成结束前会核对原包和工作副本。请准备逐文件匹配 `baseline_manifest.json` 的原基准配置包及 `baseline/` 副本。清单中的 `source` 默认指向当前目录下的 `baseline_original/`，也可在解压副本中改为原基准包的实际路径。

将命令中的权重、RoPE 目录替换为实际路径。输出目录须尚未存在。

```powershell
python -B generate_golden.py --weights "<权重目录>" --rope "<RoPE目录>" --input reference_input.npy --valid-length 32 --runtime golden_runtime_v9 --output golden_fullsize/valid32_v9
```

复核旧版参考时可显式指定 `--runtime golden_runtime`，并选择另一输出目录。`--valid-length 23` 可生成 23 个有效 token 的用例，计算图仍保留 32 个位置。

### 3. 装配本地配置包

```powershell
python -B install_fullsize.py --compiled package_src/model_execplan/output/prefill_fullsize_v1 --golden golden_fullsize/valid32_v9 --name prefill_fullsize_example --output packages/prefill_fullsize_example
```

`sca_cfg.local.json` 与 `sca_cfg_D.local.json` 使用包内相对路径。`sca_cfg.json` 与 `sca_cfg_D.json` 使用脚本预设的服务器安装根目录和 `--name` 拼出路径；这一步仅生成本地文件。数值参考生成、数据装包和 RTL 验收分别产出各自的结果。

## 历史版本封装

| 脚本 | 用途及需要的历史输入 |
| --- | --- |
| `finalize_package.py` | 将已完成本地校验的 v4 候选目录与校验记录封装为部署 ZIP。入口固定读取 v4。 |
| `build_delta_v7.py` | 在已建好的 v7 候选包上补齐验证记录和哈希，按已有 v4–v6 文件计算逐文件差分，生成 `delta_v7.zip`。 |
| `build_delta_v8.py` | 冻结已经修复 V→SV 接口的 v8 候选包，相对已冻结的 v7 打出 `delta_v8.zip` 并校验改动范围。 |
| `freeze_reference_v9.py` | 在已有 v8、v9 候选目录及本地检验结果的基础上，复核实际加载文件的 SHA-256 一致性，冻结 v9 参考和来源记录。 |
| `archive_candidate.py` | 读取已冻结候选目录的 `SHA256SUMS.json`，校验清单后为指定版本生成带 `RTL_pending` 标志的 ZIP。 |
| `finalize_reference_v9.py` | 读取 v8 验收 ZIP、对应服务器验收记录和已冻结的 v9 候选目录，用 v8 实际 RTL 回读重新比对 v9 修正参考并生成 v9 发布 ZIP。历史实际运行使用 v8 配置。 |

本 ZIP 收录生成脚本、编译器、基础图、参考 hidden 和数值核。完整模型权重、外置 RoPE 数据、原配置包、预生成位流和数据、历史候选包与 RTL 回读证据需从原工作目录或归档取得。历史封装脚本还会读取对应版本保存的校验脚本与报告。若需复现已验收发布 ZIP，应使用对应版本的冻结文件和验收记录。

ZIP 根目录的 `SHA256SUMS.txt` 记录说明文档及随包文件的 SHA-256。
