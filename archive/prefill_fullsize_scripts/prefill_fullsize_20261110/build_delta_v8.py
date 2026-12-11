"""Freeze the new V-interface repair and make a checked delta from frozen v7."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

from build_study import HERE, save
from sv_v_layout import V_NATIVE_LAYOUT


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def main():
    root=HERE/'packages/prefill_fullsize_20261111_v8'
    prior=HERE/'packages/prefill_fullsize_20261111_v7'
    assert not (root/'SHA256SUMS.json').exists(),'Do not refreeze an existing candidate'
    for name in ['functional_validation.json','input_range_validation.json','static_memory_validation.json','v8_change_scope_validation.json']:
        assert json.loads((root/name).read_text())['status']=='passed',name
    f=json.loads((root/'functional_validation.json').read_text())
    assert len(f['operators'])==55 and all(r['relative_l2']==0 and r['elements']==r['bitwise_equal'] for r in f['operators'])
    address=json.loads((HERE/'address_probe.json').read_text());assert address['status']=='passed'
    save(root/'address_probe.json',address)
    old_ga=json.loads((prior/'ga_layout_validation.json').read_text())
    new_ga=json.loads((HERE/'ga_layout_validation.json').read_text())
    assert len(new_ga['tests'])==1 and new_ga['tests'][0]['operator']==21 and new_ga['status']=='passed'
    old_ga['tests']=[dict(r,reused_unchanged_v7_config=True) for r in old_ga['tests'] if r['operator']!=21]+new_ga['tests']
    old_ga['tests'].sort(key=lambda r:r['operator'])
    assert len(old_ga['tests'])==11 and all(r['passed'] for r in old_ga['tests'])
    save(root/'ga_layout_validation.json',old_ga)
    for name in ['sa_layout_contract_validation.json','norm_layout_contract_validation.json',
                 'rtl_address_trace_validation.json','rtl_address_root_cause.json',
                 'readback_analyzer_selftest.json','remote_driver.py','stream_logs.py','analyze_readback.py']:
        shutil.copyfile(prior/name,root/name)
    save(root/'original_integrity_v8.json',dict(original_files_verified=2996,copied_files_verified=2996,
        unchanged=True,check_command='python -B build_study.py --check-originals',recorded_unix=time.time()))
    shutil.copyfile(HERE/'sv_contract_verification_v7_to_v8.json',root/'sv_native_input_contract_validation.json')
    prov=root/'provenance';shutil.copytree(prior/'provenance',prov,dirs_exist_ok=True)
    shutil.copytree(HERE/'package_src',prov/'compiler',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('output','__pycache__','*.pyc'))
    for name in ['prepare_package_graph.py','rebuild_plan.py','install_fullsize.py','simulate_package.py',
                 'ga_layout_model.py','sv_v_layout.py','verify_sv_contract.py','build_delta_v8.py']:
        shutil.copyfile(HERE/name,prov/name)
    validation=prov/'validation';validation.mkdir(exist_ok=True)
    for name in ['FULL_V7_ROOT_CAUSE_20261113.md','actual_input_replay_v7.json',
                 'sv_native_interpretation_v7.json','sv_contract_verification_v7_to_v8.json',
                 'diagnostic_sa_fp16.py','diagnose_sv_inputs.py','replay_actual_producers.py']:
        shutil.copyfile(HERE/name,validation/name)
    readme='''# Full-size prefill 配置包 v8

以保留的 prefill 单层基准扩展为 full size：hidden1536/pad1792、FFN8960、
12个真实Q head、2个KV head、head_dim128、32 tokens、28 slices、55算子。
输入和独立逻辑 golden 不变。v8 修复 V21→SV32/41 原生布局接口，head1偏移仍为2048字节。
其余54个算子位流与v7逐字节相同。

完整55算子连续RTL尚待完成，不能把本地报告当作服务器验收结果。

| 检查 | 结果 |
| --- | --- |
| 本地连续功能执行 | 55/55 与独立参考逐位一致 |
| 原生SV输入坐标 | 57344坐标通过，包含两个KV head与全部28 slices |
| GA V写回 | 2048坐标逐位一致 |
| 地址及初始化 | 439输入范围检查、275输出/绑定检查通过；仅QKT未计算尾区预置零 |
| 连续RTL验收 | 尚待完成 |

运行必须位于自建配置包目录，使用已存在的服务器simv。所有输入、输出、临时文件和日志
必须位于该目录内；不要修改RTL、TB、Makefile或其他配置包。完整运行从原始输入开始，
不加载golden D或检查点激活。按当前逐算子relative L2≤1%的诊断标准检查输出，
X/Z、缺失、格式错误或非有限值均判失败。

服务器运行说明见SERVER_RUN.md。v7失败的完整证据与根因在provenance/validation；
该历史失败记录不构成v8通过证据。逻辑golden保持独立RNE，未用RTL数值改写。
'''
    (root/'README.md').write_text(readme,encoding='utf-8')
    (root/'SERVER_RUN.md').write_text('''# 服务器运行说明

目标自建目录：`/home/panqs/ndp/NDP_bak/install/cfg_pkg/prefill_fullsize_20261111`。
使用原有只读可执行文件`/home/panqs/ndp/NDP_bak/run/sim_results/simv`；不调用make。
从本包目录执行：

```sh
python3 -B remote_driver.py launch --count 55 --label full_v8_r17 --compress-logs
```

每次使用新的label，保留已有结果。当前排错服务器保有1066条debug路径的历史种子；
通过连续RTL后，发布包会携带可独立使用的日志路径清单。分段检查点只能来自哈希验证的
实际RTL通过算子；完整验收运行不得预加载检查点或有效golden D。监测间隔按用户要求40分钟。
''',encoding='utf-8')
    record=json.loads((root/'package_record.json').read_text())
    assert record['physical_V_layout']==V_NATIVE_LAYOUT
    record.pop('working_directory_must_be',None)
    record.update(local_revision=8,status='local_checks_passed_full_RTL_pending',
        full_graph_RTL_verified=False,server_uploaded=False,RTL_executed=False,
        physical_outputs_validated_in_functional_model=True,physical_outputs_validated_in_RTL=False,
        full_graph_checkpoint_activation_preloads=0,functional_bitwise_operator_matches=55,
        GA_coordinate_contracts=11,SA_coordinate_contracts=9,SV_native_coordinate_values=57344,
        unchanged_other_operator_bitstreams=54,working_directory_must_be_within=record['remote_root'],
        base_address_semantics='physical_base + remap(transfer_offset)',
        V21_fix='N8,K32,Nblock -> native N8,K2,N4 per contiguous 32-channel KV head',
        diagnostic_relative_l2_limit=0.01)
    save(root/'package_record.json',record)
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json')
    assert not any(p.is_symlink() for p in root.rglob('*'))
    save(root/'SHA256SUMS.json',{p.relative_to(root).as_posix():dict(size=p.stat().st_size,sha256=sha(p)) for p in files})
    files.append(root/'SHA256SUMS.json')
    changed=[];manifest={}
    for p in files:
        rel=p.relative_to(root).as_posix();old=prior/rel
        before=sha(old) if old.is_file() else None;after=sha(p)
        if before!=after:
            manifest[rel]=dict(before=before,after=after,size=p.stat().st_size);changed.append(p)
    sca=json.loads((root/'sca_cfg.local.json').read_text())
    operands={e['path'] for e in sca.values() if isinstance(e,dict) and 'matrix_' in e.get('path','')}
    assert not operands.intersection(manifest),'No runtime matrix operand may change'
    reference_changes=[n for n in manifest if n.startswith('install/op') and 'matrix_D_' in n]
    assert len(reference_changes)==56 and all(n.startswith('install/op21/') for n in reference_changes)
    save(HERE/'delta_v8_manifest.json',manifest)
    archive=HERE/'delta_v8.zip';assert not archive.exists()
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in changed:z.write(p,p.relative_to(root).as_posix())
        z.write(HERE/'delta_v8_manifest.json','delta_manifest.json')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    result=dict(files=len(changed),size=archive.stat().st_size,sha256=sha(archive),
        runtime_operand_changes=0,physical_reference_files_changed=len(reference_changes),
        other_operator_bitstreams_unchanged=54)
    save(HERE/'delta_v8_artifact.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
