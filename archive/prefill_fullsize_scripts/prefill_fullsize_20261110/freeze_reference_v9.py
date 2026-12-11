"""Freeze a corrected-reference candidate with exactly the active v8 runtime bytes."""
import hashlib
import json
from pathlib import Path
import shutil

from build_study import HERE, save


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def main():
    root=HERE/'packages/prefill_fullsize_20261111_v9'
    old=HERE/'packages/prefill_fullsize_20261111_v8'
    assert not (root/'SHA256SUMS.json').exists(), 'Never refreeze an existing candidate'
    eq=json.loads((root/'runtime_equivalence_v8_v9.json').read_text(encoding='utf-8'))
    assert eq['status']=='passed' and eq['loaded_runtime_files']==1572
    for name,digest in eq['loaded_file_sha256'].items():
        assert sha(old/name)==sha(root/name)==digest, name
    for name in ('sca_cfg.json','sca_cfg.local.json','sca_cfg_D.json','sca_cfg_D.local.json','runtime_stream_bases.json'):
        assert (old/name).read_bytes()==(root/name).read_bytes(),name
    functional=json.loads((root/'functional_validation.json').read_text(encoding='utf-8'))
    assert functional['status']=='passed' and len(functional['operators'])==55
    assert all(r['elements']==r['bitwise_equal'] and r['nonfinite']==0 for r in functional['operators'])
    for name in ('input_range_validation.json','static_memory_validation.json'):
        assert json.loads((root/name).read_text(encoding='utf-8'))['status']=='passed'
    address=json.loads((HERE/'address_probe.json').read_text(encoding='utf-8'))
    assert address['status']=='passed' and len(address['tests'])==275
    save(root/'address_probe.json',address)
    for index in range(55):
        declared=next((root/'config'/f'op{index}').glob('*bitstream_128b.bin'))
        loaded=next((root/'install/cfg_pkg').glob(f'op{index}_*bitstream_128b.bin'))
        assert declared.read_bytes()==loaded.read_bytes(),index
    for length in (32,23):
        case=HERE/f'golden_fullsize/valid{length}_v9'
        assert json.loads((case/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    regression=json.loads((HERE/'zero_guard_validation.json').read_text(encoding='utf-8'))
    assert regression['status']=='passed' and regression['uses_RTL_output_values'] is False
    for name in ('remote_driver.py','stream_logs.py','analyze_readback.py'):
        shutil.copyfile(old/name,root/name)
    seed=next((HERE/'server_results/full_v7_r07_final_evidence_20261113').rglob('compressed_logs.json'))
    compressed=json.loads(seed.read_text(encoding='utf-8'))
    assert compressed['status']=='passed'
    paths=sorted(Path(row['path']).relative_to('sim_results').as_posix() for row in compressed['files'])
    assert len(paths)==len(set(paths)) and all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in paths)
    save(root/'log_stream_paths.json',paths)
    source=(root/'stream_logs.py').read_text(encoding='utf-8')
    line="        paths=sorted(p.relative_to(seed) for p in Path(seed).rglob('*.log') if p.is_file())"
    assert source.count(line)==1
    source=source.replace(line,"        if Path(seed).is_dir():\n    "+line+"\n        else:\n            paths=[Path(p) for p in json.loads(Path(__file__).with_name('log_stream_paths.json').read_text(encoding='utf-8'))]")
    compile(source,'stream_logs.py','exec')
    (root/'stream_logs.py').write_text(source,encoding='utf-8')
    prov=root/'provenance';prov.mkdir(exist_ok=True)
    shutil.copytree(HERE/'package_src',prov/'compiler',dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('output','__pycache__','*.pyc'))
    runtime=prov/'golden_runtime_v9';runtime.mkdir(exist_ok=True)
    for name in ('sa_dual_mac.cpp','sa_dual_mac.dll','SFU_Coeff.zip','sfu_bitexact_probe.py','build.cmd','compile.log'):
        shutil.copyfile(HERE/'golden_runtime_v9'/name,runtime/name)
    for name in ('build_study.py','prepare_package_graph.py','rebuild_plan.py','install_fullsize.py',
                 'simulate_package.py','generate_golden.py','validate_golden.py','probe_package_layout.py',
                 'probe_input_ranges.py','audit_static_memory.py','sv_v_layout.py','ga_layout_model.py',
                 'audit_actual_loaded_state_v8.py','exact_dual_mac_oracle.py','validate_zero_guard.py',
                 'freeze_reference_v9.py','head_routes.json','config_full.json','prefill_fullsize.resolved.draft.json',
                 'baseline_manifest.json','baseline_program.json','package_src_initial_manifest.json','reference_input.npy'):
        shutil.copyfile(HERE/name,prov/name)
    validation=prov/'validation';validation.mkdir(exist_ok=True)
    for name in ('zero_guard_validation.json','zero_guard_build_record.json','FULL_V7_ROOT_CAUSE_20261113.md',
                 'actual_loaded_register_state_v8_audit.json','gate49_dual_mac_prefix_diagnosis_v7.json',
                 'sv_native_repair_diagnosis_v8.json','sv_contract_verification_v7_to_v8.json'):
        shutil.copyfile(HERE/name,validation/name)
    for length in (32,23):
        for name in ('manifest.json','verification.json'):
            shutil.copyfile(HERE/f'golden_fullsize/valid{length}_v9'/name,prov/f'golden_valid{length}_{name}')
    reference_changes=[]
    for p in sorted((root/'install').rglob('*matrix_D*')):
        if p.is_file():
            rel=p.relative_to(root)
            if sha(p)!=sha(old/rel):reference_changes.append(rel.as_posix())
    save(root/'reference_revision_changes.json',dict(status='passed',source_runtime_revision=8,
        corrected_reference_revision=9,changed_reference_files=reference_changes,
        runtime_input_or_instruction_bytes_changed=0,
        declaration_copies_normalized=True,reference_repair_uses_RTL_output_values=False))
    record=json.loads((root/'package_record.json').read_text(encoding='utf-8'))
    record.pop('working_directory_must_be',None)
    record.update(local_revision=9,status='local_checks_passed_corrected_reference_full_RTL_pending',
        full_graph_RTL_verified=False,server_uploaded=False,RTL_executed=False,
        physical_outputs_validated_in_functional_model=True,physical_outputs_validated_in_RTL=False,
        functional_bitwise_operator_matches=55,source_identical_runtime_revision=8,
        golden_runtime_relative_path='provenance/golden_runtime_v9',
        golden_runtime_dll_sha256=sha(runtime/'sa_dual_mac.dll'),
        actual_loaded_runtime_file_count=1572,declaration_copies_match_loaded_blobs=True,
        requires_fresh_actual_full_readback_comparison=True,diagnostic_relative_l2_limit=0.01,
        unchanged_other_operator_effective_configurations_to_v7=54,
        working_directory_must_be_within=record['remote_root'])
    save(root/'package_record.json',record)
    (root/'README.md').write_text('''# Full-size prefill 配置包 v9（RTL验收待完成）

hidden1536/pad1792、FFN8960、12个真实Q head、2个KV head、head_dim128、
32 tokens、28 slices、55算子。V21采用原生SA N8,K2,N4布局，KV head1偏移2048字节。

本包实际加载的1572个文件、执行计划与四份SCA JSON均与正在运行的v8逐字节一致。
配置声明副本已与实际加载位流统一；与v7相比，54个算子的有效寄存器配置一致，
唯一有效变化为V21写回映射。初始化位流与v7存在差异，详见provenance/validation的实际加载审计。

独立golden修复了SA数值参考核的精确抵消为零分支。10001个抵消案例全部通过，
10000个非零对照结果不变。没有使用RTL回读数值生成或拟合golden；保留原核其他近似。
valid32及valid23均完成55算子独立数学/文件验证；本包安装valid32物理输入和参考输出。
最终真实hidden结果与旧golden逐位相同，但中间的极小FP32值及有符号零存在修订。

本地功能执行55/55逐位一致；439项输入范围、275项地址/绑定及静态内存检查通过。
这不是服务器RTL通过结论。只有完整真实运行结束后，对1876个回读文件重新比较55个算子，
并核验无X/Z、无缺失、无非有限值及原始输入起算，才能发布RTL验收包。
若使用full_v8_r17结果，必须注明运行修订为8、参考修订为9及实际运行文件完全一致的证明。
当前诊断标准为逐算子相对L2≤1%（零参考使用最大绝对误差≤1e-6），不承诺逐元素误差上限。

所有服务器输入、配置、输出和临时文件只可位于本包自建目录；不得修改RTL、TB、
Makefile、可执行文件或其他配置包。原始prefill单层包保持不变。见SERVER_RUN.md。
''',encoding='utf-8')
    (root/'SERVER_RUN.md').write_text('''# 服务器运行和验收

自建目录：/home/panqs/ndp/NDP_bak/install/cfg_pkg/prefill_fullsize_20261111。
只读使用已有/home/panqs/ndp/NDP_bak/run/sim_results/simv，不编译RTL。
当前full_v8_r17运行期间禁止替换其冻结核心。本v9仅为本地候选，尚未上传。

后续可以对full_v8_r17完整真实回读使用本包参考执行新的55算子比较；前提是核对
runtime_equivalence_v8_v9.json内全部1572个加载文件及SCA JSON/执行计划相同。
记录运行修订8/参考修订9，不能称为一次新的RTL执行。不得加载golden D或内部激活。
需要新运行时，在自建包目录使用remote_driver.py launch --count 55 --label full_v9_recheck_01 --compress-logs。
日志压缩可使用包内log_stream_paths.json。监测间隔按用户要求40分钟。
''',encoding='utf-8')
    files=sorted(p for p in root.rglob('*') if p.is_file())
    assert not any(p.is_symlink() for p in root.rglob('*'))
    save(root/'SHA256SUMS.json',{p.relative_to(root).as_posix():dict(size=p.stat().st_size,sha256=sha(p)) for p in files})
    print(json.dumps(dict(status='frozen_RTL_pending',revision=9,manifest_files=len(files),
        changed_physical_reference_files=len(reference_changes),runtime_loaded_files_identical=1572)),flush=True)


if __name__=='__main__':main()
