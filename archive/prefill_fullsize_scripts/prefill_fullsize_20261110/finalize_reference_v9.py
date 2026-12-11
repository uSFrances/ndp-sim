"""Validate corrected references using an accepted, byte-identical actual RTL run.

Does not launch RTL, modify the source candidate, or mutate any server files.
Both downloaded v8 acceptance ZIP and its server artifact record are required.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

import numpy as np

from analyze_readback import compare, read_words
from build_study import HERE, save

PREFIX='prefill_fullsize_20261111/'
SIMV_SHA='31634cba3a0e16ac16e0227113bab49bf2bf9e150d91728c85b78b1ee7d01648'


def encoded(value):return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-v8-zip',type=Path,required=True)
    parser.add_argument('--server-release-record',type=Path,required=True)
    args=parser.parse_args()
    root=HERE/'packages/prefill_fullsize_20261111_v9'
    artifact=json.loads(args.server_release_record.read_text(encoding='utf-8'))
    assert artifact['status']=='passed' and artifact['full_graph_RTL_verified'] is True
    assert artifact['protected_server_files_unchanged'] is True
    source_sha=sha(args.source_v8_zip)
    assert source_sha==artifact['sha256'] and args.source_v8_zip.stat().st_size==artifact['size']
    frozen=json.loads((root/'SHA256SUMS.json').read_text(encoding='utf-8'))
    for name,item in frozen.items():
        assert not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts
        p=root/name
        assert p.resolve().is_relative_to(root.resolve()) and not p.is_symlink()
        assert p.stat().st_size==item['size'] and sha(p)==item['sha256'],name
    record=json.loads((root/'package_record.json').read_text(encoding='utf-8'))
    assert record['local_revision']==9 and record['full_graph_RTL_verified'] is False
    equivalence=json.loads((root/'runtime_equivalence_v8_v9.json').read_text(encoding='utf-8'))
    assert equivalence['status']=='passed' and equivalence['loaded_runtime_files']==1572
    archive=HERE/'packages/prefill_fullsize_20261111_v9_RTL_passed.zip'
    assert not archive.exists(),archive
    evidence=HERE/'server_results/full_v8_r17_reference_v9_verification'
    assert not evidence.exists(),'Use a fresh verification folder; preserve previous results'
    with zipfile.ZipFile(args.source_v8_zip) as source:
        members=source.namelist()
        assert len(members)==len(set(members))
        for item in source.infolist():
            assert item.filename.startswith(PREFIX) and not item.is_dir()
            rel=PurePosixPath(item.filename[len(PREFIX):])
            assert not rel.is_absolute() and '..' not in rel.parts
            assert not stat.S_ISLNK(item.external_attr>>16)
        def data(name):return source.read(PREFIX+name)
        def obj(name):return json.loads(data(name).decode('utf-8'))
        manifest=obj('SHA256SUMS.json')
        assert set(members)=={PREFIX+n for n in manifest}|{PREFIX+'SHA256SUMS.json'}
        for name,item in manifest.items():
            h=hashlib.sha256();size=0
            with source.open(PREFIX+name) as stream:
                for block in iter(lambda:stream.read(1048576),b''):h.update(block);size+=len(block)
            assert size==item['size'] and h.hexdigest()==item['sha256'],name
        assert source.testzip() is None
        source_record=obj('package_record.json')
        assert source_record['local_revision']==8 and source_record['full_graph_RTL_verified'] is True
        assert source_record['validated_attempt']=='full_v8_r17'
        state=obj('RTL_validation/status.json')
        assert state['status']=='passed' and state['RTL_executed'] is True
        assert state['operator_ids']==list(range(55))
        assert state['slice_starts']==state['slice_completions']==55
        assert state['simulator_exit_code']==0 and state['testbench_success'] is True
        assert state['checkpoint']=={} and state['simulator_sha256']==SIMV_SHA
        plan=obj('RTL_validation/full_plan_equivalence.json')
        assert plan['execution_plan_bytes_identical'] is True
        assert plan['checkpoint_activations_preloaded']==plan['valid_golden_outputs_preloaded']==0
        assert obj('RTL_validation/server_integrity_final.json')['unchanged'] is True
        assert obj('RTL_validation/compressed_logs.json')['status']=='passed'
        assert data('RTL_validation/execplan.txt').split()==(root/'install/execplan.txt').read_bytes().split()
        for name,digest in equivalence['loaded_file_sha256'].items():
            assert manifest[name]['sha256']==frozen[name]['sha256']==digest,name
        for name in ('sca_cfg.json','sca_cfg.local.json','sca_cfg_D.json','sca_cfg_D.local.json','runtime_stream_bases.json'):
            assert data(name)==(root/name).read_bytes(),name
        installed=obj('sca_cfg.json');actual=obj('RTL_validation/sca_cfg.json')
        actual['ExecutionPlan']['path']=installed['ExecutionPlan']['path']
        assert installed==actual
        dumps=obj('RTL_validation/sca_cfg_D.json')
        expected=json.loads((root/'sca_cfg_D.local.json').read_text(encoding='utf-8'))
        assert len(dumps)==len(expected)==1876
        attempt=PurePosixPath('/home/panqs/ndp/NDP_bak/install/cfg_pkg/prefill_fullsize_20261111/attempts/full_v8_r17')
        output_sources={}
        for key,entry in dumps.items():
            rel=PurePosixPath(entry['path']).relative_to(attempt/'output')
            assert '..' not in rel.parts
            normalized=dict(entry,path='output/attempt01/'+rel.as_posix())
            assert normalized==expected[key]
            name='RTL_validation/output/'+rel.as_posix()
            output_sources[rel.as_posix()]=dict(source_member=name,sha256=manifest[name]['sha256'])
        assert len(output_sources)==1876
        evidence.mkdir(parents=True)
        for rel,item in output_sources.items():
            target=evidence/'output'/rel;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data(item['source_member']))
            assert sha(target)==item['sha256']
        source_extras={name:data('RTL_validation/'+name) for name in (
            'status.json','full_plan_equivalence.json','sca_cfg.json','sca_cfg_D.json',
            'execplan.txt','compressed_logs.json','server_integrity_final.json')}
    graph=json.loads((root/'prefill_fullsize_v1_withbaseaddr.json').read_text(encoding='utf-8'))
    for index,op in enumerate(graph['operators']):
        dtype=np.dtype('<f2' if op['output'].get('dtype')=='fp16' else '<f4')
        for key,entry in expected.items():
            if key.startswith(f'op{index}_matrixD_'):
                rel=PurePosixPath(entry['path']).relative_to('output/attempt01')
                values,known=read_words(root/'install'/str(rel),dtype)
                assert known.all() and np.isfinite(values).all()
    report=compare(root,evidence/'output',0.01,1e-6)
    save(evidence/'readback_validation.json',report)
    assert report['status']=='passed' and len(report['operators'])==55
    assert all(r['unknown_elements']==r['nonfinite_elements']==0 for r in report['operators'])
    # Preserve the limitation and its explicitly historical scope. This is not
    # a claim that the current full run has the identical single-point residue.
    historical_path=HERE/'op41_padded_residual_impact_v8.json'
    historical=json.loads(historical_path.read_text(encoding='utf-8'))
    assert historical['status']=='passed' and historical['source_attempt']=='sv41_v8_r16'
    assert historical['full_current_run_result'] is False
    assert historical['verified_output_channels']==1792 and historical['installed_weight_files_verified']==56
    assert historical['this_finite_residual_contribution_to_O42_is_zero'] is True
    assert historical['general_FP16_conversion_defect_is_not_fixed'] is True
    for name,digest in historical['installed_weight_file_sha256'].items():
        assert frozen[name]['sha256']==equivalence['loaded_file_sha256'][name]==digest
    errors=[r['relative_l2_known_only'] for r in report['operators']]
    provenance=dict(source_runtime_revision=8,corrected_reference_revision=9,
        source_attempt='full_v8_r17',new_RTL_execution_for_reference_revision=False,
        full_graph_continuous=True,original_inputs=True,golden_or_checkpoint_activation_preloads=0,
        source_accepted_v8_zip_sha256=source_sha,source_server_release_record=artifact,
        loaded_runtime_files_byte_identical=1572,all_four_SCA_JSON_bytes_identical=True,
        corrected_reference_manifest_sha256=sha(root/'SHA256SUMS.json'),
        fresh_actual_readback_files=1876,fresh_operator_comparisons=55,
        max_operator_relative_l2=max(errors),relative_l2_limit=0.01,zero_reference_max_abs_limit=1e-6,
        existing_SA_FP16_tie_carry_defect_modified=False,
        historical_staged_residual_analysis='provenance/validation/sv41_staged_padded_residual_impact.json',
        protected_server_files_unchanged=True,finalizer_source_sha256=sha(Path(__file__)))
    save(evidence/'cross_revision_provenance.json',provenance)
    record.update(status='continuous_runtime_v8_corrected_reference_v9_RTL_passed',
        full_graph_RTL_verified=True,RTL_executed=True,physical_outputs_validated=True,
        physical_outputs_validated_in_RTL=True,validated_attempt='full_v8_r17',
        actual_RTL_runtime_revision=8,corrected_reference_revision=9,new_RTL_execution_for_revision9=False,
        continuous_RTL_operator_count=55,max_operator_relative_l2=max(errors),
        unknown_or_nonfinite_output_values=0,requires_fresh_actual_full_readback_comparison=False)
    overrides={'package_record.json':encoded(record),
        'RTL_validation/readback_validation.json':encoded(report),
        'RTL_validation/cross_revision_provenance.json':encoded(provenance),
        'RTL_validation/actual_output_source_sha256.json':encoded(output_sources),
        'RTL_validation/finalize_reference_v9.py':Path(__file__).read_bytes(),
        'provenance/validation/sv41_staged_padded_residual_impact.json':historical_path.read_bytes(),
        'provenance/validation/verify_op41_padded_residual_impact.py':(HERE/'verify_op41_padded_residual_impact.py').read_bytes()}
    for name,content in source_extras.items():overrides['RTL_validation/'+name]=content
    overrides['README.md']=(f'''# Full-size prefill 配置包 v9（完整RTL回读通过）

full_v8_r17从原始输入连续执行55算子，1876个真实回读文件已对本v9参考重新比较，
55/55通过，最大逐算子相对L2={max(errors):.9g}，无X/Z、缺失或非有限值。
当前采用相对L2≤1%的诊断标准；零参考采用最大绝对误差≤1e-6。

现有SA FP32→FP16精确中点进位缺陷未修改。历史分段sv41_v8_r16曾出现应为
-0.125却得到-0.0625的单点；该点位于补齐head，O42对应输入权重全部为零。
已随包保存此历史案例的56个实际权重文件SHA和1792个输出通道的影响核验。
这不保证其他输入下的中点问题都落在补齐head，本次验收采用上述逐算子L2标准。

实际RTL运行修订为8，独立参考修订为9；这不是一次新的RTL执行。
本包1572个加载文件、执行计划及四份SCA JSON与该实际运行逐字节一致。
V21原生布局修复及参考核精确抵消为零修复均已保留。没有预加载golden D或内部激活。
参考核采用原有数值近似，未用RTL回读数值拟合golden，不承诺逐元素误差上限。

hidden1536/pad1792、FFN8960、12个真实Q head、2个KV head、head_dim128、
32 tokens、28 slices。完整原始回读、执行计划、数值比较和修订对应证明见RTL_validation。
构建来源及独立valid32/valid23验证见provenance；runtime_equivalence_v8_v9.json
记录相同运行文件的SHA256。仅可在自建配置包目录运行，不修改RTL、TB、Makefile或其他包。
''').encode('utf-8')
    overrides['SERVER_RUN.md']=('完整验收来自实际full_v8_r17，运行修订8/参考修订9。\n'
        '服务器其他文件未修改。重新运行时使用自建包目录和新的label。\n'
        'python3 -B remote_driver.py launch --count 55 --label full_v9_recheck_01 --compress-logs\n'
        '监测间隔40分钟；不得预加载golden D或内部激活。\n').encode('utf-8')
    files={name:root/name for name in frozen}
    for rel in output_sources:files['RTL_validation/output/'+rel]=evidence/'output'/rel
    manifest={}
    for name in sorted(set(files)|set(overrides)):
        if name in overrides:
            content=overrides[name];manifest[name]=dict(size=len(content),sha256=hashlib.sha256(content).hexdigest())
        else:
            p=files[name];manifest[name]=dict(size=p.stat().st_size,sha256=sha(p))
    overrides['SHA256SUMS.json']=encoded(manifest)
    temporary=archive.with_suffix('.building.zip')
    assert not temporary.exists()
    with zipfile.ZipFile(temporary,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as target:
        for name in sorted(set(files)|set(overrides)):
            if name in overrides:target.writestr(PREFIX+name,overrides[name])
            else:target.write(files[name],PREFIX+name)
    with zipfile.ZipFile(temporary) as target:
        assert len(target.namelist())==len(manifest)+1 and target.testzip() is None
        for name,item in manifest.items():
            h=hashlib.sha256();size=0
            with target.open(PREFIX+name) as stream:
                for block in iter(lambda:stream.read(1048576),b''):h.update(block);size+=len(block)
            assert size==item['size'] and h.hexdigest()==item['sha256'],name
        assert target.read(PREFIX+'SHA256SUMS.json')==overrides['SHA256SUMS.json']
    temporary.rename(archive)
    result=dict(status='passed',archive=str(archive),sha256=sha(archive),size=archive.stat().st_size,
        file_count=len(manifest)+1,source_runtime_revision=8,corrected_reference_revision=9,
        source_attempt='full_v8_r17',new_RTL_execution=False,max_operator_relative_l2=max(errors),
        full_graph_RTL_verified=True,protected_server_files_unchanged=True,zip_crc_verified=True)
    save(HERE/'accepted_artifact_v9.json',result)
    archive.with_suffix('.zip.sha256').write_text(result['sha256']+'  '+archive.name+'\n',encoding='ascii')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
