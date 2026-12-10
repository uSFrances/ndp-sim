"""Freeze the v7 candidate and build a verified update to the owned server package."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from build_study import HERE, save


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1048576),b''):h.update(data)
    return h.hexdigest()


def main():
    root=HERE/'packages/prefill_fullsize_20261111_v7'
    for name in ('functional_validation.json','input_range_validation.json','sa_layout_contract_validation.json'):
        assert json.loads((root/name).read_text())['status']=='passed'
    for name in ('ga_layout_validation.json','address_probe.json'):
        assert json.loads((HERE/name).read_text())['status']=='passed'
        shutil.copyfile(HERE/name,root/name)
    shutil.copyfile(HERE/'PACKAGING.md',root/'README.md')
    for name in ('SERVER_RUN.md','remote_driver.py','stream_logs.py','norm_layout_contract_validation.json',
                 'rtl_address_trace_validation.json','rtl_address_root_cause.json','original_integrity_v7.json',
                 'readback_analyzer_selftest.json','analyze_readback.py'):
        shutil.copyfile(HERE/name,root/name)
    provenance=root/'provenance';provenance.mkdir(exist_ok=True)
    shutil.copytree(HERE/'package_src',provenance/'compiler',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('output','__pycache__','*.pyc'))
    shutil.copytree(HERE/'golden_runtime',provenance/'golden_runtime',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('build_study.py','prepare_package_graph.py','rebuild_plan.py','install_fullsize.py',
                 'simulate_package.py','probe_package_layout.py','probe_input_ranges.py','ga_layout_model.py',
                 'sa_layout_contract.py','verify_rtl_address_trace.py','generate_golden.py','validate_golden.py',
                 'GOLDEN.md','PACKAGING.md','prefill_fullsize.resolved.draft.json','head_routes.json',
                 'config_full.json','package_src_initial_manifest.json','baseline_manifest.json',
                 'baseline_program.json','reference_input.npy'):
        shutil.copyfile(HERE/name,provenance/name)
    shutil.copyfile(HERE/'golden_fullsize/valid32/manifest.json',provenance/'golden_manifest_valid32.json')
    initial=json.loads((HERE/'package_src_initial_manifest.json').read_text())
    save(provenance/'compiler_changes.json',[
        dict(path=k,before_sha256=v,after_sha256=sha(HERE/'package_src'/k))
        for k,v in initial.items() if sha(HERE/'package_src'/k)!=v])
    record=json.loads((root/'package_record.json').read_text())
    record.pop('working_directory_must_be',None);record.pop('RTL_executed',None)
    record.update(local_revision=7,status='local_checks_passed_full_RTL_pending',
        base_address_semantics='physical_base + remap(transfer_offset)',
        physical_FFN_layout='five N64 M8_N blocks; product converts to ringA320',
        GA_coordinate_contracts=11,SA_coordinate_contracts=9,
        previous_staged_RTL_verified_operators=[0,1,2,3,4],full_graph_RTL_verified=False,
        full_graph_checkpoint_activation_preloads=0,
        working_directory_must_be_within=record['remote_root'],
        deployment_status='See server_deployment_state.json and attempts/*/status.json')
    save(root/'package_record.json',record)
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json')
    save(root/'SHA256SUMS.json',{p.relative_to(root).as_posix():dict(size=p.stat().st_size,sha256=sha(p)) for p in files})
    files.append(root/'SHA256SUMS.json')
    priors=[HERE/f'packages/prefill_fullsize_20261111_v{v}' for v in (6,5,4)]
    changes={};changed=[]
    for p in files:
        name=p.relative_to(root).as_posix();old=next((q/name for q in priors if (q/name).is_file()),None)
        before=sha(old) if old else None;after=sha(p)
        if before!=after:changes[name]=dict(before=before,after=after,size=p.stat().st_size);changed.append(p)
    sca=json.loads((root/'sca_cfg.local.json').read_text())
    runtime_matrices={v['path'] for v in sca.values() if isinstance(v,dict) and 'matrix_' in v.get('path','')}
    assert not runtime_matrices.intersection(changes),'Runtime operand matrices must remain unchanged'
    save(HERE/'delta_v7_manifest.json',changes)
    target=HERE/'delta_v7.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in changed:z.write(p,p.relative_to(root).as_posix())
        z.write(HERE/'delta_v7_manifest.json','delta_manifest.json')
    result=dict(files=len(changed),size=target.stat().st_size,sha256=sha(target),
                runtime_operand_changes=0,physical_reference_files_changed=sum(n.startswith('install/op') for n in changes))
    save(HERE/'delta_v7_artifact.json',result);print(json.dumps(result))


if __name__=='__main__':main()
