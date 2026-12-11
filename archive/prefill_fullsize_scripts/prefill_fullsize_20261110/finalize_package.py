"""Freeze validation/provenance and produce the new deployment ZIP."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from build_study import HERE, save


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    root=HERE/"packages/prefill_fullsize_20261111_v4"
    functional=json.loads((root/"functional_validation.json").read_text())
    inputs=json.loads((root/"input_range_validation.json").read_text())
    address=json.loads((HERE/"address_probe.json").read_text())
    assert all(r['status']=='passed' for r in (functional,inputs,address))
    assert len(functional['operators'])==55
    assert all(r['relative_l2']==0 and r['elements']==r['bitwise_equal'] for r in functional['operators'])
    for name in ("analyze_readback.py","run_package.py"):
        shutil.copyfile(HERE/name,root/name)
    for name in ("address_probe.json","readback_analyzer_selftest.json","original_integrity_final.json"):
        shutil.copyfile(HERE/name,root/name)
    shutil.copyfile(HERE/"PACKAGING.md",root/"README.md")
    source=root/"provenance";source.mkdir(exist_ok=True)
    shutil.copytree(HERE/"package_src",source/"compiler",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("output","__pycache__","*.pyc"))
    shutil.copytree(HERE/"golden_runtime",source/"golden_runtime",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    for name in ("build_study.py","prepare_package_graph.py","rebuild_plan.py","install_fullsize.py",
                 "simulate_package.py","probe_package_layout.py","probe_input_ranges.py","generate_golden.py",
                 "validate_golden.py","GOLDEN.md","PACKAGING.md","prefill_fullsize.resolved.draft.json",
                 "head_routes.json","config_full.json","package_src_initial_manifest.json",
                 "baseline_manifest.json","baseline_program.json","reference_input.npy"):
        shutil.copyfile(HERE/name,source/name)
    shutil.copyfile(HERE/"golden_fullsize/valid32/manifest.json",source/"golden_manifest_valid32.json")
    initial=json.loads((HERE/"package_src_initial_manifest.json").read_text())
    changes=[dict(path=k,before_sha256=v,after_sha256=digest(HERE/"package_src"/k))
             for k,v in initial.items() if digest(HERE/"package_src"/k)!=v]
    save(source/"compiler_changes.json",changes)
    record=json.loads((root/"package_record.json").read_text())
    record.update(status="local_validation_passed_waiting_for_server_authentication",
        local_revision=4,actual_stream_footprints_validated=True,input_range_tests=len(inputs['tests']),
        output_and_kv_address_tests=len(address['tests']),functional_bitwise_operator_matches=55,
        physical_outputs_validated_in_functional_model=True,physical_outputs_validated_in_RTL=False,
        server_uploaded=False,RTL_executed=False,ssh_connection_attempt="Permission denied (publickey,password)",
        server_files_modified=False,original_and_baseline_unchanged=True)
    save(root/"package_record.json",record)
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json')
    assert not any(p.is_symlink() for p in root.rglob('*'))
    manifest={p.relative_to(root).as_posix():dict(size=p.stat().st_size,sha256=digest(p)) for p in files}
    save(root/"SHA256SUMS.json",manifest)
    name=record['package_name'];archive=HERE/"packages"/(name+"_v4.zip")
    if archive.exists(): raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files+[root/"SHA256SUMS.json"]:
            z.write(p,name+'/'+p.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)+1
    result=dict(archive=str(archive),archive_size=archive.stat().st_size,sha256=digest(archive),
                package_file_count=len(files)+1,uncompressed_size=sum(p.stat().st_size for p in files)+
                (root/"SHA256SUMS.json").stat().st_size,zip_crc_verified=True,
                local_validation_passed=True,server_uploaded=False,RTL_executed=False)
    save(HERE/"deployment_artifact.json",result)
    archive.with_suffix('.zip.sha256').write_text(result['sha256']+'  '+archive.name+'\n',encoding='ascii')
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__": main()
