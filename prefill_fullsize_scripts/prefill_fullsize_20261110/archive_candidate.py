"""Archive an immutable, manifest-verified candidate without changing its files."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', type=int, required=True)
    args = parser.parse_args()
    root = HERE / f'packages/prefill_fullsize_20261111_v{args.revision}'
    record = json.loads((root / 'package_record.json').read_text())
    assert record['local_revision'] == args.revision
    # This tool deliberately creates a pending candidate, never a success artifact.
    assert record['full_graph_RTL_verified'] is False
    manifest = json.loads((root / 'SHA256SUMS.json').read_text())
    paths = []
    for name, expected in manifest.items():
        path = root / name
        assert path.resolve().is_relative_to(root.resolve())
        assert path.is_file() and not path.is_symlink(), name
        assert path.stat().st_size == expected['size'], name
        assert sha(path) == expected['sha256'], name
        paths.append(path)
    paths.append(root / 'SHA256SUMS.json')
    assert not any(p.is_symlink() for p in root.rglob('*'))
    name = record['package_name']
    assert re.fullmatch(r'[A-Za-z0-9_-]+', name)
    archive = HERE / f'packages/{name}_v{args.revision}_RTL_pending.zip'
    assert not archive.exists(), archive
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(paths):
            z.write(path, name + '/' + path.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(paths)
    result = dict(archive=str(archive), size=archive.stat().st_size,
                  sha256=sha(archive), file_count=len(paths), revision=args.revision,
                  full_graph_RTL_verified=False, zip_crc_verified=True,
                  manifest_files_verified=len(manifest))
    archive.with_suffix('.zip.sha256').write_text(
        result['sha256'] + '  ' + archive.name + '\n', encoding='ascii')
    (HERE / f'candidate_artifact_v{args.revision}.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
