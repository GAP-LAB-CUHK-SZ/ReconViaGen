"""Resolve old recorded paths without changing historical JSON or payloads.

Only registered workspace prefixes are redirected. Ordinary/new paths retain
pathlib semantics. This is an explicit I/O helper, not a global file-system patch.
"""
import json
import os
from pathlib import Path
from .resources import BASE

_cache={}
def _read_cached(path):
    stamp=(path.stat().st_mtime_ns,path.stat().st_size)
    if _cache.get(path,(None,))[0]!=stamp:
        _cache[path]=(stamp,json.loads(path.read_text()))
    return _cache[path][1]

def resolve_path(*parts):
    path=Path(*parts)
    absolute=Path(os.path.abspath(path))
    try:rel=absolute.relative_to(BASE)
    except ValueError:return path
    if not rel.parts:return path
    if rel.parts[0]=='runs' and len(rel.parts)>1:
        table=_read_cached(BASE/'experiments/locations.json')
        entry=table['runs'].get(rel.parts[1])
        if entry:
            root=Path(table['storage_roots'][entry['root']]).resolve()
            suffix=Path(entry['path'])
            if suffix.is_absolute() or '..' in suffix.parts:raise ValueError('Invalid stored run location')
            target=root/suffix/Path(*rel.parts[2:])
            if not target.resolve().is_relative_to(root):raise ValueError('Recorded run path escapes registered storage')
            return target
    mapping=_read_cached(BASE/'compat/path_aliases.json')
    if rel.as_posix() in mapping.get('file_paths', {}):
        target=BASE/mapping['file_paths'][rel.as_posix()]
        if not target.resolve().is_relative_to(BASE):raise ValueError('File alias escapes workspace')
        return target
    aliases=mapping['paths']
    if rel.parts[0] in aliases:
        target=BASE/aliases[rel.parts[0]]/Path(*rel.parts[1:])
        if not target.resolve().is_relative_to(BASE):raise ValueError('Code alias escapes workspace')
        return target
    return path


def require_run_output(path):
    """Allow local runs or an explicitly writable registered run (e.g. active NAS).

    Merely registering an archive does not authorize writes to that archive.
    Existing-result overwrite checks remain the responsibility of each writer.
    """
    target = Path(path).resolve()
    if target.is_relative_to((BASE / 'runs').resolve()):
        return target
    table = _read_cached(BASE / 'experiments/locations.json')
    for run_id, entry in table['runs'].items():
        if entry.get('allow_new_outputs') is not True:
            continue
        from .catalog import resolve_run
        root = resolve_run(run_id)
        if target.is_relative_to(root):
            return target
    raise ValueError(f'Output is outside local runs and explicitly writable registered runs: {target}')
