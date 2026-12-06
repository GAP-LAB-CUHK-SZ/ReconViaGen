"""Validate direct raw inputs of an RGB-only ScanNet++ room rebuild."""
from pathlib import Path
import re
def rgb_input(dslr,relative):
    allowed=(relative in ('train_test_lists.json','nerfstudio/transforms_undistorted.json') or
             re.fullmatch(r'resized_undistorted_images/DSC[0-9]+\.JPG', relative) or
             re.fullmatch(r'resized_undistorted_masks/DSC[0-9]+\.png', relative))
    if not allowed:
        raise ValueError(f'Outside DSLR input policy: {relative}')
    path=dslr/relative
    if not path.is_file():raise FileNotFoundError(path)
    if path.resolve()!=dslr.resolve()/relative:
        raise ValueError(f'Raw input resolves outside its declared location: {relative}')
    return path
def verify_inputs(manifest):
    root=Path(manifest['root'])
    if root.name!='dslr':raise ValueError('Expected DSLR directory')
    for relative in manifest['files']:rgb_input(root,relative)
    return len(manifest['files'])
