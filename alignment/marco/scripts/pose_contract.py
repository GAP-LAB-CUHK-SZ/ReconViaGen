"""Coordinate-version and content checks for legacy MARCO completion markers."""
import hashlib
import json
from pathlib import Path

POSE_COORDINATE_VERSION = 3  # v2 included a mislabelled assemble_annotate OBB basis.


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def legacy_ransac_current(directory):
    directory = Path(directory)
    try:
        result = json.loads((directory / 'result.json').read_text())
        return (result.get('success') is True
                and result.get('pose_coordinate_version') == POSE_COORDINATE_VERSION
                and result.get('constrained_ransac_available', True) is True
                and (directory / 'world_pose_constrained_ransac.npy').is_file())
    except (OSError, ValueError, TypeError):
        return False


def legacy_final_current(directory):
    directory = Path(directory)
    try:
        quality = json.loads((directory / 'pose_quality.json').read_text())
        return (legacy_ransac_current(directory)
                and quality.get('pose_coordinate_version') == POSE_COORDINATE_VERSION
                and quality.get('init_pose_sha256') == sha256(directory / 'world_pose_constrained_ransac.npy')
                and quality.get('final_pose_sha256') == sha256(directory / 'world_pose_final.npy'))
    except (OSError, ValueError, TypeError):
        return False


def stamp_legacy_quality(directory):
    """Publish the completion marker after the selected final matrix is written."""
    directory = Path(directory)
    path = directory / 'pose_quality.json'
    quality = json.loads(path.read_text())
    quality.update(pose_coordinate_version=POSE_COORDINATE_VERSION,
                   init_pose_sha256=sha256(directory / 'world_pose_constrained_ransac.npy'),
                   final_pose_sha256=sha256(directory / 'world_pose_final.npy'))
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(quality, indent=2) + '\n')
    temp.replace(path)
