"""读 glb 的统一入口：自动解开 meshopt 压缩（EXT_meshopt_compression）。

10-27 起训练数据里的 glb（HyperScene _geometry、Realsee3D、MARCO v23）大多用
gltfpack -cc 原地压缩过（体积约 1/6，位置 14 bit 量化，误差 ≤0.15 mm）。
trimesh 不支持这个扩展，直接 trimesh.load 会抛 IndexError；改用 load_mesh。
训练本身只读 voxel，不读 glb。

  from mesh_io import load_mesh
  m = load_mesh(path, force='mesh', process=False)

命令行解压出一份普通 glb：python mesh_io.py in.glb out.glb
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

import trimesh

NODE_BIN = '/root/.nvm/versions/node/v22.23.1/bin'
GLTFPACK = '/root/csz/yingbo/tools/gltfpack/node_modules/.bin/gltfpack'


def glb_json(path):
    with open(path, 'rb') as f:
        head = f.read(20)
        if head[:4] != b'glTF':
            return None
        n = struct.unpack('<I', head[12:16])[0]
        return json.loads(f.read(n))


def is_meshopt(path):
    j = glb_json(path)
    return bool(j) and 'EXT_meshopt_compression' in j.get('extensionsUsed', [])


def gltfpack(*args):
    env = dict(os.environ, PATH=NODE_BIN + os.pathsep + os.environ.get('PATH', ''))
    r = subprocess.run([GLTFPACK, *args], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'gltfpack {" ".join(args)} failed: {r.stderr.strip()[-500:]}')


def decompress(src, dst):
    """meshopt glb → 不量化、不压缩的普通 glb（trimesh 可读）。"""
    gltfpack('-noq', '-i', str(src), '-o', str(dst))


def load_mesh(path, **kwargs):
    if not is_meshopt(path):
        return trimesh.load(path, **kwargs)
    with tempfile.TemporaryDirectory(dir='/dev/shm' if os.path.isdir('/dev/shm') else None) as d:
        out = os.path.join(d, 'decoded.glb')
        decompress(path, out)
        return trimesh.load(out, **kwargs)


if __name__ == '__main__':
    decompress(sys.argv[1], sys.argv[2])
