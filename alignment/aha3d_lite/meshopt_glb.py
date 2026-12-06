"""Plain GLB from a gltfpack (EXT_meshopt_compression) GLB, which trimesh cannot read. Since 10-27 09:01 most v23 input
meshes (v23_pilot/raw/*/mesh.glb) are meshopt-compressed in place (not by this batch). Only the meshopt layer is undone:
bufferViews are decoded into one plain buffer, KHR_mesh_quantization stays (trimesh reads quantized accessors and the
node transform that dequantizes them), so the loaded mesh is the one gltfpack wrote (16-bit positions, no simplification).
Decoder: meshoptimizer python bindings installed in <batch>/pylib (no shared environment touched)."""
import json, struct, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pylib'))
import meshoptimizer as mo  # noqa: E402

FILTERS = {'OCTAHEDRAL': mo.decode_filter_oct, 'QUATERNION': mo.decode_filter_quat, 'EXPONENTIAL': mo.decode_filter_exp}


def is_meshopt(path):
    with open(path, 'rb') as f:
        head = f.read(20)
        if head[:4] != b'glTF': return False
        return b'EXT_meshopt_compression' in f.read(struct.unpack('<I', head[12:16])[0])


def decompress(src, dst):
    b = Path(src).read_bytes()
    n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n])
    rest = b[20 + n:]
    binary = rest[8:8 + struct.unpack('<I', rest[:4])[0]] if rest else b''  # GLB BIN chunk = buffer 0
    out, views = bytearray(), []
    for bv in j['bufferViews']:
        ext = bv.get('extensions', {}).get('EXT_meshopt_compression')
        if ext:
            assert ext['buffer'] == 0, 'compressed data outside the GLB BIN chunk'
            data = binary[ext.get('byteOffset', 0): ext.get('byteOffset', 0) + ext['byteLength']]
            count, stride = ext['count'], ext['byteStride']
            if ext['mode'] == 'ATTRIBUTES':
                raw = np.asarray(mo.decode_vertex_buffer(count, stride, data))
                f = ext.get('filter', 'NONE')
                if f != 'NONE': raw = np.asarray(FILTERS[f](raw, count, stride))
            elif ext['mode'] == 'TRIANGLES':
                raw = np.asarray(mo.decode_index_buffer(count, stride, data))
            else:
                raw = np.asarray(mo.decode_index_sequence(count, stride, data))
            raw = raw.tobytes()  # the bindings return 2-byte indices packed in a uint32 array: the first count*stride bytes
            assert len(raw) >= count * stride, (len(raw), count, stride)
            raw = raw[:count * stride]
        else:
            assert bv['buffer'] == 0, 'uncompressed view in a fallback buffer'
            raw = binary[bv.get('byteOffset', 0): bv.get('byteOffset', 0) + bv['byteLength']]
        while len(out) % 4: out.append(0)
        nv = {k: v for k, v in bv.items() if k not in ('extensions', 'buffer', 'byteOffset', 'byteLength')}
        nv.update(buffer=0, byteOffset=len(out), byteLength=len(raw))
        if ext and ext['mode'] == 'ATTRIBUTES': nv['byteStride'] = ext['byteStride']
        views.append(nv); out += raw
    while len(out) % 4: out.append(0)
    j['bufferViews'] = views; j['buffers'] = [{'byteLength': len(out)}]
    for key in ('extensionsUsed', 'extensionsRequired'):
        if key in j:
            j[key] = [e for e in j[key] if e != 'EXT_meshopt_compression']
            if not j[key]: del j[key]
    js = json.dumps(j, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    glb = struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(out)) + struct.pack('<I4s', len(js), b'JSON') + js \
        + struct.pack('<I4s', len(out), b'BIN\x00') + bytes(out)
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.tmp.glb'); tmp.write_bytes(glb); tmp.replace(dst)
