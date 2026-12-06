"""Reduce an indexed object mesh without changing its measured topology."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def topology_signature(vertices, faces):
    """Count boundary and nonmanifold edges, Euler characteristic, components and degenerate faces."""
    points = np.ascontiguousarray(vertices, dtype=np.float32)
    _, index = np.unique(points.view('V12').ravel(), return_inverse=True)
    welded = index.ravel()[faces]
    used, index = np.unique(welded, return_inverse=True)
    a, b, c = index.reshape(-1, 3).T
    n = len(used)
    edges = np.concatenate([np.minimum(x, y) * n + np.maximum(x, y)
                            for x, y in ((a, b), (b, c), (c, a))])
    keys, counts = np.unique(edges, return_counts=True)
    graph = coo_matrix((np.ones(len(keys), dtype=np.uint8), (keys // n, keys % n)), shape=(n, n))
    return (int((counts == 1).sum()), int((counts > 2).sum()), n - len(keys) + len(faces),
            connected_components(graph, directed=False, return_labels=False),
            int(((a == b) | (b == c) | (a == c)).sum()))


def simplify_for_scene(vertices, faces, colors):
    """Keep the source geometry when neither edge-collapse candidate passes verification."""
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.uint32)
    colors = np.asarray(colors)
    original = topology_signature(vertices, faces)
    face_budget = min(len(faces), max(50000, len(faces) // 10))
    if face_budget < len(faces):
        try:
            import meshoptimizer
        except ImportError:
            meshoptimizer = None
        if meshoptimizer is not None:
            indices = np.empty(faces.size, dtype=np.uint32)
            n = meshoptimizer.simplify(indices, faces.ravel(), vertices,
                                       target_index_count=3 * face_budget, target_error=.00045,
                                       options=meshoptimizer.SIMPLIFY_LOCK_BORDER)
            keep, inverse = np.unique(indices[:n], return_inverse=True)
            candidate = inverse.reshape(-1, 3).astype(np.int32)
            if topology_signature(vertices[keep], candidate) == original:
                return vertices[keep], candidate, colors[keep], original, 'edge collapse with locked border'
        try:
            import pymeshlab
        except ImportError:
            pymeshlab = None
        if pymeshlab is not None:
            meshes = pymeshlab.MeshSet()
            meshes.add_mesh(pymeshlab.Mesh(vertex_matrix=vertices.astype(np.float64),
                                           face_matrix=faces.astype(np.int32)))
            meshes.meshing_decimation_quadric_edge_collapse(
                targetfacenum=face_budget, preservetopology=True, preserveboundary=True,
                preservenormal=True, autoclean=False, optimalplacement=False)
            candidate_mesh = meshes.current_mesh()
            points = candidate_mesh.vertex_matrix().astype(np.float32)
            triangles = candidate_mesh.face_matrix().astype(np.int32)
            if topology_signature(points, triangles) == original:
                _, nearest = cKDTree(vertices).query(points, workers=1)
                return points, triangles, colors[nearest], original, 'topology-preserving quadric edge collapse'
    return vertices, faces.astype(np.int32), colors, original, 'original indexed geometry'
