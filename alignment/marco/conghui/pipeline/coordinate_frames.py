"""Pose convention verified against mesh export and SceneVisualizer.object_pointcloud."""
import numpy as np
from scipy.spatial.transform import Rotation

# to_glb uses ROW vertices_glb = vertices_raw @ EXPORT_ROW.
EXPORT_ROW=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]])
CV_FROM_P3D=np.diag([-1.,-1.,1.,1.])


def glb_to_world(pose,camera_to_world):
    q=np.asarray(pose['rotation']).reshape(4)
    r=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
    s=np.broadcast_to(np.asarray(pose['scale']).reshape(-1),(3,))
    # Native pose is ROW (raw * scale) @ R + t. Undo GLB export first.
    m=np.eye(4)
    m[:3,:3]=r.T @ np.diag(s) @ EXPORT_ROW
    m[:3,3]=np.asarray(pose['translation']).reshape(3)
    return np.asarray(camera_to_world) @ CV_FROM_P3D @ m
