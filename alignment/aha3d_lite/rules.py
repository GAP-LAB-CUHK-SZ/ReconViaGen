"""Frozen expansion rules: pose fallback, calibrated depth lookup, visibility-only masks."""
import numpy as np

def choose_pose(before_iou,after_iou,up_axis_changed):
 if not np.isfinite(after_iou) or up_axis_changed or after_iou < before_iou-.02:return 'before'
 return 'after'

def geometry_pass(cd90,bbox_iou):
 return cd90 is not None and bbox_iou is not None and np.isfinite(cd90) and np.isfinite(bbox_iou) and cd90<=.03 and bbox_iou>=.5

def depth_on_rgb(depth,Kdepth,Krgb,width,height):
 y,x=np.indices((height,width));rays=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(np.asarray(Krgb)).T;uv=rays@np.asarray(Kdepth).T;uv=np.floor(uv[...,:2]/uv[...,2:]+.5).astype(int);h,w=depth.shape;valid=(uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h);out=np.zeros((height,width),np.float32);out[valid]=depth[uv[...,1][valid],uv[...,0][valid]].astype(np.float32)/1000.;return out

def visibility_mask(rendered,observed):
 projected=np.isfinite(rendered)&(rendered>0);known=np.isfinite(observed)&(observed>0);support=projected&known;tol=np.maximum(.02,.01*observed);occluded=support&(rendered>observed+tol);visible=support&~occluded
 # Do not trim in-front conflicts out of the mask to make a bad mesh look correct.
 free=support&(rendered<observed-np.maximum(.05,.01*observed))
 return visible,{'projected_pixels':int(projected.sum()),'visible_pixels':int(visible.sum()),'known_depth_fraction':float(support.sum()/max(1,projected.sum())),'occluded_fraction':float(occluded.sum()/max(1,support.sum())),'free_space_fraction':float(free.sum()/max(1,support.sum()))}
