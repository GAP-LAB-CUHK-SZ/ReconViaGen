"""Exact pose-objective accounting and output-scale gradient diagnostics.

Positive isotropic derivative means that gradient descent would shrink size.
This module does not modify the production loss or model parameter gradients.
"""
from dataclasses import replace

import torch

from pose_task_loss import decode_pose, pose_task_terms


def loss_pieces(prediction, target, context, config, weights,
                detach_decoded_translation=False, stop_box_isotropic=False):
    """Scalar weighted components of the current terminal pose objective.

    The identity symmetry restriction prevents changing the selected symmetry
    when extracting the centered part in a separate exact loss call.
    """
    if context['symmetry_valid'].sum(-1).max().item() != 1:
        raise ValueError('Attribution currently requires one target symmetry')
    if config.rotation_supervision != 'geometry_only' or config.geometry_source != 'generated':
        raise ValueError('This audit targets the current generated/geometry_only recipe')
    if any(getattr(config, k) != 0 for k in (
            'quality_weight', 'tilt_weight', 'aniso_scale_weight', 'rotation_teacher_weight')):
        raise ValueError('Unsupported nonzero auxiliary objective')
    geo_prediction = prediction
    if detach_decoded_translation and config.translation_norm == 'object':
        # Identical forward decoded t; d(t)/d(log s)=0. Latent losses still use
        # the original raw prediction, so their accounting stays unchanged.
        scale = decode_pose(prediction, config, context['visible_extent'])[1]
        factor = scale.detach().mean(-1, keepdim=True) / scale.mean(-1, keepdim=True)
        geo_prediction = {**prediction, 'translation': prediction['translation'] * factor[:, None]}
    terms = pose_task_terms(geo_prediction, target, context, config, weights['6drotation_normalized'])
    centered = pose_task_terms(geo_prediction, target, context,
        replace(config, geometry_center_weight=0.), weights['6drotation_normalized'])['pose_geometry']
    box_corner = terms['pose_box_corner']
    if stop_box_isotropic:
        z=geo_prediction['scale'].float()
        u=z.mean(-1,keepdim=True)
        # The zero in parentheses is bitwise zero in forward. Backward projects
        # out exactly the uniform log-scale direction, preserving proportions.
        box_pred={**geo_prediction,'scale':z+(u.detach()-u)}
        box_corner=pose_task_terms(box_pred,target,context,config,
                                  weights['6drotation_normalized'])['pose_box_corner']
    mse = lambda k: (prediction[k].float()-target[k].float()).square().mean()
    scale_weight = config.scale_latent_weight
    if scale_weight is None:
        scale_weight = config.latent_weight * weights['scale']
    zero = 0. * prediction['scale'].sum()
    return dict(
        centered_chamfer=config.geometry_weight * centered.mean(),
        center=config.geometry_weight * (terms['pose_geometry']-centered).mean(),
        box_corner=config.box_corner_weight * box_corner.mean(),
        translation_latent=config.latent_weight * weights['translation'] * mse('translation'),
        translation_scale_latent=config.latent_weight * weights['translation_scale'] * mse('translation_scale'),
        scale_latent=scale_weight * mse('scale'),
        regularity=config.regularity_weight * terms['pose_regularity'].mean(),
        scale_geometry=config.scale_geometry_weight * terms['pose_scale_geometry'].mean(),
        box_iou=config.box_iou_weight * terms['pose_box_iou'].mean(),
        rotation_latent=zero, rotation_angle=zero)


def measure_scale(prediction, target, context, config, weights):
    pred = {k: v.detach().float().requires_grad_(k == 'scale') for k,v in prediction.items()}
    result = {}
    forward = {}
    for mode, detach_t in [('full', False), ('decoded_translation_fixed', True)]:
        pieces = loss_pieces(pred, target, context, config, weights, detach_t)
        pieces['total'] = sum(pieces.values())
        grads = {}
        for name, value in pieces.items():
            grad = (torch.autograd.grad(value, pred['scale'], retain_graph=True, allow_unused=True)[0]
                    if value.requires_grad else None)
            if grad is None:
                grad = torch.zeros_like(pred['scale'])
            grads[name] = dict(xyz=grad.detach().flatten().tolist(), isotropic=grad.sum().item())
            if not torch.isfinite(grad).all():
                raise ValueError(f'Nonfinite gradient: {mode}/{name}')
        result[mode] = grads
        forward[mode] = {k:v.detach().item() for k,v in pieces.items()}
    for k in forward['full']:
        if abs(forward['full'][k]-forward['decoded_translation_fixed'][k]) > 2e-6:
            raise AssertionError(f'Chain-rule probe changed forward {k}')
    result['loss_values'] = forward['full']
    result['via_decoded_translation'] = {k:result['full'][k]['isotropic'] -
        result['decoded_translation_fixed'][k]['isotropic'] for k in result['full']}
    return result
