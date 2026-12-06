"""Read historical inference config without changing pose decoding semantics."""
from dataclasses import fields

# Both fields affect training selection/backward gradients only. Pose decoding
# reads translation_norm and scale_norm, which must always be preserved.
_TRAINING_ONLY={'geometry_center_stop_scale','scale_supervision_min_mask_frac'}

def inference_config(config_type,saved):
    known={field.name for field in fields(config_type)}
    unknown=set(saved)-known
    if unknown-_TRAINING_ONLY:
        raise ValueError('Unsupported pose configuration fields: '+str(sorted(unknown-_TRAINING_ONLY)))
    ignored={key:saved[key] for key in sorted(unknown)}
    return config_type(**{key:value for key,value in saved.items() if key in known}),ignored
