"""Head alignment and runtime audit for the isolated Pose FFT experiment."""
from pose_regression import head_train_modalities


def align_fft_heads(backbone, modalities):
    """Use the same heads as the mean-noise LoRA output-trainable control."""
    for head in backbone.latent_mapping.values():
        head.requires_grad_(False)
    for name in head_train_modalities(modalities):
        head = backbone.latent_mapping[name]
        head.input_layer.bias.requires_grad_(True)
        head.pos_emb.requires_grad_(True)
        head.out_layer.requires_grad_(True)


def audit_fft(pipeline, backbone, modalities):
    allowed = set()
    for name, module in backbone.named_modules():
        if name.startswith('blocks.') and name.endswith('.6drotation_normalized'):
            allowed.update(id(p) for p in module.parameters())
            assert all(p.requires_grad for p in module.parameters()), name
    for name in head_train_modalities(modalities):
        head = backbone.latent_mapping[name]
        allowed.update(id(p) for p in (head.input_layer.bias, head.pos_emb))
        allowed.update(id(p) for p in head.out_layer.parameters())
        assert not head.input_layer.weight.requires_grad
    actual = {id(p) for p in pipeline.parameters() if p.requires_grad}
    assert actual == allowed, (len(actual - allowed), len(allowed - actual))
    assert not any('lora_' in name for name, _ in pipeline.named_parameters())
    return {'strategy': 'pose_fft_aligned_heads_v1',
            'trainable': sum(p.numel() for p in pipeline.parameters() if p.requires_grad),
            'shape_shared_trainable': 0,
            'head_trainable': sum(p.numel() for p in backbone.latent_mapping.parameters() if p.requires_grad)}
