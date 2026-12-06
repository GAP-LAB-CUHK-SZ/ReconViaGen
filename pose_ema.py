"""[2026-10-10] 可训练参数的指数滑动平均（EMA）影子。

不改训练轨迹：优化器照常更新原参数，这里只额外维护一份平均权重，存成只含可训练键的差分 ckpt，
评估侧 strict=False 加载（缺的键取 base；冻结 shape 分支的 lora_B 为 0，不受影响）。动机：单个
checkpoint 在 ADT 上抖 ±0.02（LR8 s8000 掉坑后回升），EMA 是平掉这种抖动的标准做法。
"""
import torch


class ParamEMA:
    def __init__(self, named_parameters, decay):
        decay = float(decay)
        if not 0. < decay < 1.:
            raise ValueError(f'EMA decay must be in (0, 1), got {decay}')
        self.decay = decay
        self.shadow = {name: p.detach().float().clone() for name, p in named_parameters if p.requires_grad}
        if not self.shadow:
            raise ValueError('EMA found no trainable parameters')

    @torch.no_grad()
    def update(self, named_parameters, step):
        d = min(self.decay, (1. + step) / (10. + step))       # 前期快速跟上，避免平均进初始化
        seen = set()
        for name, p in named_parameters:
            if not p.requires_grad:
                continue
            if name not in self.shadow:
                raise KeyError(f'EMA 没有跟踪参数 {name}（可训练参数集合变了）')
            self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1. - d)
            seen.add(name)
        missing = set(self.shadow) - seen
        if missing:
            raise KeyError(f'EMA 跟踪的参数本步没出现：{sorted(missing)[:3]}')

    def state_dict(self):
        return {'decay': self.decay, 'shadow': {k: v.detach().cpu().clone() for k, v in self.shadow.items()}}

    def load_state_dict(self, state):
        self.decay = float(state['decay'])
        if set(state['shadow']) != set(self.shadow):
            raise KeyError('EMA 状态的参数集合与当前模型不一致')
        for k, v in state['shadow'].items():
            self.shadow[k].copy_(v.to(self.shadow[k].device))

    def export(self, prefix=''):
        return {prefix + k: v.detach().cpu().clone() for k, v in self.shadow.items()}
