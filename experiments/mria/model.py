"""MRI-A J0 model: strict compatibility with all original state_dict keys.

Inactive fusion heads and target-exchange parameters remain because removing
their construction would change the random stream and checkpoint layout.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .case_grid import MODALITIES
from .models.decoder import FiLMUNetDecoder


class ConvEncoder(nn.Module):
    def __init__(self, out_ch=256, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, 1, 1), nn.GroupNorm(8, width), nn.GELU(),
            nn.Conv2d(width, width, 3, 2, 1), nn.GroupNorm(8, width), nn.GELU(),
            nn.Conv2d(width, width * 2, 3, 1, 1), nn.GroupNorm(8, width * 2), nn.GELU(),
            nn.Conv2d(width * 2, out_ch, 3, 2, 1), nn.GroupNorm(8, out_ch), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class Encoder(nn.Module):
    def __init__(self, out_ch=256, width=64):
        super().__init__()
        self.out_ch = out_ch
        self._fallback = ConvEncoder(out_ch, width)

    def forward(self, x):
        return self._fallback(x)


class ModalityTokens(nn.Module):
    def __init__(self, n_mod, dim=128, dropout_p=.2):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(n_mod, dim) * .02)
        self.unk = nn.Parameter(torch.randn(dim) * .02)
        self.p, self.dim = dropout_p, dim

    def embed(self, ids, training=None):
        training = self.training if training is None else training
        t = self.tokens[ids]
        if training and self.p > 0:
            # These draws are retained even though HeMIS does not use source tokens.
            keep = (torch.rand(ids.shape, device=t.device) > self.p).float().unsqueeze(-1)
            t = keep * t + (1 - keep) * self.unk
        return t


class HeMIS(nn.Module):
    def __init__(self, c, d_t, hidden=128):
        super().__init__()
        self.mlp_rel = nn.Sequential(nn.Linear(c + 2*d_t, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.mlp_tau = nn.Sequential(nn.Linear(c + d_t, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.conv_w = nn.Conv2d(c + 2*d_t, 1, 1)
        self.hemis_combine = nn.Conv2d(2*c, c, 1)

    def forward(self, features):
        stack = torch.stack([features[i] for i in range(len(features))], 0)
        mean_f, var_f = stack.mean(0), stack.var(0, unbiased=False)
        return self.hemis_combine(torch.cat([mean_f, var_f], 0).unsqueeze(0)).squeeze(0)


class TargetExchange(nn.Module):
    def __init__(self, channels, token_dim, attention_dim=64):
        super().__init__()
        self.q = nn.Conv2d(channels, attention_dim, 1, bias=False)
        self.k = nn.Conv2d(channels, attention_dim, 1, bias=False)
        self.v = nn.Conv2d(channels, channels, 1, bias=False)
        self.tq = nn.Linear(token_dim, attention_dim, bias=False)
        self.tk = nn.Linear(token_dim, attention_dim, bias=False)
        self.mix = nn.Sequential(nn.Conv2d(2*channels, channels, 3, padding=1), nn.GELU())
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)


class MRIModel(nn.Module):
    def __init__(self, n_mod=4, c=256, d_t=128, dropout_p=.2, attention_dim=64, encoder_width=64):
        super().__init__()
        self.encoder = Encoder(c, encoder_width)
        self.tokens = ModalityTokens(n_mod, d_t, dropout_p)
        self.hrgf = HeMIS(c, d_t)
        self.decoder = FiLMUNetDecoder(c, d_t)
        self.exchange_mode = 'none'
        self.target_exchange = TargetExchange(c, d_t, attention_dim)

    def forward(self, inputs, input_ids, target_ids, case_ids):
        if not len(inputs) == len(input_ids) == len(target_ids) == len(case_ids):
            raise ValueError('Joint-target batch fields must have equal length.')
        predictions = []
        for images, source_ids, wanted in zip(inputs, input_ids, target_ids):
            if not len(images) or not len(wanted) or set(source_ids.tolist()) & set(wanted.tolist()):
                raise ValueError('Sources and targets must be nonempty and disjoint.')
            features = self.encoder(images)
            self.tokens.embed(source_ids)
            target_tokens = self.tokens.embed(wanted, training=False)
            fused = self.hrgf(features)
            repeated = fused.unsqueeze(0).expand(len(wanted), -1, -1, -1)
            skips, bottlenecks = self.decoder.encode_target(repeated, target_tokens)
            predictions.append(self.decoder.decode_target(bottlenecks, skips, target_tokens))
        return {'predictions': predictions}


def build_model(cfg):
    m = cfg['model']
    if m.get('fusion_mode', 'hemis') != 'hemis' or m.get('exchange_mode', 'none') != 'none':
        raise ValueError('Only the published HeMIS J0 model is supported.')
    if m.get('encoder', 'conv') != 'conv' or not m.get('joint_target', True):
        raise ValueError('MRI-A requires the convolutional joint-target model.')
    return MRIModel(len(cfg['data']['modalities']), m.get('channels', 256),
                    m['token_dim'], m['token_dropout'], m['attention_dim'], m.get('encoder_width', 64))


class Predictor:
    def __init__(self, checkpoint, device='cpu', threads=4):
        torch.set_num_threads(threads)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.config, self.seed = payload['config'], payload.get('seed')
        self.device = torch.device(device)
        self.model = build_model(self.config).to(self.device)
        self.model.load_state_dict(payload['model'], strict=True)
        self.model.eval()
        self.modalities = self.config['data']['modalities']

    def prepare(self, src, target):
        names = list(src)
        return (torch.from_numpy(np.stack([src[k] for k in names])).unsqueeze(1).to(self.device),
                torch.tensor([self.modalities.index(k) for k in names], dtype=torch.long, device=self.device),
                torch.tensor([self.modalities.index(target)], dtype=torch.long, device=self.device))

    def forward(self, tensors):
        x, ids, target = tensors
        return self.model([x], [ids], [target], ['inference'])['predictions'][0][0, 0]

    @torch.inference_mode()
    def __call__(self, src, target):
        return self.forward(self.prepare(src, target)).detach().cpu().numpy().astype(np.float32)
