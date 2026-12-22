from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VIPRRegularizer(nn.Module):

    def __init__(
        self,
        embed_dim: int = 512,
        proj_dim: int = 256,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, proj_dim),
        )

    def project(self, emb: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(emb), p=2, dim=-1)

    def forward(
        self,
        gen_img_emb: torch.Tensor,
        target_modality_ids: torch.Tensor,
        frozen_text_prototypes: torch.Tensor,
        frozen_ref_img_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_gen = self.project(gen_img_emb)
        z_txt = self.project(frozen_text_prototypes.detach())
        logits_txt = (z_gen @ z_txt.T) / self.temperature
        loss = F.cross_entropy(logits_txt, target_modality_ids)

        if frozen_ref_img_emb is not None:
            z_ref = self.project(frozen_ref_img_emb.detach())
            logits_img = (z_gen @ z_ref.T) / self.temperature
            labels = torch.arange(z_gen.shape[0], device=z_gen.device)
            loss = 0.5 * (loss + F.cross_entropy(logits_img, labels))

        return loss
