from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def excess_executable_loss(losses: torch.Tensor, delta: float = 0.002) -> torch.Tensor:
    l_min = losses.min(dim=-1, keepdim=True).values
    return torch.clamp(losses - l_min - delta, min=0.0)


class SignedMonotoneProposer(nn.Module):

    def __init__(self, n_targets: int = 4):
        super().__init__()
        self.n_targets = n_targets
        self.b = nn.Parameter(torch.zeros(n_targets, 2))
        self.alpha = nn.Parameter(torch.zeros(n_targets, 2))
        self.beta = nn.Parameter(torch.zeros(n_targets))
        self.register_buffer("s_u", torch.ones(n_targets, 2))
        self.register_buffer("s_c", torch.ones(n_targets))

    @torch.no_grad()
    def freeze_orientations_from_training_gains(
        self,
        target_ids: torch.Tensor,
        cardinalities: torch.Tensor,
        u: torch.Tensor,
        c: torch.Tensor,
        leave_one_out_gains: torch.Tensor,
    ) -> None:
        for t in range(self.n_targets):
            for k_idx, k_val in enumerate((2, 3)):
                mask = (target_ids == t) & (cardinalities == k_val)
                if mask.any():
                    u_m = u[mask].reshape(-1)
                    g_m = leave_one_out_gains[mask].reshape(-1)
                    cov_u = ((u_m - u_m.mean()) * (g_m - g_m.mean())).mean()
                    self.s_u[t, k_idx] = 1.0 if cov_u >= 0 else -1.0
            mask3 = (target_ids == t) & (cardinalities == 3)
            if mask3.any():
                c_m = c[mask3].reshape(-1)
                g_m = leave_one_out_gains[mask3].reshape(-1)
                cov_c = ((c_m - c_m.mean()) * (g_m - g_m.mean())).mean()
                self.s_c[t] = 1.0 if cov_c >= 0 else -1.0

    def forward(
        self,
        u: torch.Tensor,
        c: torch.Tensor,
        target_ids: torch.Tensor,
        cardinality: int,
    ) -> torch.Tensor:
        if cardinality not in (2, 3):
            raise ValueError(f"cardinality K must be 2 or 3, got {cardinality}")
        k_idx = 0 if cardinality == 2 else 1
        b_tk = self.b[target_ids, k_idx].unsqueeze(-1)
        w_u = self.s_u[target_ids, k_idx].unsqueeze(-1) * F.softplus(self.alpha[target_ids, k_idx]).unsqueeze(-1)
        z = b_tk + w_u * u
        if cardinality == 3:
            w_c = self.s_c[target_ids].unsqueeze(-1) * F.softplus(self.beta[target_ids]).unsqueeze(-1)
            z = z + w_c * c
        return z

    def routing_probabilities(self, z_drop: torch.Tensor) -> torch.Tensor:
        z_keep = torch.zeros(z_drop.shape[0], 1, device=z_drop.device, dtype=z_drop.dtype)
        return F.softmax(torch.cat([z_keep, z_drop], dim=-1), dim=-1)

    def routing_loss(
        self,
        z_drop: torch.Tensor,
        action_losses_a1: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        delta: float = 0.002,
    ) -> torch.Tensor:
        pi = self.routing_probabilities(z_drop)
        C = excess_executable_loss(action_losses_a1, delta=delta)
        per_case = (pi * C).sum(dim=-1)
        if sample_weights is not None:
            w = sample_weights / (sample_weights.sum() + 1e-12)
            return (w * per_case).sum()
        return per_case.mean()


class SubsetValueVerifier(nn.Module):

    def __init__(
        self,
        source_feat_dim: int = 3,
        n_targets: int = 4,
        max_cardinality: int = 3,
        n_guardrails: int = 0,
    ):
        super().__init__()
        self.n_targets = n_targets
        self.max_cardinality = max_cardinality
        self.n_guardrails = n_guardrails

        self.phi = nn.Sequential(
            nn.Linear(source_feat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        rho_in = 64 + 64 + n_targets + max_cardinality
        self.rho = nn.Sequential(
            nn.Linear(rho_in, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.out_head = nn.Linear(64, 1 + n_guardrails)

    def forward(
        self,
        source_feats: torch.Tensor,
        subset_mask: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, K, _ = source_feats.shape
        M = subset_mask.shape[1]
        h = self.phi(source_feats)
        mean_S = h.mean(dim=1, keepdim=True).expand(B, M, 64)

        mask_f = subset_mask.to(h.dtype)
        card = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_A = torch.bmm(mask_f, h) / card

        t_oh = F.one_hot(target_ids, num_classes=self.n_targets).to(h.dtype)
        t_oh = t_oh.unsqueeze(1).expand(B, M, self.n_targets)

        card_idx = (card.squeeze(-1).long() - 1).clamp(0, self.max_cardinality - 1)
        k_oh = F.one_hot(card_idx, num_classes=self.max_cardinality).to(h.dtype)

        ctx = torch.cat([mean_S, mean_A, t_oh, k_oh], dim=-1)
        out = self.out_head(self.rho(ctx))
        pred_loss = out[..., 0]
        pred_guard = out[..., 1:] if self.n_guardrails > 0 else None
        return pred_loss, pred_guard


def hemis_matched_soft_torch(
    source_features: torch.Tensor,
    pred_losses: torch.Tensor,
    subset_mask: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pi = F.softmax(-pred_losses / temperature, dim=-1)
    w = torch.bmm(pi.unsqueeze(1), subset_mask.to(pi.dtype)).squeeze(1)
    w_norm = w / (w.sum(dim=-1, keepdim=True) + 1e-12)
    w_view = w_norm.view(w.shape[0], w.shape[1], 1, 1, 1)
    mu_w = (w_view * source_features).sum(dim=1)
    var_w = (w_view * (source_features - mu_w.unsqueeze(1)) ** 2).sum(dim=1)
    return mu_w, var_w, w
