"""Historical whole-image loss: targets averaged per case, then cases.

Training SSIM uses zero padding; evaluation uses reflective boundaries.
"""
import torch
from torch.nn import functional as F

def _gauss(win, sigma, device):
    coords = torch.arange(win, device=device) - (win - 1) / 2.0
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    k = g[:, None] * g[None, :]
    return k.view(1, 1, win, win)

def ssim(pred, target, win=11, sigma=1.5, data_range=1.0):
    device = pred.device
    k = _gauss(win, sigma, device)
    pad = win // 2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_p = F.conv2d(pred, k, padding=pad)
    mu_t = F.conv2d(target, k, padding=pad)
    (mu_p2, mu_t2, mu_pt) = (mu_p ** 2, mu_t ** 2, mu_p * mu_t)
    sig_p = F.conv2d(pred * pred, k, padding=pad) - mu_p2
    sig_t = F.conv2d(target * target, k, padding=pad) - mu_t2
    sig_pt = F.conv2d(pred * target, k, padding=pad) - mu_pt
    s = (2 * mu_pt + c1) * (2 * sig_pt + c2) / ((mu_p2 + mu_t2 + c1) * (sig_p + sig_t + c2))
    return s.mean()
def joint_reconstruction_loss(
    predictions: list[torch.Tensor], targets: list[torch.Tensor],
    *, w_l1: float = 1.0, w_ssim: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    if len(predictions) != len(targets) or not predictions:
        raise ValueError('prediction and target case lists must be non-empty and equal')
    case_losses = []
    case_l1 = []
    case_ssim = []
    n_targets = 0
    for (prediction, target) in zip(predictions, targets):
        if prediction.shape != target.shape:
            raise ValueError(f'prediction/target shape mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}')
        if prediction.ndim != 4 or prediction.shape[0] < 1:
            raise ValueError('each case tensor must have shape [K,1,H,W]')
        l1_value = F.l1_loss(prediction, target)
        ssim_loss = 1.0 - ssim(prediction, target)
        case_l1.append(l1_value)
        case_ssim.append(ssim_loss)
        case_losses.append(w_l1 * l1_value + w_ssim * ssim_loss)
        n_targets += int(prediction.shape[0])
    loss = torch.stack(case_losses).mean()
    return loss, {
        'l1': torch.stack(case_l1).mean().detach(),
        'ssim_loss': torch.stack(case_ssim).mean().detach(),
        'n_cases': len(predictions), 'n_targets': n_targets,
    }

def _to_device(batch: dict, device: torch.device) -> dict:
    return {
        'inputs': [value.to(device, non_blocking=True) for value in batch['inputs']],
        'input_ids': [value.to(device, non_blocking=True) for value in batch['input_ids']],
        'targets': [value.to(device, non_blocking=True) for value in batch['targets']],
        'target_ids': [value.to(device, non_blocking=True) for value in batch['target_ids']],
        'case_id': list(batch['case_id']),
    }

def training_step(model, batch: dict, optimizer, device: torch.device, *, w_l1: float=1.0, w_ssim: float=1.0) -> tuple[float, dict]:
    moved = _to_device(batch, device)
    output = model(moved['inputs'], moved['input_ids'], moved['target_ids'], case_ids=moved['case_id'])
    (loss, parts) = joint_reconstruction_loss(output['predictions'], moved['targets'], w_l1=w_l1, w_ssim=w_ssim)
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError(f'non-finite joint-target loss: {loss.detach().cpu().item()}')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return (float(loss.detach().cpu()), parts)
