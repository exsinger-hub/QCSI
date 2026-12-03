"""Paper evaluation metrics: full SSIM map, then average on fixed brain support."""
import numpy as np
from scipy.ndimage import gaussian_filter

METRICS = ('ssim_brain', 'psnr_brain', 'ssim_whole')


def ssim_map(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    c1, c2 = .01**2, .03**2
    filt = lambda value: gaussian_filter(value, 1.5, truncate=5/1.5)
    mu_p, mu_t = filt(pred), filt(target)
    var_p = filt(pred*pred) - mu_p*mu_p
    var_t = filt(target*target) - mu_t*mu_t
    cov = filt(pred*target) - mu_p*mu_t
    return ((2*mu_p*mu_t+c1)*(2*cov+c2))/((mu_p*mu_p+mu_t*mu_t+c1)*(var_p+var_t+c2))


def ssim(pred, target, data_range=1.):
    if data_range != 1.:
        raise ValueError('MRI-A has data range one.')
    p, t = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    filt = lambda x: gaussian_filter(x, 1.5, truncate=5/1.5)
    mu_p, mu_t = filt(p), filt(t)
    mu_p2, mu_t2, mu_pt = mu_p**2, mu_t**2, mu_p*mu_t
    sigma_p = filt(p*p)-mu_p2
    sigma_t = filt(t*t)-mu_t2
    sigma_pt = filt(p*t)-mu_pt
    # Singleton evidence uses the original metric's operation order.
    value = ((2*mu_pt+.01**2)*(2*sigma_pt+.03**2))/((mu_p2+mu_t2+.01**2)*(sigma_p+sigma_t+.03**2))
    return float(value.mean())


def brain_mask(allclean):
    mask = np.logical_or.reduce([allclean[m] > 0 for m in ('t1n', 't1c', 't2f')])
    if not mask.any():
        raise ValueError('Empty brain support.')
    return mask


def metric_bundle(pred, target, mask):
    pred = np.asarray(pred, dtype=np.float64).squeeze()
    target = np.asarray(target, dtype=np.float64).squeeze()
    mask = np.asarray(mask, dtype=bool)
    if pred.shape != target.shape or pred.shape != mask.shape or not mask.any():
        raise ValueError('Metric shapes must match with nonempty support.')
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite metric input.')
    smap = ssim_map(pred, target)
    mse = float(((pred-target)**2)[mask].mean())
    out = dict(ssim_whole=float(smap.mean()), ssim_brain=float(smap[mask].mean()),
               psnr_brain=float(10*np.log10(1/mse)) if mse else float('inf'),
               mae_brain=float(np.abs(pred-target)[mask].mean()))
    out['loss_brain_ssim'] = 1-out['ssim_brain']
    return out


def checkpoint_metrics(pred, target, mask):
    """Later checkpoint experiments floor MSE at 1e-12 (120 dB)."""
    pred = np.asarray(pred, dtype=np.float64).squeeze()
    target = np.asarray(target, dtype=np.float64).squeeze()
    mask = np.asarray(mask, dtype=bool)
    if pred.shape != target.shape or pred.shape != mask.shape or not mask.any():
        raise ValueError('Invalid scoring support.')
    filt = lambda x: gaussian_filter(x, 1.5, truncate=5/1.5)
    mp, my = filt(pred), filt(target)
    vp, vy = filt(pred*pred)-mp*mp, filt(target*target)-my*my
    cov = filt(pred*target)-mp*my
    # Keep this evaluation path's original operation order and literal constants.
    s = ((2*mp*my+.0001)*(2*cov+.0009))/((mp*mp+my*my+.0001)*(vp+vy+.0009))
    e = (pred-target)**2
    return dict(ssim_brain=float(s[mask].mean()), ssim_whole=float(s.mean()),
                psnr_brain=float(-10*np.log10(max(e[mask].mean(), 1e-12))),
                psnr_whole=float(-10*np.log10(max(e.mean(), 1e-12))))


def quality(values):
    return {m: values[m] for m in METRICS}


def difference(a, b):
    return {m: a[m]-b[m] for m in METRICS}
