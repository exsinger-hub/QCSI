"""Six published MRI-A corruptions; no post-corruption renormalization."""
import numpy as np
from scipy.ndimage import affine_transform

SEVERITIES = [0., .25, .5, .75, 1.]
GRIDS = {"noise": [0., .02, .03, .04, .05], "motion": [1, 3, 5, 7, 11], "bias": [0., .15, .30, .45, .60]}
FAMILIES = list(GRIDS)
_OUT_LO, _OUT_HI = 0., 1.

def _smooth_bias(h, w, rng, ctrl=4, amp=0.3):
    coarse = rng.uniform(-1.0, 1.0, size=(ctrl, ctrl))
    ys = np.linspace(0, ctrl - 1, h)
    xs = np.linspace(0, ctrl - 1, w)
    y0 = np.floor(ys).astype(int)
    y1 = np.minimum(y0 + 1, ctrl - 1)
    x0 = np.floor(xs).astype(int)
    x1 = np.minimum(x0 + 1, ctrl - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = coarse[y0][:, x0] * (1.0 - wx) + coarse[y0][:, x1] * wx
    bot = coarse[y1][:, x0] * (1.0 - wx) + coarse[y1][:, x1] * wx
    field = top * (1.0 - wy) + bot * wy
    return (1.0 + amp * field).astype(np.float32)

def _motion_blur(a, rng, k):
    axis = int(rng.integers(0, 2))
    pad = k // 2
    acc = np.zeros_like(a, dtype=np.float32)
    for off in range(-pad, pad + 1):
        acc += np.roll(a, off, axis=axis)
    return acc / float(k)
def _severity_index(severity) -> int:
    for (i, s) in enumerate(SEVERITIES):
        if abs(float(severity) - s) < 1e-09:
            return i
    raise ValueError(f'severity must be one of {SEVERITIES}, got {severity!r}')

def param_for(family: str, severity):
    if family not in GRIDS:
        raise ValueError(f'unknown family {family!r}; choose from {FAMILIES}')
    return GRIDS[family][_severity_index(severity)]

def apply(img, family: str, severity, rng=None) -> np.ndarray:
    if family not in GRIDS:
        raise ValueError(f'unknown family {family!r}; choose from {FAMILIES}')
    a = np.asarray(img)
    dtype = a.dtype if np.issubdtype(a.dtype, np.floating) else np.float32
    a = a.astype(np.float32, copy=False)
    idx = _severity_index(severity)
    if idx == 0:
        return a.astype(dtype, copy=True)
    if rng is None:
        rng = np.random.default_rng()
    p = GRIDS[family][idx]
    if family == 'noise':
        out = a + rng.normal(0.0, float(p), size=a.shape).astype(np.float32)
    elif family == 'motion':
        out = _motion_blur(a, rng, int(p))
    elif family == 'bias':
        out = a * _smooth_bias(a.shape[-2], a.shape[-1], rng, amp=float(p))
    else:
        raise ValueError(family)
    return np.clip(out, _OUT_LO, _OUT_HI).astype(dtype)
def apply_hidden_anomaly(image: np.ndarray, row: dict, donor: np.ndarray | None=None) -> np.ndarray:
    source = np.asarray(image)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError('hidden anomaly expects one finite 2-D image')
    dtype = source.dtype if np.issubdtype(source.dtype, np.floating) else np.float32
    family = row.get('anomaly_family')
    if family == 'subject_swap':
        if donor is None:
            raise ValueError('subject_swap requires a donor image')
        donor_array = np.asarray(donor)
        if donor_array.shape != source.shape:
            raise ValueError(f'donor shape {donor_array.shape} does not match source shape {source.shape}')
        if not np.isfinite(donor_array).all():
            raise ValueError('donor image must be finite')
        return donor_array.astype(dtype, copy=True)
    if family != 'misregistration':
        raise ValueError(f'unknown hidden anomaly {family!r}')
    params = row.get('anomaly_params', {})
    shift_y = float(params['shift_y'])
    shift_x = float(params['shift_x'])
    angle = np.deg2rad(float(params['angle']))
    rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float64)
    inverse = rotation.T
    center = (np.asarray(source.shape, dtype=np.float64) - 1.0) / 2.0
    translation = np.asarray([shift_y, shift_x], dtype=np.float64)
    offset = center - inverse @ (center + translation)
    transformed = affine_transform(
        source.astype(np.float32, copy=False), inverse, offset=offset,
        output_shape=source.shape, order=1, mode='constant', cval=0.0, prefilter=False,
    )
    return np.clip(transformed, 0.0, 1.0).astype(dtype, copy=False)

def apply_visible_control(image: np.ndarray, row: dict) -> np.ndarray:
    source = np.asarray(image)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError('visible control expects one finite 2-D image')
    family = row.get('control_family')
    params = row.get('control_params', {})
    if family == 'regional_dropout':
        (y0, y1) = (int(params['y0']), int(params['y1']))
        (x0, x1) = (int(params['x0']), int(params['x1']))
        if not (0 <= y0 < y1 <= source.shape[0] and 0 <= x0 < x1 <= source.shape[1]):
            raise ValueError('regional dropout rectangle lies outside the image')
        output = source.copy()
        output[y0:y1, x0:x1] = 0
        return output
    if family not in ('noise', 'motion', 'bias'):
        raise ValueError(f'unknown visible control {family!r}')
    rng = np.random.default_rng(int(row['control_seed']))
    return apply(source, family, float(params.get('severity', 1.0)), rng)
