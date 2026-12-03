"""Clean-reference unary deviation and singleton SSIM distances."""
from typing import Sequence
import numpy as np
from .metrics import ssim

def unary_features(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError('unary features expect one finite 2-D image')
    foreground = array > 0
    values = array[foreground]
    if values.size == 0:
        quantiles = np.zeros(3, dtype=np.float64)
    else:
        quantiles = np.quantile(values, [0.1, 0.5, 0.9])
    (grad_y, grad_x) = np.gradient(array)
    high_frequency = float(np.mean(grad_y * grad_y + grad_x * grad_x))
    return np.asarray([high_frequency, *quantiles.tolist(), float(foreground.mean())], dtype=np.float64)

def fit_unary_reference(by_modality: dict[str, Sequence[np.ndarray]], eps: float=1e-06) -> dict[str, dict[str, list[float]]]:
    reference = {}
    for (modality, values) in sorted(by_modality.items()):
        matrix = np.stack([np.asarray(value, dtype=np.float64) for value in values])
        if matrix.ndim != 2 or matrix.shape[0] < 2 or (not np.isfinite(matrix).all()):
            raise ValueError(f'invalid unary calibration values for {modality}')
        mean = matrix.mean(axis=0)
        std = np.maximum(matrix.std(axis=0), eps)
        reference[modality] = {'mean': mean.tolist(), 'std': std.tolist()}
    return reference

def unary_score(features: np.ndarray, reference: dict) -> float:
    values = np.asarray(features, dtype=np.float64)
    mean = np.asarray(reference['mean'], dtype=np.float64)
    std = np.asarray(reference['std'], dtype=np.float64)
    if values.shape != mean.shape or mean.shape != std.shape or np.any(std <= 0):
        raise ValueError('unary score shapes or standard deviations are invalid')
    return float(np.linalg.norm((values - mean) / std))

def set_relative_scores(predictions: np.ndarray) -> np.ndarray:
    values = np.asarray(predictions, dtype=np.float32)
    if values.ndim != 3 or values.shape[0] < 2 or (not np.isfinite(values).all()):
        raise ValueError('predictions must have shape [K,H,W] with K>=2')
    distances = np.zeros((values.shape[0], values.shape[0]), dtype=np.float64)
    for left in range(values.shape[0]):
        for right in range(left + 1, values.shape[0]):
            distance = 1.0 - ssim(values[left], values[right], data_range=1.0)
            distances[left, right] = distances[right, left] = distance
    return np.asarray([np.median(np.delete(distances[index], index)) for index in range(len(values))], dtype=np.float64)
