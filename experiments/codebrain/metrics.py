"""Brain-support and whole-image metrics used by the frozen CodeBrain runs."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, gaussian_laplace, sobel

METRIC_NAMES = ("ssim_brain", "psnr_brain", "ssim_whole", "psnr_whole")


def ssim_map(prediction, target):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("SSIM requires matched 2-D images")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("images must be finite")
    def filt(image):
        return gaussian_filter(image, 1.5, truncate=5 / 1.5)
    mp, mt = filt(prediction), filt(target)
    vp = filt(prediction * prediction) - mp * mp
    vt = filt(target * target) - mt * mt
    covariance = filt(prediction * target) - mp * mt
    return ((2 * mp * mt + 0.0001) * (2 * covariance + 0.0009)) / (
        (mp * mp + mt * mt + 0.0001) * (vp + vt + 0.0009)
    )


def metric(prediction, target, variant="original"):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    similarity = ssim_map(prediction, target)
    support = target > 0
    if not support.any():
        raise ValueError("target support is empty")
    squared_error = (prediction - target) ** 2
    def psnr(mse):
        # The position-1 extension capped PSNR at 120 dB; earlier runs did not.
        if variant == "position1":
            return float(-10 * np.log10(max(mse, 1e-12)))
        if variant != "original":
            raise ValueError(f"unknown metric variant {variant}")
        with np.errstate(divide="ignore"):
            return float(10 * np.log10(1 / mse))
    return dict(ssim_brain=float(similarity[support].mean()),
                psnr_brain=psnr(squared_error[support].mean()),
                ssim_whole=float(similarity.mean()), psnr_whole=psnr(squared_error.mean()))


def legacy_metrics(metrics):
    return {"ssim": metrics["ssim_whole"], "psnr": metrics["psnr_whole"],
            "masked_ssim": metrics["ssim_brain"], "masked_psnr": metrics["psnr_brain"]}


def named_metrics(metrics):
    return dict(ssim_brain=metrics["masked_ssim"], psnr_brain=metrics["masked_psnr"],
                ssim_whole=metrics["ssim"], psnr_whole=metrics["psnr"])


def gradient_magnitude(image):
    image = np.asarray(image, dtype=np.float64)
    gx, gy = sobel(image, axis=0), sobel(image, axis=1)
    return np.sqrt(gx * gx + gy * gy)


def high_frequency_ratio(image):
    image = np.asarray(image, dtype=np.float64)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(image))) ** 2
    yy, xx = np.indices(image.shape)
    radius = np.sqrt((yy - (image.shape[0] - 1) / 2.0) ** 2 + (xx - (image.shape[1] - 1) / 2.0) ** 2)
    high = radius >= 0.25 * min(image.shape)
    return float(spectrum[high].sum() / (spectrum.sum() + 1e-12))


def local_metrics(prediction, target, segmentation):
    prediction, target = np.asarray(prediction, np.float64), np.asarray(target, np.float64)
    lesion = np.asarray(segmentation).astype(bool)
    if lesion.shape != target.shape:
        raise ValueError("segmentation shape differs from target")
    pl, tl = gaussian_laplace(prediction, 1.5), gaussian_laplace(target, 1.5)
    frequency = high_frequency_ratio(target)
    result = dict(local_ssim=None, lesion_mae=None, lesion_boundary_gradient_error=None,
                  normalized_hfen=float(np.linalg.norm(pl - tl) / (np.linalg.norm(tl) + 1e-8)),
                  detail_hf_retention=high_frequency_ratio(prediction) / frequency if frequency > 1e-12 else None)
    if lesion.any():
        yy, xx = np.where(lesion)
        region = (slice(max(int(yy.min()) - 16, 0), min(int(yy.max()) + 17, target.shape[0])),
                  slice(max(int(xx.min()) - 16, 0), min(int(xx.max()) + 17, target.shape[1])))
        result["local_ssim"] = float(ssim_map(prediction[region], target[region]).mean())
        result["lesion_mae"] = float(np.abs(prediction - target)[lesion].mean())
        boundary = binary_dilation(lesion, iterations=2) ^ binary_erosion(lesion, iterations=2)
        if boundary.any():
            result["lesion_boundary_gradient_error"] = float(
                np.abs(gradient_magnitude(prediction) - gradient_magnitude(target))[boundary].mean())
    return result
