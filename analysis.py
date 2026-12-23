"""Camera-independent beam intensity measurements."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Measurement:
    centroid_x: float
    centroid_y: float
    d4x_um: float
    d4y_um: float
    d4x_px: float
    d4y_px: float
    peak_raw: int
    integrated_counts: float
    saturated_roi: int
    saturated_full: int
    valid: bool
    roi_x: float
    roi_y: float
    roi_radius: float
    roi_clipped: bool
    full_scale: int


def analyze(image, pixel_um=2.2, full_scale=255, roi=None, dark=None):
    """Intensity-weighted moments on raw 2D data, optionally dark corrected.

    ROI is (x center, y center, radius), in sensor pixels.
    D4 values are sensor-axis diameters, not principal-axis diameters.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("Expected a two-dimensional monochrome image.")
    if pixel_um <= 0 or full_scale <= 0:
        raise ValueError("Invalid calibration.")
    h, w = image.shape
    if roi is None:
        roi = ((w-1)/2, (h-1)/2, float(np.hypot(w, h)))
    cx, cy, radius = map(float, roi)
    if not np.isfinite([cx, cy, radius]).all() or radius <= 0:
        raise ValueError("Enter a finite, positive ROI radius and finite coordinates.")
    if not (0 <= cx < w and 0 <= cy < h):
        raise ValueError("ROI center must be inside the image.")

    clipped = cx-radius < 0 or cy-radius < 0 or cx+radius > w-1 or cy+radius > h-1
    x0, x1 = max(0, int(np.floor(cx-radius))), min(w, int(np.ceil(cx+radius))+1)
    y0, y1 = max(0, int(np.floor(cy-radius))), min(h, int(np.ceil(cy+radius))+1)
    xx = np.arange(x0, x1, dtype=np.float64)
    yy = np.arange(y0, y1, dtype=np.float64)
    mask = (xx[None, :]-cx)**2 + (yy[:, None]-cy)**2 <= radius**2
    raw = image[y0:y1, x0:x1]
    pixels = raw.astype(np.float64)
    if dark is not None:
        if dark.shape != image.shape:
            raise ValueError("Dark frame dimensions differ from the live image.")
        pixels -= dark[y0:y1, x0:x1]
        np.maximum(pixels, 0, out=pixels)
    pixels[~mask] = 0
    sum_x, sum_y = pixels.sum(axis=0), pixels.sum(axis=1)
    total = float(sum_x.sum())
    peak = int(raw[mask].max()) if mask.any() else 0
    saturated_roi = int(np.count_nonzero((raw >= full_scale) & mask))
    saturated_full = int(np.count_nonzero(image >= full_scale))
    valid = total > 0
    if valid:
        xc = float(np.dot(sum_x, xx) / total)
        yc = float(np.dot(sum_y, yy) / total)
        d4x = 4 * np.sqrt(np.dot(sum_x, (xx-xc)**2) / total)
        d4y = 4 * np.sqrt(np.dot(sum_y, (yy-yc)**2) / total)
    else:
        xc = yc = d4x = d4y = float("nan")
    return Measurement(xc, yc, d4x*pixel_um, d4y*pixel_um, d4x, d4y,
                       peak, total, saturated_roi, saturated_full,
                       valid, cx, cy, radius, clipped, full_scale)


def synthetic_image(seed=5, phase=0, exposure_us=100):
    """Explicit software-only demo. Never opens or controls real hardware."""
    rng = np.random.default_rng(seed)
    h, w = 480, 640
    y, x = np.ogrid[:h, :w]
    cx, cy = 320 + 18*np.sin(phase), 240 + 12*np.cos(phase)
    signal = 195 * exposure_us / 100 * np.exp(
        -2*((x-cx)**2/65**2 + (y-cy)**2/40**2))
    return np.clip(np.rint(signal + 4 + rng.normal(0, 0.5, (h, w))),
                   0, 255).astype(np.uint8)
