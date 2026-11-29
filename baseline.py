"""Official naive baseline for 2D sum-of-squared-differences template matching.

This file is the reference implementation. Official scoring imports this exact
module from the starter package. Do not submit a patched copy of this file;
submit your own solution.py instead.
"""

from __future__ import annotations

import numpy as np

# Official timing fixture. The scorer builds arrays from this seed and shape.
TIMING_SEED = 20261129
TIMING_SHAPE = {
    "B": 8,
    "H": 120,
    "W": 120,
    "T": 6,
    "th": 12,
    "tw": 12,
}


def make_timing_arrays(rng: np.random.Generator | None = None):
    """Return (images, templates) for the official timing fixture."""
    if rng is None:
        rng = np.random.default_rng(TIMING_SEED)
    shape = TIMING_SHAPE
    images = rng.standard_normal((shape["B"], shape["H"], shape["W"]), dtype=np.float64)
    templates = rng.standard_normal((shape["T"], shape["th"], shape["tw"]), dtype=np.float64)
    return images, templates


def ssd_template_match(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Return SSD between every template and every placement in every image.

    Parameters
    ----------
    images:
        Array of shape (B, H, W), float64.
    templates:
        Array of shape (T, Th, Tw), float64, with Th <= H and Tw <= W.

    Returns
    -------
    out:
        Array of shape (B, T, H - Th + 1, W - Tw + 1). out[b, t, i, j] is the
        sum of squared differences between templates[t] and the window
        images[b, i:i+Th, j:j+Tw].
    """
    if images.ndim != 3 or templates.ndim != 3:
        raise ValueError("images must be (B, H, W) and templates must be (T, Th, Tw)")
    images = np.asarray(images, dtype=np.float64)
    templates = np.asarray(templates, dtype=np.float64)
    B, H, W = images.shape
    T, th, tw = templates.shape
    if th > H or tw > W:
        raise ValueError("each template must fit inside the images")
    oh = H - th + 1
    ow = W - tw + 1
    out = np.empty((B, T, oh, ow), dtype=np.float64)
    for b in range(B):
        img = images[b]
        for t in range(T):
            tmpl = templates[t]
            for i in range(oh):
                for j in range(ow):
                    diff = img[i : i + th, j : j + tw] - tmpl
                    out[b, t, i, j] = np.sum(diff * diff)
    return out
