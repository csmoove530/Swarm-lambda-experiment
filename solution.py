"""Fast SSD template matching.

SSD(b, t, i, j) = sum(win^2) - 2 * sum(win * tmpl) + sum(tmpl^2).
All three terms are assembled in the frequency domain: the cross term is a
circular cross-correlation with the template, the window energy is a
circular cross-correlation of img^2 with a box, and the template energy is a
constant added to the DC bin. One inverse real FFT then yields the SSD map.
Valid placements never wrap, so any FFT size >= (H, W) works. Work is split
over images across a thread pool, since numpy's FFT and ufuncs release the GIL.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_NTHREADS = max(1, min(8, os.cpu_count() or 1))
_POOL: ThreadPoolExecutor | None = None


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(_NTHREADS)
    return _POOL


def _fft_shape(H: int, W: int) -> tuple[int, int]:
    return H, W


def ssd_template_match(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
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
    if B == 0 or T == 0:
        return out

    # SSD is shift-invariant; centering limits cancellation in the expansion.
    c = float(templates.mean())
    if c != 0.0:
        images = images - c
        templates = templates - c

    s = _fft_shape(H, W)
    n_el = s[0] * s[1]
    G = np.fft.rfft2(templates, s)
    np.conjugate(G, out=G)
    G *= -2.0
    tsq_dc = n_el * np.einsum("tij,tij->t", templates, templates)
    Bx = np.conj(np.fft.rfft2(np.ones((th, tw)), s))

    def work(lo: int, hi: int) -> None:
        img = images[lo:hi]
        n = hi - lo
        F = np.fft.rfft2(np.concatenate((img, img * img)), s)
        F[n:] *= Bx
        P = F[:n, None] * G[None]
        P += F[n:, None]
        P[:, :, 0, 0] += tsq_dc
        full = np.fft.irfft2(P, s)
        np.maximum(full[:, :, :oh, :ow], 0.0, out=out[lo:hi])

    nchunks = min(B, _NTHREADS)
    if nchunks <= 1 or B * T * H * W < 20000:
        work(0, B)
        return out
    bounds = [B * k // nchunks for k in range(nchunks + 1)]
    futs = [_pool().submit(work, bounds[k], bounds[k + 1]) for k in range(nchunks)]
    for f in futs:
        f.result()
    return out
