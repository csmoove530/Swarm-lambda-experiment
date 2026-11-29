"""Fast SSD template matching.

SSD = sum(window**2) - 2 * correlate(window, template) + sum(template**2).
The correlation is computed with FFTs (circular transforms of size (H, W) are
exact on the valid region). Entries whose floating-point error bound could
approach the tolerance (near-exact matches) are recomputed directly.
"""

from __future__ import annotations

import inspect
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_EPS = np.finfo(np.float64).eps
# Error budget: 1% of the allowed tolerance (atol = rtol = 1e-8).
_ATOL = 1e-10
_RTOL = 1e-10
_NTHREADS = max(1, min(8, os.cpu_count() or 1))
_POOL = None
_LOCAL = threading.local()
_FFT_OUT = "out" in inspect.signature(np.fft.ifft).parameters


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(_NTHREADS - 1)
    return _POOL


@lru_cache(maxsize=32)
def _dft(n, m, k):
    """(m, k) matrix of exp(+2j*pi*a*b/n): conjugated forward DFT twiddles."""
    ab = (np.arange(m)[:, None] * np.arange(k)[None, :]) % n
    e = np.exp((2j * np.pi / n) * ab)
    e.flags.writeable = False
    return e


def _template_spectrum(y, H, W):
    """conj(rfft2(y, s=(H, W))) for a small zero-padded template stack."""
    T, th, tw = y.shape
    if th <= 32 and tw <= 32:
        return _dft(H, th, H).T @ (y @ _dft(W, tw, W // 2 + 1))
    return np.fft.rfft2(y, s=(H, W)).conj()


def _buffers(key, specs):
    cache = getattr(_LOCAL, "cache", None)
    if cache is None or cache[0] != key:
        cache = (key, [np.empty(shape, dtype=dt) for shape, dt in specs])
        _LOCAL.cache = cache
    return cache[1]


def _sl(a, axis, start, stop):
    idx = [slice(None)] * a.ndim
    idx[axis] = slice(start, stop)
    return a[tuple(idx)]


def _box_sum(a, k, axis, out):
    """out = sums of k consecutive entries of a along axis (binary doubling)."""
    n = a.shape[axis]
    acc, acc_len = None, 0
    pw, pw_len = a, 1
    while True:
        if k & 1:
            if acc is None:
                acc, acc_len = pw, pw_len
            else:
                m = n - acc_len - pw_len + 1
                acc = _sl(acc, axis, 0, m) + _sl(pw, axis, acc_len, acc_len + m)
                acc_len += pw_len
        k >>= 1
        if not k:
            break
        m = n - 2 * pw_len + 1
        pw = _sl(pw, axis, 0, m) + _sl(pw, axis, pw_len, pw_len + m)
        pw_len *= 2
    np.copyto(out, _sl(acc, axis, 0, n - acc_len + 1))


def _exact(images, templates, idx):
    b, t, i, j = idx
    win = sliding_window_view(images, templates.shape[1:], axis=(1, 2))
    out = np.empty(b.size, dtype=np.float64)
    step = 4096
    for k in range(0, b.size, step):
        sl = slice(k, k + step)
        d = win[b[sl], i[sl], j[sl]] - templates[t[sl]]
        out[sl] = np.sum(d * d, axis=(1, 2))
    return out


def _work(images, c, fy, dc, out, lo, xx, th, tw):
    nb, H, W = images.shape
    T, oh, ow = out.shape[1:]
    wr = W // 2 + 1
    x, x2, rs, ws, prod, real = _buffers(
        (nb, T, H, W, th, tw),
        [
            ((nb, H, W), np.float64),
            ((nb, H, W), np.float64),
            ((nb, oh, W), np.float64),
            ((nb, oh, ow), np.float64),
            ((nb, T, H, wr), np.complex128),
            ((nb, T, oh, W), np.float64),
        ],
    )
    np.subtract(images, c, out=x)
    fx = np.fft.rfft2(x)
    np.multiply(fx[:, None], fy[None], out=prod)
    prod[:, :, 0, 0] += dc
    if _FFT_OUT:
        np.fft.ifft(prod, axis=-2, out=prod)
        np.fft.irfft(prod[:, :, :oh], n=W, axis=-1, out=real)
    else:
        real = np.fft.irfft(np.fft.ifft(prod, axis=-2)[:, :, :oh], n=W, axis=-1)

    np.multiply(x, x, out=x2)
    _box_sum(x2, th, 1, rs)
    _box_sum(rs, tw, 2, ws)

    np.add(real[..., :ow], ws[:, None], out=out)
    np.min(out, axis=(2, 3), out=lo)
    np.sum(x2, axis=(1, 2), out=xx)


def ssd_template_match(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Return SSD between every template and every placement in every image.

    See baseline.py for the full contract.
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
    if out.size == 0:
        return out

    # SSD is invariant to a common shift; centring shrinks the error bound.
    c = images.mean()
    y = templates - c
    tt = np.einsum("tij,tij->t", y, y)
    HW = H * W
    fy = _template_spectrum(y * -2.0, H, W)
    # Adding tt * H * W to the DC bin adds tt to every output pixel.
    dc = tt * HW
    lo = np.empty((B, T))
    xx = np.empty(B)

    nchunks = min(_NTHREADS, B)
    if nchunks > 1:
        edges = [B * k // nchunks for k in range(nchunks + 1)]
        pool = _pool()
        futs = [
            pool.submit(_work, images[b0:b1], c, fy, dc, out[b0:b1], lo[b0:b1], xx[b0:b1], th, tw)
            for b0, b1 in zip(edges[1:-1], edges[2:])
        ]
        b1 = edges[1]
        _work(images[:b1], c, fy, dc, out[:b1], lo[:b1], xx[:b1], th, tw)
        for fu in futs:
            fu.result()
    else:
        _work(images, c, fy, dc, out, lo, xx, th, tw)

    # Conservative per-(b, t) bound on the absolute error of every entry.
    lg = np.log2(HW) + 4.0
    n = th * tw
    bound = _EPS * (32.0 * lg + 8.0 * (th + tw) * np.sqrt(n)) * (
        2.0 * np.sqrt(xx)[:, None] * np.sqrt(tt)[None, :] + tt[None, :]
    ) + _EPS * (n + th + tw + 8.0) * (xx[:, None] + tt[None, :])
    flag = bound > _ATOL + _RTOL * np.maximum(lo, 0.0)
    if flag.any():
        for b, t in zip(*np.nonzero(flag)):
            blk = out[b, t]
            ii, jj = np.nonzero(bound[b, t] > _ATOL + _RTOL * np.abs(blk))
            if ii.size:
                bb = np.full(ii.size, b)
                tq = np.full(ii.size, t)
                blk[ii, jj] = _exact(images, templates, (bb, tq, ii, jj))
    return out
