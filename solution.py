"""Fast 2D sum-of-squared-differences template matching.

SSD(w, t) = sum(w**2) + sum(t**2) - 2 * <w, t>.

Primary path: the cross term for every (image, template) pair is a circular
correlation computed with real FFTs of size (H, W) (no wrap-around reaches the
valid region). The template energy is folded into the DC bin, the window
energies come from separable doubling rolling sums, and the inverse transform
only keeps the rows/columns that are needed. Work is split over images on a
small thread pool (numpy's FFT releases the GIL).

The expansion can lose precision through cancellation. The FFT path is only
used when a conservative normwise error bound is far inside the tolerance;
otherwise a block-Toeplitz BLAS path with a per-entry error bound is used, and
any entry whose bound is not comfortably within the tolerance is recomputed
directly from its differences.
"""

from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_EPS = float(np.finfo(np.float64).eps)
_TOL = 1e-8
_CHUNK_ELEMS = 1 << 21
_FFT_C = 16.0
_MIN_PARALLEL = 1 << 16

try:
    _NTHREADS = len(os.sched_getaffinity(0))
except (AttributeError, OSError):
    _NTHREADS = os.cpu_count() or 1
_NTHREADS = max(1, min(_NTHREADS, 8))
_POOL = ThreadPoolExecutor(_NTHREADS) if _NTHREADS > 1 else None
_FFT_OUT = np.lib.NumpyVersion(np.__version__) >= "2.0.0"
_LOCAL = threading.local()
_SCRATCH_MAX = 1 << 25


def _scratch(name, shape, dtype):
    """Per-thread reusable work buffer (avoids page-faulting fresh memory)."""
    size = math.prod(shape)
    if size * np.dtype(dtype).itemsize > _SCRATCH_MAX:
        return np.empty(shape, dtype=dtype)
    pool = getattr(_LOCAL, "bufs", None)
    if pool is None:
        pool = _LOCAL.bufs = {}
    buf = pool.get(name)
    if buf is None or buf.dtype != dtype or buf.size < size:
        buf = pool[name] = np.empty(size, dtype=dtype)
    return buf[:size].reshape(shape)


def _check(images, templates):
    if images.ndim != 3 or templates.ndim != 3:
        raise ValueError("images must be (B, H, W) and templates must be (T, Th, Tw)")
    images = np.asarray(images, dtype=np.float64)
    templates = np.asarray(templates, dtype=np.float64)
    B, H, W = images.shape
    T, th, tw = templates.shape
    if th > H or tw > W:
        raise ValueError("each template must fit inside the images")
    return images, templates


def _rolling_sum(a, n, axis):
    """Sums of n consecutive entries along `axis`, built by doubling."""

    def sl(x, s, e):
        idx = [slice(None)] * x.ndim
        idx[axis] = slice(s, e)
        return x[tuple(idx)]

    out_len = a.shape[axis] - n + 1
    acc = None
    acc_off = 0
    p = a
    plen = 1
    k = n
    while True:
        if k & 1:
            if acc is None:
                acc = sl(p, 0, out_len).copy()
            else:
                acc += sl(p, acc_off, acc_off + out_len)
            acc_off += plen
        k >>= 1
        if not k:
            break
        m = p.shape[axis] - plen
        p = sl(p, 0, m) + sl(p, plen, plen + m)
        plen *= 2
    return acc


def _window_energy(images, th, tw):
    return _rolling_sum(_rolling_sum(images * images, th, 1), tw, 2)


def _direct_entries(images, templates, b, t, i, j):
    """SSD for selected (b, t, i, j) entries, computed from the differences."""
    T, th, tw = templates.shape
    win = sliding_window_view(images, (th, tw), axis=(1, 2))
    res = np.empty(b.shape[0], dtype=np.float64)
    step = max(1, _CHUNK_ELEMS // (th * tw))
    for s in range(0, b.shape[0], step):
        e = s + step
        d = win[b[s:e], i[s:e], j[s:e]] - templates[t[s:e]]
        d *= d
        res[s:e] = d.reshape(d.shape[0], -1).sum(axis=1)
    return res


def _direct_all(images, templates, out):
    B, T, oh, ow = out.shape
    idx = np.indices((B, T, oh, ow)).reshape(4, -1)
    out[...] = _direct_entries(images, templates, *idx).reshape(B, T, oh, ow)


def _fft_bound(images, templates, tsq):
    B, H, W = images.shape
    T, th, tw = templates.shape
    nx2 = float(np.einsum("bij,bij->b", images, images).max())
    ny1 = float(np.abs(templates).reshape(T, -1).sum(axis=1).max())
    logn = math.log2(max(2, H)) + math.log2(max(2, W)) + 2.0
    return _EPS * (
        _FFT_C * logn * (2.0 * math.sqrt(nx2) * ny1 + float(tsq.max()))
        + 2.0 * (th + tw + 2) * (nx2 + float(tsq.max()))
    )


def _fft_path(images, templates, tsq, out):
    B, H, W = images.shape
    T, th, tw = templates.shape
    oh, ow = H - th + 1, W - tw + 1
    nk = W // 2 + 1
    # Row-wise real FFTs along W; the sum over template rows is done in the
    # frequency domain as one small complex matmul per frequency.
    # G[k, d, t] = conj(rfft(-2 * templates[t, d, :]))[k]
    G = np.fft.rfft(templates * -2.0, n=W, axis=2).conj().transpose(2, 1, 0)
    G = np.ascontiguousarray(G)[:, None]
    dc = tsq * float(W)

    def work(b0, b1, t0, t1):
        x = images[b0:b1]
        nb, nt = b1 - b0, t1 - t0
        F = np.fft.rfft(x, axis=2)
        Fs = sliding_window_view(F, th, axis=1).transpose(2, 0, 1, 3)
        C = _scratch("C", (nb, nt, oh, nk), np.complex128)
        np.matmul(Fs, G[..., t0:t1], out=C.transpose(3, 0, 2, 1))
        C[..., 0] += dc[t0:t1, None]
        if _FFT_OUT:
            r = _scratch("R", (nb, nt, oh, W), np.float64)
            np.fft.irfft(C, n=W, axis=3, out=r)
        else:
            r = np.fft.irfft(C, n=W, axis=3)
        w = _window_energy(x, th, tw)
        np.add(r[..., :ow], w[:, None], out=out[b0:b1, t0:t1])

    n = _NTHREADS if (_POOL is not None and B * T * H * W >= _MIN_PARALLEL) else 1
    if n == 1:
        work(0, B, 0, T)
        return
    units = []
    if B >= n:
        edges = [B * k // n for k in range(n + 1)]
        units = [(edges[k], edges[k + 1], 0, T) for k in range(n)]
    else:
        tparts = min(T, -(-n // B))
        tedges = [T * k // tparts for k in range(tparts + 1)]
        units = [(b, b + 1, tedges[k], tedges[k + 1]) for b in range(B) for k in range(tparts)]
    futures = [_POOL.submit(work, *u) for u in units]
    for f in futures:
        f.result()


def _toeplitz_path(images, templates, tsq, out):
    B, H, W = images.shape
    T, th, tw = templates.shape
    oh, ow = H - th + 1, W - tw + 1
    bw = min(max(16, tw), ow)
    nb = -(-ow // bw)
    L = bw + tw - 1
    K = th * L

    # M[di, j + dj, t, j] = -2 * templates[t, di, dj]  (scaling by -2 is exact)
    tm2 = templates.transpose(1, 2, 0) * -2.0
    M = np.zeros((th, L, T, bw), dtype=np.float64)
    for j in range(bw):
        M[:, j : j + tw, :, j] = tm2
    M = M.reshape(K, T * bw)

    Wp = nb * bw + tw - 1
    if Wp == W:
        imp = images
    else:
        imp = np.zeros((B, H, Wp), dtype=np.float64)
        imp[:, :, :W] = images

    wsq = _window_energy(images, th, tw)

    rows_per_b = oh * nb
    bchunk = max(1, _CHUNK_ELEMS // max(1, rows_per_b * K))
    for b0 in range(0, B, bchunk):
        b1 = min(B, b0 + bchunk)
        Z = sliding_window_view(imp[b0:b1], (th, L), axis=(1, 2))[:, :oh, ::bw]
        Z = Z.reshape((b1 - b0) * rows_per_b, K)
        R = (Z @ M).reshape(b1 - b0, oh, nb, T, bw)
        R = R.transpose(0, 3, 1, 2, 4).reshape(b1 - b0, T, oh, nb * bw)[..., :ow]
        np.add(R, wsq[b0:b1, None], out=out[b0:b1])
    out += tsq[None, :, None, None]

    # Forward error bound: every term is a dot/sum of at most K + th + tw + 2
    # products, and |2<w,t>| <= wsq + tsq.
    gamma = 2.0 * (K + th + tw + 2) * _EPS
    bound_max = gamma * 2.0 * (float(wsq.max()) + float(tsq.max()))
    if bound_max > 0.25 * _TOL:
        bound = gamma * 2.0 * (wsq[:, None] + tsq[None, :, None, None])
        bad = bound > 0.25 * (_TOL + _TOL * np.abs(out))
        if bad.any():
            b, t, i, j = np.nonzero(bad)
            out[b, t, i, j] = _direct_entries(images, templates, b, t, i, j)


def ssd_template_match(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Return SSD between every template and every placement in every image.

    See baseline.py for the full contract.
    """
    images, templates = _check(images, templates)
    B, H, W = images.shape
    T, th, tw = templates.shape
    out = np.empty((B, T, H - th + 1, W - tw + 1), dtype=np.float64)
    if out.size == 0:
        return out
    if not (np.isfinite(images).all() and np.isfinite(templates).all()):
        _direct_all(images, templates, out)
        return out
    tsq = np.einsum("tij,tij->t", templates, templates)
    if _fft_bound(images, templates, tsq) <= 0.5 * _TOL:
        _fft_path(images, templates, tsq, out)
    else:
        _toeplitz_path(images, templates, tsq, out)
    return out
