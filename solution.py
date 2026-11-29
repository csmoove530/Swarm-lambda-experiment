from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_EPS = np.finfo(np.float64).eps
_ATOL = 1e-10
_RTOL = 1e-10
_POOL = None
_NTHREADS = max(1, min(8, os.cpu_count() or 1))


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(_NTHREADS)
    return _POOL


def _window_sums(x2, th, tw, oh, ow):
    r = x2[:, 0:oh, :].copy()
    for u in range(1, th):
        r += x2[:, u : u + oh, :]
    s = r[:, :, 0:ow].copy()
    for v in range(1, tw):
        s += r[:, :, v : v + ow]
    return s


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


def _work(images, c, fy, dc, out, lo, xx, th, tw, oh, ow, W):
    x = images - c
    fx = np.fft.rfft2(x)
    prod = fx[:, None] * fy[None]
    prod[:, :, 0, 0] += dc
    r = np.fft.ifft(prod, axis=-2)[..., :oh, :]
    r = np.fft.irfft(r, n=W, axis=-1)
    x2 = x * x
    a = _window_sums(x2, th, tw, oh, ow)
    np.add(r[..., :ow], a[:, None], out=out)
    np.min(out, axis=(2, 3), out=lo)
    np.sum(x2, axis=(1, 2), out=xx)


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
    if out.size == 0:
        return out

    c = images.mean()
    y = templates - c
    tt = np.einsum("tij,tij->t", y, y)
    HW = H * W
    fy = np.fft.rfft2(y * -2.0, s=(H, W)).conj()
    dc = tt * HW

    lo = np.empty((B, T))
    xx = np.empty(B)
    nchunks = min(_NTHREADS, B)
    if nchunks > 1:
        edges = [B * k // nchunks for k in range(nchunks + 1)]
        pool = _pool()
        futs = [
            pool.submit(_work, images[b0:b1], c, fy, dc, out[b0:b1], lo[b0:b1], xx[b0:b1], th, tw, oh, ow, W)
            for b0, b1 in zip(edges[:-1], edges[1:])
        ]
        for fu in futs:
            fu.result()
    else:
        _work(images, c, fy, dc, out, lo, xx, th, tw, oh, ow, W)

    # Per-(b, t) bound on the absolute error of every entry in that block.
    lg = np.log2(HW) + 4.0
    n = th * tw
    bound = 16.0 * _EPS * lg * (
        2.0 * np.sqrt(xx)[:, None] * np.sqrt(tt)[None, :] + tt[None, :]
    ) + _EPS * (n + th + tw + 8.0) * (xx[:, None] + tt[None, :])
    lo = np.maximum(lo, 0.0)
    flag = bound > _ATOL + _RTOL * lo
    if flag.any():
        for b, t in zip(*np.nonzero(flag)):
            blk = out[b, t]
            ii, jj = np.nonzero(bound[b, t] > _ATOL + _RTOL * np.abs(blk))
            if ii.size:
                bb = np.full(ii.size, b)
                tq = np.full(ii.size, t)
                blk[ii, jj] = _exact(images, templates, (bb, tq, ii, jj))
    return out
