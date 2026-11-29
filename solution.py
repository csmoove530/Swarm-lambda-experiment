"""Fast SSD template matching.

SSD(b, t, i, j) = sum(window^2) - 2 * corr(window, template) + sum(template^2).
The cross-correlation is computed with real FFTs of size (H, W) (circular
correlation is exact on the valid region), window energies with separable
cumulative sums, and the batch is split across a thread pool (numpy's FFT
releases the GIL). Inputs are shifted by the template mean first, which leaves
SSD unchanged but keeps the expansion well conditioned for offset data.

The expansion can lose absolute accuracy when the SSD is tiny compared with
the window/template energies (e.g. exact matches on large-magnitude data).
A conservative rounding-error bound is evaluated, and any output whose bound
is not comfortably inside the 1e-8 tolerance is recomputed directly.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_NTHREADS = max(1, min(8, os.cpu_count() or 1))
_POOL = ThreadPoolExecutor(_NTHREADS - 1) if _NTHREADS > 1 else None
_EPS = np.finfo(np.float64).eps
_TOL = 1e-8


def _box_sum(x: np.ndarray, th: int, tw: int) -> np.ndarray:
    n, H, W = x.shape
    ow = W - tw + 1
    oh = H - th + 1
    c = np.cumsum(x, axis=2)
    r = np.empty((n, H, ow))
    r[:, :, 0] = c[:, :, tw - 1]
    np.subtract(c[:, :, tw:], c[:, :, : W - tw], out=r[:, :, 1:])
    c = np.cumsum(r, axis=1)
    o = np.empty((n, oh, ow))
    o[:, 0] = c[:, th - 1]
    np.subtract(c[:, th:], c[:, : H - th], out=o[:, 1:])
    return o


try:
    np.fft.ifft(np.zeros((2, 2), dtype=complex), axis=0, out=np.empty((2, 2), dtype=complex))
    _HAS_OUT = True
except TypeError:
    _HAS_OUT = False


def _rfft2(x, out):
    if _HAS_OUT:
        np.fft.rfft2(x, out=out)
    else:
        out[...] = np.fft.rfft2(x)


def _ifft(x, out):
    if _HAS_OUT:
        np.fft.ifft(x, axis=2, out=out)
    else:
        out[...] = np.fft.ifft(x, axis=2)


def _irfft(x, n, out):
    if _HAS_OUT:
        np.fft.irfft(x, n=n, axis=3, out=out)
    else:
        out[...] = np.fft.irfft(x, n=n, axis=3)


def _alloc(n, T, H, W, th):
    Wf = W // 2 + 1
    return (
        np.empty((n, H, W)),
        np.empty((n, H, Wf), dtype=np.complex128),
        np.empty((n, T, H, Wf), dtype=np.complex128),
        np.empty((n, T, H - th + 1, W)),
    )


_LOCK = threading.Lock()
_SCRATCH: dict = {}


def _scratch(k, n, T, H, W, th):
    key = (k, n, T, H, W, th)
    buf = _SCRATCH.get(key)
    if buf is None:
        if len(_SCRATCH) > 4 * _NTHREADS:
            _SCRATCH.clear()
        buf = _SCRATCH[key] = _alloc(n, T, H, W, th)
    return buf


def _direct(images, templates, out, b, t, i, j):
    th, tw = templates.shape[1:]
    win = sliding_window_view(images, (th, tw), axis=(1, 2))
    step = 4096
    for s in range(0, b.size, step):
        sl = slice(s, s + step)
        d = win[b[sl], i[sl], j[sl]] - templates[t[sl]]
        out[b[sl], t[sl], i[sl], j[sl]] = np.einsum("nij,nij->n", d, d)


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

    c = float(templates.mean())
    K = templates - c
    Kr = K[:, ::-1, ::-1]
    FK = np.empty((T, H, W // 2 + 1), dtype=np.complex128)
    k2 = np.einsum("tij,tij->t", K, K)
    e_img = np.empty(B)
    e_row = np.empty(B)
    s2max = np.empty(B)

    have_lock = _LOCK.acquire(blocking=False)
    nchunks = min(_NTHREADS, B)
    if not have_lock or _POOL is None or B * T * H * W < 20000:
        nchunks = 1
    bounds = [B * k // nchunks for k in range(nchunks + 1)]
    tbounds = [T * k // nchunks for k in range(nchunks + 1)]
    barrier = threading.Barrier(nchunks) if nchunks > 1 else None
    # The DC bin of the product carries the constant sum(template^2) term.
    dc = k2 * float(H * W)

    def work(k: int) -> None:
        try:
            _work(k)
        except BaseException:
            if barrier is not None:
                barrier.abort()
            raise

    def _work(k: int) -> None:
        b0, b1 = bounds[k], bounds[k + 1]
        n = b1 - b0
        if have_lock:
            buf = _scratch(k, n, T, H, W, th)
        else:
            buf = _alloc(n, T, H, W, th)
        I, FI, P, R = buf
        np.subtract(images[b0:b1], c, out=I)
        _rfft2(I, FI)
        t0, t1 = tbounds[k], tbounds[k + 1]
        if t1 > t0:
            fk = FK[t0:t1]
            fk[...] = np.fft.rfft2(Kr[t0:t1], s=(H, W))
            fk *= -2.0
        if barrier is not None:
            barrier.wait()
        np.multiply(FI[:, None], FK[None], out=P)
        P[:, :, 0, 0] += dc
        _ifft(P, P)
        _irfft(P[:, :, th - 1 :], W, R)
        I *= I
        rows = I.sum(axis=2)
        e_img[b0:b1] = rows.sum(axis=1)
        e_row[b0:b1] = rows.max(axis=1)
        s2 = _box_sum(I, th, tw)
        s2max[b0:b1] = s2.max(axis=(1, 2))
        o = out[b0:b1]
        np.add(R[:, :, :, tw - 1 :], s2[:, None], out=o)
        np.maximum(o, 0.0, out=o)

    try:
        if nchunks == 1:
            work(0)
        else:
            futs = [_POOL.submit(work, k) for k in range(1, nchunks)]
            try:
                work(0)
            finally:
                for f in futs:
                    f.result()
    finally:
        if have_lock:
            _LOCK.release()

    # Conservative per-(b, t) absolute error bound for the FFT correlation,
    # the cumulative-sum window energies, and the final cancellation.
    lg = np.log2(H * W) + 1.0
    e_fft = (64.0 * lg * _EPS) * np.sqrt(np.maximum(e_img, 0.0)[:, None] * k2[None, :])
    e_cs = (2.0 * _EPS * (th + 1)) * (e_img + (tw + 1) * e_row)
    e_canc = (16.0 * _EPS) * (s2max[:, None] + k2[None, :])
    bound = e_fft + e_cs[:, None] + e_canc
    limit = 0.25 * _TOL
    if not np.all(bound < limit) or not np.all(np.isfinite(bound)):
        bad_bt = ~(bound < limit)
        for b, t in zip(*np.nonzero(bad_bt)):
            o = out[b, t]
            elem = e_fft[b, t] + e_cs[b] + (16.0 * _EPS) * (2.0 * o + 3.0 * k2[t])
            ii, jj = np.nonzero(~(elem < limit * (1.0 + np.abs(o))))
            if ii.size:
                n = ii.size
                _direct(images, templates, out,
                        np.full(n, b), np.full(n, t), ii, jj)
    return out
