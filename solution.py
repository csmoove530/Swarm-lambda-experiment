"""Fast SSD template matching.

SSD(b, t, i, j) = sum(win^2) - 2 * sum(win * tmpl) + sum(tmpl^2).
All three terms are assembled in the frequency domain: the cross term is a
circular cross-correlation with the template, the window energy is a
circular cross-correlation of img^2 with a box, and the template energy is a
constant added to the DC bin. One inverse real FFT then yields the SSD map.
Valid placements never wrap, so an FFT of size (H, W) suffices.

Work is split into one task per thread (numpy's FFT and ufuncs release the
GIL); the caller only waits, so threads never exceed the core count.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_NTHREADS = max(1, min(8, os.cpu_count() or 1))
_POOL: ThreadPoolExecutor | None = None
# Below this many FFT output samples, threading overhead outweighs the gain.
_SMALL = 20000
_ATOL = 1e-8
_RTOL = 1e-8
_EPS = float(np.finfo(np.float64).eps)
_ERR_C = 8.0


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(_NTHREADS)
    return _POOL


def _splits(n: int, k: int) -> list[tuple[int, int]]:
    k = max(1, min(n, k))
    return [(n * i // k, n * (i + 1) // k) for i in range(k)]


def _run(fn, tasks: list[tuple]) -> None:
    if len(tasks) == 1:
        fn(*tasks[0])
        return
    pool = _pool()
    futs = [pool.submit(fn, *a) for a in tasks]
    for f in futs:
        f.result()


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
    templates_orig = templates
    c = float(templates.mean())
    templates = templates - c

    n_el = H * W
    G = np.empty((T, H, W // 2 + 1), dtype=np.complex128)
    tsq = np.einsum("tij,tij->t", templates, templates)
    tsq_dc = n_el * tsq
    tsq_max = float(tsq.max())
    tn = np.sqrt(tsq_max)
    Bx = np.conj(np.outer(np.fft.fft(np.ones(th), H), np.fft.rfft(np.ones(tw), W)))

    def tmpl_work(lo: int, hi: int) -> None:
        # Transform the short axis first so padded rows are never transformed.
        g = np.fft.fft(np.fft.rfft(templates[lo:hi], W, axis=2), H, axis=1)
        np.conjugate(g, out=g)
        np.multiply(g, -2.0, out=G[lo:hi])

    def img_work(b_lo: int, b_hi: int, t_lo: int, t_hi: int) -> None:
        n = b_hi - b_lo
        X = np.empty((2 * n, H, W))
        np.subtract(images[b_lo:b_hi], c, out=X[:n])
        np.multiply(X[:n], X[:n], out=X[n:])
        F = np.fft.rfft2(X)
        F[n:] *= Bx
        P = F[:n, None] * G[None, t_lo:t_hi]
        P += F[n:, None]
        P[:, :, 0, 0] += tsq_dc[t_lo:t_hi]
        # Two 1D passes instead of irfft2: faster, and only the oh valid rows
        # need the second (real) pass.
        np.fft.ifft(P, axis=2, out=P)
        full = np.fft.irfft(P[:, :, :oh], W, axis=3)
        o = out[b_lo:b_hi, t_lo:t_hi]
        np.maximum(full[:, :, :, :ow], 0.0, out=o)

        # FFT rounding error is global: it scales with whole-array norms, not
        # with the local SSD. Where that bound could exceed the tolerance near
        # small SSD values, recompute those entries directly.
        xn = np.sqrt(np.vdot(X[:n], X[:n]))
        x2n = np.sqrt(np.vdot(X[n:], X[n:]))
        bound = _ERR_C * _EPS * np.log2(n_el + 1.0) * (
            2.0 * xn * tn + x2n * np.sqrt(th * tw) + tsq_max
        )
        if bound > 0.5 * _ATOL:
            bi, ti, ii, jj = np.nonzero(o < (bound - 0.5 * _ATOL) / (0.5 * _RTOL))
            img_win = sliding_window_view(images, (th, tw), axis=(1, 2))
            for s in range(0, bi.size, 4096):
                sl = slice(s, s + 4096)
                b_, t_, i_, j_ = bi[sl] + b_lo, ti[sl] + t_lo, ii[sl], jj[sl]
                win = img_win[b_, i_, j_]
                d = win - templates_orig[t_]
                o[bi[sl], ti[sl], i_, j_] = np.einsum("kij,kij->k", d, d)

    if B * T * H * W < _SMALL or _NTHREADS == 1:
        tmpl_work(0, T)
        img_work(0, B, 0, T)
        return out

    _run(tmpl_work, _splits(T, _NTHREADS))
    b_parts = _splits(B, _NTHREADS)
    t_parts = _splits(T, -(-_NTHREADS // len(b_parts)))
    _run(img_work, [(bl, bh, tl, thi) for bl, bh in b_parts for tl, thi in t_parts])
    return out
