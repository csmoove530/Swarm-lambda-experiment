"""Fast SSD template matching.

SSD(b, t, i, j) = sum(window**2) - 2 * corr(window, template) + sum(template**2)

All three terms are produced by a single inverse 2-D real FFT per
(image, template) pair: the spectrum is
    F(img) * F(-2 * flipped template) + F(img**2) * F(box) + sum(template**2) * H * W
evaluated on the minimal circular size (H, W), which leaves the valid region
alias-free. FFTs always run along the contiguous last axis (with explicit
transposes) because numpy's FFT along other axes scales poorly across threads.
Images are processed in parallel by a thread pool; numpy's FFT and ufunc loops
release the GIL.

A conservative per-(image, template) floating-point error bound is evaluated.
Any output entry whose bound could exceed the 1e-8 comparison tolerance (e.g.
near-exact matches on large-magnitude data) is recomputed directly from the
definition, so accuracy never depends on cancellation in the expansion.
"""

from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_EPS = float(np.finfo(np.float64).eps)
_TOL = 1e-8
_SAFETY = 0.25
# Empirical max of |fft corr error| / (eps * (log2(HW) + 2) * |a| * |b|) is ~0.5.
_FFT_C = 16.0
_PARALLEL_MIN_WORK = 200_000

_rfft = np.fft.rfft
_fft = np.fft.fft
_ifft = np.fft.ifft
_irfft = np.fft.irfft

try:
    _NCPU = len(os.sched_getaffinity(0))
except (AttributeError, OSError):
    _NCPU = os.cpu_count() or 1

_pool: ThreadPoolExecutor | None = None
_pool_lock = threading.Lock()
_tls = threading.local()

try:
    _irfft(np.zeros((1, 3), complex), 4, axis=-1, out=np.empty((1, 4)))
    _FFT_OUT = True
except TypeError:
    _FFT_OUT = False


def _get_pool() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ThreadPoolExecutor(max_workers=min(_NCPU, 32))
    return _pool


def _scratch(key, shape, dtype):
    cache = getattr(_tls, "cache", None)
    if cache is None:
        cache = _tls.cache = {}
    k = (key, shape, dtype)
    a = cache.get(k)
    if a is None:
        if len(cache) > 32:
            cache.clear()
        a = cache[k] = np.empty(shape, dtype=dtype)
    return a


def _spectrum_small(k: np.ndarray, H: int, W: int) -> np.ndarray:
    """2-D DFT of (..., kh, kw) zero-padded to (H, W), transposed layout (..., W//2+1, H).

    Uses only zero-padded FFTs (no BLAS: OpenBLAS worker threads spin after a
    GEMM and starve the FFT thread pool).
    """
    r = _rfft(k, W, axis=-1)  # (..., kh, Wr)
    r = np.ascontiguousarray(np.swapaxes(r, -1, -2))
    return _fft(r, H, axis=-1)


def _direct_full(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    B, H, W = images.shape
    T, th, tw = templates.shape
    oh = H - th + 1
    ow = W - tw + 1
    out = np.zeros((B, T, oh, ow), dtype=np.float64)
    img = images[:, None]
    for di in range(th):
        for dj in range(tw):
            d = img[:, :, di : di + oh, dj : dj + ow] - templates[None, :, di, dj, None, None]
            d *= d
            out += d
    return out


def _direct_points(images, templates, b, t, i, j) -> np.ndarray:
    T, th, tw = templates.shape
    di = np.arange(th)[:, None]
    dj = np.arange(tw)[None, :]
    res = np.empty(len(b))
    step = max(1, 1_000_000 // (th * tw))
    for s in range(0, len(b), step):
        sl = slice(s, s + step)
        win = images[b[sl, None, None], i[sl, None, None] + di, j[sl, None, None] + dj]
        d = win - templates[t[sl]]
        d *= d
        res[sl] = d.reshape(d.shape[0], -1).sum(axis=1)
    return res


def ssd_template_match(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    if images.ndim != 3 or templates.ndim != 3:
        raise ValueError("images must be (B, H, W) and templates must be (T, Th, Tw)")
    images = np.ascontiguousarray(images, dtype=np.float64)
    templates = np.ascontiguousarray(templates, dtype=np.float64)
    B, H, W = images.shape
    T, th, tw = templates.shape
    if th > H or tw > W:
        raise ValueError("each template must fit inside the images")
    oh = H - th + 1
    ow = W - tw + 1
    if B == 0 or T == 0 or th == 0 or tw == 0:
        return np.zeros((B, T, oh, ow), dtype=np.float64)

    with np.errstate(all="ignore"):
        return _fft_path(images, templates)


def _fft_path(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    B, H, W = images.shape
    T, th, tw = templates.shape
    oh = H - th + 1
    ow = W - tw + 1
    Wr = W // 2 + 1
    n = th * tw

    spectra = {}
    ready = threading.Event()

    buf = np.empty((B, T, oh, W))
    nI2 = np.empty(B)  # sum x^2
    nI4 = np.empty(B)  # sum x^4
    mx2 = np.empty(B)  # max x^2

    def work(bs):
        s2 = _scratch("s2", (2, H, W), np.float64)
        r2 = _scratch("r2", (2, Wr, H), np.complex128)
        ff = _scratch("ff", (2, Wr, H), np.complex128)
        p = _scratch("p", (T, Wr, H), np.complex128)
        q = _scratch("q", (T, H, Wr), np.complex128)
        f2 = _scratch("f2", (Wr, H), np.complex128)
        for b in bs:
            x = images[b]
            s2[0] = x
            sq = s2[1]
            np.multiply(x, x, out=sq)
            nI2[b] = sq.sum()
            mx2[b] = sq.max()
            nI4[b] = np.einsum("ij,ij->", sq, sq)
            # Transposed (strided) FFT outputs keep every FFT on the last axis.
            if _FFT_OUT:
                _rfft(s2, W, axis=-1, out=r2.swapaxes(-1, -2))
                _fft(r2, axis=-1, out=ff)
            else:
                np.copyto(r2, _rfft(s2, W, axis=-1).swapaxes(-1, -2))
                ff[...] = _fft(r2, axis=-1)
            if not ready.is_set():
                ready.wait()
            np.multiply(ff[1], spectra["BX"], out=f2)
            np.multiply(ff[0], spectra["G"], out=p)
            p += f2
            p[:, 0, 0] += spectra["STHW"]
            if _FFT_OUT:
                _ifft(p, axis=-1, out=q.swapaxes(-1, -2))
                _irfft(q[:, th - 1 :], W, axis=-1, out=buf[b])
            else:
                np.copyto(q, _ifft(p, axis=-1).swapaxes(-1, -2))
                buf[b] = _irfft(q[:, th - 1 :], W, axis=-1)

    def make_spectra():
        st = np.einsum("tij,tij->t", templates, templates)
        spectra["ST"] = st
        spectra["STHW"] = st * float(H * W)
        spectra["G"] = _spectrum_small(templates[:, ::-1, ::-1] * -2.0, H, W)  # (T, Wr, H)
        spectra["BX"] = _spectrum_small(np.ones((1, th, tw)), H, W)[0]  # (Wr, H)
        ready.set()

    nw = min(_NCPU, B)
    if nw <= 1 or B * T * H * W < _PARALLEL_MIN_WORK:
        make_spectra()
        work(range(B))
    else:
        pool = _get_pool()
        futs = [pool.submit(work, range(k, B, nw)) for k in range(nw)]
        try:
            make_spectra()
        finally:
            ready.set()
        for f in futs:
            f.result()
    ST = spectra["ST"]

    out = buf[..., tw - 1 :]

    # Error bound per (b, t) for the computed SSD.
    log_term = math.log2(H * W) + 2.0
    fft_c = _FFT_C * log_term * _EPS
    nI = np.sqrt(nI2)
    nT = np.sqrt(ST)
    corr_err = fft_c * (
        2.0 * nI[:, None] * nT[None, :]
        + (np.sqrt(nI4) * math.sqrt(n))[:, None]
        + (ST * math.sqrt(H * W))[None, :]
    )
    si_max = np.minimum(nI2, mx2 * n)
    e_lin = 4.0 * (n + th + tw + 4) * _EPS
    bound_bt = corr_err + e_lin * (si_max[:, None] + ST[None, :])  # (B, T)
    floor = _SAFETY * _TOL
    if bool(np.all(bound_bt <= floor)):
        return out

    if not bool(np.all(np.isfinite(bound_bt))):
        return _direct_full(images, templates)

    bb, tt = np.nonzero(bound_bt > floor)
    blk = out[bb, tt]  # (k, oh, ow) copy
    bnd = bound_bt[bb, tt][:, None, None]
    lo = np.maximum(blk - bnd, 0.0)
    bad = bnd > floor * (1.0 + lo)
    nbad = int(np.count_nonzero(bad))
    if nbad == 0:
        return out
    if nbad * n > B * T * oh * ow * 4:
        return _direct_full(images, templates)
    k, i, j = np.nonzero(bad)
    out[bb[k], tt[k], i, j] = _direct_points(images, templates, bb[k], tt[k], i, j)
    return out
