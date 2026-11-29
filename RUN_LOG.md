# RUN_LOG — fleet-2

Arm: FLEET, agent fleet-2 of 4. Worked independently (no other branches or submissions consulted).

## Final result

- `solution.py`: FFT-based SSD, threaded, with a rounding-error guard.
- Final METRIC (`python3 score.py --solution solution.py`, numpy 2.5.5):
  - Last three runs: **259790, 188775, 228764** (median **228764**).
  - Best run in this session: **641162**, measured on the same code before the
    error guard was added, while the VM was quiet. The guard costs about 4%.
  - The scores swing because the VM got noisier during the session. In the same
    loop, single-threaded time went from about 4.8 ms to 6.6 ms, and candidate
    runs right after the baseline ranged from 3 to 22 ms. The baseline itself
    stayed at about 1.46–1.6 s.
- All 6 public tests pass. Extra local checks also pass: 14 edge-case shapes
  and 8 large-magnitude or exact-crop stress cases, all within the tolerance
  (ratio ≤ 1).
- Wall-clock time: about 25 minutes (22:40 → 23:05 UTC).

## Approach (final)

SSD = Σwin² − 2·Σ(win·tmpl) + Σtmpl², with all three terms built in the frequency domain:

1. Subtract the template mean from both inputs. SSD doesn't change under a
   shared shift, and this reduces cancellation.
2. Template spectra: `rfft` along W on the unpadded rows, then `fft` along H.
   Conjugate and scale by −2.
3. Per image: run `rfft2` on [x, x²]. Multiply the x² spectrum by the box
   spectrum (the outer product of two 1D transforms), so it gives the window
   energy. Then P = F(x)·G + F(x²)·Box, plus the template energy in the DC bin.
4. Inverse with two 1D passes instead of `irfft2`: an in-place complex `ifft`
   along H, then a real `irfft` along W on only the `oh` valid rows. This is
   about 2x faster than numpy's `irfft2`.
5. Use a thread pool with one task per core (numpy's FFT and ufuncs release
   the GIL). The main thread only waits, which keeps the thread count at the
   core count.
6. Rounding-error guard: the FFT error grows with whole-image norms. Each task
   computes a bound from those norms. If the bound could exceed the tolerance,
   the near-zero entries are recomputed directly. On the timing fixture the
   bound is far below the tolerance, so the guard costs almost nothing.

## Approaches tried

| # | Approach | Timing-fixture time | Notes |
|---|----------|---------------------|-------|
| 0 | baseline | ~1.5 s | |
| 1 | Expansion + one BLAS matmul over row windows (`(B·H·ow, tw) @ (tw, th·T)`) + th shifted adds | ~18 ms (METRIC 82960) | memory-bound; the big intermediate Y is 60 MB |
| 2 | Threaded FFT (`rfft2`/`irfft2`) + spatial box sums | ~3 ms | |
| 3 | All terms in the frequency domain, single `irfft2` | ~2.6 ms | first try had a bug: DC constant added before the multiply |
| 4 | Manual 1D inverse passes (ifft H, then irfft W on valid rows only) | ~2.3 ms | |
| 5 | Template/box spectra via 1D transforms; per-image tasks | 1-thread 7.9 → 4.9 ms | the 4-thread run was hurt by 5 threads on 4 cores |
| 6 | Block-Toeplitz GEMM (column blocks, strided view, row stride L) | ~2.8 ms for correlation alone | ~170 GFLOPS but 2x redundant flops; not better than FFT |
| 7 | Tuned task count and main-thread role; overlapped template FFT using an Event | best: 4 tasks, main waits, ~1.9 ms | the Event overlap had a worse median |
| 8 | In-place `ifft` (`out=P`) | ~1.85 ms median | |
| 9 | Rounding-error bound + direct recompute of near-zero entries | +~4% | needed: without it, large-magnitude inputs with exact crops fail by 15–213x |
| — | Padded FFT sizes (125, 128, 135, 144) | no gain | |
| — | `irfft` straight into a padded output, returning a strided view (skips copy and clamp) | ~5% | rejected: non-contiguous return value, small gain |

## Environment note

The VM came with distro numpy 1.26 on reference BLAS (4.6 GFLOPS). I installed
numpy 2.5.5 with `pip --user` to match the stated numpy 2.x scoring environment.
Every number above uses numpy 2.5.5.
