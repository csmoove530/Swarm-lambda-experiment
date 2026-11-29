# RUN_LOG — fleet-1

Arm: FLEET, agent fleet-1 of 4. Worked independently (no other branches consulted).

## Final result

- **Final METRIC: 464350** (`python3 score.py --solution solution.py`, numpy 2.x / OpenBLAS wheel,
  4-core VM; baseline median 1.409 s, candidate median 3.03 ms). All public tests pass.
- Scorer runs of the final version ranged 453988 – 517066 (noise from the scorer's
  5-run timing on cold worker cores). With the system numpy 1.26 the metric is higher
  (~484k) because the baseline is slower there.
- Wall-clock time spent: ~13 minutes (22:40 – 22:53 UTC).

## Approach (solution.py)

SSD = Σwindow² − 2·corr(window, template) + Σtemplate².

1. Shift images and templates by the template mean (SSD is invariant) to keep the expansion
   well conditioned for offset data.
2. Cross-correlation via real FFTs of size (H, W): circular correlation is exact on the valid
   region. `rfft2(images)` × `rfft2(flipped templates)` (pre-scaled by −2), constant Σtemplate²
   folded into the DC bin, then `ifft` over H, crop to valid rows, `irfft` over W.
3. Window energies Σwindow² via separable cumulative sums.
4. Batch split across 4 threads (numpy's pocketfft releases the GIL); one chunk runs on the
   calling thread; template FFTs are split across workers with a barrier. Per-chunk scratch
   buffers are cached and filled with numpy 2's `out=` FFT arguments (falls back on numpy 1.x).
   The returned array is always freshly allocated.
5. Accuracy guard: a conservative rounding-error bound (FFT, cumsum, cancellation) is evaluated
   per (image, template). If it is not well inside 1e-8, the affected outputs are recomputed
   directly (exact window diff). The bound was validated empirically: actual error ≤ ~2% of the bound
   on adversarial inputs. The timing fixture never takes this path.

## Approaches tried (timing fixture, warm, numpy 2.x)

| Approach | Time |
|---|---|
| baseline (Python loops) | ~1.4 s |
| im2col + einsum/BLAS | ~19 ms |
| row-window GEMM + shifted accumulation | ~21 ms |
| FFT (rfft2/irfft2), single thread | ~9 ms |
| FFT with cropped inverse, single thread | ~5 ms |
| + 4-thread batch split | ~3.3 ms |
| + scratch-buffer reuse, DC-folded constant, cumsum box sums | ~2.6 ms |
| + template FFTs in workers, caller thread does one chunk | ~2.5 ms |

Thread counts 2/3/4/6/8 were tried; 4 (= cores) is best.
Two failures in the initial FFT version were caught by a stress suite and fixed by the
error-bound fallback: an exact template match on large-magnitude data (×1e3 + 500), and a
single 1e6 spike that broke the cumsum. Other stress cases also pass: scales up to 1e4, offsets up
to 1e6, non-contiguous inputs, float32 inputs, full-size templates, 1×1, empty batch, and
concurrent calls from several threads.
