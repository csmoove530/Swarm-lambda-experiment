# RUN_LOG — solo-1 (arm: SOLO)

## Final result

- **Final METRIC: 608157** (`python3 score.py --solution solution.py`, numpy 2.5.5, 4-core VM).
  Repeated runs: 444412, 608157, 610427 (numpy 2.5.5) and 588541 (numpy 1.26.4).
  The spread comes from timing noise in both the baseline (~1.2–1.5 s) and the candidate (~2–2.5 ms).
- All public tests pass. I also ran my own randomized checks against `baseline.py`: random shapes up to 70x70 (including
  prime sizes), large offsets, templates cut exactly from the image (SSD = 0), pixel-range data, inf/nan
  inputs, integer inputs, empty batch, and the `ValueError` paths.
- **Wall-clock time: about 20 minutes** (22:40 to 23:00 UTC).

## Final approach (solution.py)

SSD = Σw² + Σt² − 2⟨w, t⟩, evaluated without losing accuracy:

1. **Main path (row-FFT plus frequency-domain matmul):** take real FFTs of every image row along W.
   For each frequency, the sum over the `th` template rows is one small batched complex
   matmul, `(nk, nb, oh, th) @ (nk, 1, th, T)`, run on a sliding-window view with no copy. Template energy
   goes into the DC bin. A trimmed `irfft` (only the `oh` valid rows) returns to space, and the window
   energies (separable doubling rolling sums) are added while writing the output.
2. **Threads:** the work is split over images on a persistent `ThreadPoolExecutor`, because numpy's FFT and
   matmul release the GIL. Each thread reuses its scratch buffers through numpy 2's `out=`.
3. **Accuracy guard:** a conservative normwise FFT error bound
   (C·eps·log(HW)·‖x‖₂·‖t‖₁ plus energy terms) is computed per call. The FFT path is used only when that
   bound is ≤ 0.5e-8. Measured error was ≤ 0.4% of the bound on randomized cases.
4. **Fallback (local error):** a block-Toeplitz BLAS matmul (one shared Toeplitz matrix for all column
   blocks) with a per-entry error bound. Any entry whose bound is not well inside the tolerance (for
   example near-exact matches on offset data) is recomputed directly from its differences.
5. Non-finite inputs fall back to direct computation, which reproduces the baseline's inf/nan.

## Approaches tried (fixture B=8, H=W=120, T=6, 12x12; times are medians on this VM)

| Approach | Time | Notes |
|---|---|---|
| Baseline (Python loops) | ~1.2–1.5 s | reference |
| Block-Toeplitz BLAS matmul + energy terms (v1) | ~5.5–8 ms | METRIC ~181k; slow with 1 BLAS thread (5 ms for the matmul alone) |
| Row-only im2col matmuls / full row-Toeplitz | 8–60 ms | too much memory traffic |
| Toeplitz with energies folded into extra K columns | ~5 ms | the strided patch copy dominated |
| 2D rfft2 correlation, single thread | ~5.7 ms | inverse FFT is ~70% of it |
| 2D FFT, axis-wise trimmed inverse, 4 threads | ~2.2–2.8 ms | METRIC ~490k |
| Complex packing (2 images per c2c FFT), half-H layouts | same as above | no gain |
| Scratch buffers with `out=` | −3% | allocation was not the bottleneck (THP on) |
| **Row-FFT + per-frequency complex matmul over template rows (final)** | **~2.0–2.1 ms** | METRIC ~545k–610k |
| Window energy folded into matmul as extra column | +10% | slower |
| Window energy added in frequency domain | ±1% | within noise; not adopted |
| Contiguous patch copy + zgemm, 12-step broadcast loop, finer units | slower | rejected |
