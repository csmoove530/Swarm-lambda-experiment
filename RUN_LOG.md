# RUN_LOG — fleet-4

Arm: FLEET, agent fleet-4 of 4. Worked independently (no other branches consulted).

## Final result

- **Final METRIC: 496383** (official `score.py`, Python 3.13.18 + numpy 2.5.5, 4-vCPU VM).
  Repeated runs of the final solution scored 459117–556785. Run-to-run noise
  comes mostly from the timing being only a 5-run median right after the
  baseline phase.
- Under the local default interpreter (Python 3.12 + numpy 1.26), the same file scored 522071.
- Candidate takes about 1.8–2.9 ms vs. a baseline of about 1.4–1.8 s.
- Wall-clock time spent: **about 20 minutes** (22:40–23:00 UTC).

## Approach (final)

`SSD = Σwindow² − 2·corr + Σtemplate²`. All three terms come out of **one inverse 2-D real FFT per
(image, template)** pair on the minimal circular size `(H, W)`, which keeps the valid region alias-free:

`spectrum = F(img)·F(−2·flipped template) + F(img²)·F(box) + Σtemplate²·H·W` (the constant goes into the DC bin)

Implementation details that mattered:
1. **Thread pool over images.** numpy's FFT and ufunc loops release the GIL, so the work runs in parallel.
2. **FFTs only along the contiguous last axis.** numpy 2's FFT along axis −2 (including inside
   `rfft2`/`irfft2`) scales only ~1.3× across threads; last-axis FFTs scale ~2.7×. Transposes are avoided
   by writing FFT results straight into transposed (strided) `out=` views.
3. **No BLAS in the hot path.** Computing the small template spectra with matmul-DFTs woke OpenBLAS
   threads, which spin and starve the FFT workers (5.0 ms vs 2.0 ms). Zero-padded `rfft`/`fft` with `n=` is used instead.
4. **Overlap.** The main thread builds the template and box spectra while the workers run the image
   forward FFTs, and an Event hands the spectra over. There are no barriers between pool tasks, so
   concurrent calls can't deadlock.
5. Thread-local, reused scratch buffers, and the inverse FFT writes directly into the output buffer. The
   result is returned as a view `buf[..., tw-1:]`, so there is no crop-and-add pass.

**Correctness guard.** A conservative per-(image, template) floating-point error bound is computed:
an FFT-error term ∝ eps·log2(HW)·(‖I‖‖T‖ + ‖I²‖√n + ΣT²√(HW)), plus final rounding. The FFT
constant is ~37× above the worst ratio observed empirically. If any entry's bound could exceed
`0.25·(1e-8 + 1e-8·|value|)`, that entry is recomputed directly from the definition. This covers cases
such as exact matches on large-magnitude or 0..255 data. If too many entries are flagged, or the input
is non-finite, the code falls back to a fully direct vectorised computation. On the timing fixture the
bound is 1.59e-9, below the 2.5e-9 fast-path threshold, so the fast path runs deterministically.

Validation: public tests; a stress suite covering exact matches, offsets of 1e3 and 1e6, scales of
1e8 and 1e-6, uint8-like data, 1×1 and full-size templates, rows and columns, int/float32/Fortran-order
inputs, B=0, T=0, inf, constant inputs, and error raising; 1,200 random fuzz cases plus larger cases on
the threaded path; and concurrent calls from 6 threads. All pass on numpy 2.5 and 1.26.

## Approaches tried (median time per call on the timing fixture)

| Approach | Time | Notes |
|---|---|---|
| Baseline (Python loops) | ~1.5–1.8 s | reference |
| GEMM correlation (im2col / per-row windows) + box sums | ~37–54 ms (corr only) | memory-bound, dropped |
| FFT correlation (`rfft2`/`irfft2`) + separable box sums, serial | 7–9 ms | first version, METRIC ~173k |
| Error-bound plus fallback | — | kept throughout |
| Single FFT that also yields window energies; per-image thread pool | ~2.6 ms | |
| Batched (B,T,…) arrays instead of per-image | worse (~7 ms serial) | cache-unfriendly |
| Split `irfft2` into last-axis passes and transposes | ~2.1 ms | axis −2 FFTs don't scale across threads |
| Matmul-DFT template spectra | 5.0 ms | OpenBLAS spin threads starve workers; replaced by padded FFTs |
| Template chunking inside workers (cache) | worse | |
| One task per image / norms on main thread | worse | |
| Event overlap of template spectra with image FFTs | ≈ same, lower variance | kept |
| FFT outputs into transposed strided `out=` views | 1.91 ms | kept |
| Cheaper norms (drop `max`, simpler bound) | 1.81 ms | final |
| glibc malloc tuning (env only) | serial gain only | not usable in solution |

Steady-state time is ~1.8 ms. Under the scorer (5 timed calls right after warmup) it is ~2–3 ms,
because of VM wake-up and warm-up noise.
