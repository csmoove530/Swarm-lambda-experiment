# RUN_LOG — fleet-3

Arm: FLEET, agent fleet-3 of 4. Worked independently (no other branches consulted).

## Final result

- **Final METRIC: 494217** (median of 3 `python3 score.py --solution solution.py` runs
  with numpy 2.5.5: 494217, 611549, 482737). With the system numpy 1.26.4: 544975.
- Candidate ~2.2–3.0 ms per call vs baseline ~1.44–1.95 s on this 4-vCPU VM.
- Public tests pass; an extra 34-case adversarial suite (random shapes incl.
  template == image, offsets up to 1e8, scales 1e-12..1e6, templates cut from the
  image so SSD == 0, 0..255 integer images, one huge-valued region) matches
  the baseline at atol = rtol = 1e-8 on both numpy versions.
- Wall-clock time spent: **~16 minutes** (22:40 → 22:56 UTC).

## Final approach (`solution.py`)

1. `SSD = sum(window^2) - 2*corr(window, template) + sum(template^2)`, computed on
   data centred by the global image mean (SSD is shift-invariant; this kills
   cancellation for offset data).
2. Correlation via FFT of size exactly (H, W): circular wrap never reaches the
   valid region, so no padding. `-2` is folded into the template spectrum and
   `sum(template^2)` is added to the DC bin, so the inverse FFT yields
   `SSD - window energy` directly.
3. Inverse done as `ifft` along H (keep only the `oh` needed rows) then `irfft`
   along W, written into cached per-thread scratch buffers via numpy 2's `out=`
   (avoids page-fault-heavy fresh allocations; falls back cleanly on numpy 1.x).
4. Window energies via separable box sums with binary doubling (positive terms,
   relative error only).
5. Work split over image chunks on a persistent `ThreadPoolExecutor` (one chunk per
   core, calling thread runs one chunk itself); numpy's FFT releases the GIL.
6. Correctness guard: a conservative per-(b, t) floating-point error bound
   (FFT error ~ eps*log(HW)*||x||*||y||, plus summation terms) is compared against
   1% of the tolerance; any entry that could be off (near-exact matches with
   large magnitudes) is recomputed directly from the original data. Never
   triggers on the timing fixture or typical data.

## Approaches tried (candidate time on the timing fixture, numpy 2)

| Approach | Time | Notes |
|---|---|---|
| Baseline (Python loops) | ~1.5–1.9 s | reference |
| Per-(u,v) broadcast accumulation (direct) | ~175 ms | exact, slow |
| Sliding-window matmul (BLAS) | ~40–50 ms | copies a 110 MB window matrix |
| FFT correlation + separable window sums, single thread | ~10 ms | first solution, METRIC ~147k |
| Pack two templates per complex inverse FFT | slower than real rfft path | dropped |
| Window energy as an extra FFT term | slower than separable sums | dropped |
| + DC-bin trick, trimmed inverse, threads over images | ~3.9 ms | |
| + reductions moved into workers | ~3.0 ms | METRIC ~330–350k |
| + cached scratch buffers with FFT `out=` | single-thread 8.4 → 5.0 ms | |
| + doubling box sums, calling thread does a chunk | ~2.2–3.0 ms | **final**, METRIC ~490–610k |
| Template spectrum via DFT-matrix matmul | faster in isolation, **worse in scorer** | OpenBLAS threads contend with FFT threads |
| Template spectrum via einsum / separable FFT | no gain / within noise | dropped |
| 8 chunks on 4 threads, 2 or 3 threads | slower | one chunk per core is best |

Note: timings on this VM are noisy (identical runs vary roughly ±20%).
