# V30 GOSP change-set validation

Base: the supplied `Public-Parameter-Safe-Set-Projection-main (1)(1).zip`. The change-set is an overlay, not a standalone repository. Copy changed files into the existing repository root and run `python apply_gosp_changes.py` before committing. Use a new output directory. No image assets or baseline algorithm files have been changed.

## Locally executed checks

- Python compileall: passed.
- GOSP tests: 5/5 passed, including boundary conditions, positive-floor infeasibility, exact continuous projection energy and parity, CDF integral and deterministic bound, registry and cache identity, KKT and independent SLSQP comparison (39/40 converged; objective agreement within the test tolerance on those 39).
- Existing Fourier tests: 7/7 passed, including bandwise gain invariance, integer lifting, clean roundtrip and max-min frontier ablation.
- Release-dependency tests: 2/2 passed.
- Applied the final overlay to a fresh extraction of the exact base archive: all 18 changes present and all 49 obsolete files removed. A one-host, two-payload runner smoke test completed both cases and exported the new budget and vulnerability diagnostics.
- A full local regression invocation exceeded the execution limit during the existing baseline-runner test; no full-suite pass is claimed.

## New paired pilot

The CSV `validation/gosp_pilot.csv` records 160 actual attack evaluations: four bundled images (airplane, baboon, house, pepper), 20 conditions (`normal60()[::3]`), one balanced 4096-bit watermark per host, seeds 42–45, same frozen band units and carriers from the supplied V29 experimental profile, period 18, PSNR target 50.2 dB, initial continuous budget 0.7B. This is a local diagnostic on previously examined bundled images, not independent held-out evidence. Both objectives used the revised common integer budget audit. The comparison isolates geometric-mean versus max-min at the same period and continuous energy. No operational workflows or external baselines were rerun for this pilot.

| Objective | Clean PSNR | BER | NC | Integrated vulnerability | Clean BER |
|---|---:|---:|---:|---:|---:|
| Max-min ablation | 50.369941 | 0.210214 | 0.790460 | 0.956187 | 0 |
| GOSP | 50.369075 | 0.198056 | 0.802559 | 0.806658 | 0 |

All eight embeddings met the RGB budget. Both measured bounds covered all 160 attack evaluations. Timing in the pilot CSV includes first-call warmup and is not suitable for speedup claims. The complete Kaggle benchmark, all eight baseline comparisons at the new operating point, full dataset calibration, geometric robustness, and absolute literature novelty remain unverified. The integrated vulnerability theorem is a certificate optimality result, not global integer or actual BER optimality.
