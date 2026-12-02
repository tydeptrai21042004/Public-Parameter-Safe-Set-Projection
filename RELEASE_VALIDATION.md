# V29 change-set validation

Base: f3d8760d8fa6f0ce652e01e8b3b2d2c79c460ca6. The two supplied V28 archives were byte-identical (SHA-256 a282bd9beaa15f43f347d9079ef2735a29d87f540e726ab537bed6f02078eb09).

## Measured tests

- Python compilation passed for retained source, scripts and tests.
- All 7 Fourier/mathematical tests passed, including 1000 randomized analytical versus bisection comparisons, exhaustive per-pixel integer tests, exact fused/reference output equality, bandwise gain invariance and clean extraction.
- Reduced integration: calibration on 3 bundled development images, 2 candidate periods, one normal and one operational condition; profile roundtrip; 4/4 normal cases, 16/16 ablation cases, and math audit passed with zero observed BER-bound violations.
- All 6 added-baseline tests and 5 dataset-download regression tests passed in the full-suite attempt. The full-suite attempt did not finish during the parallel/resume test; serial and parallel case execution completed in that test, but subsequent resume/detection was not confirmed. Do not claim full regression pass.
- Frozen earlier pilot profile: three fit images (airplane, house, pepper); five separate bundled evaluation images (athens, butfly, manhatan, milkdrop, safari), balanced 4096-bit payload, 60 normal attacks and 24 operational conditions. Integrated V29 exactly reproduces the earlier BBSP aggregate BER and PSNR. Mean PSNR 50.637590 dB; min 50.370292 dB; clean BER 0; normal BER 0.281575; journey BER 0.269312; normal NC 0.719670; journey NC 0.732303. Local warmed mean embed 14.54 ms, extract 6.29 ms. These are development diagnostics, not independent full benchmark results. The released calibration refits on the manifest development images, rather than hard-coding the bundled fit units.

## Limitations

The continuous margin optimization does not prove a hard RGB distortion constraint. Infeasible cases are audited; no silent exclusions. The matched baseline track now includes a finite compensation grid and attack-risk selection within the development PSNR tolerance. No original-paper reproduction is certified. The main benchmark configurations remain unchanged. No claim of superiority over every baseline, or novelty priority, is made.

## Migration

Overlay this change-set at the repository root, then run `python apply_v29_migration.py` to remove explicitly enumerated obsolete files. Do not delete `.git`, datasets or result archives. Commit the additions, modifications and deletions together. Start a new result directory. Retain the V28 commit and outputs for controlled historical comparisons outside the active source tree.
