# Public-Parameter Safe-Set Projection — V28 Final

One active proposal: **Journey-Conditioned Orthogonal Fourier Safe-Set Projection** (reported as `Proposal method`). The stable experiment identifier `proposal_msscp` is retained solely for report compatibility. There are no previous image proposal implementations or historical execution modes. The expanded image benchmark, eight comparison implementations, attacks, workflows, metrics and dataset splits are unchanged. The old standalone cross-media experiments are not part of this release; the retained protocol is the expanded image protocol.

## Run

```bash
python -m pip install -e .
python -m playwright install --with-deps chromium
python -m unittest discover -s tests -v
python scripts/run_revision.py --mode fast --track all --workers auto --seed 42 --time-budget-hours 11 --data-dir revision_data_fast_v28 --output revision_results_fast_v28 --resume --export-zip
```

Alternatively run `bash scripts/run_revision_all.sh`. Internet is needed for official dataset downloads. Use a fresh result directory; an existing matching dataset manifest can be reused. CPU execution is sufficient. Set `CHROMIUM_PATH` if using system Chromium. The orchestrator enforces the execution budget, but completion within 11 hours is not a measured guarantee. Smoke/pilot modes use smaller datasets and are not publication-scale results.

## Proposal

The orthonormal achromatic field is `(R+G+B)/sqrt(3)`. The unitary real FFT has one independent complex carrier per conjugate pair in positive non-Nyquist columns. The public bank selects 4096 distinct low-frequency locations from 6600 candidates. Each carrier has a public period and positive guard. Embedding is the exact nearest nonnegative parity-safe interval, preserves phase, and uses inverse FFT synthesis. The continuous minimum energy equals twice the sum of squared magnitude changes. Integer synthesis realizes the nearest attainable integer channel sum at each pixel by exact bounded minimum-square allocation among the three channels. This is an exact per-pixel conditional integer optimum, NOT a global optimum subject to spectral safe-set constraints. Synthesis residuals and clipping are measured; exact clean recovery is not assumed.

Development calibration measures normal and operational parity errors on actual marked RGB images. An additive finite risk model is calibrated from 8 period/guard configurations. Its integer energy proxy rescales pilot spectral energy by the actual total integer/spectral energy ratio; this is not an exact separable RGB cost. The minimax Lagrangian subproblem selects carrier/configuration pairs; lower and upper bounds refer only to the finite additive surrogate (including a clean-error penalty). Candidate whole profiles are independently scored on held-out development hosts using actual integer SSE and normal/operational BER. The primary target is 50.2 dB; separate 48 and 50 dB operating points are frozen for matched comparisons. If no candidate reaches the development budget and clean target, measured violations are reported rather than hidden. No attack-dependent processing, host-side metadata, repetition or error-correction is introduced. The fixed receiver uses the frozen public profile for all inputs. Public embedding is not cryptographic ownership authentication.

## Experimental scope

Fast mode: 20 development and 32 test hosts (bundled, DIV2K, COCO), two payloads per host, 60 normal attacks, 24 ordered operational conditions, 12 diagnostics, 500 negative calibration and 500 negative test images, unchanged 15-condition detection and 13-condition sensitivity subsets. Baselines and baseline sanity checks are retained without modification. Ablations compare uniform bank, uniform period, uniform normalized margin, mean-risk allocation, and continuous energy proxy using the same operator. Equivalent profiles are identified and not rerun. Security uses a separately permuted public carrier assignment of the same method for mismatched-profile evaluation. Hyperparameter sensitivity is development-only. Distortion matching reports achieved PSNR and deviations, not merely nominal targets.

The compact result ZIP contains measured scalar records, public profiles, calibration candidates, detection and security results, coverage and mathematical audit. SQLite and cached images remain local for resume. Check `pipeline_status.json`, `coverage.csv`, `archive_status.json` and `math_certificate.json` before interpreting results. Do not claim full superiority or a hard per-image PSNR guarantee before full evaluation. No performance results are shipped as if measured by this release.
