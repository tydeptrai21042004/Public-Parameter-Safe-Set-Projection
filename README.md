# Public-Parameter Safe-Set Projection — V29

One active proposal: **Bandwise Budget-Optimal Safe-Set Projection** (BBSP), reported as `Proposal method` (`proposal_msscp` is the stable benchmark identifier). The expanded image benchmark, eight baseline mechanisms, dataset splits, payloads, 60 single attacks, 24 operational conditions, detection and security tracks are retained. No cross-media legacy proposal is executed.

## Run

After applying the changed files and migration script, use a fresh results directory (an unchanged fast dataset manifest may be reused):

```bash
python -m pip install -e .
python -m playwright install --with-deps chromium
python -m unittest discover -s tests -v
python scripts/run_revision.py --mode fast --track all --workers auto --seed 42 --time-budget-hours 11 --data-dir revision_data_fast_v28 --output revision_results_fast_v29 --resume --export-zip
```

Or use `bash scripts/run_revision_all.sh --data-dir revision_data_fast_v28 --output revision_results_fast_v29`. Internet is required for dataset downloads. Do not reuse a V28 result directory or public profile. Replace old notebook preflight checks for `reference_normalized_fourier_rms` with `bandwise_budget_optimal_safe_set` in `watermark_pipeline/revision/proposal.py`. First-time Numba compilation is excluded from worker steady-state embedding timings and remains part of total pipeline runtime.

## Mathematical method

Use the unitary real FFT of `(R+G+B)/sqrt(3)`. From the original 6600 independent candidate frequencies (positive non-Nyquist columns, excluding radius <= 8), reserve locations with `(row+2*col)%4==0`; use the first 4096 remaining locations as carriers. Partition the carrier radii into eight quantile bands; assign the disjoint reference frequencies by the same edges. The mean reference magnitude in each band divided by its fixed positive development-calibrated unit gives `a_g(X)`. The units are medians of band means divided by the original low-frequency RMS reference scale on fit hosts; the original low-frequency statistic is not used at extraction by the full proposal. A tiny floor is a numerical extension for degenerate bands, not an invariance theorem.

Normalized magnitudes are `z_i = |F_X(omega_i)| / a_g(X)`. For a common positive gain within each band (including its reference bank), the coordinates are unchanged in the ideal nondegenerate model. This does not assert invariance under arbitrary geometric, nonlinear, or integer-image operations.

For a public common period Delta, nearest nonnegative parity-compatible center `c_i`, threshold `t_i = Delta/2 - abs(z_i-c_i)` and weight `w_i=2*a_g(X)^2`, the minimum continuous energy for margin gamma is `E(gamma)=sum_i w_i*max(gamma-t_i,0)^2`. It is nondecreasing, continuous, convex and piecewise quadratic. Sorting `t_i` and solving the active quadratic gives the largest positive margin permitted by the continuous budget, capped by `Delta/2`. A minimal positive guard is used when no positive guard is feasible; such budget violations are recorded explicitly. This is not a guarantee of feasible embedding. The exact projection is onto the nearest nonnegative safe interval; Fourier phases are preserved. The receiver only needs the received image and frozen public carrier assignment, band units and period, not the embedding margin or original host.

The continuous budget is 70% of the nominal RGB SSE budget, chosen in the earlier pilot. It is not a proven uniform reserve for quantization error. Exact conditional per-pixel integer minimum-SSE allocation is fused into a Numba kernel; clean recovery, measured RGB SSE, continuous feasibility, clipping and margin bounds are audited separately. No global integer optimum is asserted. The per-case BER bound compares the full reanalysis perturbation (including synthesis error) with the actual projected decision margins. The decoder is fixed and public, not cryptographic authentication.

## Experimental scope and calibration

The full proposal freezes eight band units on a development fit split; a separate development validation split selects the common period from 14, 16, 17.55078125 and 19 using actual fidelity, clean recovery and balanced single/journey BER. The primary PSNR target is 50.2 dB; separate 48 and 50 dB profiles are selected for the original matched track. If none achieves the constraints, the validation record exposes failures. Ablation compares global/fixed, bandwise/fixed and global/budget on the same carrier assignment and period. Sensitivity varies the period and continuous budget fraction only. Results are not selected from test data.

Fast mode retains 20 development and 32 test hosts, two payloads per host, 60 normal attacks, 24 ordered operational conditions, 12 diagnostic conditions, 500 negative calibration and 500 negative test hosts, the existing 15-condition detection and 13-condition sensitivity subsets. Four classical QIM mechanisms are jointly calibrated for period and, where applicable, compensation factor in the matched track. The main benchmark retains their original operating points. Published baselines are transparently identified as paper-guided adaptations, not independently verified reproductions. The Nha parameter audit now uses 32x32 for its paper-size check; the common 4096-bit adapter remains unchanged. See `BASELINE_ADDITIONS.md` and the validation CSV disclosure.

Inspect `pipeline_status.json`, `coverage.csv`, `archive_status.json`, `math_certificate.json`, `baseline_validation.csv` and actual PSNR offsets before drawing conclusions. No claim that BBSP beats every baseline in PSNR and NC is supported by the pilot. Full expanded evaluation, exact source-paper baseline replication, and completion within 11 hours remain unverified.
