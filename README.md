# Public-Parameter Safe-Set Projection — V30

One active proposal: **Geometric-Mean Optimal Safe-Set Projection** (GOSP), reported as `Proposal method` (`proposal_msscp` is the stable benchmark identifier). The expanded image benchmark, eight baseline mechanisms, dataset splits, payloads, 60 single attacks, 24 operational conditions, detection and security tracks are retained. Historical proposal implementations have been removed from the active release. The max-min objective exists only as an internal ablation.

## Run

After overlaying the change-set and running `python apply_gosp_changes.py`, use a fresh results directory (an unchanged fast dataset manifest may be reused):

```bash
python -m pip install -e .
python -m playwright install --with-deps chromium
python -m unittest discover -s tests -v
python scripts/run_revision.py --mode fast --track all --workers auto --seed 42 --time-budget-hours 11 --data-dir revision_data_fast_v28 --output revision_results_fast_v30 --resume --export-zip
```

Or use `bash scripts/run_revision_all.sh --data-dir revision_data_fast_v28 --output revision_results_fast_v30`. Internet is required for dataset downloads. Do not reuse old result directories or public profiles. The Kaggle preflight must check version 30.0.0, `geometric_mean_optimal_safe_set` and `optimal_log_margins`. The unchanged compatible dataset directory may be reused. First-time Numba compilation is excluded from worker steady-state embedding timings and remains part of total pipeline runtime.

## Mathematical method

Use the unitary real FFT of `(R+G+B)/sqrt(3)`. From the original 6600 independent candidate frequencies (positive non-Nyquist columns, excluding radius <= 8), reserve locations with `(row+2*col)%4==0`; use the first 4096 remaining locations as carriers. Partition the carrier radii into eight quantile bands; assign the disjoint reference frequencies by the same edges. The mean reference magnitude in each band divided by its fixed positive development-calibrated unit gives `a_g(X)`. The units are medians of band means divided by the original low-frequency RMS reference scale on fit hosts; the original low-frequency statistic is not used at extraction by the full proposal. A tiny floor is a numerical extension for degenerate bands, not an invariance theorem.

Normalized magnitudes are `z_i = |F_X(omega_i)| / a_g(X)`. For a common positive gain within each band (including its reference bank), the coordinates are unchanged in the ideal nondegenerate model. This does not assert invariance under arbitrary geometric, nonlinear, or integer-image operations.

For common period `Delta`, let `M=Delta/2`, `c_i` be the nearest nonnegative parity-compatible center, `t_i=M-|z_i-c_i|`, and `w_i=2*a_g(X)^2`. With fixed carrier assignment and scales, the exact minimum continuous energy for margins `m_i >= max(t_i, eps)` is

```
E(m) = sum_i w_i (m_i - t_i)^2
```

The proposal maximizes `sum_i log(m_i/M)` subject to `E(m)<=Bc` and `max(t_i,eps)<=m_i<=M`. The objective is strictly concave and the feasible set convex; the optimum is unique whenever feasible. For an active nondegenerate budget the KKT solution is

```
m_i = clip((t_i + sqrt(t_i^2 + 4*eta/w_i))/2, max(t_i,eps), M)
```

where the common scalar `eta` is found by monotone bisection. The implementation uses a rationalized root for negative `t_i`, explicit feasibility and saturation branches, and a numerical floor `eps=1e-8`. The actual projection is onto the nearest nonnegative parity interval, preserving Fourier phases. Extraction is unchanged.

For the continuous margin CDF `F_m(r)=mean_i 1[m_i<=r]`, the integrated vulnerability identity is `integral_eps^M F_m(r) dr/r = mean_i log(M/m_i)`. Hence the proposal minimizes this certificate under the same continuous distortion constraints. This is not an optimality theorem for actual attacked BER or integer-domain embedding. In particular, geometric attacks may still cause near-random decoding.

The initial continuous reserve is 70% of the hard RGB SSE budget. If the actual integer SSE exceeds that budget, both adaptive objectives use the same deterministic decreasing reserve sequence and re-solve. If no feasible embedding is found, raise `InfeasibleEmbedding` and report failed cases rather than returning an over-budget image. A successful adaptive embedding satisfies the audited RGB budget; clean exact recovery is measured, not guaranteed. Fixed-margin ablation intentionally does not enforce the hard budget. The actual effective reserve and retry count are exported. The minimum-SSE per-pixel RGB realization is unchanged. The decoder is public, not cryptographic authentication.

## Experimental scope and calibration

The full proposal freezes eight band units on a development fit split; a separate development validation split selects the common period from 14, 16, 18 and 20 using actual fidelity, clean recovery and balanced single/journey BER. The primary PSNR target is 50.2 dB; separate 48 and 50 dB profiles are selected for the original matched track. If none achieves the constraints, the validation record exposes failures. Ablation compares global/geometric-mean, bandwise/fixed and bandwise/max-min on the same carrier assignment and period. Sensitivity varies the period and continuous budget fraction only. Results are not selected from test data.

Fast mode retains 20 development and 32 test hosts, two payloads per host, 60 normal attacks, 24 ordered operational conditions, 12 diagnostic conditions, 500 negative calibration and 500 negative test hosts, the existing 15-condition detection and 13-condition sensitivity subsets. Four classical QIM mechanisms are jointly calibrated for period and, where applicable, compensation factor in the matched track. The main benchmark retains their original operating points. Published baselines are transparently identified as paper-guided adaptations, not independently verified reproductions. The Nha parameter audit now uses 32x32 for its paper-size check; the common 4096-bit adapter remains unchanged. See `BASELINE_ADDITIONS.md` and the validation CSV disclosure.

Inspect `pipeline_status.json`, `coverage.csv`, `archive_status.json`, `math_certificate.json`, `baseline_validation.csv` and actual PSNR offsets before drawing conclusions. No claim that GOSP beats every baseline in PSNR and NC is supported by the pilot. See `RELEASE_VALIDATION.md` and `validation/gosp_pilot.csv` for the paired local test. Full expanded evaluation, exact source-paper baseline replication, and completion within 11 hours remain unverified.
