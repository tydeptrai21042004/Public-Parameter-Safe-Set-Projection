# Public-Parameter Safe-Set Projection — V27

The revision preserves the manuscript's log-polar Fourier/full-colour analysis, fixed public parity detector, 4096 raw bits, 60 normal attacks and 24 ordered operational workflows. The active proposal uses **journey-conditioned robust preimage projection**. Historical methods are retained only for comparison and reproducibility. Do not merge V26 and V27 output directories.

## Install and execute

```bash
python -m pip install -e .
python -m playwright install --with-deps chromium
python -m unittest discover -s tests -v
python scripts/run_revision.py --mode fast --track all --workers auto --seed 42 --time-budget-hours 11 --data-dir revision_data_fast_v27 --output revision_results_fast_v27 --resume --export-zip
```

Internet is required for the initial dataset download. CPU execution is sufficient. If available, set `CHROMIUM_PATH` to a compatible system Chromium. The deadline is enforced by the existing orchestrator; incomplete stages are explicitly reported. The eleven-hour limit is an execution budget, not a verified full-scale completion time. Use a fresh output directory for changed code, profile or settings. Local smoke/pilot modes are not publication-scale results. To reuse V26's exact dataset manifest, pass its existing `--data-dir` with matching seed and split sizes, but never reuse the V26 result directory.

## Mathematical formulation

The active proposal fits nonnegative affine carrier transports on actual pilot embeddings, `z_J = a_J u + c_J + epsilon_J`. Three empirical residual quantile intervals per processing condition define a finite weighted scenario distribution. These intervals describe the fitted sample; no universal coverage claim is made. The deterministic decoder remains `round(z/delta) mod 2`.

For each coordinate, restrict the clean safe set to `[max(0,z-delta), z+delta]`. A transport scenario is certified when its entire residual interval lies inside a guarded decoder cell of the desired parity. Optimize `risk(u) + 2*penalty*((u-z)/delta)^2`, where risk is the weighted sum of uncertified scenarios. The finite optimizer enumerates clean interval endpoints, the clipped host coordinate, and intersected robust preimage endpoints. Since the risk is constant between these endpoints and each certified preimage is closed, a global scalar minimizer is among these candidates (up to floating-point arithmetic). A zero-slope transport is constant and contributes no breakpoints.

Development calibration uses periods 14.5, 20, 26 and normalized symmetric guard fractions 0.25, 0.415. Normal and operational calibration tracks each receive half the total weight. The fit/validation split is seeded and disjoint. Candidate risk and ideal spectral costs are used in a cardinality-constrained public bank allocation. Lagrangian lower bounds and feasible upper bounds are reported for the **additive surrogate**, not for the nonlinear RGB problem. The candidate bank is frozen before test evaluation. A 48 dB primary target is selected on development validation; 50 dB is a separate comparison profile. Achieved PSNR and clean correctness are reported even if targets are missed. No test-dependent retuning is allowed.

For unconstrained continuous synthesis, the fixed orthonormal colour basis, normalized disjoint cell sums and unitary rFFT give the ideal energy `2*sum((u-z)^2)` for distinct non-real carriers. The factor two counts their conjugate partners. V27 additionally applies 20 deterministic alternating orthogonal projections onto the selected complex spectral affine subspace and attainable RGB cell-sum box. The box is `0 <= normalized RGB sum <= 255*sqrt(cell_count)`. The final projection is box-feasible, and the existing integer minimum-square synthesis realizes rounded sums. Finite iterations do not guarantee exact selected spectral equality; extra unselected spectral energy and integer rounding may raise actual RGB distortion. Actual clean recovery, clipping, RGB SSE, target spectral SSE and synthesis coordinate residuals are measured. The realized directional distance to decoder boundaries gives the tightened sufficient BER certificate; the original conservative guard bound is retained for comparison.

## Fixed fast protocol

- 20 development hosts, 32 test hosts, 500 negative calibration hosts and 500 independent negative test hosts; no new image sources. Existing DIV2K, COCO and 12 bundled non-Lenna images are reused. Two payloads per test host, with two logos and fixed balanced random payloads.
- Nine primary methods and receiver-access-separated comparisons; the main 48,960 case matrix is unchanged. Native baseline checks remain sanity validations, not certified exact reproductions of published implementations.
- Normal and operational robustness, stage order/composition, seen/unseen calibration cases, and host-level bootstrap statistics.
- Empirical detection on 15 conditions for the six null-compatible methods. 1% FPR is the primary target; 0.1% cannot be resolved nontrivially using only 500 calibration negatives. Wrong-message and max-reference identification are explicitly evaluated. Public embedding is not authenticated ownership.
- Matched PSNR targets 48 and 50 dB: proposal, historical manuscript algorithm and four public QIM methods; 12 stratified test hosts and the fixed 13-condition subset. Baseline strength is selected exclusively on development data. Test PSNR offsets are reported, so the comparisons must not be called exactly distortion-matched if the measured offsets are large. Recent baselines retain their original operating points in the primary matrix.
- Security: public re-embedding, overwrite, repeat-same embedding, two-copy collusion and wrong public profile on 8 existing test hosts; max-reference thresholds from independent negatives. A threshold from the original profile is only descriptive for a mismatched receiver, not a calibrated FPR guarantee for that alternate profile.
- Ablation: original manuscript, V26 (when calibration succeeds), point projection, static selected bank, additive instead of affine transport, no box projection, no synthesis reserve and the full method. Mathematically identical configurations are not rerun; see `ablation_scope.json`. Sensitivity changes the actual projection penalty/guard on development hosts; period sensitivity is reported by the calibration grid because changing periods requires refitting.
- Mathematical audit: allocation gap, exact projection unit tests, realized-margin certificate, ideal spectral SSE versus actual RGB SSE, synthesis residuals and observed BER. No theoretical or performance superiority is presumed.

The fixed 13-condition secondary subset is clean, N02, N05, N14, N26, N37, N44, R02, R05, R08, R11, R17, R20. Operational workflows are declared digital proxies, not measured commercial platform or physical capture traces.

## Compact archive

`revision_results_fast_v27.zip` includes scalar case-level results, summaries, calibration/profile metadata, security/detection scores, stage measurements, coverage, mathematical audit and measured PDF plots. SQLite databases, raw bit strings, duplicate attack CSVs, cached images, installation logs and checkpoints are **not** included. SQLite and local caches are retained in the working directory for resuming and full bit-level auditing. Existing scalar statistics can be recomputed from the archive; new bit-level scoring requires the local database or rerunning the experiment. See `archive_status.json` and `pipeline_status.json` before using results. Archive size depends on measured results and profile compression.

## Scope and limitations

This is one active mathematical proposal; alternate operators are isolated experimental ablations, not attack-dependent fallbacks. The compact archive does not prove mathematical novelty relative to all published literature. Full benchmark superiority, exact clean recovery across all test hosts, 48/50 dB fidelity, security outcomes and full execution time require a complete publication-scale run. Public parameters allow anyone to embed a message; this is not a cryptographic authentication scheme.
