# Public-Parameter Safe-Set Projection — major revision

The **revision entry point** is `scripts/run_revision.py`. It uses one workflow-calibrated proposal, separate `normal` (60 settings) and `operational` (24 profiles) suites, and independent development/test/negative host splits. Original scripts remain for historical reproduction only. Do not combine their results with revision results.

## Install

```bash
python -m pip install -e .
python -m playwright install chromium
```

Linux may need `python -m playwright install --with-deps chromium`; on managed hosts install system dependencies as permitted, or set `CHROMIUM_PATH` to an installed compatible Chromium. OpenJPEG, JPEG, and WebP support in Pillow are required. Codec/browser failures are recorded, not substituted. Browser screenshots are digital rendering, PDF rasterization is digital document processing, not physical screen-camera or print-scan. No research repository, social-media login, API, or pretrained model is required for either attack suite.

## Run a local pilot (no external dataset download)

```bash
python scripts/run_revision.py --track prepare --data-dir pilot_data --output pilot_results
python scripts/run_revision.py --track all --data-dir pilot_data --output pilot_results --methods proposal dm_qim stdm_qim --dev-limit 1 --max-hosts 1 --case-limit 5 --resume
```

The local pilot partitions bundled non-Lenna hosts; it is not the publication-scale dataset. `--legacy-pilot` explicitly uses an uncalibrated original profile and is for smoke tests only. Case-limit counts clean as the first condition; omit to run the entire track. Preserve all calibration options on subsequent commands. 

## Publication-scale run

```bash
python scripts/run_revision.py --track prepare --download --negative-hosts 1000
python scripts/run_revision.py --track calibrate
python scripts/run_revision.py --track normal --methods all --resume
python scripts/run_revision.py --track operational --methods all --resume
python scripts/run_revision.py --track diagnostics --methods primary --resume
python scripts/run_revision.py --track detection --methods primary --resume
python scripts/run_revision.py --track ablation --max-hosts 12 --resume
python scripts/run_revision.py --track hyperparameters --resume
python scripts/run_revision.py --track baseline-validation --methods zhu2021_iwt_svd_adapted hess_nha2023 dwt_hd_svd_2025 --max-hosts 2
python scripts/report_revision.py revision_results
```

`--track all` runs clean + normal + operational; separate tracks reuse the clean row and cached embedding. `--methods primary` = the proposal, DM-QIM, STDM-QIM, and retained blind Nha, Zhu and Zhang configurations. `--methods all` additionally runs retained side-information and host-assisted methods, including the 2024 and 2025 adaptations. Guo is treated as semi-blind because its local adapter stores a host-derived sorting permutation; this is stricter than the historical label. All retained adapters are paper-guided implementations, not independent verified reproductions. DM-QIM/STDM-QIM are DCT block adaptations of Chen & Wornell, IEEE TIT 47 (2001), DOI:10.1109/18.923725, not exact reproductions of a particular image benchmark. No unverified content-aware or neural method is represented as a published baseline. Native validation is a sanity check, and original reported data/conditions must still be checked against the corresponding papers. The native-mode checks can be expensive.

`prepare --download` downloads official DIV2K validation HR and COCO val2017 archives, and extracts a deterministic subset (20 development + 50 test from each; 12 bundled non-Lenna test hosts, 112 total). COCO supplies disjoint negative splits. Archives are large; network and disk space are required. Existing dataset files are not included in this patch. Host preprocessing is EXIF transpose + center crop to 512×512. Two payloads per host are assigned from two bundled logos and two fixed balanced random messages; original hosts use both logos. Exact manifest/checksums are saved. Increase `--negative-hosts` before creating the manifest for more precise FPR evaluation. Public dataset downloads were not executed in the patch environment.

## Mathematical change

`revision/proposal.py` retains the original log-polar/Fourier analysis, color basis and integer synthesis. Calibration embeds pilots across a 6600-coordinate candidate pool, estimates per-carrier empirical one-sided disturbance quantiles and synthesis reserves on eight declared development workflows, then selects 4096 feasible carriers using an additive risk/distortion surrogate. The smallest predeclared feasible period is used; infeasible guards are not clipped. `public_profile.json` freezes bank, period and guards. Extraction requires only the received image and this public profile. The remaining sixteen operating profiles are labeled as unseen in test results. Empirical quantiles are not guaranteed joint coverage, and changing the pilot carrier bank or period changes the disturbance distribution. Calibration is a surrogate, not a proof of general robustness. The exact projection, measured synthesis error, and conditional BER bound are checked on actual outputs. Clean bit errors are recorded rather than discarded; they must be assessed before publication.

## Operational validity

`revision/attacks.py` and `revision/workflows.py` are the authoritative frozen definitions. Normal attacks have 60 independent settings; the operational suite has eight workflow families with three explicit profiles each: messaging, publishing, web preview, screenshot, document, editing, repeated forwarding and cross-format circulation. Every native-resolution stage records parameters, pixel checksums, dimensions and available encoded-byte metadata. Receiver normalization is explicit and separate. The operating limits are engineering design choices, **not empirical measurements of commercial platforms**. Do not describe them as actual WhatsApp/Messenger processing. No actual physical print-scan or camera capture is simulated as real measurement.

## Results and limitations

SQLite records cases with full content/config identity. Embedding cache is local and trusted (pickle); never load cache files from untrusted sources. Use a fresh result directory after any source/profile/manifest change. Failed cases are retried, not counted as successes. Outputs include separate normal/operational/clean CSVs, coverage, failure log, stage traces, rank agreement by exact receiver-access class, host-cluster bootstrap intervals, order/composition comparisons, empirical detection results, wrong-message scores, and figures. `report_revision.py` generates measured plots only. Negative host trials are evaluated for proposal and the two keyless QIM adapters; wrong-message scores are also produced for other cached methods. Thresholds are calibrated separately per reference/condition on disjoint negative hosts; unsupported low-FPR targets return an infinite threshold and an explicit flag. Wrong-key and side-information-specific null protocols still need method-specific validation. Use held-out samples for all detection conclusions.

Ablation includes historical V25, fixed point/symmetric variants, calibrated symmetric vs. directional guards, selected bank with fixed guards, reserve removal and the full proposal. The period/width sensitivity grid is development-only. The `--quantile`, `--weight` options support alternate calibration profiles in fresh output directories; the default is a fixed predeclared selection, not a full optimized hyperparameter search. Comprehensive PSNR-matched tuning of all baseline methods and a verified additional recent baseline remain publication tasks. The code does not guarantee the research targets or acceptance; run and assess results before updating the manuscript.

## Tests

```bash
python -m unittest discover -s tests -p test_revision.py -v
```

The test suite uses the bundled pepper image and installed codecs/Chromium/PyMuPDF. The shell wrapper `scripts/run_revision_all.sh` runs the main revision tracks with automatic data download; publication-scale CPU runtime and memory have not yet been benchmarked.

### Additional traditional comparators

DC-DM and DC-STDM (Chen & Wornell, 2001), CAMD-QIM (Mao et al., 2024), and Hahn-DM (Elbatawy et al., 2026) are available in the revision runner. `--methods new` selects exactly these four. `--methods all` includes all retained baselines and the new methods. CAMD-QIM requires an embedding-derived map and is not in the blind ranking. Use a fresh output directory after applying this patch. See [BASELINE_ADDITIONS.md](BASELINE_ADDITIONS.md) for citations, parameters, reproduction limitations and test instructions.
