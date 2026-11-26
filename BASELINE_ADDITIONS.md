# Four additional traditional comparators

This patch is against archive commit `25328b3964fd529b59bb66c74b8e9302a850b578`. It adds exactly four method configurations. Existing DM-QIM and STDM-QIM, original baselines, proposal, attacks and workflows remain available. No external research repository, models or additional package dependencies are used.

| ID | Family | Reference | Detector information | Default |
|---|---|---|---|---|
| `dc_dm` | Original QIM | Chen & Wornell (2001) | public dither / fixed configuration | delta=24, alpha=.75 |
| `dc_stdm` | Original QIM | Chen & Wornell (2001) | public dither and spreading vector | delta=24, alpha=.75 |
| `camd_qim2024` | Recent traditional | Mao et al. (2024) | embedding-derived 4-symbol coset permutation | D2, delta=18, epsilon=4 |
| `hahn_dm2026` | Recent traditional | Elbatawy et al. (2026) | fixed Hahn/Arnold algorithm parameters | delta=45, alpha=beta=2, k=1, one Arnold iteration |

## Source and reproduction disclosures

- Chen B, Wornell GW. Quantization index modulation: a class of provably good methods for digital watermarking and information embedding. IEEE Trans Inf Theory 47(4):1423–1443 (2001). https://doi.org/10.1109/18.923725. DC-DM/DC-STDM use the paper's distortion-compensation rule `z + alpha*(Q_b(z)-z)` in the existing block-DCT adapter; spreading is a fixed unit vector. Alpha=.75 and delta=24 give alpha*delta=18, matching the nominal displacement scale of the existing uncompensated adapters. This is not an exact PSNR match or a reproduction of a published image table. Decoder: nearest dither coset.
- Mao J, Tang H, Lyu S, Zhou Z, Cao X. Content-Aware Quantization Index Modulation: Leveraging Data Statistics for Enhanced Image Watermarking. IEEE Trans Inf Forensics Secur 19:1935–1947 (2024). https://doi.org/10.1109/TIFS.2023.3342612; author manuscript https://arxiv.org/html/2306.15896. Implements D2/2D2 nested lattices (rotated square lattice with four cosets), maximum-weight assignment of actual cover-vector cosets to 2-bit symbols (Eqs. 14–16), and radial minimum-distortion motion with packing-radius reserve (Eq. 22). Vectors already in the correct cell are unchanged. The common-payload adapter uses two DCT coefficients per checkerboard-selected 8x8 luminance block (2048 vectors x 2 bits = 4096 bits). The paper evaluates other lattice choices and payload distributions; this adapter is not a replication of those numerical tables. The embedding-derived label permutation is retained at the receiver, making this semi-blind. Epsilon=4 is a fixed adapter choice to accommodate pixel rounding; it is not a reported universal paper parameter.
- Elbatawy NI, Karawia AA, El-Gayar MM, Fouda YM. An improved blind watermarking scheme for color image copyright protection using Hahn moments. Scientific Reports 16:13027 (2026). https://doi.org/10.1038/s41598-026-42088-9. Uses the native 512x512 RGB and 64x64 watermark configuration, red-channel 8x8 blocks, the (8,8) matrix entry (zero-based degree 7,7), normalized Hahn basis evaluated by finite hypergeometric series, Arnold permutation and Eq. (24) candidates. The standard Hahn weight is used and orthogonality checked. Paper's Eq. (25) puts absolute value only on the first term, which cannot consistently decode negative Eq. (24) targets. This implementation interprets the signed Eq. (24) and uses the signed residual in Eq. (25); it does not claim literal equation reproduction. Delta=45 follows a reported setting; alpha=beta=2 and Arnold parameters are explicit adapter choices because the watermark-specific values were not established. Thus this is a paper-guided implementation, not a verified numerical reproduction. Only the red channel is modified. The algorithm key is fixed and publicly disclosed in this benchmark.

All methods use 4096 raw bits. No ECC, original-host access, hidden fallback, or substituted predictions. The proposal is unchanged. Clean BER is measured, not forced to zero. No attempt was made to match the source papers' exact host images, data or reported performance. Parameter choices require development-only calibration and matched-distortion analysis before publication claims.

## Run

From repository root, use a fresh output directory because the code hash is part of the resume identity. Existing dataset manifests can be reused if compatible. Without `--download`, preparation creates a small local pilot, not a publication dataset.

```bash
python scripts/run_revision.py --track prepare --download
python scripts/run_revision.py --track all --methods new --output revision_results_v2 --resume
python scripts/run_revision.py --track normal --methods new --output revision_results_v2 --resume
python scripts/run_revision.py --track operational --methods new --output revision_results_v2 --resume
python scripts/run_revision.py --track baseline-validation --methods new --output revision_results_v2
python scripts/run_revision.py --track detection --methods new --output revision_results_v2 --resume
```

`--methods new` selects exactly these four. `--methods primary` includes the three new blind comparators, while `--methods all` also includes CAMD-QIM and all retained baselines. The existing `scripts/run_revision_all.sh` runs all methods in the main benchmark; use a fresh default `revision_results` directory if running that script. Detection includes DC-DM, DC-STDM and Hahn-DM; CAMD-QIM needs a separate null experiment with an authorized label map. `detection_scope.json` discloses exclusions. Existing unrelated baseline detection exclusions remain. The validation command performs clean and JPEG70 checks, not complete native reproduction or parameter matching.

## Verification

`python -m unittest discover -s tests -p test_added_baselines.py -v` passed six tests: registry/access classification, compensated QIM, Hahn orthogonality/targets, CAMD assignment and key, all 60 normal and 24 operational conditions on pepper with each new method, and 16 runner cases with two payloads. The 336 attack extractions are execution tests, not proof of robustness. Two additional bundled development hosts (Girl and airplane) completed the clean/JPEG70 sanity check. In this sanity check Hahn-DM had clean BER 0 but JPEG70 BER approximately 0.51, so the present implementation cannot be claimed to reproduce the paper's robustness. CAMD-QIM and Hahn-DM need further source-level verification and development-only operating point selection. Full-scale results and matched-PSNR comparisons have not been produced.
