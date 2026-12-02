# Reference-Normalized Fourier Safe-Set Projection — V28 patch

## Apply

Extract the archive into the root of the supplied V28 repository (base 483d7f3cff1aaed0cd6e2ce21274b14d99cbe280), overwriting matching files. This patch supersedes the earlier parameter-grid robustness patch and includes the runtime dependency hotfix. Keep the 46-path migration cleanup in RELEASE_VALIDATION.md and use a fresh output directory. The existing Kaggle cell and dataset manifest may be reused, but never reuse the old public profile, embedding cache, results or calibration signature. The current method identifier remains `proposal_msscp`; no legacy proposal implementation is included.

## One mathematical change

Let F be the orthonormal FFT of the achromatic field. Let R be the fixed positive-column nonzero Fourier locations of radius <= 8, and exclude them from the carrier bank. For nonzero reference energy let a = RMS(|F_R|)/1800, z_i=|F_i|/a. The constant 1800 fixes numerical units; it does not itself define an invariant or a learned threshold. The radius and units are public design choices, not optimized against benchmark test images. Embed by the same nearest parity-safe interval in z, and synthesize physical magnitudes a*z_i* with original phase. Decode using the received reference scale and the same public parity decoder. For an exactly zero reference scale, a finite extension a=1 is defined; the invariance theorem only applies on the nondegenerate chart. Low-reference-energy hosts may be unstable after integer realization or attacks.

For unclipped continuous positive affine intensity changes, all nonzero frequencies and a scale by the same positive factor; hence z is invariant. Because embedding changes no reference location in the continuous model, the minimum continuous spectral cost is 2*a^2*sum((z*-z)^2). This is exact within fixed-reference, fixed-carrier continuous synthesis, not global integer-image optimality. If received scale a'>0, the normalized perturbation from a continuous ideal marked magnitude obeys |z_i'-z_i*| <= (|F_i'-F_i*|+|z_i*|*|a'-a|)/a', and |a'-a| <= ||F_R'-F_R*||_2/(1800*sqrt(|R|)). The existing bit-error bound is computed from the normalized coordinate perturbation, including integer synthesis/reference drift. `ideal_spectral_sse` is in physical energy units; `synthesis_coordinate_sse` is a normalized-coordinate diagnostic, not physical energy. Rotation/cropping/shear invariance is not implied.

The original eight configurations, twelve representative normal calibration conditions, minimax allocation, full experimental protocols, integer RGB synthesis, baselines, metrics and 4096-bit payload are retained. The enlarged grid and all-60 validation ranking from the earlier patch are deliberately removed. No attack-specific decoder branch, synchronization heuristic, ECC or neural model is introduced. The contribution is a reference-preserving safe-set projection with exact photometric invariance and a reference-aware energy/perturbation analysis; priority over existing normalized watermarking research is not established.

## Local exploratory comparison

Four bundled images (Girl, house, sailboat, tiffany), balanced payload seeds 4242+j, all 60 conditions, attack seed 42+j, one payload per image. Same input and attack realizations for each profile. Fixed uniform profiles (not the final fitted profile):

| Operator | Period | Guard fraction | Mean PSNR dB | Clean BER | Single-attack BER |
|---|---:|---:|---:|---:|---:|
| Original | 16 | .25 | 50.802826 | 0 | .35882568 |
| Original near-matched | 16.7 | .25 | 50.480774 | 0 | .35364990 |
| Reference normalized | 16 | .25 | 50.517411 | 0 | .30326029 |

Near-matched relative reduction: 14.25%, with 0.037 dB higher PSNR. Brightness .52332 -> .11314; contrast .52122 -> .06651; gamma .43038 -> .29360. Rotation .49773 -> .50032 and crop .49807 -> .50041 remain essentially chance. The carrier bank also changes slightly because the reference coordinates must be reserved, so this is an operator comparison, not an isolated ablation. The four images were used in exploratory design and are not an independent publication test. The old Kaggle .4379 calibration value is from a different profile and dataset; improvement relative to that number is not established. Full-scale superiority, clean exactness on all images, and runtime under 11 hours are unverified. The profile is still fitted exclusively on development data in the official run.

## Verification

All 31 unit/integration tests passed after deleting the 46 obsolete paths; Python compilation passed. Added exact affine-invariance and disjoint-reference tests, updated Parseval energy test; existing clean-roundtrip, projection, integer realization, allocation, normal60, operational24, serial/parallel/resume and dependency tests passed. Runtime patches address the missing legacy payload dependency and missing positive-case prerequisites. The full Kaggle benchmark has not been executed here.

Reduced calibration smoke test on pepper and airplane, two periods (16,19), one normal condition N55 and one workflow R01, completed and generated the main profile, both matched profiles and all five ablations. The single validation host achieved 50.594 dB and zero clean BER. This is a functional integration check only, not a robustness benchmark.
