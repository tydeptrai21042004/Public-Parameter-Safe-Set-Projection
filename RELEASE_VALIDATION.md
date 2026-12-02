# Base V28 release validation (historical, before reference normalization)

- 28 unit/integration tests passed (`unittest discover -s tests -v`), including all 60 normal attacks, 24 operational workflows, serial/parallel equivalence, resume and reduced detection.
- Projection verified on 10,000 randomized heterogeneous cases against exhaustive nearest interval search.
- Bounded per-pixel integer realization checked against exhaustive integer optima.
- Parseval energy, clean round-trip, BER bounds and finite allocation bounds checked.
- Reduced development calibration: two bundled images, two periods, one normal and one operational condition; profile serialization, matched profiles and all five ablations checked. The selected primary profile achieved 49.77 dB on the single validation image, below the 50.2 dB target. This is a functionality check, not a performance benchmark.
- All retained baseline implementations, attack/workflow definitions, data preparation, detection and metrics are byte-for-byte unchanged.
- Full expanded fast benchmark and 11-hour completion have not been independently verified for this release. No superiority claim is made.

# Migration

This archive is a complete clean replacement. Replace the tracked source tree (preserve `.git`), rather than overlaying these files. Use a new output directory. Existing matching dataset manifests may be reused. The following tracked paths were removed relative to the supplied source. If applying manually, delete them as well.

- `REVISION_CHANGELOG.md`
- `V27_PATCH_NOTES.md`
- `scripts/run_multimedia_validation.py`
- `scripts/run_proposal_ablation.py`
- `scripts/run_proposal_multihost_validation.py`
- `scripts/run_unified_pipeline.py`
- `scripts/run_unified_resumable.py`
- `scripts/sweep_proposal_safe_set.py`
- `tests/test_v27.py`
- `watermark_pipeline/adapters/__init__.py`
- `watermark_pipeline/adapters/audio.py`
- `watermark_pipeline/adapters/base.py`
- `watermark_pipeline/adapters/binary.py`
- `watermark_pipeline/adapters/image.py`
- `watermark_pipeline/adapters/video.py`
- `watermark_pipeline/baselines/benchmark.py`
- `watermark_pipeline/canonical/__init__.py`
- `watermark_pipeline/canonical/conformance.py`
- `watermark_pipeline/canonical/coset.py`
- `watermark_pipeline/canonical/profiles.py`
- `watermark_pipeline/canonical/theorem.py`
- `watermark_pipeline/evaluation/__init__.py`
- `watermark_pipeline/evaluation/source_attacks/__init__.py`
- `watermark_pipeline/evaluation/source_attacks/bridge.py`
- `watermark_pipeline/journeys/__init__.py`
- `watermark_pipeline/journeys/calibration.py`
- `watermark_pipeline/journeys/grammar.py`
- `watermark_pipeline/journeys/metrics.py`
- `watermark_pipeline/journeys/realizations.py`
- `watermark_pipeline/journeys/severity.py`
- `watermark_pipeline/journeys/templates.py`
- `watermark_pipeline/media.py`
- `watermark_pipeline/merge.py`
- `watermark_pipeline/multimedia_runner.py`
- `watermark_pipeline/payloads.py`
- `watermark_pipeline/proposal/__init__.py`
- `watermark_pipeline/proposal/adapter.py`
- `watermark_pipeline/proposal/msscp_lpfc.py`
- `watermark_pipeline/proposal/research.py`
- `watermark_pipeline/realworld/__init__.py`
- `watermark_pipeline/realworld/channels.py`
- `watermark_pipeline/realworld/output.py`
- `watermark_pipeline/realworld/scenarios.py`
- `watermark_pipeline/realworld/types.py`
- `watermark_pipeline/registry.py`
- `watermark_pipeline/runner.py`
