# MSSCP-Journey V25 — Code-Only Release

This archive contains only the runnable source code, essential sample carriers, package metadata, and this README.
Generated results, reports, tests, wheels, logs, checksums, historical files, and build artifacts have been removed.

## Included structure

```text
watermark_pipeline/   Main Python package
scripts/              Benchmark, validation, ablation, and sweep commands
data/                 Essential bundled host images and watermark samples
pyproject.toml         Installation metadata
README.md              This file
```

The project contains one package, ten literature baselines, and one proposal: `proposal_msscp`.
There is no nested repository, `baseline_suite`, `pham_thi_yen`, or older proposal implementation.

## Core proposal

The proposal is **Maximal Safe-Set Coset Projection (MSSCP)** with a 4,096-bit payload.

For canonical period

```text
Delta = 14.5
```

and normalized safe half-width

```text
h = 0.085
```

the decoder cell indexed by integer `k` is

```text
C_k = [(k - 1/2) Delta, (k + 1/2) Delta].
```

The safe embedding interval is

```text
S_k = [(k - h) Delta, (k + h) Delta].
```

For bit `b`, embedding projects a canonical coordinate `z` to the nearest point in

```text
union(S_k : k mod 2 = b).
```

The blind decoder is

```text
bit = round(z / Delta) mod 2.
```

The guaranteed symmetric canonical disturbance margin is

```text
(1/2 - h) Delta = 6.0175.
```

The same canonical projection and decoder are used by the image, video, audio, and mutable-byte adapters. Each medium retains its own validity-preserving analysis and synthesis mapping.

The proposal does not use denoising, attack classification, attack-dependent embedding, ECC, bit repetition, CRC repair, synchronization pilots, geometric search, iterative closure, or lattice-gain correction.

## Installation

Python 3.10 or newer is required.

```bash
python -m pip install -e .
```

FFmpeg is required for MP3 and H.264 round-trip experiments.

## Main commands

### Ten baselines plus MSSCP

Runs clean extraction, ten normal attacks, and seven real-life image journeys.

```bash
python scripts/run_unified_resumable.py \
  --output results/unified_v25 \
  --normal-preset lite \
  --journeys all
```

### Proposal on every bundled image host

```bash
python scripts/run_proposal_multihost_validation.py \
  --output results/proposal_multihost_v25 \
  --normal-preset lite
```

### Cross-media validation

Runs image, video, audio, mutable-byte, codec, and non-image-payload tests.

```bash
python scripts/run_multimedia_validation.py \
  --output results/multimedia_v25
```

### Publication ablation

Compares point cosets, the earlier one-sided interval, a same-period symmetric set, and final MSSCP.

```bash
python scripts/run_proposal_ablation.py \
  --output results/proposal_ablation_v25 \
  --configs all \
  --normal-preset lite \
  --min-psnr 50 \
  --resume
```

### Clean-feasibility sweep

```bash
python scripts/sweep_proposal_safe_set.py \
  --output results/proposal_sweep_v25 \
  --deltas 14.35,14.425,14.475,14.5,14.55 \
  --half-widths 0.075,0.080,0.085,0.090 \
  --min-psnr 50 \
  --clean-only \
  --resume
```

### Full robustness sweep

```bash
python scripts/sweep_proposal_safe_set.py \
  --output results/proposal_sweep_v25 \
  --deltas 14.475,14.5 \
  --half-widths 0.085,0.090 \
  --min-psnr 50 \
  --resume
```

All output directories are created when the commands run.

## Shared fairness infrastructure

All methods import common evaluation operations from single source files:

```text
watermark_pipeline/shared/attacks.py
watermark_pipeline/shared/metrics.py
watermark_pipeline/shared/io.py
watermark_pipeline/evaluation_policy.py
watermark_pipeline/canonical/coset.py
```

Baseline-specific mathematical decompositions remain inside their respective baseline classes so their algorithms are not silently changed.

## Built-in image attacks

The common `lite` suite contains JPEG Q90, JPEG Q70, Gaussian noise, salt-and-pepper noise, median filtering, Gaussian blur, histogram equalization, 2-degree rotation, centered 90% crop/resize, and gamma correction.

## Built-in real-life journeys

Every image method uses the same deterministic workflows:

1. Local archive
2. Messaging resize and recompression
3. Social-media upload and repost
4. Cloud preview
5. Screen capture and repost
6. Office print-scan
7. Casual crop, enhancement, and sharing

These are disclosed reproducible simulations, not exact reverse engineering of named commercial services.
