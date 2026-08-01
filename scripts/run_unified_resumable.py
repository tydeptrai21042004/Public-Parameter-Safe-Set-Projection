from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from watermark_pipeline.merge import merge_isolated_results

from watermark_pipeline.registry import DEFAULT_METHOD_IDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="data/host/airplane.bmp")
    parser.add_argument("--watermark", default="data/watermark/wm.png")
    parser.add_argument("--output", default="results/unified_pipeline")
    parser.add_argument("--methods", default="all")
    parser.add_argument("--normal-preset", default="lite")
    parser.add_argument("--journeys", default="all")
    parser.add_argument("--timeout-seconds", type=int, default=900)
    args = parser.parse_args()

    methods = (
        list(DEFAULT_METHOD_IDS)
        if args.methods.strip().lower() == "all"
        else [part.strip() for part in args.methods.split(",") if part.strip()]
    )
    output = Path(args.output)
    parts = output / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), env.get("PYTHONPATH", "")]
    )
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    failures = []
    for method_id in methods:
        method_dir = parts / method_id
        manifest = method_dir / "unified_manifest.json"
        if manifest.is_file():
            print(f"skip completed: {method_id}")
            continue
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_unified_pipeline.py"),
            "--host",
            str(args.host),
            "--watermark",
            str(args.watermark),
            "--output",
            str(method_dir),
            "--methods",
            method_id,
            "--normal-preset",
            args.normal_preset,
            "--journeys",
            args.journeys,
        ]
        try:
            subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                check=True,
                timeout=args.timeout_seconds,
            )
        except Exception as exc:
            failures.append((method_id, f"{type(exc).__name__}: {exc}"))
            print(f"failed: {method_id}: {exc}")

    result = merge_isolated_results(part_roots=[parts], output_dir=output)
    print(
        f"merged rows={len(result['results'])}; methods={result['manifest']['method_count']}; "
        f"subprocess_failures={len(failures)}"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
