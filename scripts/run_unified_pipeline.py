from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from watermark_pipeline.runner import run_unified_image_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="data/host/airplane.bmp")
    parser.add_argument("--watermark", default="data/watermark/wm.png")
    parser.add_argument("--output", default="results/unified_pipeline")
    parser.add_argument("--methods", default="all")
    parser.add_argument("--normal-preset", default="lite")
    parser.add_argument("--journeys", default="all")
    args = parser.parse_args()

    selected = [part.strip() for part in args.methods.split(",") if part.strip()]
    result = run_unified_image_pipeline(
        host_path=args.host,
        watermark_path=args.watermark,
        output_dir=args.output,
        selected_methods=selected,
        normal_attack_preset=args.normal_preset,
        journey_selector=args.journeys,
    )
    print(
        f"rows={len(result['results'])}; methods={len(result['manifest']['method_ids'])}; "
        f"failures={len(result['failures'])}"
    )


if __name__ == "__main__":
    main()
