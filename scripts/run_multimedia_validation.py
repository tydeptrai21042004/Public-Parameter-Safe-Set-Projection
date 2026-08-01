from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from watermark_pipeline.multimedia_runner import run_multimedia_validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/multimedia_v25")
    args = parser.parse_args()
    result = run_multimedia_validation(root=ROOT, output_dir=ROOT / args.output)
    print(result["summary"].to_string(index=False))
    print(f"failures={len(result['manifest']['failures'])}")


if __name__ == "__main__":
    main()
