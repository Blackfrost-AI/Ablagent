#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .fp8_overlay import build_overlay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an atomic DeepSeek V4.1 wo_b DWMIP overlay")
    parser.add_argument("--run-config", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_overlay(args.run_config)
    print(json.dumps({
        "run_id": result["run_id"],
        "overlay_tensor_count": result["overlay_tensor_count"],
        "changed_weight_count": result["changed_weight_count"],
        "weights_written_to_source": result["weights_written_to_source"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
