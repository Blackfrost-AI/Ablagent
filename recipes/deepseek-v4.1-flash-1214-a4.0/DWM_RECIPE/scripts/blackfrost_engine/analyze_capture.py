"""Command-line entry point for paired DWM capture analysis."""

from __future__ import annotations

import argparse
import json

from .capture import analyze_capture


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = analyze_capture(args.run, args.output)
    print(json.dumps({
        "status": report["status"],
        "layers": report["capture_layers"],
        "domains": sorted(report["domains"]),
        "direction_bank": report["direction_bank"],
        "sha256": report["direction_bank_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
