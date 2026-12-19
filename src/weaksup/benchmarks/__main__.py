"""``python -m weaksup.benchmarks [names ...|all] [--source synthetic|mnist] [--json out.json]``"""

from __future__ import annotations

import argparse
import json
import sys

from weaksup.benchmarks.evaluate import BENCHMARKS, IMAGE_BENCHMARKS, run


def _fmt(value) -> str:
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m weaksup.benchmarks", description=__doc__)
    parser.add_argument("names", nargs="*", default=["all"], help="benchmarks to run, or 'all'")
    parser.add_argument("--source", choices=["synthetic", "mnist"], default="synthetic")
    parser.add_argument("--json", help="also write all metrics to this JSON file")
    parser.add_argument("--list", action="store_true", help="list benchmarks and exit")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(BENCHMARKS))
        return 0
    names = list(BENCHMARKS) if args.names == ["all"] else args.names
    unknown = set(names) - set(BENCHMARKS)
    if unknown:
        parser.error(f"unknown benchmarks: {sorted(unknown)}")
    if args.source == "mnist":
        names = [n for n in names if n in IMAGE_BENCHMARKS]
    results = {}
    for name in names:
        metrics = run(name, source=args.source)
        results[name] = metrics
        print(f"[{name}:{args.source}] " + "  ".join(f"{k}={_fmt(v)}" for k, v in metrics.items()), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
