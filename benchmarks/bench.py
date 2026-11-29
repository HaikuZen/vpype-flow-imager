"""Time the flow_img pipeline per stage.

Examples:
    python benchmarks/bench.py                         # all configs, hnsw + kdt
    python benchmarks/bench.py -c noise -s grid -r 3
    python benchmarks/bench.py --max-size 400 --json out.json
"""
import argparse
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", action="append", choices=list(harness.CONFIGS),
                    help="config(s) to run (default: all)")
    ap.add_argument("-s", "--searcher", action="append",
                    choices=list(harness.SEARCHERS),
                    help="searcher(s) to run (default: hnsw and kdt)")
    ap.add_argument("-i", "--image", default=harness.DEFAULT_IMAGE)
    ap.add_argument("--max-size", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-r", "--repeat", type=int, default=1,
                    help="runs per combination; the fastest total is reported")
    ap.add_argument("-j", "--jobs", type=int, default=1,
                    help="parallel layer processes (0: auto); stage times only "
                         "cover the main process")
    ap.add_argument("--json", help="also write results to this JSON file")
    args = ap.parse_args()

    configs = args.config or list(harness.CONFIGS)
    searchers = args.searcher or [s for s in ("hnsw", "kdt")
                                  if harness.SEARCHERS.get(s) is not None]

    print(f"python {platform.python_version()} | {platform.processor() or platform.machine()}"
          f" | image={os.path.basename(args.image)} max_size={args.max_size} seed={args.seed}"
          f" jobs={args.jobs or 'auto'}")
    results = []
    for config in configs:
        for searcher in searchers:
            best = None
            for _ in range(args.repeat):
                layers, t = harness.run_pipeline(config, image=args.image,
                                                 max_size=args.max_size, seed=args.seed,
                                                 searcher=searcher, jobs=args.jobs or None)
                if best is None or t["total"] < best[1]["total"]:
                    best = (layers, t)
            layers, t = best
            n_paths, n_pts = harness.summarize(layers)
            stages = ", ".join(f"{k}={v:.2f}s" for k, v in t.items()
                               if k != "total" and v >= 0.005)
            print(f"{config:10s} {searcher:6s} total={t['total']:7.2f}s  "
                  f"paths={n_paths:6d} pts={n_pts:8d}  [{stages}]", flush=True)
            results.append(dict(config=config, searcher=searcher, timings=t,
                                n_paths=n_paths, n_points=n_pts))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(max_size=args.max_size, seed=args.seed,
                           image=os.path.basename(args.image), results=results), f, indent=2)


if __name__ == "__main__":
    main()
