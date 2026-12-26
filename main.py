import os

os.environ["NUMBA_NUM_THREADS"] = str(max(8, os.cpu_count() or 8))

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("test")
    subparsers.add_parser("validate")
    subparsers.add_parser("compare")

    bench_parser = subparsers.add_parser("benchmark")
    bench_parser.add_argument("--quick", action="store_true")

    plot_parser = subparsers.add_parser("plot")
    plot_parser.add_argument("--csv", default=None)
    plot_parser.add_argument("--out-dir", default="results")

    anim_parser = subparsers.add_parser("animate")
    anim_parser.add_argument("--save", nargs="?", const="results/nbody_disk.gif", default=None)
    anim_parser.add_argument("--n", type=int, default=500)
    anim_parser.add_argument("--frames", type=int, default=140)
    anim_parser.add_argument("--steps-per-frame", type=int, default=8)

    args = parser.parse_args(argv)

    if args.command == "test":
        import pytest

        return pytest.main(["-v"])
    if args.command == "validate":
        import validate

        return validate.main()
    if args.command == "compare":
        import compare

        return compare.main()
    if args.command == "benchmark":
        import benchmark

        benchmark.run_benchmarks(quick=args.quick)
        return 0
    if args.command == "plot":
        import plots

        plot_args = ["--out-dir", args.out_dir]
        if args.csv:
            plot_args.extend(["--csv", args.csv])
        return plots.main(plot_args)
    if args.command == "animate":
        import animate

        anim_args = ["--n", str(args.n), "--frames", str(args.frames), "--steps-per-frame", str(args.steps_per_frame)]
        if args.save:
            anim_args.extend(["--save", args.save])
        return animate.main(anim_args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
