import argparse
import csv
import os
import statistics
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import CSV_PATH, STRONG_N, THREADS


def load_medians(csv_path):
    grouped = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (row["experiment"], row["backend"], int(row["n"]), int(row["threads"]))
            grouped.setdefault(key, []).append(float(row["seconds"]))
    return {key: statistics.median(vals) for key, vals in grouped.items()}


def plot_time_vs_n(medians, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    series = [
        ("baseline", "python", 1, "Pure Python", "o-"),
        ("baseline", "numpy", 1, "NumPy (500-row blocks)", "s-"),
        ("baseline", "numba_serial", 1, "Numba Serial (@njit)", "^-"),
        ("strong", "numba_parallel", max(THREADS), f"Numba Parallel ({max(THREADS)} threads)", "D-"),
    ]
    all_ns = sorted({n for (_, _, n, _) in medians.keys() if n in STRONG_N})
    for exp, backend, threads, label, marker in series:
        xs = []
        ys = []
        for n in all_ns:
            key = (exp, backend, n, threads)
            if key in medians:
                xs.append(n)
                ys.append(medians[key])
        if xs:
            ax.plot(xs, ys, marker, linewidth=2, markersize=6, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(all_ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Particle Count (N)")
    ax.set_ylabel("Median Force Evaluation Time (s)")
    ax.set_title("Execution Time vs Particle Count (Log Scale)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "time_vs_n.png"))
    plt.close(fig)


def plot_speedup(medians, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for n in STRONG_N:
        serial_key = ("baseline", "numba_serial", n, 1)
        if serial_key not in medians:
            continue
        t_serial = medians[serial_key]
        xs = []
        ys = []
        for p in THREADS:
            par_key = ("strong", "numba_parallel", n, p)
            if par_key in medians:
                xs.append(p)
                ys.append(t_serial / medians[par_key])
        if xs:
            ax.plot(xs, ys, "o-", linewidth=2, markersize=6, label=f"N = {n}")

    ax.plot(THREADS, THREADS, "k--", linewidth=1.5, label="Ideal (y = p)")
    ax.set_xticks(THREADS)
    ax.set_xlabel("Threads (p)")
    ax.set_ylabel("Speedup = T(numba_serial) / T(parallel, p)")
    ax.set_title("Strong Scaling Speedup vs Threads")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "speedup.png"))
    plt.close(fig)


def plot_efficiency(medians, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    max_eff = 1.0
    for n in STRONG_N:
        serial_key = ("baseline", "numba_serial", n, 1)
        if serial_key not in medians:
            continue
        t_serial = medians[serial_key]
        xs = []
        ys = []
        for p in THREADS:
            par_key = ("strong", "numba_parallel", n, p)
            if par_key in medians:
                speedup = t_serial / medians[par_key]
                eff = speedup / p
                max_eff = max(max_eff, eff)
                xs.append(p)
                ys.append(eff)
        if xs:
            ax.plot(xs, ys, "o-", linewidth=2, markersize=6, label=f"N = {n}")

    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.5, label="Ideal (1.0)")
    ax.set_xticks(THREADS)
    ax.set_ylim(0, max(1.15, max_eff * 1.1))
    ax.set_xlabel("Threads (p)")
    ax.set_ylabel("Parallel Efficiency = Speedup / p")
    ax.set_title("Parallel Efficiency vs Threads")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "efficiency.png"))
    plt.close(fig)


def plot_weak_scaling(medians, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    weak_entries = sorted(
        [(p, n, t) for (exp, backend, n, p), t in medians.items() if exp == "weak" and backend == "numba_parallel"]
    )
    if not weak_entries:
        plt.close(fig)
        return
    t_base = weak_entries[0][2]
    xs = [p for p, _, _ in weak_entries]
    ys = [t_base / t for _, _, t in weak_entries]
    ns = [n for _, n, _ in weak_entries]

    ax.plot(xs, ys, "o-", linewidth=2, markersize=7, color="#2563eb", label="Numba Parallel")
    for p, eff, n in zip(xs, ys, ns):
        offset = (0, 10) if eff >= 1.0 else (0, -24)
        ax.annotate(f"N={n}\n({eff:.2f})", (p, eff), textcoords="offset points", xytext=offset, ha="center", fontsize=8)
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.5, label="Ideal (1.0)")
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("Threads (p)")
    ax.set_ylabel("Weak-Scaling Efficiency = T(1, 4000) / T(p, Np)")
    ax.set_title("Weak-Scaling Efficiency (Constant Work per Thread)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "weak_scaling.png"))
    plt.close(fig)


def print_summary(medians):
    print("Strong scaling summary (median seconds, speedup, efficiency):")
    for n in STRONG_N:
        t_ser = medians.get(("baseline", "numba_serial", n, 1))
        if t_ser is None:
            continue
        for p in THREADS:
            t_par = medians.get(("strong", "numba_parallel", n, p))
            if t_par is not None:
                sp = t_ser / t_par
                eff = sp / p
                print(f"  N={n:5d} | T={p} | serial={t_ser:.6f}s | par={t_par:.6f}s | speedup={sp:.2f}x | eff={eff:.3f}")
    weak_entries = sorted(
        [(p, n, t) for (exp, backend, n, p), t in medians.items() if exp == "weak" and backend == "numba_parallel"]
    )
    if weak_entries:
        print("Weak scaling summary:")
        t_base = weak_entries[0][2]
        for p, n, t in weak_entries:
            print(f"  N={n:5d} | T={p} | time={t:.6f}s | weak_eff={t_base / t:.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=CSV_PATH)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    medians = load_medians(args.csv)
    plot_time_vs_n(medians, args.out_dir)
    plot_speedup(medians, args.out_dir)
    plot_efficiency(medians, args.out_dir)
    plot_weak_scaling(medians, args.out_dir)
    print_summary(medians)
    print(f"Saved plots to {args.out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
