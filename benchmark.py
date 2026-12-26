import os

os.environ["NUMBA_NUM_THREADS"] = str(max(8, os.cpu_count() or 8))

import argparse
import csv
import ctypes
import math
import platform
import sys
import time
import winreg
import matplotlib
import numba
import numpy as np
import pytest
from common import get_backend, make_particles
from config import CSV_HEADER, CSV_PATH, EPS, G, REPEATS, STRONG_N, THREADS, WEAK_N0

QUICK_CSV_PATH = "results/results_quick.csv"
SYSTEM_PATH = "results/system.txt"
PYTHON_MAX_N = 4000
ECORE_MASK = 0xFF0
COOLDOWN_SECONDS = 30


def pin_process_to_ecores():
    if os.name != "nt":
        return None, None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    kernel32.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.GetProcessAffinityMask.restype = ctypes.c_int
    kernel32.GetCurrentProcessorNumber.restype = ctypes.c_uint32

    proc = kernel32.GetCurrentProcess()
    if not kernel32.SetProcessAffinityMask(proc, ECORE_MASK):
        raise ctypes.WinError(ctypes.get_last_error())

    proc_mask = ctypes.c_size_t(0)
    sys_mask = ctypes.c_size_t(0)
    if not kernel32.GetProcessAffinityMask(proc, ctypes.byref(proc_mask), ctypes.byref(sys_mask)):
        raise ctypes.WinError(ctypes.get_last_error())
    if proc_mask.value != ECORE_MASK:
        raise RuntimeError(f"Expected process affinity mask 0x{ECORE_MASK:x}, got 0x{proc_mask.value:x}")

    cur_cpu = int(kernel32.GetCurrentProcessorNumber())
    if cur_cpu not in range(4, 12):
        raise RuntimeError(f"Expected CPU in 4..11, got CPU {cur_cpu}")
    return proc_mask.value, cur_cpu


def get_current_cpu():
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcessorNumber.restype = ctypes.c_uint32
    return int(kernel32.GetCurrentProcessorNumber())


def get_cpu_name():
    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return name.strip()
    except OSError:
        return platform.processor() or "Unknown"


def get_physical_cores():
    if os.name != "nt":
        return os.cpu_count()

    class LogicalProcInfo(ctypes.Structure):
        _fields_ = [
            ("ProcessorMask", ctypes.c_size_t),
            ("Relationship", ctypes.c_int),
            ("Pad", ctypes.c_int),
            ("Reserved1", ctypes.c_size_t),
            ("Reserved2", ctypes.c_size_t),
        ]

    size = ctypes.c_uint32(0)
    ctypes.windll.kernel32.GetLogicalProcessorInformation(None, ctypes.byref(size))
    count = size.value // ctypes.sizeof(LogicalProcInfo)
    if count == 0:
        return os.cpu_count()
    buf = (LogicalProcInfo * count)()
    ok = ctypes.windll.kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(size))
    if not ok:
        return os.cpu_count()
    return sum(1 for item in buf if item.Relationship == 0)


def get_ram_gb():
    if os.name != "nt":
        return None

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("sullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = MemoryStatusEx(dwLength=ctypes.sizeof(MemoryStatusEx))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullTotalPhys / (1024 ** 3)


def write_system_info(path, proc_mask, cur_cpu):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ram_gb = get_ram_gb()
    ram_str = f"{ram_gb:.2f} GiB" if ram_gb is not None else "Unknown"
    mask_str = f"0x{proc_mask:x} (CPUs 4-11)" if proc_mask is not None else "Unpinned"
    lines = [
        f"OS: {platform.platform()}",
        f"CPU: {get_cpu_name()}",
        f"Physical cores: {get_physical_cores()}",
        f"Logical cores: {os.cpu_count()}",
        f"RAM: {ram_str}",
        f"Python: {sys.version.split()[0]}",
        f"NumPy: {np.__version__}",
        f"Numba: {numba.__version__}",
        f"Matplotlib: {matplotlib.__version__}",
        f"Pytest: {pytest.__version__}",
        f"Numba threading layer: {numba.threading_layer()}",
        f"NUMBA_NUM_THREADS: {os.environ.get('NUMBA_NUM_THREADS')}",
        f"Process affinity mask: {mask_str}",
        f"Verified active CPU: {cur_cpu}",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def warmup_backends(backends):
    pos, _, mass = make_particles(64)
    for name in ("python", "numpy", "numba_serial"):
        backends[name](pos, mass, G, EPS)
    for threads in THREADS:
        numba.set_num_threads(threads)
        backends["numba_parallel"](pos, mass, G, EPS)


def measure_runs(fn, pos, mass, repeats, warm_call=True):
    if warm_call:
        fn(pos, mass, G, EPS)
    timings = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(pos, mass, G, EPS)
        t1 = time.perf_counter()
        timings.append(t1 - t0)
    return timings


def record_case(rows, experiment, backend, n, threads, fn, repeats, cooldown=0, warm_call=True):
    if cooldown > 0:
        time.sleep(cooldown)
    if backend == "numba_parallel":
        numba.set_num_threads(threads)
    pos, _, mass = make_particles(n)
    timings = measure_runs(fn, pos, mass, repeats, warm_call=warm_call)
    for run_idx, elapsed in enumerate(timings, start=1):
        rows.append([experiment, backend, n, threads, run_idx, f"{elapsed:.9f}"])
    cpu_after = get_current_cpu()
    if cpu_after is not None and cpu_after not in range(4, 12):
        raise RuntimeError(f"Thread escaped E-core mask onto CPU {cpu_after}")
    print(
        f"{experiment:8s} | {backend:14s} | N={n:5d} | T={threads} | cpu={cpu_after} | "
        f"median={sorted(timings)[len(timings)//2]:.6f}s",
        flush=True,
    )


def run_benchmarks(quick=False):
    proc_mask, cur_cpu = pin_process_to_ecores()
    print(f"Verified process affinity mask: 0x{proc_mask:x} (CPUs 4-11), current CPU={cur_cpu}", flush=True)
    backends = {
        name: get_backend(name)
        for name in ("python", "numpy", "numba_serial", "numba_parallel")
    }
    warmup_backends(backends)

    if quick:
        python_sizes = [200, 400]
        fast_sizes = [200, 400, 800]
        weak_n0 = 400
        repeats = 2
        cooldown = 0
        csv_path = QUICK_CSV_PATH
    else:
        python_sizes = [n for n in STRONG_N if n <= PYTHON_MAX_N]
        fast_sizes = STRONG_N
        weak_n0 = WEAK_N0
        repeats = REPEATS
        cooldown = COOLDOWN_SECONDS
        csv_path = CSV_PATH

    write_system_info(SYSTEM_PATH, proc_mask, cur_cpu)
    rows = []

    for n in fast_sizes:
        record_case(rows, "baseline", "numba_serial", n, 1, backends["numba_serial"], repeats, cooldown=cooldown)

    for n in fast_sizes:
        for threads in THREADS:
            record_case(rows, "strong", "numba_parallel", n, threads, backends["numba_parallel"], repeats, cooldown=cooldown)

    for threads in THREADS:
        n_weak = round(weak_n0 * math.sqrt(threads))
        record_case(rows, "weak", "numba_parallel", n_weak, threads, backends["numba_parallel"], repeats, cooldown=cooldown)

    for n in fast_sizes:
        record_case(rows, "baseline", "numpy", n, 1, backends["numpy"], repeats, cooldown=cooldown)

    for n in python_sizes:
        record_case(rows, "baseline", "python", n, 1, backends["python"], repeats, cooldown=cooldown, warm_call=False)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {csv_path} and system info to {SYSTEM_PATH}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    run_benchmarks(quick=args.quick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
