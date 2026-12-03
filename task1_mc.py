"""Weak-scaling Monte Carlo path-integral benchmark."""

import argparse
import concurrent.futures
import ctypes
import getpass
import hashlib
import json
import math
import multiprocessing
import os
import platform
import random
import sys
import time

try:
    import resource
except ImportError:
    resource = None


TASK = "task1_mc"
STEPS = 64
CHUNK_SIZE = 256
SMOKE_N1 = 20000
TARGET_LOW = 180.0
TARGET_HIGH = 210.0
TARGET_MID = 195.0
TRIALS = 3
PROCESS_COUNTS = (1, 2, 4, 8)
RUSAGE_SELF = resource.RUSAGE_SELF if resource is not None else 0
RUSAGE_CHILDREN = resource.RUSAGE_CHILDREN if resource is not None else 1


def _nodename():
    try:
        return os.uname().nodename
    except (AttributeError, OSError):
        return platform.node()


def _login():
    try:
        return os.getlogin()
    except (AttributeError, OSError):
        return getpass.getuser()


def _affinity_count():
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        return len(os.sched_getaffinity(0))
    except OSError:
        return None


def _host_info(nodename):
    return {
        "nodename": nodename,
        "cpu_count": os.cpu_count(),
        "affinity_count": _affinity_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def _maxrss_kib(value):
    return value / 1024.0 if sys.platform == "darwin" else float(value)


def _maxrss_kib(value):
    return value / 1024.0 if sys.platform == "darwin" else float(value)


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_rusage(who):
    empty = {
        "utime": None,
        "stime": None,
        "maxrss_kib": None,
        "nvcsw": None,
        "nivcsw": None,
    }
    if who != RUSAGE_SELF:
        return empty

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handle = kernel32.GetCurrentProcess()
    creation, exit_time, kernel_time, user_time = (
        _FileTime(),
        _FileTime(),
        _FileTime(),
        _FileTime(),
    )
    kernel32.GetProcessTimes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
        ctypes.POINTER(_FileTime),
    ]
    kernel32.GetProcessTimes.restype = ctypes.c_int
    if not kernel32.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_time),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        raise OSError(ctypes.get_last_error(), "GetProcessTimes failed")

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_uint32,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    if not psapi.GetProcessMemoryInfo(
        handle, ctypes.byref(counters), counters.cb
    ):
        raise OSError(
            ctypes.get_last_error(), "GetProcessMemoryInfo failed"
        )

    def seconds(file_time):
        ticks = (file_time.high << 32) | file_time.low
        return ticks / 10000000.0

    return {
        "utime": seconds(user_time),
        "stime": seconds(kernel_time),
        "maxrss_kib": counters.PeakWorkingSetSize / 1024.0,
        "nvcsw": None,
        "nivcsw": None,
    }


def get_rusage(who):
    if resource is None:
        if os.name == "nt":
            return _windows_rusage(who)
        raise RuntimeError("The resource module is unavailable on this platform.")
    usage = resource.getrusage(who)
    return {
        "utime": usage.ru_utime,
        "stime": usage.ru_stime,
        "maxrss_kib": _maxrss_kib(usage.ru_maxrss),
        "nvcsw": usage.ru_nvcsw,
        "nivcsw": usage.ru_nivcsw,
    }


def _usage_delta(before, after):
    delta = {}
    for key in ("utime", "stime", "maxrss_kib", "nvcsw", "nivcsw"):
        if before[key] is None or after[key] is None:
            delta[key] = None
        else:
            difference = after[key] - before[key]
            delta[key] = max(0.0, difference) if key == "maxrss_kib" else difference
    return delta


def _worker_initializer(barrier):
    barrier.wait(timeout=120)


def _warmup(_worker_id):
    return os.getpid()


def _run_worker(worker_id, samples, nodename, login):
    worker_start_ns = time.perf_counter_ns()
    before = get_rusage(RUSAGE_SELF)
    seed_text = "{}:{}:{}".format(nodename, login, worker_id)
    seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest(), 16)
    rng = random.Random(seed)
    chunk_sums = []
    chunk_squares = []
    values = []
    squares = []

    for sample_index in range(samples):
        position = 0.0
        path_squares = 0.0
        for _ in range(STEPS):
            position += rng.gauss(0.0, 1.0)
            path_squares += position * position
        value = math.exp(-path_squares / STEPS)
        values.append(value)
        squares.append(value * value)
        if len(values) == CHUNK_SIZE or sample_index + 1 == samples:
            chunk_sums.append(math.fsum(values))
            chunk_squares.append(math.fsum(squares))
            values = []
            squares = []

    partial_sum = math.fsum(chunk_sums)
    partial_squares = math.fsum(chunk_squares)
    after = get_rusage(RUSAGE_SELF)
    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "n": samples,
        "partial_sum": partial_sum,
        "partial_squares": partial_squares,
        "wall_s": (time.perf_counter_ns() - worker_start_ns) / 1e9,
        "rusage": _usage_delta(before, after),
    }


def _run_once(size_per_worker, p, kind, trial, log_path, nodename, login,
              t1_ref, p1_prior=None):
    context = multiprocessing.get_context("spawn")
    start_ns = time.perf_counter_ns()
    parent_before = get_rusage(RUSAGE_SELF)
    children_before = get_rusage(RUSAGE_CHILDREN)
    max_workers = min(p, os.cpu_count() or p)
    barrier = context.Barrier(max_workers)
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=context,
        initializer=_worker_initializer,
        initargs=(barrier,),
    )

    list(executor.map(_warmup, range(max_workers)))
    setup_end_ns = time.perf_counter_ns()

    parallel_start_ns = setup_end_ns
    try:
        futures = [
            executor.submit(
                _run_worker, worker_id, size_per_worker, nodename, login
            )
            for worker_id in range(p)
        ]
        results = [future.result() for future in futures]
        parallel_end_ns = time.perf_counter_ns()
    finally:
        executor.shutdown(wait=True)

    reduce_start_ns = parallel_end_ns
    results.sort(key=lambda result: result["worker_id"])
    total_samples = math.fsum(result["n"] for result in results)
    total_sum = math.fsum(result["partial_sum"] for result in results)
    total_squares = math.fsum(
        result["partial_squares"] for result in results
    )
    estimate = total_sum / total_samples
    if total_samples > 1:
        variance = max(
            0.0,
            (total_squares - total_sum * total_sum / total_samples)
            / (total_samples - 1),
        )
        std_error = math.sqrt(variance / total_samples)
    else:
        std_error = 0.0

    digest = hashlib.sha256()
    for result in results:
        canonical = (
            result["worker_id"],
            result["n"],
            result["partial_sum"].hex(),
        )
        digest.update((repr(canonical) + "\n").encode("utf-8"))
    digest.update(("estimate:" + estimate.hex()).encode("utf-8"))
    sha256 = digest.hexdigest()
    reduce_end_ns = time.perf_counter_ns()

    parent_after = get_rusage(RUSAGE_SELF)
    children_after = get_rusage(RUSAGE_CHILDREN)
    end_ns = time.perf_counter_ns()
    total_s = (end_ns - start_ns) / 1e9
    if kind == "trial" and p == 1 and p1_prior is not None:
        t1_ref = math.fsum(p1_prior + [total_s]) / (len(p1_prior) + 1)
    alpha_p = (
        ((setup_end_ns - start_ns) + (reduce_end_ns - reduce_start_ns))
        / 1e9
    ) / total_s
    record = {
        "task": TASK,
        "kind": kind,
        "trial": trial,
        "p": p,
        "variant": None,
        "size_per_worker": size_per_worker,
        "w_ratio": float(p),
        "parent_pid": os.getpid(),
        "worker_pids": [
            result["pid"] for result in results
        ],
        "host": _host_info(nodename),
        "t_start_ns": start_ns,
        "t_end_ns": end_ns,
        "t_setup": (setup_end_ns - start_ns) / 1e9,
        "t_parallel": (parallel_end_ns - parallel_start_ns) / 1e9,
        "t_reduce": (reduce_end_ns - reduce_start_ns) / 1e9,
        "t_total": total_s,
        "parent_rusage": _usage_delta(parent_before, parent_after),
        "children_rusage": _usage_delta(children_before, children_after),
        "worker_rusage": [
            {
                "pid": result["pid"],
                "wall_s": result["wall_s"],
                **result["rusage"],
            }
            for result in results
        ],
        "sha256": sha256,
        "alpha_p": alpha_p,
        "t1_ref": t1_ref,
        "e_weak": t1_ref / total_s if t1_ref is not None else None,
        "s_scaled": p - alpha_p * (p - 1),
        "estimate": estimate,
        "std_error": std_error,
        "n_total": int(total_samples),
    }
    _append_jsonl(log_path, record)
    return record


def _append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())


def _calibrate(log_dir, nodename, login):
    log_path = os.path.join(log_dir, TASK + ".jsonl")
    calibration_path = os.path.join(log_dir, TASK + "_calibration.json")
    size = 1000
    for iteration in range(1, 13):
        record = _run_once(
            size, 1, "calibration", iteration, log_path, nodename, login, None
        )
        elapsed = record["t_total"]
        print(
            "Calibration {}/12: N1={} Tp={:.3f}s".format(
                iteration, size, elapsed
            ),
            flush=True,
        )
        if TARGET_LOW <= elapsed <= TARGET_HIGH:
            calibration = {
                "task": TASK,
                "size_per_worker": size,
                "N1": size,
                "target_seconds": [TARGET_LOW, TARGET_HIGH],
                "measured_seconds": elapsed,
            }
            with open(calibration_path, "w", encoding="utf-8") as output:
                json.dump(calibration, output, sort_keys=True, indent=2)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            print("Calibration saved: {}".format(calibration_path), flush=True)
            return
        next_size = max(1, int(round(size * TARGET_MID / elapsed)))
        if next_size == size:
            next_size += 1 if elapsed < TARGET_LOW else -1
        size = max(1, next_size)
    raise RuntimeError(
        "Calibration did not reach the target window after 12 measurements."
    )


def _run_trials(log_dir, size_per_worker, nodename, login):
    log_path = os.path.join(log_dir, TASK + ".jsonl")
    p1_times = []
    for trial in range(1, TRIALS + 1):
        for p in PROCESS_COUNTS:
            if p == 1:
                t1_ref = None
            else:
                t1_ref = math.fsum(p1_times) / len(p1_times)
            record = _run_once(
                size_per_worker,
                p,
                "trial",
                trial,
                log_path,
                nodename,
                login,
                t1_ref,
                p1_prior=p1_times if p == 1 else None,
            )
            if p == 1:
                p1_times.append(record["t_total"])
            print(
                "Trial {}/{} p={} N1={} Tp={:.3f}s".format(
                    trial, TRIALS, p, size_per_worker, record["t_total"]
                ),
                flush=True,
            )


def _print_git_suggestion(log_dir=None):
    paths = "task1_mc.py"
    if log_dir is not None:
        paths += " " + log_dir.replace(os.sep, "/")
    print(
        'Suggested: git add {} && git commit -m "Add task1 Monte Carlo benchmark"'
        .format(paths),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("calibrate", "run"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    log_dir = os.path.join("logs", "smoke") if args.smoke else "logs"
    if args.smoke and args.command == "calibrate":
        print("Smoke mode skips calibration; use 'run --smoke'.", flush=True)
        _print_git_suggestion()
        return

    os.makedirs(log_dir, exist_ok=True)
    nodename = _nodename()
    login = _login()
    if args.command == "calibrate":
        _calibrate(log_dir, nodename, login)
        _print_git_suggestion(log_dir)
        return

    if args.smoke:
        size_per_worker = SMOKE_N1
    else:
        calibration_path = os.path.join(
            log_dir, TASK + "_calibration.json"
        )
        with open(calibration_path, "r", encoding="utf-8") as source:
            calibration = json.load(source)
        if calibration.get("task") != TASK:
            raise ValueError("Calibration file is for a different task.")
        size_per_worker = calibration.get(
            "size_per_worker", calibration.get("N1")
        )
        if not isinstance(size_per_worker, int) or size_per_worker < 1:
            raise ValueError("Calibration file has an invalid size_per_worker.")
    _run_trials(log_dir, size_per_worker, nodename, login)
    _print_git_suggestion(log_dir)


if __name__ == "__main__":
    main()
