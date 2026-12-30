"""Bounded chunk storage benchmarks and the virtual corpus replay interface."""

import json
import resource
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from base import REPORT, RUN, check, dump, note, rng, table
from engine import anatomy, build, fingerprint, integrity


def payload(data, arm):
    arrays = data["data"][arm]["arrays"]
    return {
        k: arrays[k]
        for k in (
            "background",
            "A_event",
            "C_event",
            "A_native_event",
            "artifact",
            "noise",
            "depth_background",
            "depth_event",
        )
    }


def worker(task):
    a, p, family = task
    d = build(a, p, [family])
    integrity(d, False)
    return fingerprint(d["data"][family]["arrays"])


def speed(family):
    tasks = [(a, 1, family) for a in range(16, 24)]
    records = []
    expected = None
    for mode, workers, chunk in [
        ("serial", 1, 1),
        ("serial", 1, 4),
        ("thread", 2, 1),
        ("process", 2, 2),
    ]:
        clock = time.perf_counter()
        if workers == 1:
            result = [worker(t) for t in tasks]
        else:
            ex = ThreadPoolExecutor if mode == "thread" else ProcessPoolExecutor
            with ex(max_workers=workers) as pool:
                result = list(pool.map(worker, tasks, chunksize=chunk))
        if expected is None:
            expected = result
        assert expected == result
        elapsed = time.perf_counter() - clock
        records.append(
            {
                "method": mode,
                "workers": workers,
                "chunk": chunk,
                "seconds": elapsed,
                "parents": len(tasks),
                "windows_per_second": 8 * len(tasks) / elapsed,
                "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
    return records


def io_test(family):
    path = RUN / "io"
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    data = []
    for i in range(8):
        d = build(i, 1, [family])
        integrity(d)
        data.append(payload(d, family))
    selected = ["background", "A_event", "C_event"]
    x = np.stack([np.stack([p[key] for key in selected]) for p in data])
    for dtype in [np.float64, np.float32]:
        y = x.astype(dtype)
        error = np.max(abs(y.astype(float) - x))
        mix_error = max(
            np.max(abs((y[:, 0] + y[:, k]).astype(float) - x[:, 0] - x[:, k])) for k in (1, 2)
        )
        assert error < 1e-4 and mix_error < 1e-4
        for format_ in ["npy", "npz", "compressed"]:
            folder = path / (dtype.__name__ + "-" + format_)
            folder.mkdir(exist_ok=True)
            files = []
            start = time.perf_counter()
            for i, chunk in enumerate(y):
                file = folder / str(i)
                with file.open("wb") as f:
                    if format_ == "npy":
                        np.save(f, chunk, allow_pickle=False)
                    elif format_ == "npz":
                        np.savez(f, data=chunk)
                    else:
                        np.savez_compressed(f, data=chunk)
                files.append(file)
            elapsed = time.perf_counter() - start

            def read(i, format_=format_, files=files):
                if format_ == "npy":
                    return np.load(files[i], allow_pickle=False, mmap_mode="r")
                with np.load(files[i], allow_pickle=False) as z:
                    return z["data"]

            start = time.perf_counter()
            for i in range(len(files)):
                assert np.array_equal(read(i), y[i])
            read_s = time.perf_counter() - start
            index = rng(0, 0, 90).integers(0, 8, (64, 2))
            start = time.perf_counter()
            for i, j in index:
                assert np.array_equal(read(i)[:, j], y[i, :, j])
            random_s = time.perf_counter() - start
            size = sum(f.stat().st_size for f in files)
            rows.append(
                {
                    "format": format_,
                    "dtype": dtype.__name__,
                    "parents": 8,
                    "windows": 64,
                    "bytes": size,
                    "bytes_per_parent": size / 8,
                    "bytes_per_window": size / 64,
                    "compression": y.nbytes / size,
                    "write_s": elapsed,
                    "read_s": read_s,
                    "random_64_s": random_s,
                    "cast_error_uv": error,
                    "mix_error_uv": mix_error,
                    "write_MB_s": size / elapsed / 1e6,
                }
            )
    return rows


def profile():
    check()
    start = time.perf_counter()
    family = json.loads((REPORT / "selection.json").read_text())["selected"]
    assert (REPORT / "test_metrics.json").exists()
    cold = []
    for a, p in [(25, 0), (25, 1), (25, 2), (26, 0)]:
        d = build(a, p, [family])
        clock = time.perf_counter()
        integrity(d)
        audit = time.perf_counter() - clock
        clock = time.perf_counter()
        fingerprint(d["data"][family]["arrays"])
        serialize = time.perf_counter() - clock
        cold.append(
            {"anatomy": a, "parent": p, "audit_s": audit, "digest_s": serialize, **d["time"]}
        )
    throughput = speed(family)
    io = io_test(family)
    path = REPORT / "performance.csv"
    table(path, [*cold, *throughput, *io])
    dump(
        REPORT / "profile.json",
        {
            "cold_warm": cold,
            "throughput": throughput,
            "io": io,
            "disk_free": shutil.disk_usage(RUN).free,
            "memory": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cache": str(anatomy.cache_info()),
            "note": "Warm local reads, no OS cache flushing. Three scalp components only. All payloads local.",
        },
    )
    note("5", "complete", start, [path, REPORT / "profile.json"])
    print("Throughput", throughput)


if __name__ == "__main__":
    profile()
