#!/usr/bin/env python3
"""U280 DPU sweep: throughput and request latency vs. batch N (and #threads) via VART.

Run inside the U280 container session (xrmd running, XRT 2.16.204 overlay, XLNX_VART_FIRMWARE set).
Inputs are the cached int8 tensors from cache_inputs.py, so there is NO host preprocessing in the
timed path (same convention as the V100 sweep: host-resident data, transfer + compute only).

One "request" = N images. The DPU batch dimension is 4 (4-engine DPU), so a request is split into
ceil(N/4) jobs of 4 images; N < 4 is padded to 4 (wasted work, counted as N images). All jobs of a
request are submitted asynchronously, then waited on. Latency = request submit -> last job done.
Each thread owns its own runner; Python threads only overlap if VART releases the GIL while waiting.

  python sweep_dpu.py --xmodel .../compiled_U280/resnet50_tf.xmodel --cache .../cache5000 \
      --out .../results/sweep_u280.csv
Quick check:  --batches 4 --threads 1 --repeats 1 --duration 5 --warmup 1 --out /tmp/s.csv

Each measured window's start/end (host unix time) is written to the CSV; merge_power.py joins them
with the host-side power_log.py samples.
"""
import argparse, csv, os, statistics, threading, time
import numpy as np
import vart
import xir


def worker(runner, N, X, barrier, tm, result):
    ot = runner.get_output_tensors()[0]
    B = runner.get_input_tensors()[0].dims[0]
    nchunk = (N + B - 1) // B
    outs = [np.empty(tuple(ot.dims), dtype=np.int8) for _ in range(nchunk)]
    pool = X.shape[0]
    lats, done, k = [], 0, 0
    barrier.wait()
    while time.perf_counter() < tm["stop"]:
        t0 = time.perf_counter()
        jobs = [runner.execute_async([X[(k + c) % pool]], [outs[c]]) for c in range(nchunk)]
        for j in jobs:
            runner.wait(j)
        lats.append(time.perf_counter() - t0)
        k += nchunk
        done += N
    result.append((done, lats, time.perf_counter()))


def run_window(runners, N, X, duration):
    T = len(runners)
    tm = {}

    def start():                      # runs once, when all workers are ready
        tm["t_unix"] = time.time()
        tm["p0"] = time.perf_counter()
        tm["stop"] = tm["p0"] + duration

    barrier = threading.Barrier(T, action=start)
    results = []
    ths = [threading.Thread(target=worker, args=(r, N, X, barrier, tm, results)) for r in runners]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if not results:
        raise RuntimeError("all worker threads failed; see the traceback printed above")
    elapsed = max(r[2] for r in results) - tm["p0"]
    images = sum(r[0] for r in results)
    lats = np.array([l for r in results for l in r[1]]) * 1000.0
    return {"t_start": tm["t_unix"], "t_end": tm["t_unix"] + elapsed, "images": images,
            "ips": images / elapsed, "lat_mean": float(lats.mean()),
            "lat_p50": float(np.percentile(lats, 50)), "lat_p99": float(np.percentile(lats, 99))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xmodel", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", default="1,2,4,8,16,32")
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--duration", type=float, default=10.0, help="seconds per measured window")
    ap.add_argument("--warmup", type=float, default=2.0, help="seconds of untimed warmup per config")
    ap.add_argument("--pool", type=int, default=128, help="distinct batches of cached images to cycle")
    a = ap.parse_args()
    batches = [int(v) for v in a.batches.split(",")]
    threads = [int(v) for v in a.threads.split(",")]

    g = xir.Graph.deserialize(a.xmodel)
    subs = [s for s in g.get_root_subgraph().toposort_child_subgraph()
            if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
    assert len(subs) == 1, "expected one DPU subgraph"
    runners = [vart.Runner.create_runner(subs[0], "run") for _ in range(max(threads))]
    B = runners[0].get_input_tensors()[0].dims[0]
    Xall = np.load(os.path.join(a.cache, "inputs_int8.npy"), mmap_mode="r")
    pool = min(a.pool, Xall.shape[0] // B)
    X = np.array(Xall[:pool * B]).reshape(pool, B, 224, 224, 3)
    print("DPU batch %d | %d runners | pool %d x %d images" % (B, len(runners), pool, B))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cols = ["platform", "precision", "batch", "threads", "repeat", "t_start_unix", "t_end_unix",
            "images", "throughput_ips", "lat_mean_ms", "lat_p50_ms", "lat_p99_ms"]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for N in batches:
            for T in threads:
                run_window(runners[:T], N, X, a.warmup)          # warmup, discarded
                ips = []
                for rep in range(a.repeats):
                    r = run_window(runners[:T], N, X, a.duration)
                    ips.append(r["ips"])
                    w.writerow(["U280", "int8", N, T, rep, "%.3f" % r["t_start"], "%.3f" % r["t_end"],
                                r["images"], "%.2f" % r["ips"], "%.3f" % r["lat_mean"],
                                "%.3f" % r["lat_p50"], "%.3f" % r["lat_p99"]])
                    f.flush()
                sd = statistics.stdev(ips) if len(ips) > 1 else 0.0
                print("N=%2d T=%d  %8.1f +/- %.1f img/s  | lat mean %.2f  p99 %.2f ms"
                      % (N, T, statistics.mean(ips), sd, r["lat_mean"], r["lat_p99"]), flush=True)
    print("sweep ->", a.out)


if __name__ == "__main__":
    main()
