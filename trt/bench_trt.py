import argparse, csv, json, statistics, subprocess, threading, time
from pathlib import Path
import torch
import tensorrt as trt

LOG = trt.Logger(trt.Logger.WARNING)
COLS = ["precision", "batch", "iters", "h2d_ms", "compute_ms", "d2h_ms", "e2e_ms_mean", "e2e_ms_p50",
        "e2e_ms_p99", "images_per_s", "avg_power_w", "power_samples", "images_per_s_per_w", "repeat"]


class Power:
    def __init__(self):
        self.w = []
        self.p = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=power.draw",
                                   "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        for line in self.p.stdout:
            try:
                self.w.append(float(line.strip()))
            except ValueError:
                pass

    def close(self):
        self.p.terminate()


def run_config(prec, batch, seconds, warmup, power, rep):
    rt = trt.Runtime(LOG)
    eng = rt.deserialize_cuda_engine(Path(f"trt/resnet50_{prec}_b{batch}.engine").read_bytes())
    ctx = eng.create_execution_context()
    ctx.set_input_shape("input", (batch, 3, 224, 224))
    x_host = torch.randn(batch, 3, 224, 224).pin_memory()
    x_dev = torch.empty(batch, 3, 224, 224, device="cuda")
    y_dev = torch.empty(batch, 1000, device="cuda")
    y_host = torch.empty(batch, 1000).pin_memory()
    ctx.set_tensor_address("input", x_dev.data_ptr())
    ctx.set_tensor_address("logits", y_dev.data_ptr())
    stream = torch.cuda.Stream()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def step():
        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            ev[0].record(stream)
            x_dev.copy_(x_host, non_blocking=True)
            ev[1].record(stream)
            ctx.execute_async_v3(stream.cuda_stream)
            ev[2].record(stream)
            y_host.copy_(y_dev, non_blocking=True)
            ev[3].record(stream)
        stream.synchronize()
        return ((time.perf_counter() - t0) * 1e3, ev[0].elapsed_time(ev[1]),
                ev[1].elapsed_time(ev[2]), ev[2].elapsed_time(ev[3]))

    for _ in range(warmup):
        step()
    time.sleep(0.5)
    i0, start, rows = len(power.w), time.perf_counter(), []
    while time.perf_counter() - start < seconds:
        rows.append(step())
    wall = time.perf_counter() - start
    w = power.w[i0:len(power.w)]
    w = w[2:] if len(w) > 4 else w
    e2e = sorted(r[0] for r in rows)
    ips = batch * len(rows) / wall
    avg_w = sum(w) / len(w) if w else float("nan")
    return [prec, batch, len(rows), statistics.fmean(r[1] for r in rows), statistics.fmean(r[2] for r in rows),
            statistics.fmean(r[3] for r in rows), statistics.fmean(e2e), e2e[len(e2e) // 2],
            e2e[min(len(e2e) - 1, int(len(e2e) * 0.99))], ips, avg_w, len(w), ips / avg_w, rep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8"])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("bench_trt"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    power = Power()
    time.sleep(3)
    idle = sum(power.w[1:]) / max(1, len(power.w) - 1)
    print(f"Idle power: {idle:.1f} W", flush=True)
    with open(args.out / "trt_benchmark.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        for prec in args.precisions:
            for b in args.batches:
                for rep in range(args.repeats):
                    row = run_config(prec, b, args.seconds, args.warmup, power, rep)
                    w.writerow(row)
                    f.flush()
                    print(f"{prec} batch {b} run {rep}: {row[9]:.1f} img/s e2e {row[6]:.2f} ms "
                          f"comp {row[4]:.2f} ms h2d {row[3]:.2f} ms {row[10]:.1f} W", flush=True)
    power.close()
    meta = {"device": torch.cuda.get_device_name(0), "tensorrt": trt.__version__, "torch": torch.__version__,
            "host_memory": "pinned", "seconds_per_run": args.seconds, "repeats": args.repeats,
            "warmup_iters": args.warmup, "idle_power_w": idle,
            "power_source": "nvidia-smi power.draw, 100 ms interval",
            "note": "each iteration synchronized; latency-bound single-request timing; random inputs; "
                    "static-batch TensorRT engines; INT8 calibrated on 500 validation images"}
    (args.out / "trt_benchmark_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
