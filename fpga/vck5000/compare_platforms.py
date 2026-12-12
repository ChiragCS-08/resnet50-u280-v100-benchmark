#!/usr/bin/env python3
import csv, statistics as st
from collections import OrderedDict
R = "/work/"
rows = []

def v100(path, label_fn):
    g = OrderedDict()
    for r in csv.DictReader(open(path)):
        g.setdefault((label_fn(r), int(r["batch"])), []).append(r)
    for (lab, b), rs in g.items():
        m = lambda k: st.mean(float(x[k]) for x in rs)
        ips, w = m("images_per_s"), m("avg_power_w")
        rows.append((lab, b, ips, w, ips / w, 1000 * w / ips, m("e2e_ms_mean"), m("e2e_ms_p99")))

v100(R + "v100_run/bench_full/gpu_benchmark.csv", lambda r: "V100 PyTorch FP32")
v100(R + "v100_run/bench_trt/trt_benchmark.csv", lambda r: "V100 TensorRT " + r["precision"].upper())

def dpu(path, label):
    for r in csv.DictReader(open(path)):
        rows.append((label % int(r["threads"]), int(r["batch"]), float(r["ips_mean"]),
                     float(r["power_w_mean"]), float(r["ips_per_w_mean"]),
                     float(r["mj_per_img_mean"]), float(r["lat_mean_ms"]), float(r["lat_p99_ms"])))

dpu(R + "dpu_model/results/sweep_u280_summary.csv", "U280 DPU INT8 T=%d")
dpu(R + "vck5000/results/sweep_vck5000_summary.csv", "VCK5000 DPU INT8 T=%d")

rows.sort(key=lambda x: (x[0], x[1]))
out = R + "vck5000/results/comparison.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["platform", "batch", "img_s", "power_w", "img_s_per_w", "mj_per_img", "lat_mean_ms", "lat_p99_ms"])
    w.writerows([(p, b, "%.1f" % i, "%.1f" % pw, "%.2f" % e, "%.1f" % mj, "%.2f" % lm, "%.2f" % l99)
                 for p, b, i, pw, e, mj, lm, l99 in rows])
cur = None
for p, b, i, pw, e, mj, lm, l99 in rows:
    if p != cur:
        cur = p; print("\n%s\n batch    img/s      W  img/s/W  mJ/img  lat_ms  p99_ms" % p)
    print("%6d %8.1f %6.1f %8.2f %7.1f %7.2f %7.2f" % (b, i, pw, e, mj, lm, l99))
print("\n->", out)
