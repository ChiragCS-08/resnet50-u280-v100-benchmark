#!/usr/bin/env python3
"""Join sweep windows (sweep_dpu.py) with the host power log (power_log.py).

For every measured window, mean power = mean of power samples with
t_start + trim <= t <= t_end (the trim drops the first seconds, where the sensor may still lag
the load change). Then images/s/W and mJ/image per window, and mean +/- std over repeats per
(batch, threads).

  python3 merge_power.py --sweep sweep_u280.csv --power full_power.csv --out-prefix sweep_u280
Writes <prefix>_merged.csv (per window) and <prefix>_summary.csv (per batch/threads).
"""
import argparse, bisect, csv, statistics
from collections import OrderedDict


def mean_sd(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--power", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--trim", type=float, default=1.0, help="seconds dropped at window start")
    a = ap.parse_args()

    pw = [(float(r["t_unix"]), float(r["power_w"])) for r in csv.DictReader(open(a.power))]
    pw.sort()
    pt = [t for t, _ in pw]

    merged, groups = [], OrderedDict()
    for r in csv.DictReader(open(a.sweep)):
        lo = float(r["t_start_unix"]) + a.trim
        hi = float(r["t_end_unix"])
        i, j = bisect.bisect_left(pt, lo), bisect.bisect_right(pt, hi)
        samples = [p for _, p in pw[i:j]]
        row = dict(r)
        if len(samples) >= 3:
            power = statistics.mean(samples)
            ips = float(r["throughput_ips"])
            row.update(power_w="%.3f" % power, power_samples=len(samples),
                       ips_per_w="%.3f" % (ips / power), mj_per_img="%.3f" % (1000.0 * power / ips))
            groups.setdefault((int(r["batch"]), int(r["threads"])), []).append(
                (ips, power, ips / power, 1000.0 * power / ips,
                 float(r["lat_mean_ms"]), float(r["lat_p99_ms"])))
        else:
            row.update(power_w="", power_samples=len(samples), ips_per_w="", mj_per_img="")
            print("WARNING: only %d power samples for batch %s threads %s repeat %s (is the power log covering it?)"
                  % (len(samples), r["batch"], r["threads"], r["repeat"]))
        merged.append(row)

    with open(a.out_prefix + "_merged.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        w.writeheader()
        w.writerows(merged)

    cols = ["batch", "threads", "n", "ips_mean", "ips_std", "power_w_mean", "power_w_std",
            "ips_per_w_mean", "ips_per_w_std", "mj_per_img_mean", "lat_mean_ms", "lat_p99_ms"]
    with open(a.out_prefix + "_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        print("%5s %3s %9s %7s %8s %9s %9s %8s" % ("batch", "thr", "img/s", "+/-", "W", "img/s/W", "mJ/img", "p99 ms"))
        for (b, t), v in groups.items():
            ips, ips_sd = mean_sd([x[0] for x in v])
            pwr, pwr_sd = mean_sd([x[1] for x in v])
            eff, eff_sd = mean_sd([x[2] for x in v])
            mj = statistics.mean(x[3] for x in v)
            lat = statistics.mean(x[4] for x in v)
            p99 = statistics.mean(x[5] for x in v)
            w.writerow([b, t, len(v), "%.2f" % ips, "%.2f" % ips_sd, "%.3f" % pwr, "%.3f" % pwr_sd,
                        "%.3f" % eff, "%.3f" % eff_sd, "%.3f" % mj, "%.3f" % lat, "%.3f" % p99])
            print("%5d %3d %9.1f %7.1f %8.2f %9.2f %9.2f %8.2f" % (b, t, ips, ips_sd, pwr, eff, mj, p99))
    print("->", a.out_prefix + "_merged.csv", a.out_prefix + "_summary.csv")


if __name__ == "__main__":
    main()
