#!/usr/bin/env python3
"""Log VCK5000 Total Power by reading the sysfs hwmon file directly (no xbutil process).
Output CSV has the same header as an existing power_log.py file; only t_unix and power_w are filled."""
import argparse, csv, glob, statistics, time

def find_sensor(bdf):
    base = "/sys/bus/pci/devices/%s/hwmon" % bdf
    for d in sorted(glob.glob(base + "/hwmon*")):
        try:
            if open(d + "/power1_label").read().strip() == "Total Power":
                return d + "/power1_input"
        except OSError:
            pass
    raise SystemExit("no 'Total Power' sensor under " + base)

ap = argparse.ArgumentParser()
ap.add_argument("--bdf", default="0000:0d:00.1")
ap.add_argument("--interval", type=float, default=0.1)
ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = until Ctrl+C")
ap.add_argument("--out", required=True)
ap.add_argument("--header-from", default="/work/vck5000/results/idle_power.csv")
a = ap.parse_args()

hdr = open(a.header_from).readline().strip().split(",")
try:
    it, ip = hdr.index("t_unix"), hdr.index("power_w")
except ValueError:
    raise SystemExit("unexpected header in %s: %s" % (a.header_from, hdr))
path = find_sensor(a.bdf)
rows, start = [], time.time()
try:
    while True:
        t0 = time.time()
        v = float(open(path).read().strip())
        t1 = time.time()
        row = [""] * len(hdr); row[it] = (t0 + t1) / 2; row[ip] = v
        rows.append(row)
        if a.duration and t1 - start >= a.duration:
            break
        time.sleep(max(0.0, a.interval - (time.time() - t0)))
except KeyboardInterrupt:
    pass
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
p = [r[ip] for r in rows]; span = rows[-1][it] - rows[0][it] if len(rows) > 1 else 0
print("samples: %d over %.1f s (%.2f Hz achieved)" % (len(rows), span, len(rows) / span if span else 0))
print("distinct power values: %d | min %.2f  mean %.2f  max %.2f W" % (len(set(p)), min(p), statistics.mean(p), max(p)))
print("sensor:", path, "| log ->", a.out)
