#!/usr/bin/env python3
import argparse, csv, re, subprocess, sys, time

XBUTIL = "/opt/xilinx/xrt/bin/xbutil"
RE_POWER = re.compile(r"^\s*Power\s*:\s*([0-9.]+)\s*Watts", re.M)
RE_RAIL = lambda name: re.compile(r"^\s*%s\s*:\s*([0-9.]+)\s*V\s+([0-9.]+)\s*A" % re.escape(name), re.M)
RE_12AUX = RE_RAIL("12 Volts Auxillary")
RE_12PCI = RE_RAIL("12 Volts PCI Express")


def read(bdf):
    t0 = time.time()
    out = subprocess.run([XBUTIL, "examine", "-d", bdf, "-r", "electrical"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, timeout=10).stdout
    t1 = time.time()
    m = RE_POWER.search(out)
    if not m:
        raise RuntimeError("could not parse power from xbutil output:\n" + out[:500])
    aux, pci = RE_12AUX.search(out), RE_12PCI.search(out)
    row = [(t0 + t1) / 2, float(m.group(1))]
    for r in (aux, pci):
        row += [float(r.group(1)), float(r.group(2))] if r else ["", ""]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdf", default="0000:37:00.1")
    ap.add_argument("--interval", type=float, default=0.25, help="target seconds between samples")
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = until Ctrl+C")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = []
    start = time.time()
    try:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_unix", "power_w", "v12aux", "i12aux", "v12pci", "i12pci"])
            while a.duration <= 0 or time.time() - start < a.duration:
                t = time.time()
                row = read(a.bdf)
                rows.append(row)
                w.writerow(["%.3f" % row[0]] + row[1:])
                f.flush()
                time.sleep(max(0.0, a.interval - (time.time() - t)))
    except KeyboardInterrupt:
        pass
    if len(rows) > 1:
        span = rows[-1][0] - rows[0][0]
        p = [r[1] for r in rows]
        print("samples: %d over %.1f s (%.2f Hz achieved)" % (len(rows), span, (len(rows) - 1) / span))
        print("distinct power values: %d | min %.2f  mean %.2f  max %.2f W"
              % (len(set(p)), min(p), sum(p) / len(p), max(p)))
    print("log ->", a.out)


if __name__ == "__main__":
    sys.exit(main())
