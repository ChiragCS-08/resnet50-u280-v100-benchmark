#!/usr/bin/env python3
import argparse
import statistics as st


def read_events(path):
    ev, seen = [], False
    for line in open(path):
        line = line.strip()
        if line == "EVENTS":
            seen = True
            continue
        if seen and line:
            f = line.split(",")
            ev.append((int(f[0]), int(f[1]), float(f[2])))
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--images-per-run", type=int, default=4)
    a = ap.parse_args()

    ev = read_events(a.trace)
    starts = {i: t for i, ref, t in ev if ref == 0}
    runs = sorted((starts[ref], t) for i, ref, t in ev if ref != 0 and ref in starts)
    dur = [e - s for s, e in runs]
    gap = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    span = runs[-1][1] - runs[0][0]
    n = len(runs)
    print("events: %d | DPU runs: %d (images per run: %d)" % (len(ev), n, a.images_per_run))
    print("DPU run time ms : mean %.3f  sd %.3f  min %.3f  max %.3f" % (st.mean(dur), st.stdev(dur), min(dur), max(dur)))
    print("gap between runs ms: mean %.3f  sd %.3f  min %.3f  max %.3f" % (st.mean(gap), st.stdev(gap), min(gap), max(gap)))
    print("span %.1f ms | DPU busy %.1f%% of span | traced throughput %.1f img/s"
          % (span, 100 * sum(dur) / span, 1000.0 * n * a.images_per_run / span))
    print("single-core ceiling at the mean DPU run time: %.1f img/s" % (1000.0 * a.images_per_run / st.mean(dur)))


if __name__ == "__main__":
    main()
