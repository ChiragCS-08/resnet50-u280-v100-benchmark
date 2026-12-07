#!/usr/bin/env python3
"""Summarise a vaitrace `vart_trace.csv` (produced with `vaitrace -p --va ...`).

Each DPU run is a pair of events in the EVENTS section: a start event (second column 0) and an
end event (second column = id of its start event); the third column is the time in ms.

  python3 analyze_vart_trace.py vart_trace.csv [--images-per-run 4]

Prints the DPU run time, the gap between consecutive runs, and the single-core throughput ceiling
(images per second if the DPU were busy back-to-back). Standard library only.

Note: the gaps include everything the traced script does between runs (here: softmax, top-5 and
CSV writing in dpu_accuracy.py) and the profiler's own overhead, so they are an upper bound on
the submit/copy overhead of a tight loop such as sweep_dpu.py.
"""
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
