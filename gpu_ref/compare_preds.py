#!/usr/bin/env python3
"""Per-image agreement of TensorRT predictions vs the PyTorch FP32 reference.

Usage:
  python compare_preds.py --ref results_5000/fp32_predictions.csv \
      --trt trt_acc/trt_fp32_predictions.csv trt_acc/trt_fp16_predictions.csv \
            trt_acc/trt_int8_predictions.csv trt_acc/trt_int8fp16_predictions.csv
"""
import argparse, csv, os, statistics


def load_ref(path):
    d = {}
    for r in csv.DictReader(open(path)):
        top5 = [int(r[f"top{i}_idx"]) for i in range(1, 6)]
        d[r["filename"]] = (int(r["label"]), top5, float(r["top1_prob"]))
    return d


def load_trt(path):
    d = {}
    for r in csv.DictReader(open(path)):
        top5 = [int(r[f"top5_{i}"]) for i in range(5)]
        d[r["file"]] = (int(r["label"]), top5, float(r["top1_conf"]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--trt", nargs="+", required=True)
    a = ap.parse_args()
    ref = load_ref(a.ref)
    print(f"{'file':34} {'n':>5} {'top1 agree':>11} {'top5-set agree':>15} "
          f"{'ref ok/trt wrong':>17} {'ref wrong/trt ok':>17} {'mean |dp| (same top1)':>22}")
    for p in a.trt:
        t = load_trt(p)
        common = sorted(set(ref) & set(t))
        agree1 = agree5 = lost = gained = 0
        dp = []
        for f in common:
            y, r5, rp = ref[f]
            _, t5, tp = t[f]
            agree1 += r5[0] == t5[0]
            agree5 += set(r5) == set(t5)
            r_ok, t_ok = r5[0] == y, t5[0] == y
            lost += r_ok and not t_ok
            gained += (not r_ok) and t_ok
            if r5[0] == t5[0]:
                dp.append(abs(rp - tp))
        n = len(common)
        print(f"{os.path.basename(p):34} {n:5d} {100*agree1/n:10.2f}% {100*agree5/n:14.2f}% "
              f"{lost:17d} {gained:17d} {statistics.mean(dp):22.5f}")


if __name__ == "__main__":
    main()
