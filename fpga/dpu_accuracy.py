#!/usr/bin/env python3
"""DPU accuracy run: cached int8 inputs -> VART -> Top-1/Top-5 + per-image CSV.

Run inside the U280 container session (xrmd running, XRT 2.16.204 overlay, XLNX_VART_FIRMWARE set):
  python dpu_accuracy.py --xmodel .../compiled_U280/resnet50_tf.xmodel \
      --cache .../cache5000 --out results/dpu_int8_preds.csv

CSV columns match the V100 prediction files: file,label,top1,top1_conf,top5_0..top5_4
"""
import argparse, csv, json, os, time
import numpy as np
import vart
import xir


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xmodel", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="limit (0 = all)")
    a = ap.parse_args()

    X = np.load(os.path.join(a.cache, "inputs_int8.npy"), mmap_mode="r")
    labels = np.load(os.path.join(a.cache, "labels.npy"))
    files = [l.strip() for l in open(os.path.join(a.cache, "files.txt")) if l.strip()]
    meta = json.load(open(os.path.join(a.cache, "meta.json")))
    N = a.n or X.shape[0]

    g = xir.Graph.deserialize(a.xmodel)
    subs = [s for s in g.get_root_subgraph().toposort_child_subgraph()
            if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
    assert len(subs) == 1, "expected exactly one DPU subgraph, got %d" % len(subs)
    runner = vart.Runner.create_runner(subs[0], "run")
    it, ot = runner.get_input_tensors()[0], runner.get_output_tensors()[0]
    in_fp, out_fp = it.get_attr("fix_point"), ot.get_attr("fix_point")
    B = it.dims[0]
    print("input dims", it.dims, "fix_point", in_fp, "| output dims", ot.dims, "fix_point", out_fp)
    assert in_fp == meta["fixpos"], \
        "cache was built with fixpos %d but the model expects %d: rebuild the cache" % (meta["fixpos"], in_fp)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out_scale = 2.0 ** (-out_fp)
    t1 = t5 = 0
    dpu_s = 0.0
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "top1", "top1_conf"] + ["top5_%d" % i for i in range(5)])
        for i in range(0, N, B):
            n = min(B, N - i)
            x = np.zeros((B, 224, 224, 3), dtype=np.int8)   # pad last batch up to the DPU batch
            x[:n] = X[i:i + n]
            y = np.empty(tuple(ot.dims), dtype=np.int8)
            t0 = time.perf_counter()
            runner.wait(runner.execute_async([x], [y]))
            dpu_s += time.perf_counter() - t0
            logits = y[:n].astype(np.float32).reshape(n, -1) * out_scale
            p = softmax(logits)
            top5 = np.argsort(-logits, axis=1)[:, :5]
            for k in range(n):
                lab = int(labels[i + k])
                t1 += int(top5[k, 0] == lab)
                t5 += int(lab in top5[k])
                w.writerow([files[i + k], lab, int(top5[k, 0]), "%.5f" % p[k, top5[k, 0]]] + top5[k].tolist())
    print("DPU INT8 : Top-1 %.2f%%  Top-5 %.2f%%  (n=%d)" % (100.0 * t1 / N, 100.0 * t5 / N, N))
    print("DPU submit+wait time %.2f s (%.2f ms per image, batch %d, 1 thread, cached inputs)"
          % (dpu_s, 1000.0 * dpu_s / N, B))
    print("predictions ->", a.out)


if __name__ == "__main__":
    main()
