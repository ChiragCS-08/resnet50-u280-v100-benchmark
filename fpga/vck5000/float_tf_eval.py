#!/usr/bin/env python3
import csv, json, os, time
import numpy as np
import tensorflow as tf
C = "/work/dpu_model/cache5000"
PB = "/work/dpu_model/tf_resnetv1_50_imagenet_224_224_6.97G_3.0/float/resnet_v1_50_baseline_6.96B_922.pb"
OUT = "/work/vck5000/results/float_tf_preds.csv"
X = np.load(os.path.join(C, "inputs_int8.npy"), mmap_mode="r")
labels = np.load(os.path.join(C, "labels.npy"))
files = [l.strip() for l in open(os.path.join(C, "files.txt")) if l.strip()]
scale = 2.0 ** -json.load(open(os.path.join(C, "meta.json")))["fixpos"]
g = tf.compat.v1.GraphDef(); g.ParseFromString(open(PB, "rb").read())
ph = [n for n in g.node if n.op == "Placeholder"]
assert len(ph) == 1, [n.name for n in ph]
inp, out = ph[0].name, g.node[-1].name
dims = [d.size for d in ph[0].attr["shape"].shape.dim]
B = dims[0] if dims and dims[0] > 0 else 50
print("input", inp, dims, "| output", out, g.node[-1].op, "| batch", B, "| input scale", scale)
with tf.Graph().as_default() as graph:
    tf.import_graph_def(g, name="")
    sess = tf.compat.v1.Session(graph=graph)
    N = X.shape[0]; rows = []; t0 = time.time()
    for i in range(0, N, B):
        x = np.asarray(X[i:i + B]).astype(np.float32) * scale
        y = sess.run(out + ":0", {inp + ":0": x}).reshape(len(x), -1)
        t5 = np.argsort(-y, axis=1)[:, :5]
        for j in range(len(x)):
            rows.append([files[i + j], int(labels[i + j]), int(t5[j, 0]), ""] + [int(v) for v in t5[j]])
        if (i // B) % 20 == 0:
            print("%d/%d  %.0fs" % (i, N, time.time() - t0), flush=True)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "label", "top1", "top1_conf"] + ["top5_%d" % k for k in range(5)])
    w.writerows(rows)
n = len(rows)
print("FLOAT TF: Top-1 %.2f%% Top-5 %.2f%% (n=%d) -> %s" % (
    100 * sum(r[1] == r[2] for r in rows) / n, 100 * sum(r[1] in r[4:] for r in rows) / n, n, OUT))
fl = {r[0]: r[2] for r in rows}
for p in ("dpu_int8_preds.csv", "dpu_int8_zoo_preds.csv"):
    d = {r["file"]: int(r["top1"]) for r in csv.DictReader(open("/work/vck5000/results/" + p))}
    print("agreement float-TF vs %-24s %.2f%%" % (p, 100 * sum(fl[k] == d[k] for k in fl) / len(fl)))
