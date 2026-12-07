#!/usr/bin/env python3
"""Preprocess the test images with the Model Zoo TF "vgg" pipeline and cache them as int8.

Replicates eval_tf_classification_models_alone.py: decode JPEG -> aspect-preserving resize
(smallest side 256, tf.rint on the new size, legacy resize_bilinear with align_corners=False)
-> central crop 224 (floor offsets) -> subtract RGB mean [123.68, 116.78, 103.94].
Then int8 = clip(round(x * 2**fixpos), -128, 127). Input fixpos comes from the compiled
xmodel (xdputil reported -1 for compiled_U280).

Run inside the vitis-ai-tensorflow container (no XRT needed):
  python cache_inputs.py --list /proj/octfpga-PG0/chiragcs/dpu_model/test_5000.txt \
      --images /data/val --out /proj/octfpga-PG0/chiragcs/dpu_model/cache5000 --fixpos -1
"""
import argparse, json, os
import numpy as np
import tensorflow as tf

MEAN = np.array([123.68, 116.78, 103.94], dtype=np.float32)


def build_graph(side=256, size=224):
    path = tf.placeholder(tf.string, shape=(), name="path")
    img = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    hw = tf.cast(tf.shape(img)[:2], tf.float32)
    scale = float(side) / tf.reduce_min(hw)
    new_hw = tf.cast(tf.rint(hw * scale), tf.int32)
    resized = tf.image.resize_bilinear(tf.expand_dims(img, 0), new_hw, align_corners=False)
    resized = tf.squeeze(resized, axis=0)
    shp = tf.shape(resized)
    oh, ow = (shp[0] - size) // 2, (shp[1] - size) // 2
    crop = resized[oh:oh + size, ow:ow + size, :]
    crop.set_shape([size, size, 3])
    return path, tf.cast(crop, tf.float32) - MEAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="lines of '<filename> <label 0..999>'")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixpos", type=int, required=True, help="input fix_point of the xmodel")
    ap.add_argument("--n", type=int, default=0, help="limit (0 = all)")
    a = ap.parse_args()

    items = [l.split() for l in open(a.list) if l.strip()]
    if a.n:
        items = items[:a.n]
    N = len(items)
    os.makedirs(a.out, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(a.out, "inputs_int8.npy"), mode="w+",
                                  dtype=np.int8, shape=(N, 224, 224, 3))
    labels = np.array([int(y) for _, y in items], dtype=np.int32)
    scale = 2.0 ** a.fixpos
    clipped = 0
    with tf.Graph().as_default():
        path, out = build_graph()
        with tf.Session() as s:
            for i, (name, _) in enumerate(items):
                x = s.run(out, {path: os.path.join(a.images, name)})
                q = np.round(x * scale)
                clipped += int(((q < -128) | (q > 127)).any())
                X[i] = np.clip(q, -128, 127).astype(np.int8)
                if (i + 1) % 500 == 0:
                    print("%d/%d" % (i + 1, N), flush=True)
    X.flush()
    np.save(os.path.join(a.out, "labels.npy"), labels)
    with open(os.path.join(a.out, "files.txt"), "w") as f:
        f.write("\n".join(n for n, _ in items) + "\n")
    json.dump({"n": N, "fixpos": a.fixpos, "images_clipped": clipped},
              open(os.path.join(a.out, "meta.json"), "w"))
    print("done: %d images, %d needed clipping -> %s" % (N, clipped, a.out))


if __name__ == "__main__":
    main()
