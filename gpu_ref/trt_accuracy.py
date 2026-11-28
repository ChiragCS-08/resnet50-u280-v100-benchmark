#!/usr/bin/env python3
"""TensorRT accuracy on the V100: builds ResNet-50 engines and scores Top-1/Top-5.

Uses the same torchvision IMAGENET1K_V1 weights, the same preprocessing and the same
5,000-image list as the FP32 PyTorch reference. INT8 calibration uses images that are
NOT in the test list.

Usage (smoke test first):
  python trt_accuracy.py --images /proj/octfpga-PG0/validation --labels labels.csv \
      --synsets synsets.txt --list results_5000/image_list.txt \
      --precisions fp32 fp16 --limit 100 --out trt_acc_test
Full run:
  python trt_accuracy.py ... --precisions fp32 fp16 int8 int8fp16 --out trt_acc
"""
import argparse, csv, json, os, random, time
import torch, torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import tensorrt as trt

B = 32  # static engine batch size
LOG = trt.Logger(trt.Logger.WARNING)
TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class Imgs(Dataset):
    def __init__(self, root, items):
        self.root, self.items = root, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, y = self.items[i]
        return TF(Image.open(os.path.join(self.root, name)).convert("RGB")), y, name


def load_labels(labels_csv, synsets):
    wn = [w.strip() for w in open(synsets) if w.strip()]
    cls = {w: i for i, w in enumerate(wn)}
    return {r[0]: cls[r[1]] for r in csv.reader(open(labels_csv)) if r}


def export_onnx(path):
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1).eval()
    x = torch.randn(B, 3, 224, 224)
    kw = dict(opset_version=13, input_names=["input"], output_names=["logits"])
    try:
        torch.onnx.export(m, x, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(m, x, path, **kw)


class Calib(trt.IInt8EntropyCalibrator2):
    def __init__(self, loader, cache):
        super().__init__()
        self.it, self.cache, self.buf = iter(loader), cache, None

    def get_batch_size(self):
        return B

    def get_batch(self, names):
        try:
            x, _, _ = next(self.it)
        except StopIteration:
            return None
        self.buf = x.cuda().contiguous()
        return [int(self.buf.data_ptr())]

    def read_calibration_cache(self):
        return open(self.cache, "rb").read() if os.path.exists(self.cache) else None

    def write_calibration_cache(self, c):
        open(self.cache, "wb").write(c)


def build_plan(onnx_path, prec, calib_loader, cache):
    builder = trt.Builder(LOG)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    net = builder.create_network(flags)
    parser = trt.OnnxParser(net, LOG)
    if not parser.parse(open(onnx_path, "rb").read()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if prec in ("fp16", "int8fp16"):
        cfg.set_flag(trt.BuilderFlag.FP16)
    if prec.startswith("int8"):
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = Calib(calib_loader, cache)
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError(f"engine build failed for {prec}")
    return bytes(plan)


@torch.no_grad()
def evaluate(plan, loader, csv_path):
    eng = trt.Runtime(LOG).deserialize_cuda_engine(plan)
    ctx = eng.create_execution_context()
    t_in, t_out = eng.get_tensor_name(0), eng.get_tensor_name(1)
    d_out = torch.empty(B, 1000, device="cuda")
    ctx.set_tensor_address(t_out, d_out.data_ptr())
    t1 = t5 = n = 0
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "top1", "top1_conf"] + [f"top5_{i}" for i in range(5)])
        for x, y, names in loader:
            k = x.shape[0]
            if k < B:
                x = torch.cat([x, x.new_zeros(B - k, *x.shape[1:])])
            d_in = x.cuda().contiguous()
            ctx.set_tensor_address(t_in, d_in.data_ptr())
            s = torch.cuda.current_stream()
            ctx.execute_async_v3(s.cuda_stream)
            s.synchronize()
            conf, idx = torch.softmax(d_out[:k], 1).topk(5, 1)
            conf, idx = conf.cpu(), idx.cpu()
            for j in range(k):
                w.writerow([names[j], int(y[j]), int(idx[j, 0]), f"{conf[j, 0]:.5f}"] + idx[j].tolist())
            t1 += (idx[:, 0] == y).sum().item()
            t5 += (idx == y[:, None]).any(1).sum().item()
            n += k
    return t1 / n, t5 / n, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True, help="csv: filename,wnid")
    ap.add_argument("--synsets", required=True)
    ap.add_argument("--list", required=True, help="the 5,000-image test list")
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8", "int8fp16"],
                    choices=["fp32", "fp16", "int8", "int8fp16"])
    ap.add_argument("--calib-n", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="use only first N test images (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="trt_acc")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lab = load_labels(a.labels, a.synsets)
    test = [os.path.basename(l.split(",")[0].strip()) for l in open(a.list) if l.strip()]
    if a.limit:
        test = test[:a.limit]
    test_items = [(f, lab[f]) for f in test]
    rest = sorted(set(lab) - set(test))
    calib = random.Random(0).sample(rest, a.calib_n)
    calib_items = [(f, lab[f]) for f in calib]
    print(f"test={len(test_items)}  calib={len(calib_items)} (disjoint from test)")

    test_dl = DataLoader(Imgs(a.images, test_items), batch_size=B, num_workers=a.workers)
    onnx_path = os.path.join(a.out, "resnet50_b32.onnx")
    if not os.path.exists(onnx_path):
        export_onnx(onnx_path)

    res = {}
    for prec in a.precisions:
        plan_path = os.path.join(a.out, f"resnet50_{prec}.plan")
        if os.path.exists(plan_path):
            plan = open(plan_path, "rb").read()
        else:
            t0 = time.time()
            cdl = DataLoader(Imgs(a.images, calib_items), batch_size=B, num_workers=a.workers, drop_last=True)
            plan = build_plan(onnx_path, prec, cdl, os.path.join(a.out, f"calib_{prec}.cache"))
            open(plan_path, "wb").write(plan)
            print(f"[{prec}] built in {time.time()-t0:.0f}s")
        t1, t5, n = evaluate(plan, test_dl, os.path.join(a.out, f"trt_{prec}_predictions.csv"))
        res[prec] = {"top1": t1, "top5": t5, "images": n}
        print(f"[{prec}] Top-1 {100*t1:.2f}%  Top-5 {100*t5:.2f}%  (n={n})")

    meta = {"tensorrt": trt.__version__, "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "batch": B, "calib_images": a.calib_n,
            "weights": "torchvision ResNet50_Weights.IMAGENET1K_V1", "results": res}
    json.dump(meta, open(os.path.join(a.out, "trt_accuracy_summary.json"), "w"), indent=2)
    if "fp32" in res:
        for p, r in res.items():
            if p != "fp32":
                print(f"{p} vs TRT-FP32: dTop-1 {100*(r['top1']-res['fp32']['top1']):+.2f}  "
                      f"dTop-5 {100*(r['top5']-res['fp32']['top5']):+.2f}")


if __name__ == "__main__":
    main()
