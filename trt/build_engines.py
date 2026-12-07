import argparse, sys, time
from pathlib import Path
import torch
import tensorrt as trt
from PIL import Image
from torchvision import models

LOG = trt.Logger(trt.Logger.WARNING)
ONNX = Path("trt/resnet50_fp32.onnx")
CACHE = Path("trt/int8_calib.cache")
IMAGES = Path("/proj/octfpga-PG0/validation")
CALIB_LIST = Path("data/calib_list_500.txt")
CALIB_BATCH = 20


class Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, use_data):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.use_data = use_data
        if use_data:
            self.names = [l.strip() for l in CALIB_LIST.read_text().splitlines() if l.strip()]
            self.pre = models.ResNet50_Weights.IMAGENET1K_V1.transforms()
            self.i = 0
            self.dev = torch.empty(CALIB_BATCH, 3, 224, 224, dtype=torch.float32, device="cuda")

    def get_batch_size(self):
        return CALIB_BATCH

    def get_batch(self, names):
        if not self.use_data or self.i + CALIB_BATCH > len(self.names):
            return None
        chunk = self.names[self.i:self.i + CALIB_BATCH]
        x = torch.stack([self.pre(Image.open(IMAGES / n).convert("RGB")) for n in chunk])
        self.dev.copy_(x)
        self.i += CALIB_BATCH
        return [int(self.dev.data_ptr())]

    def read_calibration_cache(self):
        return CACHE.read_bytes() if CACHE.exists() else None

    def write_calibration_cache(self, cache):
        CACHE.write_bytes(cache)


def is_int8(precision):
    return precision in ("int8", "int8fp16")


def build(precision, batch, calib=None, dynamic=False):
    builder = trt.Builder(LOG)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, LOG)
    if not parser.parse(ONNX.read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    profile = builder.create_optimization_profile()
    if dynamic:
        profile.set_shape("input", (1, 3, 224, 224), (CALIB_BATCH, 3, 224, 224), (32, 3, 224, 224))
    else:
        s = (batch, 3, 224, 224)
        profile.set_shape("input", s, s, s)
    config.add_optimization_profile(profile)
    if precision in ("fp16", "int8fp16"):
        config.set_flag(trt.BuilderFlag.FP16)
    if is_int8(precision):
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = calib
        if dynamic:
            config.set_calibration_profile(profile)
    if precision == "int8fp16":
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    return builder.build_serialized_network(network, config)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8"],
                    help="fp32 fp16 int8 (INT8 flag only) int8fp16 (INT8 + FP16 flags)")
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--recalibrate", action="store_true")
    args = ap.parse_args()
    if any(is_int8(p) for p in args.precisions):
        if args.recalibrate and CACHE.exists():
            CACHE.unlink()
        if not CACHE.exists():
            t = time.time()
            print("INT8 calibration on", CALIB_LIST, flush=True)
            blob = build("int8", None, Calibrator(True), dynamic=True)
            if blob is None or not CACHE.exists():
                sys.exit("calibration failed")
            print(f"calibration cache written ({time.time() - t:.0f} s)", flush=True)
        else:
            print("using existing calibration cache", CACHE, flush=True)
    for prec in args.precisions:
        for b in args.batches:
            out = Path(f"trt/resnet50_{prec}_b{b}.engine")
            if out.exists():
                print("exists:", out)
                continue
            t = time.time()
            blob = build(prec, b, Calibrator(False) if is_int8(prec) else None)
            if blob is None:
                sys.exit(f"build failed: {prec} batch {b}")
            out.write_bytes(bytes(blob))
            print(f"built {out} ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
