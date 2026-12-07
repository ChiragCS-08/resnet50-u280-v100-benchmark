import collections, json, sys
from pathlib import Path
import tensorrt as trt

path = sys.argv[1] if len(sys.argv) > 1 else "trt/resnet50_int8fp16_b1.engine"
rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
eng = rt.deserialize_cuda_engine(Path(path).read_bytes())
info = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
layers = info.get("Layers", [])
print("engine:", path, "| layers:", len(layers))


def precision(layer):
    outs = layer.get("Outputs") or []
    text = " ".join(str(o.get("Format/Datatype", "")) for o in outs).upper()
    for key, label in (("INT8", "INT8"), ("FP16", "FP16"), ("HALF", "FP16"), ("FP32", "FP32"), ("FLOAT", "FP32")):
        if key in text:
            return label
    return "unknown"


count = collections.Counter()
types = collections.defaultdict(collections.Counter)
for layer in layers:
    if not isinstance(layer, dict):
        count["reformat/other"] += 1
        continue
    p = precision(layer)
    count[p] += 1
    types[p][layer.get("LayerType", "?")] += 1
print("output precision per layer:", dict(count))
for p, c in types.items():
    print(" ", p, dict(c.most_common(6)))
