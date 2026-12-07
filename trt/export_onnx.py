import torch, torchvision
m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1).eval()
x = torch.randn(1, 3, 224, 224)
torch.onnx.export(m, x, "trt/resnet50_fp32.onnx", input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=17, dynamo=False)
print("exported")
