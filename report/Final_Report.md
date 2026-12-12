# &#91;LastName\] Final Report Draft: ResNet-50 INT8 Inference on Alveo U280 and VCK5000 vs NVIDIA V100

Dec 11, 2026 · @Chirag Chandrappa Shivakumar

## Abstract

I benchmarked INT8 ResNet-50 inference on an AMD Alveo U280 (Vitis AI DPUCAHX8H) and an AMD VCK5000 (DPUCVDX8H) against an NVIDIA V100 running PyTorch and TensorRT, using 5,000 ImageNet validation images and batch sizes 1 to 32. The INT8 DPU model reaches 73.30% Top-1 and 91.06% Top-5, a 1.34-point Top-1 drop against the float TensorFlow model of the same network, inside the 2% budget. On the VCK5000 at batch 32 with four threads the DPU delivers 3,817 images/s at 19.7 mJ/image. TensorRT FP16 on the V100 delivers 4,431 images/s at 45.1 mJ/image.

**GitHub repository:** https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/tree/final-submission

**Open item:** the report title needs your last name (replace `[LastName]` above).

## Goals and changes from the proposal

The question is how a DPU-based FPGA accelerator compares with a GPU on ResNet-50 (6.97 GOP per image) in throughput, latency and energy per image, and what quantization costs in accuracy. This is a measurement project: the DPU IP is AMD's, and the work is the quantization flow, the VART host code, the correctness check and the benchmarking method.

Three things differ from the proposal:

1. **A third platform.** The VCK5000 (DPUCVDX8H, 8 processing engines, 350 MHz) was added next to the U280. Its predictions are byte-identical to the U280's for the same quantized model on all 5,000 images.
2. **Two quantized models.** I compiled my own quantized graph and the Model Zoo quantized graph (`quantized_baseline_6.96B_919.pb`).
3. **GPU reference network.** The V100 runs torchvision ResNet-50 (IMAGENET1K\_V1), not the TensorFlow Model Zoo network the DPU runs. The accuracy budget is therefore checked two ways: against the float TensorFlow model (same network) and against the torchvision FP32 model (cross-framework).

## Method

**Tool flow.** Model Zoo `tf_resnetv1_50_imagenet_224_224_6.97G_3.0` goes through the Vitis AI 3.5.0 quantizer (post-training INT8, calibrated on ImageNet training images), then `vai_c_tensorflow` compiles an `.xmodel` for the target architecture (`arch/DPUCVDX8H/VCK50008PE/arch.json` on the VCK5000). A VART C++ host runs the xmodel; the DPU batch size is 8 on the VCK5000.

**Platforms.**

| Platform | Device and runtime | Precision |
| --- | --- | --- |
| Alveo U280 | DPUCAHX8H overlay (`u280_min.xclbin`), CloudLab OCT | INT8 |
| VCK5000 | DPUCVDX8H 8PE at 350 MHz, shell `xilinx_vck5000_gen4x8_qdma_base_2`, XRT 2.14.354, node pc178 | INT8 |
| NVIDIA V100 | PyTorch and TensorRT, torchvision ResNet-50 | FP32, FP16, INT8 |

**Test data.** The same 5,000 ImageNet validation images on every platform.

**Accuracy.** Top-1 and Top-5 from each platform, plus Top-1 agreement between platforms image by image.

**Throughput and latency.** Batch sizes N = 1, 2, 4, 8, 16, 32. Each thread count runs in its own process, because running four runners in one process distorted the single-thread rows. I report mean and p99 latency.

**Power.** Total board power from the `hwmon6/power1_input` sysfs sensor at 10 Hz on the VCK5000, and `nvidia-smi` on the V100. An `xbutil` process polling every 0.25 to 2 s slowed the card by about 25 to 30%, so I do not use it during timed runs. The sensor reports whole watts and includes about 44 W of idle board power. Energy per image is power divided by throughput.

## Results

**Accuracy.** The INT8 DPU model stays within the 2-point budget on Top-1 and Top-5 under both references. Against the float TensorFlow model of the same network the Top-1 drop is 1.34 points for my quantized model and 0.94 for the Model Zoo model. The float run used the DPU's dequantized INT8 inputs, so input rounding is not counted in that loss.

| Run (5,000 images) | Top-1 % | Top-5 % |
| --- | --- | --- |
| Float TensorFlow model | 74.64 | 91.92 |
| DPU INT8, my quantized model | 73.30 | 91.06 |
| DPU INT8, Model Zoo quantized model | 73.70 | 91.62 |
| V100 torchvision FP32 (reference) | 75.02 | 92.92 |
| V100 TensorRT FP16 | 75.00 | 92.94 |
| V100 TensorRT INT8 | 74.98 | 93.00 |

Against the torchvision FP32 reference the drops are 1.72 Top-1 and 1.86 Top-5 (my model) and 1.32 and 1.30 (Model Zoo model). These cross-framework figures are the closest to the 2.0 limit. DPU Top-1 agrees with the float model on about 90% of images, with torchvision FP32 on about 80%, and TensorRT INT8 agrees with torchvision FP32 on 96.82%.

**Throughput.** Throughput rises with batch size and saturates near N = 16 for one thread. Four asynchronous threads help most at small and medium batches, where one thread leaves the DPU idle between submissions.

&#91;embedded content: VCK5000 DPUCVDX8H 8PE, 5,000-image runs, sysfs power logger on; V100 line from comparison.csv\]

**Latency.** One thread at N = 1 gives 4.59 ms mean and 5.92 ms p99. Four threads at N = 32 give 33.49 ms mean and 81.58 ms p99, so the throughput gain costs tail latency.

**Energy.** Power is total board power. Energy per image falls from 278.7 mJ (one thread, N = 1) to 23.6 mJ (one thread, N = 32) and 19.7 mJ (four threads, N = 32), because power rises only from about 61 W to 75 W while throughput rises 17-fold.

**Cross-platform comparison at batch 32.**

| Platform | Images/s | mJ/image |
| --- | --- | --- |
| V100 PyTorch FP32 | 1,012 | 208 |
| V100 TensorRT FP32 | 1,441 | 167 |
| V100 TensorRT FP16 | 4,431 | 45.1 |
| V100 TensorRT INT8 | 3,853 | 49.3 |
| U280 DPU | 349 | 136 |
| VCK5000 DPU, 1 thread | 2,898.6 | 23.6 |
| VCK5000 DPU, 4 threads | 3,817 | 19.7 |

## Discussion and limitations

On this workload a modern DPU on the VCK5000 matches a V100 on throughput and uses less than half the energy per image. TensorRT FP16 is still 16% faster at N = 32, but costs 45.1 mJ per image against 19.7 mJ.

Limits a reader should know:

1. **Different networks.** The V100 runs torchvision ResNet-50, the heavier v1.5 variant, and the DPU runs the TensorFlow v1 network of 6.97 GOP. I did not verify the operation counts. V100 speed benchmarks used random weights, so they say nothing about V100 accuracy.
2. **Power.** Total board power includes about 44 W idle, the sensor reads whole watts with about 5 W window-to-window noise, and throughput varies about 10% between processes. FPGA and GPU figures come from different sensors (sysfs and `nvidia-smi`), so energy ratios carry that uncertainty.
3. **U280 DPU build.** The U280 result uses `u280_min.xclbin`. I did not verify whether that is a minimal build, so the 349 images/s figure may understate what DPUCAHX8H can do.
4. **Quantization.** The DPU changes about 10% of Top-1 predictions against float, TensorRT INT8 about 3%. Aggregate accuracy hides this per-image disagreement.
5. **XRT profiler traces.** The proposal required profiler traces before trusting latency. \[Add the trace evidence here, or state that it was not collected.\]

## How to run

The commands below are the verified parts of the flow. Fill every `<...>` from the repository before submitting.

1. **Clone.** `git clone https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark` and check out `final-submission`.
2. **Get the inputs** (links below) and unpack them to `<data-dir>`: the 5,000 validation images, their labels, the calibration images, and the Model Zoo model `tf_resnetv1_50_imagenet_224_224_6.97G_3.0`.
3. **Quantize** inside the `xilinx/vitis-ai-tensorflow-cpu` container (Vitis AI 3.5.0): `python <quantize-script> --float-model <frozen.pb> --calib-dir <calib-dir> --output quantized_ours`. This produces `quantize_eval_model.pb`.
4. **Compile** for the VCK5000: `vai_c_tensorflow -f quantized_ours/quantize_eval_model.pb -a arch/DPUCVDX8H/VCK50008PE/arch.json -o <out-dir> -n resnet50`. For the U280, use the DPUCAHX8H `arch.json`. Expected xmodel md5 for my quantized model: `5f1ae2f195d54d2f74b5c9cee68d46ee`.
5. **Load the DPU image.** VCK5000: the overlay under `/opt/xilinx/overlaybins/DPUCVDX8H/8PE/`. U280: `u280_min.xclbin` (link below). Host needs XRT 2.14 (release 2022.2).
6. **Build and run the VART host.** `<build-command>`, then `<run-command> --xmodel <out-dir>/resnet50.xmodel --images <data-dir>/val5000 --threads <1|4> --batch <1..32>`. It writes per-image predictions to `dpu_int8_preds.csv`.
7. **Sweep and log power.** `vck5000_session.sh` runs each thread count in its own process; `power_log_sysfs.py` reads `hwmon6/power1_input` at 10 Hz. Do not run `xbutil` polling during timed runs.
8. **GPU side.** `<gpu-script>` runs torchvision ResNet-50 under PyTorch and TensorRT FP32, FP16 and INT8 on the V100.
9. **Compare.** `float_tf_eval.py` produces the float baseline and `compare_platforms.py` merges everything into `comparison.csv`.

**Inputs and large files (links, not in the repository):**

| Item | Link |
| --- | --- |
| 5,000 ImageNet validation images and labels | `<link>` |
| Calibration images | `<link>` |
| Model Zoo float model | `<link>` |
| Compiled `.xmodel` files | `<link>` |
| U280 and VCK5000 DPU `.xclbin` / bit files | `<link>` |
| Result CSVs (`/proj/octfpga-PG0/chiragcs/vck5000/results`) | `<link>` |

**No comments rule.** Before the final push, check every script: `grep -rnE '^\s*(#|//)|\s#\s|/\*' --include='*.py' --include='*.sh' --include='*.cpp' --include='*.h' .` should print nothing except the shebang lines. Remove any it finds.

## Plan for the rest of the semester

The core deliverables are done: accuracy on 5,000 images, the batch sweep on the VCK5000, and the V100 baselines. The remaining work closes consistency gaps.

- [ ] Pick one quantized model for the final tables. The Model Zoo model is 0.4 Top-1 points better; if I switch, recompile it and rerun it on the U280.
- [ ] Verify the U280 DPU build. Build the DPUCAHX8H image for the OCT U280 shell on the `oct-build` machine, rerun the U280 sweep and replace the 349 images/s figure if the build differs.
- [ ] Count the operations of torchvision ResNet-50 and the TensorFlow v1 network, and state the real ratio.
- [ ] Add XRT profiler trace evidence for DPU kernel execution.
- [ ] Finish the project GitHub Pages site and the final repository cleanup (no comments, links to large files).

If you consider the project finished after the first two items, say so in this section instead.

## Use of AI

I used Claude (Anthropic) to help draft this report and the earlier project proposal: organizing my measured results into the required sections, tightening wording, and building the results table and chart from the numbers I supplied. I ran every experiment on CloudLab myself: quantization, compilation, the VART runs, the V100 benchmarks and the power logging. Claude had no access to CloudLab or the hardware and did not run any code or produce any measurement. I checked every figure in this report against my result files. \[Add here any code or debugging help from Claude or other AI tools, or state that there was none.\]
