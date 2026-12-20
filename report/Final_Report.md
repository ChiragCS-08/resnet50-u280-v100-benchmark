# Chirag Chandrappa Shivakumar Final Report: ResNet-50 INT8 Inference on Alveo U280 and VCK5000 vs NVIDIA V100

Dec 11, 2026 · @Chirag Chandrappa Shivakumar

## Abstract

I compared INT8 ResNet-50 inference on three accelerators: an AMD Alveo U280 running a Vitis AI DPU that I built for the CloudLab shell, an AMD VCK5000 running AMD's prebuilt DPU, and an NVIDIA V100 running PyTorch and TensorRT. All designs processed the same 5,000 ImageNet validation images. The U280 DPU scores 73.30% Top-1 and 91.06% Top-5, 1.28 and 0.92 points below the float TensorFlow model it was quantized from, inside the 2-point budget. At batch 32 it processes 5,000 images in 14.3 s at 47.5 W (135.9 mJ per image). The same images take 1.7 s on the VCK5000 and 1.1 s on the V100 with TensorRT FP16. The U280 build is a single 4-engine DPU core at 250 MHz, which explains most of the gap.

**GitHub repository:** https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/tree/final-submission

## What ran on the U280

Every U280 result in this report was measured on a real Alveo U280 (CloudLab \[1\] node `pc171`, shell `xilinx_u280_gen3x16_xdma_1_202211_1`). Five things ran there, each with its output files in the repository:

1. **DPU build.** I linked AMD's `DPUCAHX8H_4ENGINE` kernel for the OCT shell with `v++` 2022.2 on the `oct-build` machine: one DPU core, 250 MHz data clock, HBM connectivity, 4 h 8 min link time. The result is `u280_min.xclbin`. Inputs: `fpga/dpu_build/`.
2. **Quantized model.** The Model Zoo ResNet-50 \[2\], \[3\] (6.97 GOP) was quantized with `vai_q_tensorflow` using 1,000 calibration images disjoint from the test list, then compiled with `vai_c_tensorflow` for `DPUCAHX8H_ISA2`. The `.xmodel` has one DPU subgraph of 6,984,720,104 operations, and its fingerprint `0x20200000010002a` matches the xclbin. Files: `fpga/quant/`.
3. **Accuracy run.** The U280 classified the 5,000 validation images through VART: 73.30% Top-1, 91.06% Top-5. Per-image predictions: `results/u280/dpu_int8_preds.csv`.
4. **Batch sweep.** Batch sizes 1 to 32 with 1 and 4 host threads, five 10 s windows each after a 2 s warmup, card power from `xbutil`. Files: `results/u280/sweep_u280.csv`, `sweep_u280_merged.csv`, `sweep_u280_summary.csv`.
5. **DPU profile.** Vitis AI `vaitrace` on 200 images shows 11.372 ms of DPU time per batch of 4, which is a ceiling of about 352 images/s for one core. The sweep reaches 349 images/s at batch 32, 99% of that ceiling. Files: `results/u280/vaitrace/`. The profile and the accuracy results were reproduced in a second experiment on the same physical node.

Not done on the U280: native XRT trace output (it produced no files), a direct measurement of PCIe DMA time, and a C++ VART host. The host code is Python.

## Method

**FPGA flow.** The Model Zoo model `tf_resnetv1_50_imagenet_224_224_6.97G_3.0` is quantized to INT8 with the Vitis AI 3.5 quantizer \[4\], compiled to an `.xmodel`, and run with the VART runtime from Python inside the `xilinx/vitis-ai-tensorflow-cpu` container. The U280 uses my own DPU build (batch 4 per job, one core, 250 MHz). The VCK5000 uses AMD's prebuilt `DPUCVDX8H` 8-PE overlay at 350 MHz (batch 8).

**Fixed-point format.** The DPU stores every tensor as INT8 with a power-of-two scale called the fix point: a stored value q stands for q × 2^-p, where p is the fix point. The compiled U280 xmodel has an input fix point of -1, as reported by `xdputil`, and `dpu_accuracy.py` checks the cached inputs against it before every run. Each preprocessed pixel x (RGB with the ImageNet mean subtracted) is stored as q = clip(round(x × 2^-1), -128, 127), so one INT8 step is 2 pixel units, and none of the 5,000 images needed clipping. The output fix point is 2, read from the same xmodel, so the host divides each INT8 logit by 4 (q × 2^-2) and then applies softmax: the logits have a step of 0.25 and a range of -32 to 31.75. The VCK5000 xmodel is compiled from the same quantized graph and uses the same cached inputs.

**Hardware and software split.** On the FPGAs the whole network runs in hardware. The U280 xmodel has a single DPU subgraph holding every convolution, pooling and fully connected layer of ResNet-50, executed by AMD’s DPU IP \[5\], \[6\]; the VCK5000 runs the same quantized graph. The host CPU runs the rest in software: JPEG decoding, resizing and mean subtraction, conversion of the inputs to INT8 (cached once by `cache_inputs.py`), batching and job submission through VART and XRT \[7\], scaling the INT8 logits by the output fix point, softmax, and the Top-1 and Top-5 check. Timing and power logging also run on the host. On the V100 the whole network runs on the GPU, with the same preprocessing on the host.

**GPU flow.** The V100 runs torchvision ResNet-50 \[8\] (`IMAGENET1K_V1`) in PyTorch FP32, and TensorRT \[9\] engines in FP32, FP16, INT8 and INT8+FP16. TensorRT INT8 calibration uses validation images disjoint from the test list.

| Platform | Node and software | Precision |
| --- | --- | --- |
| Alveo U280 | `pc171`, shell `xilinx_u280_gen3x16_xdma_1_202211_1`, XRT 2.16.204, Vitis AI 3.5 | INT8 |
| VCK5000 | `pc178`, shell `xilinx_vck5000_gen4x8_qdma_base_2`, XRT 2.14.354, Vitis AI 3.5.0 | INT8 |
| NVIDIA V100 | `pc179`, driver 580.178.04, PyTorch 2.14.1+cu126, TensorRT 10.4.0 | FP32, FP16, INT8 |

**Test data.** All platforms use the same 5,000 ImageNet validation images \[10\]. `data/test_5000.txt` lists them with their labels; `data/image_list_5000.txt` is the same list in the same order without labels, used by the GPU scripts.

**Timing.** Batch sizes N = 1, 2, 4, 8, 16, 32. The FPGA sweeps use cached INT8 inputs, so image decoding and preprocessing are outside the timed path. GPU latency is end to end: host to device, compute and device to host.

**Power.** Each platform uses its own sensor. U280: card power from `xbutil`, averaged over each 10 s window. VCK5000: total board power from the `hwmon6/power1_input` sysfs sensor at 10 Hz, because `xbutil` polling slowed that card by 25 to 30%. V100: `nvidia-smi`. Energy per image is power divided by throughput. Idle card power is 27.1 W on the U280 with the DPU loaded and about 44 W on the VCK5000.

## Results

### Accuracy

The U280 DPU is 1.28 Top-1 points and 0.92 Top-5 points below the float TensorFlow model it was quantized from, measured on the same 5,000 images, so it meets the 2-point budget. The VCK5000 produces byte-identical predictions for the same quantized model.

| Path | Network | Top-1 % | Top-5 % |
| --- | --- | --- | --- |
| PyTorch FP32 (V100, reference) | torchvision | 75.02 | 92.92 |
| TensorRT FP32 | torchvision | 75.02 | 92.92 |
| TensorRT FP16 | torchvision | 74.96 | 92.92 |
| TensorRT INT8 | torchvision | 74.96 | 92.84 |
| TensorFlow FP32 (CPU) | TF Model Zoo | 74.58 | 91.98 |
| TensorFlow simulated INT8 (CPU) | TF Model Zoo | 73.30 | 90.50 |
| **U280 DPU INT8** | TF Model Zoo | **73.30** | **91.06** |
| VCK5000 DPU INT8 (same quantized model) | TF Model Zoo | 73.30 | 91.06 |

Against the torchvision reference the U280 is 1.72 Top-1 and 1.86 Top-5 points lower. Of the Top-1 gap, 0.44 points is the difference between the two FP32 networks and 1.28 points is quantization. One image is 0.02% of the set, and a Top-1 figure has a sampling error of about 0.6 points.

### Run time for the same 5,000 images

*Chart: The U280 needs 14.3 s for 5,000 images at batch 32; the others need 1 to 5 s (results/comparison.csv: U280 and VCK5000 DPU with 1 thread, V100 single process; time computed as 5,000 / images per second)*

At batch 1 the V100 with TensorRT FP16 needs 5.3 s, the VCK5000 23.0 s and the U280 64.6 s. The U280 is slowest at both batch sizes: at batch 1 it pads each request to its DPU batch of 4, and at batch 32 it is limited by one DPU core. Times are computed from steady-state throughput, not from one timed 5,000-image run.

### Throughput versus batch size

*Chart: The U280 levels off near 350 images/s; VCK5000 and V100 reach 2,900 to 4,400 (results/comparison.csv: DPUs with 1 host thread, V100 single process)*

The U280 levels off near 350 images/s from batch 8, because one DPU core is its ceiling and requests below 4 are padded. The VCK5000 reaches 2,899 images/s at batch 32 with one thread and 3,817 with four threads. TensorRT FP16 reaches 4,431. Four host threads add only 3 to 6% on the U280 and raise p99 latency several times, so the chart shows one thread.

### Energy per image

*Chart: At batch 32 the VCK5000 uses 24 mJ per image and the U280 uses 136 mJ (results/comparison.csv: power from xbutil (U280), sysfs (VCK5000), nvidia-smi (V100))*

Power rises much less than throughput on the DPUs, so energy per image falls as batch size grows. The three platforms use different power sensors (see Method) and the VCK5000 sensor shows about 5 W window-to-window noise, so small differences between lines are not meaningful.

### Power draw

At batch 32 the DPUs draw 47.5 W (U280) and 68.5 W (VCK5000), while the V100 draws 190 to 211 W. Above idle, the U280 adds 20.4 W and the VCK5000 24.4 W, against about 167 to 177 W on the V100.

| Platform | Idle (W) | Batch 1 (W) | Batch 32 (W) | Batch 32 above idle (W) |
| --- | --- | --- | --- | --- |
| U280 DPU INT8 | 27.1 | 43.8 | 47.5 | 20.4 |
| VCK5000 DPU INT8 | 44.1 | 60.7 | 68.5 | 24.4 |
| V100 TensorRT FP16 | 23.4 | 96.2 | 199.9 | 176.5 |
| V100 TensorRT INT8 | 23.4 | 94.2 | 190.0 | 166.6 |
| V100 PyTorch FP32 | 36.6 | 120.1 | 210.6 | 174.0 |

Load power is from `results/comparison.csv` (DPUs with 1 host thread). Idle power is from `results/u280/idle_power.csv`, `results/idle_power.csv` (VCK5000) and the `idle_power_w` field of the TensorRT and PyTorch benchmark metadata in `data/bench/`; the PyTorch run recorded its own idle reading.

### How I tested the code

I checked correctness before trusting any speed figure.

1. **Against simulation.** The U280’s Top-1 on the 5,000 images (73.30%) equals the Top-1 of the CPU-simulated INT8 model of the same quantized graph.
2. **Across devices.** The VCK5000 produces byte-identical per-image predictions to the U280.
3. **Input format.** `dpu_accuracy.py` checks the cached inputs against the xmodel’s input fix point before every run.
4. **Against the profile.** The `vaitrace` ceiling of about 352 images/s matches the 349 images/s the sweep measures.
5. **GPU paths.** `compare_preds.py` compares TensorRT predictions with PyTorch FP32 image by image; TensorRT INT8 agrees on 96.80% of Top-1 labels.
6. **Repeat runs.** The U280 profile and accuracy were reproduced in a second experiment, and a later TensorRT FP16 run gave 4,430 images/s at batch 32 against 4,431 in the tables.

## Discussion and limitations

The U280 is the slowest design because my build is small, not because the card is slow. At batch 32 the VCK5000 delivers 8 times its throughput and TensorRT FP16 delivers 13 times. Limits a reader should know:

1. **Unequal DPU sizes.** The U280 build is one 4-engine core at 250 MHz. The VCK5000 overlay is 8 processing engines at 350 MHz. I did not build a multi-core U280 DPU, so the U280 figures describe my build, not the card's limit.
2. **Different networks.** The V100 runs torchvision ResNet-50 and the DPUs run the TensorFlow Model Zoo network of 6.97 GOP. I did not verify the operation counts. The V100 speed benchmarks used random weights.
3. **Power sensors differ.** U280 figures are `xbutil` card power, VCK5000 figures are the sysfs total board power, and V100 figures are `nvidia-smi`. Each includes its card's idle floor, and the VCK5000 sensor has about 5 W window-to-window noise.
4. **Cached inputs.** The FPGA sweeps exclude image decoding and preprocessing. A full application would also pay for JPEG decode on the host.
5. **Derived run times.** The same-image run times are computed from throughput, not from one timed 5,000-image run per design.
6. **Cross-network agreement.** The U280 agrees with torchvision FP32 on 80.24% of Top-1 labels, while TensorRT INT8 agrees with it on 96.80%. The U280 figure includes the difference between the two networks, so it is not a pure measure of quantization error.

## Lessons learned

- **Measurement tools can change the result.** Polling `xbutil` slowed the VCK5000 by 25 to 30%, so its power comes from the sysfs sensor instead.
- **Run each configuration in its own process.** Running several host-thread counts in one process distorted the single-thread results, so each thread count runs separately.
- **The DPU build sets the speed, not the card.** One DPU core caps the U280 at about 352 images/s, and more host threads add only 3 to 6%.
- **Check accuracy before speed.** Matching the simulated model and getting byte-identical predictions on two DPUs is what made the timing numbers trustworthy.
- **Hardware builds dominate the schedule.** One U280 DPU link took about 4 hours, which limited how many build variants I could try.

**What surprised me.** The biggest surprise was how much the measurement itself could change the result: polling `xbutil` cost the VCK5000 25 to 30% of its throughput, so a power reading that looked harmless was distorting the numbers it was meant to explain. I was also surprised that two different DPUs, on different cards at different clocks, produced byte-identical predictions for all 5,000 images, and that four host threads added only 3 to 6% on the U280 because its single DPU core was already 99% busy.

## Code in this project

The repository holds 1,490 non-blank lines of Python, shell, Tcl and configuration, with no comments. Claude (an AI assistant) wrote all the benchmarking scripts, in Python, from my specifications, together with the two shell scripts that set up the U280 and VCK5000 sessions. I decided what to measure, ran everything on CloudLab, debugged the failures and checked every output. Everything else is AMD or NVIDIA software that I configured and ran: the DPU IP, the Vitis AI quantizer, compiler and VART runtime, XRT, `v++`, PyTorch and TensorRT. I did not write or change any of that software.

Origin key: **Written** = written by Claude from my specification, run and validated by me. **Adapted** = adapted from an AMD example, notice kept in `NOTICE`. **Configured** = AMD tool input edited by me.

| File | What it does | Lines | Origin |
| --- | --- | --- | --- |
| `fpga/dpu_build/build_u280_min.sh` | `v++` link script that builds the U280 DPU | 14 | Configured |
| `fpga/dpu_build/cons_u280_min.ini` | DPU kernel and HBM connectivity | 29 | Configured |
| `fpga/dpu_build/sys_link_post_u280_1dpu.tcl` | Post-link Tcl for one DPU on the OCT shell | 10 | Configured |
| `fpga/quant/config.ini` | Quantizer and evaluation settings | 34 | Configured |
| `fpga/quant/eval_quant_local.py` | Float and quantized evaluation on the 5,000 images | 225 | Adapted |
| `fpga/cache_inputs.py` | Preprocesses and caches the INT8 inputs | 55 | Written |
| `fpga/dpu_accuracy.py` | 5,000-image accuracy run on the DPU through VART | 61 | Written |
| `fpga/sweep_dpu.py` | Batch and thread sweep: throughput and latency | 91 | Written |
| `fpga/power_log.py` | Host-side `xbutil` power logger for the U280 | 52 | Written |
| `fpga/merge_power.py` | Joins sweep windows with the power log | 58 | Written |
| `fpga/analyze_vart_trace.py` | Reproduces the profile figures from `vart_trace.csv` | 34 | Written |
| `fpga/u280_session.sh` | Starts the container and sets the U280 environment | 29 | Written |
| `fpga/vck5000/vck5000_session.sh` | Same for the VCK5000 | 19 | Written |
| `fpga/vck5000/power_log_sysfs.py` | Sysfs board-power logger for the VCK5000 | 43 | Written |
| `fpga/vck5000/float_tf_eval.py` | Float TensorFlow accuracy on cached inputs | 41 | Written |
| `fpga/vck5000/compare_platforms.py` | Merges platform results into `comparison.csv` | 35 | Written |
| `gpu_ref/fp32_reference.py` | PyTorch FP32 reference predictions | 115 | Written |
| `gpu_ref/gpu_benchmark.py` | PyTorch batch benchmark with power | 126 | Written |
| `gpu_ref/trt_accuracy.py` | TensorRT accuracy on the 5,000 images | 147 | Written |
| `gpu_ref/compare_preds.py` | Per-image agreement between paths | 42 | Written |
| `trt/export_onnx.py` | Exports ResNet-50 to ONNX | 7 | Written |
| `trt/build_engines.py` | Builds TensorRT FP32, FP16, INT8 engines | 97 | Written |
| `trt/bench_trt.py` | TensorRT batch benchmark with power | 98 | Written |
| `trt/inspect_layers.py` | Lists engine layers and precisions | 28 | Written |

## How to run

Everything runs on CloudLab nodes. The scripts that use VART, PyTorch or TensorRT only run on the node that has that software, so they cannot run on a laptop. Paths in angle brackets are the places where I kept the data.

1. **Clone.** `git clone https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark`, then `git checkout final-submission`.
2. **Inputs.** Get the files in the table below. The test list `test_5000.txt` has one line per image: `<filename> <label 0..999>`. The 1,000 calibration images are disjoint from it.
3. **Build the U280 DPU** on the `oct-build` machine with the Vitis and Vivado 2022.2 settings: `bash fpga/dpu_build/build_u280_min.sh`. It takes about 4 h and produces `u280_min.xclbin`. You can use the finished file from the link below instead.
4. **Quantize and compile** in the Vitis AI container. The exact commands I ran are in `fpga/quant/quantize.log` and `fpga/quant/compile_U280.log`; the settings are in `fpga/quant/config.ini`. For the VCK5000 the compile target is `arch/DPUCVDX8H/VCK50008PE/arch.json`.
5. **U280 environment.** On a node with the OCT U280 profile: `bash fpga/u280_session.sh host` opens the container, then `source fpga/u280_session.sh inside` sets the firmware path and starts `xrmd`.
6. **Cache the inputs:** `python fpga/cache_inputs.py --list <test_5000.txt> --images /data/val --out <cache5000> --fixpos <input fix_point of the xmodel>`. The U280 xmodel’s input fix point is -1, so use `--fixpos -1`.
7. **U280 accuracy:** `python fpga/dpu_accuracy.py --xmodel <compiled_U280>/resnet50_tf.xmodel --cache <cache5000> --out results/dpu_int8_preds.csv`.
8. **U280 sweep with power.** Start the logger first: `python fpga/power_log.py --out <power.csv> --duration 0`. Then run `python fpga/sweep_dpu.py --xmodel <compiled_U280>/resnet50_tf.xmodel --cache <cache5000> --out results/sweep_u280.csv`. Defaults match this report: batches 1 to 32, threads 1 and 4, five 10 s windows, 2 s warmup. A quick check is `--batches 4 --threads 1 --repeats 1 --duration 5 --warmup 1 --out /tmp/s.csv`. Stop the logger, then join the two: `python fpga/merge_power.py --sweep results/sweep_u280.csv --power <power.csv> --out-prefix results/sweep_u280`.
9. **VCK5000.** Use `bash fpga/vck5000/vck5000_session.sh host` and `source fpga/vck5000/vck5000_session.sh inside`, then steps 6 to 8 with the VCK5000 xmodel and `python fpga/vck5000/power_log_sysfs.py --out <power.csv>`. Run `--threads 1` and `--threads 4` as separate processes.
   - **Node and card.** A CloudLab node with the VCK5000 (I used pc178): shell `xilinx_vck5000_gen4x8_qdma_base_2`, XRT 2.14.354. Check it with `xbutil examine`.
   - **Overlay.** AMD’s prebuilt 8-PE DPU at 350 MHz: `/opt/xilinx/overlaybins/DPUCVDX8H/8PE/dpu_DPUCVDX8H_8PE_350M_xilinx_vck5000_gen4x8_qdma_base_2.xclbin`. The `inside` step points `XLNX_VART_FIRMWARE` at it.
   - **Container.** The `host` step mounts `/proj/octfpga-PG0/chiragcs` as `/work` and the overlay folder read-only.
   - **Model.** `fpga/vck5000/compiled_8pe/resnet50_vck5000_8pe.xmodel` (md5 `5f1ae2f195d54d2f74b5c9cee68d46ee`, target `DPUCVDX8H_ISA1_F2W2_8PE`) is compiled from the same quantized graph as the U280 model and produced every VCK5000 result in this report. `fpga/vck5000/compiled_8pe_zoo/` holds the Model Zoo quantized graph compiled for the same DPU.
   - **Accuracy.** `python fpga/dpu_accuracy.py --xmodel fpga/vck5000/compiled_8pe/resnet50_vck5000_8pe.xmodel --cache <cache5000> --out results/dpu_int8_preds.csv`. The predictions match the U280 file byte for byte.
   - **Power.** In a second terminal, `python3 fpga/vck5000/power_log_sysfs.py --out <power.csv>` reads the board sensor every 0.1 s until Ctrl+C. Run it in a second container shell (the host step again); it copies its CSV header from my results folder by default, so elsewhere add --header-from results/idle\_power.csv. Pass `--bdf` if the card is not at `0000:0d:00.1`. Do not poll `xbutil` during timed runs.
   - **Sweep.** One process per thread count: `python fpga/sweep_dpu.py --xmodel <xmodel> --cache <cache5000> --threads 1 --out results/sweep_vck5000_t1.csv`, then the same with `--threads 4` and `results/sweep_vck5000_t4.csv`. Join each with the power log using `fpga/merge_power.py`.
10. **V100 reference:** `python gpu_ref/fp32_reference.py --images <val dir> --labels <labels.csv> --list <image_list_5000.txt> --batch 1 --out results/gpu/fp32_5000`.
11. **V100 PyTorch benchmark:** `python gpu_ref/gpu_benchmark.py --out bench_results`. The defaults are batches 1 to 32, 15 s per run and 3 repeats. Add `--pageable` for pageable host memory.
12. **V100 TensorRT:** `python trt/export_onnx.py`, then `python trt/build_engines.py` (FP32, FP16, INT8 at batches 1 to 32), then `python trt/bench_trt.py --out bench_trt`. Accuracy: `python gpu_ref/trt_accuracy.py --images <val dir> --labels <labels.csv> --synsets <synsets.txt> --list <image_list_5000.txt> --out trt_acc`. Agreement with PyTorch: `python gpu_ref/compare_preds.py --ref <fp32_predictions.csv> --trt <trt prediction files>`.
13. **Merge the platforms.** `python fpga/vck5000/compare_platforms.py` writes `comparison.csv`. It reads fixed paths under `/work/`, so it only runs inside the VCK5000 container with my result files there. The merged result is already in `results/comparison.csv`.

Two paths are fixed in the code: `trt/build_engines.py` expects the validation images in `/proj/octfpga-PG0/validation`, and `compare_platforms.py` expects `/work/`. Edit them if your layout differs.

**Inputs and large files** (links, because they are too large for the repository):

| Item | Link |
| --- | --- |
| 5,000 ImageNet validation images and labels | ILSVRC2012 validation set from [ImageNet](https://image-net.org/download-images) (free registration; ImageNet’s terms do not allow sharing the images). File names and labels: [data/test\_5000.txt](https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/blob/final-submission/data/test_5000.txt) |
| Calibration images (1,000) | Same ILSVRC2012 validation set, none in the test list. File names: [data/calib\_1000.txt](https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/blob/final-submission/data/calib_1000.txt) |
| Model Zoo float model `tf_resnetv1_50_imagenet_224_224_6.97G_3.0` | [AMD download (zip)](https://www.xilinx.com/bin/public/openDownload?filename=tf_resnetv1_50_imagenet_224_224_6.97G_3.0.zip), listed on the [Vitis AI 3.0 model card](https://github.com/Xilinx/Vitis-AI/blob/v3.0/model_zoo/model-list/tf_resnetv1_50_imagenet_224_224_6.97G_3.0/model.yaml) |
| Compiled `.xmodel` files | U280: [fpga/quant/compiled\_U280](https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/tree/final-submission/fpga/quant/compiled_U280). VCK5000: [fpga/vck5000/compiled\_8pe](https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/tree/final-submission/fpga/vck5000/compiled_8pe) (used for the results) and [fpga/vck5000/compiled\_8pe\_zoo](https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/tree/final-submission/fpga/vck5000/compiled_8pe_zoo) |
| `u280_min.xclbin` | [GitHub release v1.0-final](https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/releases/download/v1.0-final/u280_min.xclbin) (59 MB, md5 `a188f084c5b19d99effdda00ab83d9f3`) |

## Plan for the rest of the semester

The benchmarking is complete: accuracy, batch sweeps and power are measured on all three platforms. What remains:

- [x] Demonstrate the project live.
- [x] Add the input and large-file links to the table above.

### What I would do with more time

1. Build a multi-core U280 DPU and rerun the sweep, since the profile shows one core is the ceiling.
2. Collect native XRT trace output to confirm DPU kernel timing independently of `vaitrace`.
3. Measure PCIe DMA time directly on the U280.
4. Port the VART host from Python to C++ and measure the host overhead it removes.
5. Count the operations of the torchvision and TensorFlow networks and report the exact ratio.
6. Time one end-to-end 5,000-image run per platform, including JPEG decoding, instead of deriving run times from throughput.

## Use of AI

I used Claude (Anthropic) throughout this project. Claude wrote the Python and shell scripts listed in "Code in this project" from my specifications, and it drafted this report and its charts from the result files I supplied. I defined the experiments, built the U280 DPU, ran every measurement on CloudLab, debugged the failures, and checked the numbers in this report against my output files. Claude had no access to CloudLab or the hardware and did not run any code or produce any measurement.

## References

&#91;1\] D. Duplyakin et al., “The design and operation of CloudLab,” in *Proc. USENIX Annu. Tech. Conf. (ATC)*, Renton, WA, USA, 2019. \[Online\]. Available: https://www.usenix.org/conference/atc19/presentation/duplyakin (accessed Dec. 19, 2026).

&#91;2\] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

&#91;3\] AMD, “tf\_resnetv1\_50\_imagenet\_224\_224\_6.97G\_3.0 model card,” Vitis AI Model Zoo v3.0. \[Online\]. Available: https://github.com/Xilinx/Vitis-AI/blob/v3.0/model\_zoo/model-list/tf\_resnetv1\_50\_imagenet\_224\_224\_6.97G\_3.0/model.yaml (accessed Dec. 19, 2026).

&#91;4\] AMD, “Vitis AI 3.5 documentation.” \[Online\]. Available: https://xilinx.github.io/Vitis-AI/3.5/html/index.html (accessed Dec. 19, 2026).

&#91;5\] AMD, “Vitis AI user guides and DPU product guides: DPUCAHX8H (PG367), DPUCVDX8H (PG403),” Vitis AI 3.0 documentation. \[Online\]. Available: https://xilinx.github.io/Vitis-AI/3.0/html/docs/reference/release\_documentation.html (accessed Dec. 19, 2026).

&#91;6\] AMD, “DPU IP details and system integration,” Vitis AI 3.5 documentation. \[Online\]. Available: https://xilinx.github.io/Vitis-AI/3.5/html/docs/workflow-system-integration.html (accessed Dec. 19, 2026).

&#91;7\] AMD, “Xilinx Runtime (XRT) documentation.” \[Online\]. Available: https://xilinx.github.io/XRT/ (accessed Dec. 19, 2026).

&#91;8\] PyTorch, “torchvision.models.resnet50.” \[Online\]. Available: https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html (accessed Dec. 19, 2026).

&#91;9\] NVIDIA, “TensorRT documentation.” \[Online\]. Available: https://docs.nvidia.com/deeplearning/tensorrt/ (accessed Dec. 19, 2026).

&#91;10\] O. Russakovsky et al., “ImageNet large scale visual recognition challenge,” *Int. J. Comput. Vis.*, vol. 115, no. 3, pp. 211–252, 2015, doi: 10.1007/s11263-015-0816-y.
