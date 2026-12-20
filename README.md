# Shivakumar: Cross-Platform ResNet-50 Benchmarking on Alveo U280, VCK5000 and NVIDIA V100

**Final submission.** Author: Chirag Chandrappa Shivakumar. Branch `final-submission`. Final report: [`report/Chirag_Final_Report.pdf`](report/Chirag_Final_Report.pdf). The `u280_min.xclbin` binary is attached to release [v1.0-final](https://github.com/ChiragCS-08/resnet50-u280-v100-benchmark/releases/tag/v1.0-final).

All the benchmarking scripts in `gpu_ref/`, `trt/`, `fpga/` and `fpga/vck5000/` were written in Python by Claude (Anthropic) from my specifications, together with the two shell session scripts; I ran, checked and edited them (sections 8 and 9). The sections below up to section 7 were written for Project Update 2; the final report has the complete, current results.

## 1. Project description

This project compares ResNet-50 inference on two accelerators in the Open Cloud Testbed (CloudLab):

- **FPGA:** AMD Alveo U280 running AMD's DPUCAHX8H deep-learning processor (INT8, Vitis AI 3.5 flow, VART host runtime)
- **GPU:** NVIDIA Tesla V100-PCIE-32GB running PyTorch (FP32 baseline) and TensorRT (FP32, FP16, INT8, INT8+FP16)

The questions are throughput, latency, performance per watt, and the accuracy cost of INT8 quantization. This is a measurement and systems-evaluation project: the DPU IP comes from AMD, and the work is getting it built and running, verifying correctness against an FP32 reference, and benchmarking fairly.

Evaluation plan:

- Accuracy: Top-1 and Top-5 on a 5,000-image ImageNet validation subset; the INT8 path should be within 2% absolute of its FP32 reference.
- Performance: batch sizes 1 to 32, end-to-end and kernel-only latency, throughput, and power (`xbutil` vs `nvidia-smi`).

## 2. What is implemented in this update

1. **FP32 GPU reference** (`gpu_ref/fp32_reference.py`): torchvision ResNet-50 (`IMAGENET1K_V1`) on the V100, writing per-image Top-1/Top-5 labels with softmax scores and a summary. Two runs on the same image list gave a byte-identical predictions file.
2. **GPU batch-size benchmark** (`gpu_ref/gpu_benchmark.py`): batch 1 to 32, pinned and pageable host memory, host-to-device, compute and device-to-host time measured separately, power from `nvidia-smi`.
3. **TensorRT path** (`trt/`, `gpu_ref/trt_accuracy.py`, `gpu_ref/compare_preds.py`): ONNX export, engines for FP32, FP16, INT8 and INT8+FP16, INT8 calibration on validation images disjoint from the test list, a benchmark script, per-image accuracy and agreement with PyTorch FP32.
4. **DPU for the U280** (`fpga/dpu_build/`): AMD's `DPUCAHX8H_4ENGINE` kernel linked for the OCT shell `xilinx_u280_gen3x16_xdma_1_202211_1` with `v++` 2022.2, one DPU core, 250 MHz data clock, HBM connectivity (`u280_min.xclbin`, link time 4 h 8 min).
5. **Quantization and compilation** (`fpga/quant/`): Vitis AI 3.5 `vai_q_tensorflow` post-training quantization of the Model Zoo `tf_resnetv1_50_imagenet_224_224_6.97G_3.0` with 1,000 calibration images disjoint from the test list, compiled with `vai_c_tensorflow` for target `DPUCAHX8H_ISA2`. The `.xmodel` has one DPU subgraph (6,984,720,104 operations); its fingerprint `0x20200000010002a` matches the built xclbin.
6. **Host side on the U280** (`fpga/`): VART (Python) scripts for the input cache, the 5,000-image accuracy run and the batch-size sweep, a host-side `xbutil` power logger, and a script that joins sweep windows with the power log.
7. **Accuracy, sweep and power results** on the U280 and a comparison with the V100 (section 3).
8. **DPU-level profile** with Vitis AI's `vaitrace` (per-run DPU time, memory traffic) and a compute-unit job-count check with `xbutil` (sections 3 and 5). The profile was reproduced in a second experiment on the same physical node (`pc171`), where the accuracy results were identical.

**Not done:** native XRT trace output (it produced no files; see section 6), a direct measurement of PCIe DMA time on the U280 (only an upper bound), and a C++ VART host.

## 3. Results

### Accuracy (5,000 images, same list on every path)

| Path | Network | Top-1 | Top-5 | Top-1 agreement with PyTorch FP32 |
|---|---|---|---|---|
| PyTorch FP32 (V100) | torchvision | 75.02% | 92.92% | n/a |
| TensorRT FP32 | torchvision | 75.02% | 92.92% | 100.00% |
| TensorRT FP16 | torchvision | 74.96% | 92.92% | 99.84% |
| TensorRT INT8 | torchvision | 74.96% | 92.84% | 96.80% |
| TensorRT INT8+FP16 | torchvision | 74.96% | 92.92% | 99.84% |
| TF FP32 (CPU, TensorFlow) | TF Model Zoo | 74.58% | 91.98% | n/a |
| TF simulated INT8 (quantizer graph, CPU) | TF Model Zoo | 73.30% | 90.50% | n/a |
| **U280 DPU INT8** | TF Model Zoo | **73.30%** | **91.06%** | 80.24% (cross-network) |

1. **Accuracy gate:** the U280 DPU is 1.28 points (Top-1) and 0.92 points (Top-5) below the FP32 TF model it was quantized from, on the same images with the same preprocessing. Both are inside the 2% bound. The quantizer's simulated INT8 graph and the DPU give the same Top-1.
2. **The DPU vs the V100 reference:** DPU Top-1 is 1.72 points below torchvision FP32. Of that, 0.44 points is the network difference (TF FP32 vs torchvision FP32) and 1.28 points is quantization.
3. **Cross-network per-image agreement** (DPU vs torchvision FP32): 3,422 images correct on both, 1,006 wrong on both, 329 torchvision-correct and DPU-wrong, 243 the reverse. Agreement is 97.8% where torchvision is at least 90% confident (2,649 images), 73.6% for 50 to 90%, 36.2% below 50%. The paired test on the 329 vs 243 images (McNemar) gives p = 0.0004, but this compares two different networks and is not a measure of quantization error. Same-network quantization agreement is shown by the TensorRT rows above.
4. At n = 5,000 one image is 0.02%, and a Top-1 figure has a sampling error of about 0.6 points.
5. On 100 images PyTorch FP32 scores 81% Top-1 and 95% Top-5; that sample is too small to mean much.

### U280 sweep (DPU INT8, 1 core, cached int8 inputs, no preprocessing in the timed path)

A request is N images, split into ceil(N/4) jobs of 4 (the DPU batch is 4; N < 4 is padded). Five 10 s windows per configuration after a 2 s warmup. Power is card power from `xbutil`, mean over each window (first second dropped), mean +/- std over the five windows in `results/u280/sweep_u280_summary.csv`.

| N | Threads | img/s | std | Power (W) | img/s/W | mJ/img | mean latency (ms) | p99 latency (ms) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 77.4 | 0.5 | 43.75 | 1.77 | 565.0 | 12.9 | 13.4 |
| 1 | 4 | 78.8 | 0.5 | 43.29 | 1.82 | 549.7 | 50.8 | 131.6 |
| 2 | 1 | 154.4 | 0.7 | 43.96 | 3.51 | 284.8 | 13.0 | 13.7 |
| 2 | 4 | 159.2 | 1.3 | 45.09 | 3.53 | 283.3 | 50.3 | 134.4 |
| 4 | 1 | 309.3 | 1.4 | 45.30 | 6.83 | 146.4 | 12.9 | 13.7 |
| 4 | 4 | 319.9 | 2.8 | 45.55 | 7.03 | 142.4 | 50.0 | 137.1 |
| 8 | 1 | 331.0 | 0.6 | 45.98 | 7.20 | 138.9 | 24.2 | 25.2 |
| 8 | 4 | 350.9 | 1.1 | 46.90 | 7.48 | 133.7 | 91.1 | 389.5 |
| 16 | 1 | 343.1 | 0.2 | 46.57 | 7.37 | 135.7 | 46.6 | 47.3 |
| 16 | 4 | 357.9 | 0.8 | 47.44 | 7.54 | 132.6 | 178.4 | 395.0 |
| 32 | 1 | 349.2 | 0.1 | 47.46 | 7.36 | 135.9 | 91.6 | 92.4 |
| 32 | 4 | 359.4 | 0.2 | 48.55 | 7.40 | 135.1 | 354.7 | 604.7 |

Idle card power (DPU loaded, no work): 27.13 W mean over 40 s (26.99 to 27.28 W).

1. N = 1, 2 and 4 take the same time per request (about 13 ms) because requests are padded to the DPU batch of 4. Throughput scales with N up to 4, then saturates near 350 img/s.
2. Four threads add 3 to 6% throughput and raise p99 latency several times (requests queue on the single DPU core). The DPU profile below shows why: at N = 32 one thread already reaches 99% of the single-core ceiling of about 352 img/s, so extra threads have almost nothing to gain.
3. Power rises only from 43.8 W (N = 1) to about 47.5 W (N = 32) over a 27.1 W idle floor, so efficiency tracks throughput. For N = 8, 16 and 32 (1 thread) efficiency is 7.20 +/- 0.19, 7.37 +/- 0.19 and 7.36 +/- 0.11 img/s/W, which are not distinguishable.

### DPU-level profile (Vitis AI `vaitrace`, 200 images, one DPU core)

`vaitrace -p --va` run on `dpu_accuracy.py` (container user is not root, so CPU function tracing was off; the DPU data were still produced). Files are in `results/u280/vaitrace/`; `fpga/analyze_vart_trace.py` reproduces the figures from `vart_trace.csv`.

| Item | Value |
|---|---|
| DPU runs traced | 50 (4 images each, as expected for 200 images) |
| DPU run time | 11.360 ms mean, 0.040 ms standard deviation, 11.262 to 11.426 ms range (profiler summary: 11.372 ms) |
| Workload per image | 6.985 GOP |
| Memory traffic per run | weights and bias 22.776 MB, feature maps in 0.587 MB, out 0.004 MB (4 x 1,000 int8 outputs) |
| Average external-memory bandwidth | about 2.05 GB/s |
| Single-core ceiling | 4 / 11.360 ms = 352 img/s (about 2.5 TOPS at 6.985 GOP per image) |

1. The one-thread sweep reaches 88% (N = 4), 94% (N = 8), 98% (N = 16) and 99% (N = 32) of that ceiling. The plateau near 350 img/s is the single DPU core.
2. **Time outside the DPU run** (mean request latency minus N/4 DPU runs of 11.372 ms): 1.55 ms (N = 4), 1.42 (N = 8), 1.14 (N = 16), 0.64 ms (N = 32), and about 1.5 ms for N = 1 and 2. This covers the input and output transfers, VART and XRT submission, and Python. **It is an upper bound on the PCIe DMA cost** (at most about 12% of a 4-image request, about 0.7% at N = 32). For scale, the V100 logs show a 602 KB host-to-device copy taking 0.06 ms; the U280 input for 4 int8 images is the same size, so the true DMA share is probably far smaller, but it was not measured on the U280.
3. **Job-count check:** the compute-unit usage counter from `xbutil examine -r dynamic-regions` read 50 after one 200-image run, 100 after two, and exactly 1,400 after runs totalling 5,600 images (5,600 / 4), with status IDLE and the card healthy after each run.
4. The profiled script's own gaps between runs (3.9 ms) are larger than the sweep's overhead because they include the accuracy script's post-processing and the profiler's cost; they are not used above.

### U280 vs V100

Each cell is throughput (img/s) / mean request latency (ms) / efficiency (img/s/W). V100 values are means of 3 runs of 15 s with `nvidia-smi` board power (pinned memory); the U280 column is 1 thread. Full table: `results/compare/comparison_u280_v100.csv`; plot: `results/compare/u280_vs_v100.png`.

| N | U280 DPU INT8 | V100 PyTorch FP32 | V100 TRT FP32 | V100 TRT FP16 | V100 TRT INT8 | V100 TRT INT8+FP16 |
|---|---|---|---|---|---|---|
| 1 | 77 / 12.9 / 1.77 | 341 / 2.92 / 2.84 | 417 / 2.39 / 3.44 | 937 / 1.06 / 9.74 | 810 / 1.22 / 8.61 | 972 / 1.02 / 10.35 |
| 4 | 309 / 12.9 / 6.83 | 684 / 5.84 / 3.89 | 1045 / 3.82 / 5.03 | 2401 / 1.66 / 16.56 | 1648 / 2.42 / 12.09 | 2454 / 1.62 / 16.68 |
| 32 | 349 / 91.6 / 7.36 | 1012 / 31.6 / 4.81 | 1441 / 22.2 / 5.97 | 4431 / 7.21 / 22.16 | 3853 / 8.29 / 20.29 | 4435 / 7.20 / 22.18 |

1. The V100 is faster than the U280 at every batch size: at N = 32 by 2.9x (PyTorch FP32), 4.1x (TensorRT FP32) and 12.7x (TensorRT INT8+FP16). At N = 1 the latency gap is about 13 ms against 1 to 3 ms.
2. At N >= 4 the U280 is more power-efficient than both FP32 V100 configurations (7.36 vs 4.81 and 5.97 img/s/W at N = 32). It is less efficient than the V100 with TensorRT INT8 and INT8+FP16 at every batch size (22.18 img/s/W at N = 32 for INT8+FP16).
3. Host-to-device copy on the V100 at batch 32 is 1.49 ms, about 21% of end-to-end time for the TensorRT engines. The U280's combined submit-to-completion time cannot be split this way with VART.
4. V100 INT8 is slower than FP16 and INT8+FP16 matches FP16: Volta tensor cores have no INT8 mode, so no INT8 speedup is claimed on the V100.
5. Nominal effective compute at N = 32: about 2.4 TOPS on the U280 (6.97 GOP x 349 img/s) and about 36 TOPS-equivalent on the V100 with TensorRT INT8+FP16 (about 8.2 GOP x 4,435 img/s). The two networks have different operation counts, so these figures are nominal.

## 4. Files

```
README.md
gpu_ref/
  fp32_reference.py        FP32 ResNet-50 reference (GPU)
  gpu_benchmark.py         PyTorch batch-size benchmark with power
  trt_accuracy.py          Top-1/Top-5 of the TensorRT engines on the 5,000 images
  compare_preds.py         per-image agreement of predictions with the PyTorch FP32 reference
  requirements-gpu.txt     pip freeze of the working GPU environment
trt/
  export_onnx.py           PyTorch to ONNX export
  build_engines.py         TensorRT engine builder and INT8 calibration
  bench_trt.py             TensorRT batch-size benchmark with power
  inspect_layers.py        per-layer precision of a built engine
fpga/
  cache_inputs.py          preprocess test images (TF pipeline), cache as int8
  dpu_accuracy.py          DPU accuracy run (VART), per-image predictions
  sweep_dpu.py             batch-size x thread sweep (VART)
  power_log.py             host-side U280 power sampler (xbutil)
  merge_power.py           join sweep windows with the power log
  analyze_vart_trace.py    DPU run times and gaps from a vaitrace vart_trace.csv
  u280_session.sh          container launch and environment setup
  dpu_build/               DPU link config, script, Tcl, xclbin info
  quant/                   config.ini, quantize and compile logs, accuracy logs, eval_quant_local.py
  quant/compiled_U280/     compiled U280 xmodel
  vck5000/                 VCK5000 session script, sysfs power logger, float TF evaluation, platform merge
  vck5000/compiled_8pe/    VCK5000 xmodel used for the results
  vck5000/compiled_8pe_zoo/  Model Zoo quantized graph compiled for the same DPU
report/
  Chirag_Final_Report.pdf  final report
  Final_Report.md          final report as Markdown
data/
  image_list.txt, image_list_5000.txt   the 100 and 5,000 images used (fixed samples, seed 0)
  test_5000.txt            the same 5,000 images with labels
  calib_1000.txt           DPU calibration images, disjoint from the test list
  calib_list_500.txt       INT8 calibration images for TensorRT, disjoint from the test lists
  labels_100.csv           ground-truth labels for the 100 images
  fp32_*.csv, fp32_*.json  golden outputs and summaries (100 and 5,000 images)
  bench/pinned, bench/pageable, bench/trt, bench/trt_int8fp16   benchmark CSVs, metadata and logs
results/
  gpu/                     5,000-image FP32 predictions, TensorRT predictions, agreement
  u280/                    DPU predictions, sweep CSVs, power logs, vaitrace/ profiler output
  compare/                 U280 vs V100 table and plot
docs/
  environment.md           nodes, versions, setup problems and fixes
  index.html               project site
```

The ImageNet validation images are not included; they are read from the shared OCT copy at `/proj/octfpga-PG0/validation`. Generated files (engines, ONNX, calibration caches, the cached input tensors of about 750 MB, and the `u280_min.xclbin` binary) are not committed.

## 5. How to run

### V100 node (from the repository root)

```
python3 -m venv ~/venv-gpu && source ~/venv-gpu/bin/activate
pip install --upgrade pip
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
```

The cu126 wheel is required; the default PyTorch wheel has no V100 kernels. The TensorRT path uses TensorRT 10.4.0.

```
LC_ALL=C ls /proj/octfpga-PG0/imagenet/val | sort > synsets.txt
find /proj/octfpga-PG0/imagenet/val \( -type f -o -type l \) -printf '%f,%h\n' | sed 's#,.*/#,#' > labels.csv

python gpu_ref/fp32_reference.py --images /proj/octfpga-PG0/validation \
    --labels labels.csv --synsets synsets.txt --list data/image_list.txt --out results_100
diff results_100/fp32_predictions.csv data/fp32_predictions.csv && echo IDENTICAL
```

Expected: `IDENTICAL`; Top-1 81%, Top-5 95%. Use `--num 5000` instead of `--list` for the 5,000-image baseline (Top-1 75.02%, Top-5 92.92%). Benchmark and TensorRT scripts: `python gpu_ref/gpu_benchmark.py --help`, then

```
python trt/export_onnx.py
python trt/build_engines.py --precisions fp32 fp16 int8 int8fp16 --batches 1 2 4 8 16 32
python trt/bench_trt.py --help
python gpu_ref/trt_accuracy.py --help
python gpu_ref/compare_preds.py --ref results/gpu/fp32_5000/fp32_predictions.csv \
    --trt results/gpu/trt_accuracy/trt_int8fp16_predictions.csv results/u280/dpu_int8_preds.csv
```

`build_engines.py` expects `trt/resnet50_fp32.onnx` (from `export_onnx.py`) and `data/calib_list_500.txt`. GPU benchmark settings: batches 1 to 32, 15 s per run after 50 warm-up iterations, 3 repeats, power from `nvidia-smi` every 100 ms.

### U280 node

1. **Build the DPU** on an OCT build machine (`fpga/dpu_build/`): `build_u280_min.sh` runs `v++ -t hw --platform xilinx_u280_gen3x16_xdma_1_202211_1` on AMD's `DPUCAHX8H_4ENGINE.xo` with `cons_u280_min.ini` and `sys_link_post_u280_1dpu.tcl`. Copy `u280_min.xclbin` to the shared drive.
2. **Quantize and compile** inside the Vitis AI 3.5 TensorFlow CPU container (`xilinx/vitis-ai-tensorflow-cpu`, image ID `eb1592093201`): the Model Zoo `code/quantize/config.ini` with the calibration paths changed (`fpga/quant/config.ini`), `bash quantize.sh`, then
   `vai_c_tensorflow --frozen_pb quantized_ours/quantize_eval_model.pb --arch /opt/vitis_ai/compiler/arch/DPUCAHX8H/U280/arch.json --output_dir compiled_U280 --net_name resnet50_tf`.
   The 3.5 quantizer writes `quantize_eval_model.pb` (no `deploy_model.pb`). The Model Zoo evaluation script needs its `decent_q` import replaced by loading `fix_neuron_op.so` (`fpga/quant/eval_quant_local.py`), and `--label_offset 1` (its default) with 0-based labels.
3. **Run environment:** the container ships XRT 2.14.418 but the host driver is 2.16.204, so the 20.04 build of XRT 2.16.204 is extracted with `dpkg-deb -x` and bind-mounted over `/opt/xilinx/xrt`; the container's XRM daemon (`xrmd`) must be running; the container runs with the host uid and the card's `/dev/dri`. `fpga/u280_session.sh host` and `source fpga/u280_session.sh inside` do this.
4. **Cache inputs, accuracy, sweep with power:**
   ```
   python fpga/cache_inputs.py --list <test_5000.txt> --images <val dir> --out cache5000 --fixpos -1
   python fpga/dpu_accuracy.py --xmodel compiled_U280/resnet50_tf.xmodel --cache cache5000 --out results/u280/dpu_int8_preds.csv
   python3 fpga/power_log.py --duration 900 --out results/u280/full_power.csv
   python fpga/sweep_dpu.py --xmodel compiled_U280/resnet50_tf.xmodel --cache cache5000 --out results/u280/sweep_u280.csv
   python3 fpga/merge_power.py --sweep results/u280/sweep_u280.csv --power results/u280/full_power.csv --out-prefix results/u280/sweep_u280
   ```
   Run `power_log.py` on the host, outside the container.

5. **Profile and job-count check** (container, xrmd running; host for `xbutil`):
   ```
   vaitrace -p --va -t 30 fpga/dpu_accuracy.py --xmodel compiled_U280/resnet50_tf.xmodel --cache cache200 --out /tmp/p.csv
   python3 fpga/analyze_vart_trace.py vart_trace.csv
   xbutil examine -d <device address> -r dynamic-regions
   ```
   The `usage` count in the `xbutil` output is the number of DPU jobs. Give `vaitrace` the script path itself (not the word `python`). On a node where the user's primary group is not the project group, `u280_session.sh host` adds the project group to the container so `/proj` is readable.

### VCK5000 node

1. **Node and card.** A CloudLab node with the VCK5000 (I used `pc178`): shell `xilinx_vck5000_gen4x8_qdma_base_2`, XRT 2.14.354. Check it with `xbutil examine`.
2. **Overlay.** AMD's prebuilt 8-PE DPU at 350 MHz: `/opt/xilinx/overlaybins/DPUCVDX8H/8PE/dpu_DPUCVDX8H_8PE_350M_xilinx_vck5000_gen4x8_qdma_base_2.xclbin`.
3. **Container.** `bash fpga/vck5000/vck5000_session.sh host` starts the Vitis AI container with `/proj/octfpga-PG0/chiragcs` mounted as `/work` and the overlay folder read-only. Inside it, `source fpga/vck5000/vck5000_session.sh inside` points `XLNX_VART_FIRMWARE` at the overlay.
4. **Model.** `fpga/vck5000/compiled_8pe/resnet50_vck5000_8pe.xmodel` (md5 `5f1ae2f195d54d2f74b5c9cee68d46ee`, target `DPUCVDX8H_ISA1_F2W2_8PE`) is compiled from the same quantized graph as the U280 model and produced every VCK5000 result.
5. **Cache the inputs** as on the U280 (`fpga/cache_inputs.py ... --fixpos -1`).
6. **Accuracy:**
   ```
   python fpga/dpu_accuracy.py --xmodel fpga/vck5000/compiled_8pe/resnet50_vck5000_8pe.xmodel --cache cache5000 --out results/dpu_int8_preds.csv
   ```
   The predictions match the U280 file byte for byte.
7. **Power.** In a second terminal, open another container with `bash fpga/vck5000/vck5000_session.sh host`, then `python3 fpga/vck5000/power_log_sysfs.py --header-from results/idle_power.csv --out vck_power.csv` reads the board sensor every 0.1 s until Ctrl+C. Pass `--bdf` if the card is not at `0000:0d:00.1`. Do not poll `xbutil` during timed runs; it slowed the card by 25 to 30%.
8. **Sweep,** one process per thread count:
   ```
   python fpga/sweep_dpu.py --xmodel fpga/vck5000/compiled_8pe/resnet50_vck5000_8pe.xmodel --cache cache5000 --threads 1 --out results/sweep_vck5000_t1.csv
   python fpga/sweep_dpu.py --xmodel fpga/vck5000/compiled_8pe/resnet50_vck5000_8pe.xmodel --cache cache5000 --threads 4 --out results/sweep_vck5000_t4.csv
   python3 fpga/merge_power.py --sweep results/sweep_vck5000_t1.csv --power vck_power.csv --out-prefix results/sweep_vck5000_t1
   ```
9. **Merge the platforms.** `python fpga/vck5000/compare_platforms.py` writes `comparison.csv` from the result files under `/work/`; the merged result is in `results/comparison.csv`.

## 6. Limitations and departures from the proposal

1. **The two platforms run different networks.** The U280 runs the TF Model Zoo ResNet-50 (6.97 GOP/image); the V100 runs torchvision ResNet-50 (about 8.2 GOP/image) with different trained weights. Throughput and efficiency comparisons are across networks. The accuracy gate is measured against the TF FP32 graph of the same network, not against the V100 reference.
2. **The accuracy gate reference ran on CPU** through TensorFlow, not on the GPU.
3. **The U280 host is Python, not C++.** VART's Python API is used for the accuracy run and the sweep. The single-thread sweep reaches 99% of the DPU-only ceiling at N = 32, so Python overhead is not what limits throughput.
4. **PCIe DMA time is not measured on the U280.** VART reports submit-to-completion time. The DPU profile gives the DPU run time (11.36 ms per 4 images), so the remainder (0.6 to 1.6 ms per request) is an upper bound on DMA plus software overhead. The V100 logs do separate host-to-device time.
5. **XRT native trace produced no output.** `native_xrt_trace=true` (alone and with `opencl_trace`, with `XRT_INI_PATH` set and `runtime_log=console`) created no trace files in the container; the cause was not found. The DPU-level profile from `vaitrace` (per-run DPU time, memory traffic, 50 runs for 200 images) and the job-count check replace the trace check required by the proposal. Device-side XRT profiling would also need `--profile` options at the `v++` link, which this build did not use. One later counter reading during the profiler runs was 50 jobs (one 200-image pass) above my tally and was not re-counted under controlled conditions.
6. **Timing closure of the DPU link was not recorded** (the link used `worstNegativeSlack=-1`); the xclbin loads and runs correctly at the 250 MHz data clock.
7. **Power:** U280 card power from `xbutil` is logged at 4 Hz, but the sensor value changes about once per second (median 1.01 s between changes in the idle log), so a 10 s window holds about 9 independent readings. V100 idle power differs between sessions (36.5 W for the PyTorch runs, 24.7 W for the TensorRT runs; cause not determined), so raw board power is reported and idle is not subtracted. Neither platform's figure includes the host CPU or memory.
8. **The U280 timed path excludes preprocessing** (cached int8 inputs, host RAM). The V100 benchmark times host-to-device, compute and device-to-host only.
9. **INT8 calibration data** are ImageNet validation images disjoint from the test list (the training set is not available on the testbed): 1,000 images for the DPU, a separate list for TensorRT.
10. The DPU is a single-core build at a 250 MHz data clock; a larger build could change the throughput ceiling.

## 7. What I would do with more time

1. Build a multi-core U280 DPU and rerun the sweep, since the profile shows one core is the ceiling.
2. Collect native XRT trace output to confirm DPU kernel timing independently of `vaitrace`.
3. Measure PCIe DMA time directly on the U280.
4. Port the VART host from Python to C++ and measure the host overhead it removes.
5. Count the operations of the torchvision and TensorFlow networks and report the exact ratio.
6. Time one end-to-end 5,000-image run per platform, including JPEG decoding, instead of deriving run times from throughput.

## 8. Code not written by me

- AMD/Xilinx DPUCAHX8H release package (`release_u280_xo`, `DPUCAHX8H_4ENGINE.xo`), linked for the OCT shell using the files in `fpga/dpu_build/`.
- Vitis AI 3.5 tools (`vai_q_tensorflow`, `vai_c_tensorflow`, VART, XRT, XRM) and the Model Zoo model and evaluation script `eval_tf_classification_models_alone.py`; `fpga/quant/eval_quant_local.py` is a copy with one import line changed.
- torchvision ResNet-50 `IMAGENET1K_V1` weights and preprocessing transform.
- TensorRT `IInt8EntropyCalibrator2` interface and the ONNX-parse and engine-build pattern follow NVIDIA's TensorRT documentation and samples.
- All other scripts in `gpu_ref/`, `trt/`, `fpga/` and `fpga/vck5000/`, that is, all the benchmarking scripts, were written in Python by Claude (section 9) from my specifications, together with the two shell session scripts, and then run, checked and edited by me.

## 9. Use of AI

Claude (Anthropic) was used throughout this project:

- To help structure the project proposal (see the original proposal for that statement).
- To troubleshoot the cluster setup (the NVIDIA driver and nouveau conflict, the PyTorch CUDA wheel, the DPU build and its shell mismatch, the Vitis AI container, XRT, XRM and permissions problems, quantizer and evaluation issues), by reading the command output I pasted.
- To write all the benchmarking scripts in Python (`gpu_ref/`, `trt/`, `fpga/`, `fpga/vck5000/`), the comparison tables and plot, `docs/environment.md` and this README, and to review the repository against the assignment checklist.

I ran every command on the cluster myself, checked the results, and reviewed and edited the files before submitting. Claude could not access the nodes. Where Claude's explanation turned out to be wrong I corrected it against measurements: for example the evaluation script's label-offset handling and the DPU's batch of 4. The project idea, platform choices and technical decisions are mine.

U280 host setup: XRT 2.16.204 for Ubuntu 20.04, extracted from the .deb with dpkg-deb -x.
Container image: xilinx/vitis-ai-tensorflow-cpu (image ID eb1592093201, ubuntu2004-3.5.0.250).

VCK5000 setup: shell xilinx_vck5000_gen4x8_qdma_base_2, XRT 2.14.354 (2022.2), DPUCVDX8H 8PE overlay at 350 MHz, Vitis AI 3.5.0.
Results CSVs are in results/.
