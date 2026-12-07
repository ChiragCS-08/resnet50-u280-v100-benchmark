# Environment and Setup Log

Everything here was observed on the nodes during bring-up. Sections 1 to 7 are the Update 1 notes, annotated where Update 2 changed them; sections 8 to 12 are new in Update 2 (the working U280 path). Items marked **TODO** still need to be filled in.

## 1. Nodes used

| Role | Node | Hardware | OS / kernel |
|---|---|---|---|
| FPGA run node (Update 1) | `pc168` (CloudLab/OCT) | Alveo U280, HPE ProLiant DL380 Gen10, 64 cores, ~580 GB RAM | Ubuntu 22.04.2, 5.15.0-187-generic |
| FPGA run node (Update 2) | `pc171` (CloudLab/OCT) | Alveo U280, HPE ProLiant DL380 Gen10, 64 cores, ~580 GB RAM | Ubuntu 22.04.2, 5.15.0-203-generic |
| GPU node | `pc179` (CloudLab) | Tesla V100-PCIE-32GB (PCI `b5:00.0`) | Ubuntu 22.04, 5.15.0-187-generic |
| Build machine | `fpga-tools` (profile `oct-build`) | 4 vCPU, 62 GB RAM, 63 GB disk | Linux |

CloudLab profile used for the FPGA and GPU nodes: **TODO** (record exact profile names and node-type names). Each CloudLab experiment gets a new node allocation; the U280 results were reproduced on two allocations (section 12).

## 2. FPGA node (`pc168`, Update 1 state)

- XRT 2.16.204 (branch 2023.2)
- Shell: `xilinx_u280_gen3x16_xdma_base_1` (platform name `xilinx_u280_gen3x16_xdma_1_202211_1`), device BDF `0000:37:00.1`, Device Ready = Yes
- Check command: `xbutil examine`
- At that time not installed: Vitis, Vivado, Docker, Vitis AI runtime (VART/XIR packages), `/opt/xilinx/overlaybins`, any `dpu.xclbin`. In Update 2 Docker was added and the Vitis AI runtime runs in a container (sections 9 and 10); Vitis and Vivado are still only on the build machine.
- Only platform present: `/opt/xilinx/platforms/xilinx_u280_gen3x16_xdma_1_202211_1`
- The shared project drive `/proj/octfpga-PG0` holds other users' Vitis AI source trees (U280 build flow, no prebuilt U280 DPU) and unrelated `.xclbin` files. Nothing there was modified.

## 3. GPU node (`pc179`)

- Driver 580.178.04 (`nvidia-smi` header shows CUDA 13.0), idle power about 23 W, power cap 250 W
- Python 3.10.12, virtual environment `~/venv-gpu`
- PyTorch 2.14.1+cu126 (see `gpu_ref/requirements-gpu.txt`); TensorRT 10.4.0 for the `trt/` scripts

Problems hit and fixes:

1. `nvidia-smi` failed although the driver packages were installed. `dmesg` showed the GPU was already bound to **nouveau**. Fix:
   ```
   printf 'blacklist nouveau\noptions nouveau modeset=0\n' | sudo tee /etc/modprobe.d/blacklist-nouveau.conf
   sudo update-initramfs -u
   sudo reboot
   ```
2. The default `pip install torch` wheel (cu130) has no kernels for the V100 (compute capability 7.0), even though `torch.cuda.is_available()` returns True. Fix:
   ```
   pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
   ```
   Verified with a real GPU matrix multiply and `get_device_capability(0) == (7, 0)`.

## 4. Build machine (`fpga-tools`)

- Profile `oct-build`. Vitis and Vivado 2023.2 are installed (`/fpga/Xilinx/...`); the DPU link script (`fpga/dpu_build/build_u280_min.sh`) sources the **2022.2** Vitis and Vivado settings from the same tree, so the xclbin was produced by `v++` 2022.2.
- Platform present: `xilinx_u280_gen3x16_xdma_1_202211_1` (same name as the shell on the U280 node)
- Login prints harmless warnings about missing `r.sh` and `Model_Composer` settings scripts.
- Bitstreams are copied to `/proj/octfpga-PG0/chiragcs/` so the FPGA node can reach them before the build machine expires.
- The Vitis AI quantizer and compiler also run on this machine, in the container described in section 9.

## 5. DPU build, first attempt (Update 1 findings)

Source: the DPUCAHX8H download linked from the Vitis AI 2.5 `reference_design` README (`.xo` kernels plus a Makefile-driven link flow). Its README says the XOs were generated with 2021.2.

Findings:

1. The package contains source and `.xo` files, not a ready bitstream.
2. Its Makefile builds U280 against `xilinx_u280_xdma_201920_3`, an older shell than the OCT card's.
3. The link script needs a per-shell file `sys_link_post_cleanup_Mike.<DEVICE>.tcl`. None exists for `202211_1`. The `201920_3` file is 0 bytes and the U55C one contains only a license header.

Changes made at that stage (originals untouched):

```
# Makefile: retarget the U280 platform
sed -i 's/override DEVICE = xilinx_u280_xdma_201920_3/override DEVICE = xilinx_u280_gen3x16_xdma_1_202211_1/' Makefile
# empty cleanup template for the new shell
touch bit_gen/constraints/sys_link_post_cleanup_Mike.xilinx_u280_gen3x16_xdma_1_202211_1.tcl
```

Build command tried (3 engines per SLR, 250 MHz):

```
make build ALVEO=u280 USE_2LV=false SLR0=3ENGINE SLR1=3ENGINE SLR2=3ENGINE ACLK_FREQ=250 DWC_EN=0 2>&1 | tee build_333_try2.log
```

Notes from that attempt:

- The first run (`build_333.log`) stopped at the missing cleanup file.
- The last lines of the `build` recipe are leftover `u50lv` steps that do not apply to U280 and may report an error after `u280.xclbin` is produced; check for the file rather than trusting the exit status.
- Placement constraints in `bit_gen/constraints` were tuned for the older shell, so timing closure was not guaranteed.

**Status (Update 2):** the xclbin used for every result in the README was produced by the link-only flow in section 8, not by the `make` flow above. The outcome of the `make build` run is not recorded here (**TODO**: add it if you want the history complete).

## 6. Golden reference (GPU, FP32)

- Script: `gpu_ref/fp32_reference.py`, torchvision ResNet-50 `IMAGENET1K_V1` weights, FP32, batch 1
- Data: ImageNet validation images from the shared copy at `/proj/octfpga-PG0/validation` (50,000 flat files); labels built from the class folders under `/proj/octfpga-PG0/imagenet/val` (folder name = wnid, 1,000 classes, sorted order)
- Sample: 100 images, seed 0 (list saved in `data/image_list.txt`); the 5,000-image run uses `data/image_list_5000.txt`
- Command:
  ```
  python fp32_reference.py --images /proj/octfpga-PG0/validation --labels ~/gpu_ref_data/labels.csv --synsets ~/gpu_ref_data/synsets.txt --num 100 --out results_100
  ```
- Result on the 100-image sample: Top-1 81%, Top-5 95% (small sample, so noisy; the weights score about 76% Top-1 on the full validation set). On the 5,000 images: Top-1 75.02%, Top-5 92.92%.
- A second run with the same image list produced a byte-identical `fp32_predictions.csv`.

The torchvision weights differ from the Model Zoo's TensorFlow ResNet-50, so the comparison with the INT8 DPU model is cross-network. State this in the write-up.

## 7. Open items (Update 1 list, resolved in Update 2)

- Vitis AI version for the runtime, quantizer and compiler: **3.5**, in the container of section 9.
- VART/XIR installation on the U280 node (no Docker at first): VART 3.5.0 and XIR 3.5.0 are in the container; Docker was installed with apt (section 10).
- Quantizer and compiler environment: `vai_q_tensorflow` 3.5.0 and `vai_c_tensorflow` in the same container.
- Exact CloudLab profile names and reservation details: **TODO** (still open).

---

# Update 2: the working U280 path

## 8. DPU build that produced the xclbin (`fpga/dpu_build/`)

- `build_u280_min.sh` runs `v++ -t hw --platform xilinx_u280_gen3x16_xdma_1_202211_1 -l --config cons_u280_min.ini -o u280_min.xclbin DPUCAHX8H_4ENGINE.xo` on AMD's pre-built kernel object, with the Vitis and Vivado 2022.2 environment. Link time was 4 h 8 min.
- `cons_u280_min.ini`: one kernel instance (`nk=DPUCAHX8H_4ENGINE:1:dpu_0`), `kernel_frequency=0:250|1:100` (data clock 250 MHz, kernel clock 100 MHz), the DPU's seven AXI ports mapped to `HBM[00:31]`, Vivado directives `Explore`, `AggressiveExplore` and `NoTimingRelaxation`, and `compiler.worstNegativeSlack=-1`. `sys_link_post_u280_1dpu.tcl` is the post-link script.
- The result loads and runs at the 250 MHz data clock. The implementation timing summary was not recorded.
- Facts from `u280_min.xclbin.info`: xclbin UUID `dc6121d5-b53a-acd1-5b30-d67a794938b4`, shell static UUID `fb2b2c5a-19ed-6359-3fea-95f51fbc8eb9`, kernel `DPUCAHX8H_4ENGINE`, generated by `v++` 2022.2.
- The model is compiled for the non-DWC `DPUCAHX8H/U280/arch.json` (fingerprint `0x20200000010002a`). The DWC variant has fingerprint `0x20200000010002b` and does not match this xclbin.

## 9. Versions used for the U280 results

| Item | Value |
|---|---|
| XRT on the node | 2.16.204 (2023.2), card shell `xilinx_u280_gen3x16_xdma_base_1`, device address `0000:37:00.1` |
| Vitis AI container | `xilinx/vitis-ai-tensorflow-cpu:latest`, image ID `eb1592093201`, banner `ubuntu2004-3.5.0.250`, Vitis AI git hash `6a9757a`, build date 2023-06-26, workflow `tf1` |
| Inside the container | VART 3.5.0-r217, XIR 3.5.0-r156, XRM 1.5.212, bundled XRT 2.14.418 (replaced by the 2.16.204 overlay, section 10), `vai_q_tensorflow` 3.5.0-dev-cpu, TensorFlow 1.15, Python 3.6 (conda) and 3.8 (system) |
| Docker | 29.1.3 (`docker.io` from apt) |

The container image was saved once (`docker save | gzip`, 2.2 GB) to the shared drive and loaded on each new node with `docker load`. Check the archive with `gzip -t` before loading; loading a file that is still being written fails with an `incomplete deflate data` error.

## 10. Running the model: problems and fixes

1. **Container XRT does not match the host driver.** The container ships XRT 2.14.418; the host driver is 2.16.204. Loading the xclbin failed with `failed to load xclbin: Bad address`. Fix: extract (do not install) the Ubuntu 20.04 build of XRT 2.16.204 with `dpkg-deb -x` into a folder on the shared drive and bind-mount it read-only over `/opt/xilinx/xrt`. Setting `LD_LIBRARY_PATH` is not enough: `xrmd` opens `/opt/xilinx/xrt/lib/libxrt_core.so` by absolute path, so the daemon ended up with half old and half new libraries (`undefined symbol ... hw_context`). The host's own 22.04 build cannot be mounted because it needs a newer glibc.
2. **`VART_XRM_CREATE_CONTEXT_ERROR`.** VART reserves the DPU through the XRM daemon. The container has `xrmd` but nothing starts it. Fix: run `/opt/xilinx/xrm/bin/xrmd` in the container (`fpga/u280_session.sh inside`). With `--network host` a second daemon fails with `Address already in use`, and clients silently connect to the first one; if that container exits, the next run fails again.
3. **`Permission denied` on `/proj` inside the container.** The project folder is group-restricted (mode 770). The container must run with the host user (`--user $(id -u):$(id -g)`) and the project group (`--group-add $(stat -c %g /proj/octfpga-PG0)`). On one allocation the user's primary group was the project group; on another it was not (`gid=136`), which is why the first launch worked and the second did not. Also needed: `--group-add` for the group of `/dev/dri/renderD128`, `--device /dev/dri`, `-e HOME=/tmp`.
4. **Harmless messages at container start:** `sudo: you do not exist in the passwd database` and `[1]+ Exit 1 sudo chown -R vitis-ai-user /opt/vitis_ai/conda` appear because the container runs under the host uid.
5. **Docker is not preinstalled on every allocation.** `sudo apt-get install -y docker.io`, `sudo usermod -aG docker $USER` (log in again), then `docker load`.
6. **Quantizer and evaluation script.** Vitis AI 3.5 writes only `quantize_eval_model.pb` (no `deploy_model.pb`). The Model Zoo evaluation script imports `tensorflow.contrib.decent_q`, which this image lacks; load `vai_q_tensorflow/gen_files/fix_neuron_op.so` with `tf.load_op_library` instead (`fpga/quant/eval_quant_local.py`). The script's `--label_offset` defaults to 1 and adds 1 to the label; with 0-based labels, `--label_offset 0` shifted every label and gave Top-1 0.88%.
7. **Read-only input arrays.** `np.ascontiguousarray` on a memory-mapped file returns the read-only view; VART's `execute_async` needs writable buffers. Copy with `np.array(...)`.
8. **`vaitrace`.** Pass the script path as the program (not the word `python`) with `-p`; use `--va` to get `vart_trace.csv` and `vitis_ai_profile.csv`. The container user is not root, so CPU function tracing is disabled; the DPU data are still produced. `native_xrt_trace=true` (with `XRT_INI_PATH` set) produced no files.
9. **SSH keys.** A key added to the CloudLab portal after an experiment started is not on that experiment's nodes; start a new experiment or install the key by hand.

## 11. Session procedure

On the node (not in a container): `bash fpga/u280_session.sh host`, which starts the container with the mounts and groups from item 3. Inside the container: `source fpga/u280_session.sh inside`, which activates the conda environment, sets `XLNX_VART_FIRMWARE`, and starts `xrmd`. Then run the scripts in `fpga/` as described in the README.

## 12. Checks that the setup is right

- `xdputil query` inside the container reports one DPU core, `DPUCAHX8H_ISA2`, fingerprint `0x20200000010002a`.
- Smoke test (`fpga/dpu_accuracy.py` on the 200-image cache): Top-1 72.50%, Top-5 91.00%, about 3.5 ms per image. The 5,000-image run gives 73.30% and 91.06%, identical on two different node allocations.
- `xbutil examine -d 0000:37:00.1 -r dynamic-regions`: the compute unit `DPUCAHX8H_4ENGINE:dpu_0` shows a usage count that rises by one per 4-image job (50 per 200 images; exactly 1,400 after 5,600 images) and status IDLE afterwards.

Open: native XRT trace output was not obtained, so the DPU-level profile from `vaitrace` replaces it. U280 PCIe DMA time is bounded (0.6 to 1.6 ms per request), not measured. One counter reading during the profiler runs was 50 jobs above the tally and was not re-counted.
