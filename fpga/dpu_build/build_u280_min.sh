#!/usr/bin/env bash
set -euo pipefail
source /fpga/Xilinx/Vitis/2022.2/settings64.sh
source /fpga/Xilinx/Vivado/2022.2/settings64.sh
source /opt/xilinx/xrt/setup.sh
export PLATFORM_REPO_PATHS=/opt/xilinx/platforms
HERE=$(cd "$(dirname "$0")" && pwd)
DPU_XO=${DPU_XO:-$HERE/release_u280_xo}
cp "$HERE/cons_u280_min.ini" "$HERE/sys_link_post_u280_1dpu.tcl" "$HERE/bit_gen/script/"
cd "$HERE/bit_gen"
v++ -t hw --platform xilinx_u280_gen3x16_xdma_1_202211_1 \
    --save-temps --temp_dir u280_min_imp -l \
    --config ./script/cons_u280_min.ini \
    -o u280_min.xclbin "$DPU_XO/DPUCAHX8H_4ENGINE.xo"
