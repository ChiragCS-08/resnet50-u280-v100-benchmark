#!/usr/bin/env bash

P=/proj/octfpga-PG0
XRT_OVERLAY=$P/chiragcs/xrt_2.16.204_u2004/opt/xilinx/xrt
XCLBIN=$P/chiragcs/dpu_u280/u280_min.xclbin
IMAGE=xilinx/vitis-ai-tensorflow-cpu:latest

case "${1:-}" in
  host)
    docker run -it --rm --network host --user "$(id -u):$(id -g)" \
      --group-add "$(stat -c %g /dev/dri/renderD128)" \
      --group-add "$(stat -c %g $P)" -e HOME=/tmp \
      --device /dev/dri \
      -v $P:$P \
      -v $P/validation:/data/val:ro \
      -v $XRT_OVERLAY:/opt/xilinx/xrt:ro \
      $IMAGE bash
    ;;
  inside)
    conda activate vitis-ai-tensorflow
    export XLNX_VART_FIRMWARE=$XCLBIN
    if ! pgrep -x xrmd >/dev/null; then
      nohup /opt/xilinx/xrm/bin/xrmd > /tmp/xrmd.log 2>&1 &
      sleep 3
    fi
    pgrep -a xrmd && ls -l /opt/xilinx/xrt/lib/libxrt_core.so.2.* 
    ;;
  *)
    echo "usage: bash u280_session.sh host | source u280_session.sh inside"
    ;;
esac
