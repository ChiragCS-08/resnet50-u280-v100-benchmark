#!/usr/bin/env bash
P=/proj/octfpga-PG0
XCLBIN=/opt/xilinx/overlaybins/DPUCVDX8H/8PE/dpu_DPUCVDX8H_8PE_350M_xilinx_vck5000_gen4x8_qdma_base_2.xclbin
IMAGE=xilinx/vitis-ai-tensorflow-cpu:latest
case "${1:-}" in
  host)
    RN=$(ls /dev/dri/renderD* | head -1)
    docker run -it --rm --network host --user "$(id -u):$(id -g)" \
      --group-add "$(stat -c %g $RN)" -e HOME=/tmp \
      --device /dev/dri \
      -v $P:$P -v $P/chiragcs:/work -w /work \
      -v /opt/xilinx/overlaybins:/opt/xilinx/overlaybins:ro \
      $IMAGE bash ;;
  inside)
    conda activate vitis-ai-tensorflow
    export XLNX_VART_FIRMWARE=$XCLBIN
    echo "firmware: $XLNX_VART_FIRMWARE" ;;
  *) echo "usage: bash vck5000_session.sh host | source vck5000_session.sh inside" ;;
esac
