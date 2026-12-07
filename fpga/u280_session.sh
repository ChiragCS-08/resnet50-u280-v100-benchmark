#!/usr/bin/env bash
# U280 / Vitis AI 3.5 session helper (documents the working environment setup).
#
#   On the pc171 HOST:         bash u280_session.sh host
#   INSIDE the container:      source u280_session.sh inside
#
# Why the overlay: the container ships XRT 2.14.418 but the host driver is 2.16.204.
# xrmd opens /opt/xilinx/xrt/lib/libxrt_core.so by absolute path, so LD_LIBRARY_PATH tricks
# leave it half-old/half-new. Bind-mounting the extracted 20.04 build of 2.16.204 over
# /opt/xilinx/xrt makes every component see one consistent XRT.

P=/proj/octfpga-PG0
XRT_OVERLAY=$P/chiragcs/xrt_2.16.204_u2004/opt/xilinx/xrt   # dpkg-deb -x of the 20.04 .deb
XCLBIN=$P/chiragcs/dpu_u280/u280_min.xclbin
IMAGE=xilinx/vitis-ai-tensorflow-cpu:latest                 # image ID eb1592093201, ubuntu2004-3.5.0.250

case "${1:-}" in
  host)
    # --user/--group-add: /proj/octfpga-PG0 is group-restricted (mode 770), and on some nodes the
    # user's primary group is not the project group, so the project group is added explicitly;
    # the card is /dev/dri. Do not run this from inside a container (docker is host-only).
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
    # (sourced) conda env + firmware + resource manager daemon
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
