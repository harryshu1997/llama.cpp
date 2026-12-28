#!/bin/sh
# runs inside the toolchain container: build only the NPU-side library (DSP_VERSION, default v81); extra cmake args pass through
# OnePlus 12 with the attention variants: DSP_VERSION=v75 sh research_dev/wm/build_skel.sh -DGGML_HEXAGON_FA_EXP2_HF=ON
set -e
V=${DSP_VERSION:-v81}
echo "HEX=$HEXAGON_SDK_ROOT TOOLS=$HEXAGON_TOOLS_ROOT"
S=/workspace/ggml/src/ggml-hexagon/htp
cmake -S $S -B /b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$S/cmake-toolchain.cmake -DCMAKE_INSTALL_LIBDIR=/b/out \
  -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT -DHEXAGON_HTP_DEBUG=OFF -DDSP_VERSION=$V -DPREBUILT_LIB_DIR=toolv19_$V "$@"
cmake --build /b -j 24
