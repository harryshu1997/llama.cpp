#!/bin/sh
# runs inside the toolchain container: build only the NPU-side library (v81); extra cmake args pass through
set -e
echo "HEX=$HEXAGON_SDK_ROOT TOOLS=$HEXAGON_TOOLS_ROOT"
S=/workspace/ggml/src/ggml-hexagon/htp
cmake -S $S -B /b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=$S/cmake-toolchain.cmake -DCMAKE_INSTALL_LIBDIR=/b/out \
  -DHEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT -DHEXAGON_TOOLS_ROOT=$HEXAGON_TOOLS_ROOT -DHEXAGON_HTP_DEBUG=OFF -DDSP_VERSION=v81 -DPREBUILT_LIB_DIR=toolv19_v81 "$@"
cmake --build /b -j 24
