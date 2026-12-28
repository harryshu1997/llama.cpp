# World-model kernels on the OnePlus 15 (branch wip/wm-fastest-20261228)

Baseline for all later comparisons: the fastest NPU kernels (tile-order linear layers, tile-order attention) plus
the stand-alone GPU kernels. Results: claude-scratch/wm-models/RESULTS_models_op15.md (data disk), log in research_dev/talks.md.

- `ggml/src/ggml-hexagon/htp/`: NPU library. `wm-linear.h` = linear layers (op_params[8] selects the layout),
  `fa-look.h` / `fa-softmax-tile.h` = attention variants.
- `wm_layer.cpp`: replays a step file on the NPU (or with WM_BACKEND=GPUOpenCL on the GPU), one STEP line per step.
- `steps/`: one transformer layer of Matrix-Game 2.0 (`mg2_*`) and Waypoint-1.5 (`waypoint_*`).
- `gpu/clmm.c`: stand-alone tiled fp16 matmul on the GPU; `gpu/shmem.cpp`: NPU + GPU on one shared buffer.

Build the NPU library (inside ghcr.io/snapdragon-toolchain/arm64-android:v0.3, repo mounted at /workspace):
`sh research_dev/wm/build_skel.sh` -> /b/libggml-htp-v81.so. Build the driver against the phone-side libraries:
`clang++ -O2 -std=c++17 -static-libstdc++ -I ggml/include research_dev/wm/wm_layer.cpp -L <libs> -lggml -lggml-base`.
Run on the phone: `LD_LIBRARY_PATH=<dir> ADSP_LIBRARY_PATH=<dir with the NPU library> GGML_HEXAGON_NHVX=8 ./wm_layer STEPS.txt SECONDS "SENSOR FILES"`.
