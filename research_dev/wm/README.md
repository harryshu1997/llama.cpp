# World-model kernels on the OnePlus 15 (branch wip/wm-fastest-20261228)

Baseline for all later comparisons: the fastest NPU kernels (tile-order linear layers, tile-order attention) plus
the stand-alone GPU kernels. Results: claude-scratch/wm-models/RESULTS_models_op15.md (data disk), log in research_dev/talks.md.

- `ggml/src/ggml-hexagon/htp/`: NPU library. `wm-linear.h` = linear layers (op_params[8] selects the layout), `wm-stream.h` = two ops as one stream,
  `fa-look.h` / `fa-softmax-tile.h` = attention variants.
- `wm_layer.cpp`: replays a step file on the NPU (or with WM_BACKEND=GPUOpenCL on the GPU), one STEP line per step.
- `steps/`: one transformer layer of Matrix-Game 2.0 (`mg2_*`) and Waypoint-1.5 (`waypoint_*`).
  Whole Matrix-Game model with its real weights: steps 28 and 29. One layer, current version (start here): `mg2_fuse14.txt` (fp16 residual, step 21, decided by the user on 2026-12-28; block sizes of step 27) and
  `waypoint_layer1.txt` (fp32 residual). Matrix-Game with the fp32 residual: `mg2_fuse12.txt`. Before a new model gets the
  fp16 residual, measure its largest residual value (fp16 ends at 65,504; Matrix-Game: 1,072).
- `gpu/clmm.c`: stand-alone tiled fp16 matmul on the GPU; `gpu/shmem.cpp`: NPU + GPU on one shared buffer.

Build the NPU library (inside ghcr.io/snapdragon-toolchain/arm64-android:v0.3, repo mounted at /workspace):
`sh research_dev/wm/build_skel.sh` -> /b/libggml-htp-v81.so. Build the driver against the phone-side libraries:
`clang++ -O2 -std=c++17 -static-libstdc++ -I ggml/include research_dev/wm/wm_layer.cpp -L <libs> -lggml -lggml-base`.
Run on the phone: `LD_LIBRARY_PATH=<dir> ADSP_LIBRARY_PATH=<dir with the NPU library> GGML_HEXAGON_NHVX=8 ./wm_layer STEPS.txt SECONDS "SENSOR FILES"`.

## Steps on this branch (OnePlus 15, one layer, time inside the NPU, cold = passes at the full clock only)

| step | Matrix-Game 2.0 | Waypoint-1.5 | check |
|---|---|---|---|
| baseline (tile-order kernels) | 27.28 ms | 2.974 ms | - |
| 1a: GELU / SiLU inside the up kernel's output step | 24.57 ms (-9.9 %) | 2.809 ms (-5.5 %) | error 1.1e-7 / 4.4e-7 of the signal against the exact function |
| 2: q, k, v as one matmul | 24.02 ms (-12.0 %) | 2.714 ms (-8.7 %) | same values as the stock kernel (difference 0) |
| 3: block sizes of the down kernel (rows 672, columns 512) / Waypoint: up + SiLU + down as one kernel | 23.01 ms (-15.7 %) | 2.554 ms (-14.1 %) | fused kernel against the chain of the two kernels: Matrix-Game difference 0, Waypoint 2.3e-7 of the signal (rounding: other slab count) |
| 4: residual add inside the f32 output store | 22.67 ms (-16.9 %) | 2.468 ms (-17.0 %) | error 6.5e-16 of the signal against separate add |
| 5: RMS norm inside the next kernel's input conversion | 21.77 ms (-20.2 %) | 2.396 ms (-19.4 %) | error 2e-10 (linear) / 1.3e-9 (fused MLP) of the signal against norm + kernel |
| 6: attention on tile-order tensors (variant 26), q,k,v writes k transposed, o reads tiles | 19.58 ms (-28.2 %) | 2.220 ms (-25.4 %) | attention 9.9e-7 / 3.7e-7 / 2.5e-7 of the signal against variant 20 (fp16 output); q,k,v and o: difference 0 |

Rows 3 and 4 come from a second series (step 2 measured again there: 24.13 / 2.718 ms), row 5 from a third (step 4
there: 22.54 / 2.473 ms). Host side per layer: Matrix-Game 29.57 -> 22.85 ms (17 -> 8 calls), Waypoint 4.55 -> 2.93 ms
(12 -> 4 calls); step 6: Matrix-Game 20.66 ms, Waypoint 2.75 ms. Step 5: a norm costs 0.11 - 0.14 ms inside the conversion against 0.46 ms as a pass of its own.
Matrix-Game keeps up and down as two kernels: its 2,640 rows do not fit fast memory, the fused kernel has to stream
both weight matrices once per row block (8.9 ms against 8.0 ms).

Numbers of one series (3 runs each, interleaved, every run from a matrix unit at or below 40 C); changes against the baseline.

Tools: `med.py RAW` tabulates a replay log (cold passes only, first clock cut); `gelu_fit.py` fits and checks the
activation polynomials; `gen_steps.py` builds step lines; `WM_CHECK=3 ./wm_layer steps/check_act.txt 5 ""` checks the fused activation on the phone, `WM_CHECK=4` with
`steps/check_res.txt` the residual, `WM_CHECK=5` with `steps/check_mlp_*.txt` the fused two-layer kernel.

## NPU + GPU row split of the FFN segment (`gpu/split.cpp`, Matrix-Game, 2,640 rows)

x and y are one shared buffer each; the NPU takes the first rows (norm, up + GELU, down + residual in one call), the
GPU the rest (OpenCL chain queued at once: norm, tiled fp16 matmul, GELU, tiled fp16 matmul, residual). Cold rounds:

| GPU rows | NPU alone, all rows | NPU, its rows alone | GPU, its rows alone | both: NPU part | both: total |
|---|---|---|---|---|---|
| 144 (5.5 %) | 7.85 - 8.04 ms | 7.47 - 7.62 | 4.83 | 7.83 (+3 to +5 %) | 7.83 ms (-0.2 to -2.6 %) |
| 240 (9.1 %) | 7.92 | 7.40 | 5.81 | 7.74 (+4.5 %) | 7.90 (-0.3 %) |
| 336 (12.7 %) | 7.88 | 7.15 | 7.33 | 7.59 (+6.1 %) | 9.81 (+24.5 %) |
| 432 (16.4 %) | 7.94 | 7.07 | 10.14 | 7.51 (+6.2 %) | 12.91 (+62.6 %) |

No gain: the GPU needs 18 microseconds per row (plus 2 ms fixed) against 3 for the NPU, and both slow down when they
run together (GPU +34 %, NPU +3 to +6 %). GPU rows are less exact: 1.2e-4 of the signal (fp16 sums over 8,960
terms) against 2.0e-7 on the NPU rows; f32 partial sums do not fit the GPU's registers (the kernel falls off a cliff:
over 200 ms). GPU kernel notes: 12 rows x 8 outputs per work item is the limit (12 x 32: 1,000x slower); any
arithmetic after the matmul loop in the same kernel (tanh GELU, polynomial GELU, buffer stores) makes the loop 3.5x
slower, so GELU and the residual are kernels of their own. Run: `split G [SECONDS]`, tabulate with `gpu/split_med.py`.

## Waypoint: two passes on one weight read (`steps/waypoint_2pass_*.txt`)

The pass that writes a frame into the history and the first denoise step of the next frame use the same weights.
Run layer by layer together, the linear kernels take 256 rows at once (weights read once); attention stays two
calls, each with its own keys.

| one layer, inside the NPU, cold, median of 3 | time | host side |
|---|---|---|
| one pass | 2.470 ms | 3.264 ms |
| two passes, one after the other | 4.940 ms | 6.520 ms |
| two passes together | 3.482 ms (-29.5 %) | 4.407 ms (-32.4 %) |

Together, per step: norm 0.077, qkv 0.320, attention 2 x 0.73, o + residual 0.257, norm 0.080, MLP 1.292 ms.
Check (`WM_CHECK=6`, `steps/check_rows_wp.txt`): every 256-row kernel gives the 128-row result twice, bit for bit.
The MLP needs the same number of hidden slabs as the 128-row kernel for that (4); with 8 slabs it is 0.02 ms faster
and half of the values differ in the last bit (2.7e-7 of the signal).
With step 5 (norm folded in, `waypoint_2pass_*5.txt`, `check_rows_wp5.txt`): 4.797 ms one after the other, 3.362 ms
together (-29.9 %; host 5.860 -> 4.029 ms), all 256-row kernels bit-identical to the 128-row ones.
Checks 5 and 6 read the first output before the second step runs and clear the output in between (the two outputs
share memory; before 2026-12-28 they did not, and reported "difference 0" for whatever ran last).

## GPU constant memory (`gpu/clmm.c`, `CLMM_SLAB` / `CLMM_UNI`)

The activations of the tiled matmul read from a `__constant` buffer with the vendor's `max_constant_size` attribute
instead of an image (all work items of a row block read the same value: the case the vendor's guide calls fastest).

| constant buffer | constant version | image version |
|---|---|---|
| 1.5 KB (12 rows x 64 inputs), on chip, uniform access | 2.47 - 2.52 TFLOP/s | 2.36 - 2.40 |
| 3.1 KB (12 x 128), on chip, uniform | 2.88 - 2.95 | 2.86 - 2.93 |
| 4.6 KB (12 x 192), no longer on chip | 1.40 | - |
| 36.9 KB (12 x 1536 = one row block of the up kernel) | 1.24 - 1.35 | 3.07 - 3.18 |
| 295 KB (96 rows), each row block its own values | 1.28 - 1.42 | 2.61 - 3.17 |

The on-chip constant memory takes a buffer of 3 KB but not of 4.6 KB. One 12-row activation block is 36.9 KB (up)
or 215 KB (down), one row 3 KB / 17.9 KB. Where the buffer fits, the kernel is as fast as with the image (0 to +8 %);
where it does not, it is 2.2x slower. Not used. (Scalars and the GELU coefficients are compile-time constants.)

## Waypoint two passes with tile-order attention, one masked attention call (`waypoint_2pass_*6.txt`, `*7.txt`)

| one layer, inside the NPU, cold, median of 3 | time | host side |
|---|---|---|
| two passes, one after the other (step 6 kernels) | 4.449 ms | 5.510 ms |
| together, two attention calls | 3.005 ms (-32.5 %) | 3.669 ms |
| together, one attention call (256 queries, 2,304 keys, op param 15 = 128) | 2.669 ms (-40.0 %) | 3.202 ms |

The one call gives each pass its own keys: pass 1 (first 128 rows) does not see the last 128 keys (the frame pass 2
writes), pass 2 not the first 128 (the frame that left its window). Attention: 2 x 0.553 -> 0.754 ms.
Check (`WM_CHECK=7`, `check_attn2pass_wp.txt`): each half against a single-pass call on its own keys: 5.5e-7 of the
signal; without the mask 5.5e-2 (the check sees it). Against two passes of the baseline layer (5.948 ms): -55.1 %.

## One submission per layer (`WM_ONE=1`), and what a call costs

The driver ran every step as a submission of its own. `WM_ONE=1` hands the whole step list to the NPU as one graph
(with `WM_LAYERS=N`: N layers). Cold, median of 3; "host" = wall time on the host per layer.

| one layer | submissions | inside the NPU | host |
|---|---|---|---|
| Waypoint, per step | 4 | 2.226 ms | 2.756 ms |
| Waypoint, one submission | 1 | 2.261 ms | 2.521 ms (-8.5 %) |
| Waypoint, 4 layers per submission | 1/4 | 2.304 ms | 2.470 ms |
| Waypoint two passes, per step | 4 | 2.671 ms | 3.207 ms |
| Waypoint two passes, one submission | 1 | 2.742 ms | 3.108 ms (-3.1 %) |
| Matrix-Game, per step | 8 | 19.34 ms | 20.44 ms |
| Matrix-Game, one submission | 1 | 19.74 ms | 20.28 ms (-0.8 %) |

A submission costs about 0.13 ms on the host; inside one submission an op still costs about 0.03 ms outside its
kernel. Run back to back the ops themselves are 1.5 - 2.5 % slower than with a host round trip between them.
Without the profile (it prints a line per op) the host numbers are the same within 0.01 ms per step.

Cache flushes: after every op the NPU side flushes and empties its whole data cache (any output above 128 KB,
`hex_l2flush`). Library built with `-DHTP_PROBE_NO_FLUSH=ON` (timing probe, results may be stale): Waypoint 2.220 ->
2.109 ms (-5.0 %; host 2.748 -> 2.565), two passes 2.667 -> 2.560, Matrix-Game 19.69 -> 19.16 ms (-2.7 %).

## A whole Waypoint layer as ONE op (layout bit 512; `waypoint_layer1.txt`, `waypoint_2pass_layer1.txt`)

`wm_layer` in wm-linear.h: sources = the layer's weights as one blob (q,k,v | o | up | down), x, key history, value
history, an f32 scratch. q, k, v and the attention output stay in fast memory (the output replaces q tile by tile);
this call's k and v are written to the end of the history, where the attention reads them. The matrix unit is not
handed back between the stages and only the scratch rows are written out of the cache (no whole-cache flush).

| one layer, cold, median of 3 | ops | inside the NPU | host |
|---|---|---|---|
| Waypoint, four ops, per step | 4 | 2.221 ms | 2.748 ms |
| Waypoint, four ops, one submission | 4 | 2.259 ms | 2.516 ms |
| Waypoint, one op | 1 | 2.170 ms (-2.3 %) | 2.408 ms (-12.4 %) |
| two passes, four ops, per step | 4 | 2.667 ms | 3.202 ms |
| two passes, four ops, one submission | 4 | 2.736 ms | 3.104 ms |
| two passes, one op | 1 | 2.677 ms (+0.4 %) | 2.927 ms (-8.6 %) |

Against the baseline layer (2.974 / 4.549 ms; two passes 5.948 / 9.10 ms): one pass -27.0 % inside the NPU and
-47.1 % on the host, two passes -55.0 % and -67.8 %.
Check (`WM_CHECK=8`, `check_layer_wp.txt`, `check_layer_wp2.txt`): against the four ops run one after the other with
the intermediates carried by the host: 0 of 262,144 (one pass) and 0 of 524,288 (two passes) output values differ in
their bits, the history holds the same k and v. The same check with the key mask left out fails (0.42 of the signal).
The gain is the calls: the layer is bound by reading its 92 MB of weights and by the softmax, which stay.
Two of nine two-pass runs measured 2.58 ms: see the next section.

## A layer's speed follows the memory its weights sit in

24 Waypoint layers in one submission, every layer with weights of its own (2.2 GB): 65.0 - 68.9 ms inside the NPU =
2.71 - 2.87 ms per layer, against 2.26 ms for one layer alone. The clock is full in every op. MLP per layer: 1.21 -
1.24 ms for the layers whose buffers were allocated first (0, 1, 6, 7), 1.30 - 1.38 ms (2, 3, 8 - 11), 1.5 - 2.8 ms
(12 - 23). With the buffers allocated last layer first (`WM_ALLOC_REV=1`) the pattern is mirrored (23, 22, 17, 16
fast). The phone had 642 MB free, all of it in blocks of 32 KB or less (`/proc/buddyinfo`: nothing at order 4 or
above; up 4 days 21 h), so most of the 2.2 GB is made of 4 KB pages. Not fixed: needs free large blocks (memory
compaction or a fresh boot, both the phone owner's call).

One memory compaction as root (`/proc/sys/vm/compact_memory`, approved by the user, 2026-12-28) changed nothing:
free blocks stayed at 32 KB or less and the 24 layers at 65 - 67 ms (one op per layer: 64.7 - 67.1 ms, layers 0, 1,
6, 7 at 2.19 - 2.22 ms, the rest 2.35 - 4.1 ms). Why: the buffers come from the page pools of the shared-memory heap
"system" (6.9 GB idle, 3.3 GB while a run holds its 2.3 GB) and return to them, so the same pages come back every
run; the kernel's free memory (0.44 GB) lies in unmovable page blocks (4,101 of 7,761), which a compaction cannot
touch. Waiting between the allocations (`WM_ALLOC_GAP_MS=300`, `1500`) changes nothing either. Open: emptying the
pools (kernel shrinkers) or a reboot.

## Which memory is fast: not the buffer layout, the pages the kernel hands out

24 Waypoint layers, one op per layer, inside the NPU (`lay24.py`, `addr24.py`; drivers switches `WM_BUF_LAYERS`,
`WM_BALLAST_MB`; probe library built with `-DHTP_PROBE_ADDR=ON`):

| layout of the 2.3 GB of weights | total | layers at 2.2 - 2.5 ms |
|---|---|---|
| a buffer per layer (default) | 64.8 - 67.1 ms | 10 - 11 of 24 |
| 4 layers per buffer | 66.4 ms | 10 |
| 12 layers per buffer | 64.2 ms | 11 |
| one buffer, 24 offsets | 67.2 ms | 10 |
| a buffer per layer, taken from the heap "system" directly (no rpcmem) | 64.0 ms | 11 |

- On the NPU side every layer's weights are one contiguous range (0 breaks in 22,528 pages), 98 MB apart, all with
  the same distance between address and physical address. Layers 0, 8, 16 have the same address bits below 16 MB
  and take 2.23, 2.42, 3.02 ms. Offset and position do not decide the speed.
- 12 layers alone: 2.66 ms per layer (6 of 12 at 2.20 - 2.47 ms). After 1.3 GB of unused buffers taken first:
  2.93 ms (4 at 2.43 - 2.45 ms, 8 at 2.8 - 4.0 ms). After 2.6 or 3.8 GB: 3.11 / 2.96 ms, none under 2.6 ms. So the
  speed belongs to the pages a buffer gets on the host side, and the phone now has about 1.1 GB of good ones
  (0.4 GB at full speed), whoever asks first.
- Not available: the heap "qcom,system" (permission denied for the shell user); the page frame numbers of these
  mappings (`/proc/PID/pagemap` reports them as holes); the NPU's translation entries (`qurt_tlb_entry_query`
  keeps the library from loading).
- Open: empty the heap's page pools or reboot, then re-measure; or allocate the weights once, early, and keep them.

## Emptying the kernel's page pools: slow layers become middle ones, fast ones stay four

One write of 2 to `/proc/sys/vm/drop_caches` and one compaction as root (approved by the user, the other user of the
phone had agreed; 2026-12-28 05:12 UTC). Three cold runs before and after, `lay24med.py`:

| 24 Waypoint layers, one op per layer | before | after |
|---|---|---|
| inside the NPU, median of 3 | 64.65 ms | 61.47 ms (-4.9 %) |
| against 24 x 2.20 = 52.8 ms | +22.4 % | +16.4 % |
| layers at 2.30 ms or less | 4 | 4 |
| layers at 2.30 - 2.50 ms | 8 | 15 |
| slower layers (2.6 - 4.0 ms) | 12 | 5 |

The pools went from 6.8 GB to 0, free memory from 0.8 to 5.2 GB: 2.9 GB of it in blocks of 32 KB or less, 1.2 GB in
blocks of 64 KB - 1 MB, 1.0 GB in blocks of 2 and 4 MB, of which 0.6 GB lies in the reserved (CMA) area that these
buffers cannot use. That leaves about 0.4 GB of large blocks = four layers of 97 MB, and four layers are fast, before
and after. Reading: fast = buffers on blocks of 2 MB or more, +9 % on 64 KB blocks, +20 - 80 % on 4 KB pages.
Open: free the file cache too (`drop_caches` = 3) and compact, or reboot.

## After a reboot: 24 layers at 54.35 ms, +2.9 % over 24 x one layer

Plain reboot of the OnePlus 15 (the user's choice, the other user had agreed; 2026-12-28 05:18 UTC), three cold runs
from 40 s after boot, same library, driver and step file:

| 24 Waypoint layers, one op per layer | phone up 4 d 22 h | caches dropped + compacted | after the reboot |
|---|---|---|---|
| inside the NPU, median of 3 | 64.65 ms | 61.47 ms | 54.35 ms (53.22, 54.35, 56.18) |
| against 24 x 2.20 = 52.8 ms | +22.4 % | +16.4 % | +2.9 % |
| layers at 2.30 ms or less / 2.30 - 2.50 ms / slower | 4 / 8 / 12 | 4 / 15 / 5 | 14 / 10 / 0 |
| fastest layer | 2.19 ms | 2.19 ms | 2.17 ms |

The fast layers are as fast as before (2.17 - 2.20 ms): the NPU is not faster, more of the weights lie in good
memory. Free memory 4 s after boot: 3.7 GB, 880 blocks of 4 MB. CPU and GPU limits, thermal state, cooling devices,
VM settings and display state read the same before and after the reboot (`wm-fast/state_pre.txt`,
`state_post0.txt`); changed: memory layout, swap (1.1 GB used -> 0), the set of running apps.
The good state does not keep by itself: a minute after my runs the kernel had shrunk the page pools from 4.0 GB to
0.1 GB, so released buffers go back to everyone. Weights that are to stay fast have to be allocated once and kept.

## Weights kept in one process: the speed holds; two passes over 24 layers

OnePlus 15, 9 - 20 minutes after the reboot, run without waiting for a free phone (the user's instruction); no
program of another user was seen in any 3 s sample, the clock was never cut.

| 24 Waypoint layers, one op per layer, inside the NPU | result |
|---|---|
| two passes per layer (`waypoint_2pass_layer1.txt`), three cold runs | 67.65, 67.75, 69.15 -> 67.75 ms; 24 x 2.677 = 64.2 ms (+5.4 %) |
| one process for 4 min, bursts of 20 passes, 20 s idle between (`WM_BURST=20 WM_REST_MS=20000`, `hold.py`) | 56.05 - 56.32 ms in 11 bursts of 12 (first 56.31, last 56.32); one burst 53.74 ms |
| the same for 1 min, 10 s idle | 55.85 - 55.96 ms in 5 bursts of 6; one burst 53.34 ms |
| the same with the buffers allocated last layer first | 55.91 - 56.01 ms; the fast layers are the last 12, not the first 11 |

Kept weights keep their speed (+6.4 % over 52.8 ms, 11 layers at 2.20 - 2.28 ms, 13 at 2.35 - 2.55 ms). The split
follows the memory, not the position in the pass. Not explained: about one burst in twelve runs 4 % faster with 20 - 23
layers at full speed on the same memory.

## Softmax of the attention: where the time goes, the limit, step 7

`fa_ph.py RAW` prints the phase timers of every attention step. Probe variants (output wrong on purpose) take the
softmax of the tile-order kernel apart; `steps/sm_probe_*.txt`, one attention call, cold, microseconds:

| softmax of variant 26 replaced by | Waypoint 128 x 2,176 | Matrix-Game self 2,640 x 5,280 | Matrix-Game cross 2,640 x 257 |
|---|---|---|---|
| nothing (variant 26) | 555 | 5,658 | 1,377 |
| no row sums (31) | 522 | 5,234 | 1,314 |
| row maxima, then P = S (30) | 363 | 4,446 | 1,193 |
| P = S (27) | 324 | 4,252 | 1,137 |
| threads woken, no work (28) | 305 | 4,027 | 1,044 |
| no softmax at all (29) = the limit | 283 | 4,020 | 914 |

The most a faster softmax can give: Waypoint 272 us per layer (12.5 % of the layer), Matrix-Game 1.64 + 0.46 = 2.1 ms
(10.7 %). Below that the matrix unit decides (Matrix-Game self: busy 3.3 of 4.0 ms). Parts of the softmax phase of the
Matrix-Game self-attention (4.20 ms): exponential 1.50, load + store 1.16, maxima pass 0.50, row sums 0.40, waking the
threads 0.27, running maxima / sums and rescale tiles 0.37 ms. With 4 instead of 8 threads the exponential takes 1.98x
as long, the maxima 1.76x, the sums 1.72x, load + store only 1.16x: memory access in fast memory does not scale.
Waypoint ran its softmax on 4 threads only (256 rows = 4 row vectors, one per thread).

Step 7 (variant 32, the default of the whole-layer op; `steps/*_fuse7.txt`, `sm_*.txt`): the rows go to the threads in
groups of 8, so all 8 threads work and the shares are even; two threads share a row vector of maxima / sums through
byte-masked stores. Same bits as variant 26 (`WM_CHECK=2 check_sm_*.txt`: 0 of 262,144 and 0 of 4,079,616 values
differ; whole layer and two-pass layer against the four ops with variant 26: 0 differ). Cold, median of 3:

| | variant 26 | variant 32 |
|---|---|---|
| Waypoint attention | 553 us | 432 us (-21.9 %) |
| Matrix-Game self / cross attention | 5,639 / 1,384 us | 5,217 / 1,344 us (-7.5 % / -2.9 %) |
| Waypoint layer, one op | 2.193 ms | 2.050 ms (-6.5 %) |
| Waypoint two passes, one op | 2.681 ms | 2.660 ms (-0.8 %; 512 rows already used 8 threads) |
| Matrix-Game layer | 19.67 ms | 19.23 ms (-2.3 %) |

Step 8 (variant 34, now the default of the whole-layer op; `steps/*_fuse8.txt`): during the attention a worker thread
that has finished a softmax job polls up to 400 times (`worker_pool_set_spin`) for the next one before it sleeps, and
the dispatcher skips the wake-up call when enough workers are awake. The jobs come 3 - 15 us apart; a sleep plus
wake-up cost more than that. Same bits as variant 32 (0 of 262,144 / 4,079,616 values differ; whole layer and two-pass
layer against the four ops: 0 differ). Cold, median of 3:

| | variant 32 | variant 34 |
|---|---|---|
| Waypoint attention | 432 us | 373 us (-13.7 %; variant 26: 553 us, -32.5 %) |
| Matrix-Game self / cross attention | 5,180 / 1,321 us | 5,000 / 1,166 us (-3.5 % / -11.7 %) |
| Waypoint layer, one op | 2.050 ms | 2.015 ms (-1.7 %; variant 26: 2.193 ms, -8.1 %) |
| Waypoint two passes, one op | 2.670 ms | 2.596 ms (-2.8 %) |
| Matrix-Game layer | 19.18 ms | 18.82 ms (-1.9 %; variant 26: 19.67 ms, -4.3 %) |
| 24 Waypoint layers (phone up 1 h 57 min, no free 4 MB block) | variant 26: 55.72 ms | 51.44 ms (-7.7 %) |

100 polls: Matrix-Game cross-attention 3 % slower than 400; 1,600 polls: same as 400. Polling through the whole
layer op and not only the attention: Waypoint layer 2.010 -> 2.095 ms, two passes 2.611 -> 2.681 ms (slower; removed).
Left to the limit after step 8: Waypoint attention 373 against 283 us, Matrix-Game self 5,000 against 4,020 us, cross
1,166 against 914 us.

Key block size (`steps/sm_bc_*.txt`, variant 34, op params 12 / 13): Waypoint 1,088 keys per block (2 blocks, the
default) 372 us, 768 (3 blocks) 356 us, 576: 367, 448: 381, 256: 462 us; Matrix-Game self-attention: the default
(1,408 rows x 896 keys) 5,018 us, 640 keys 5,037 - 5,138, 448 keys 5,263 - 5,389 us. Not changed.
The integer exponential (16 instructions): the clamp guards the integer "times 2048" and the final compare + select
zeroes results below 2^-14; no instruction can go without changing bits.
Where the rest is: per head the matrix unit computes the first scores and the last output update + normalisation
while the vector threads wait (Waypoint: 139 of 372 us; Matrix-Game self: about 750 of 5,018 us).

Tried and dropped: scalar stores of the maxima / sums (about 80 cycles each: Matrix-Game 18 % slower); row sums on the
matrix unit (variant 33, the values of variant 20): softmax phase -0.14 ms, matrix unit +0.45 ms, total +1 % (Waypoint
+3.7 %); 7 or 6 vector threads (the NPU has 8 hardware threads and the matrix-unit thread needs one): +4.7 / +12.6 %.

## Step 9: one matrix-unit pipeline across heads and query blocks (variant 37)

The tile-order kernel started every group (head x query block) with the matrix unit alone (first scores) and ended it
the same way (last output update, normalisation) while the vector threads waited. Variant 37 (`fa-look.h`, now the
default of the whole-layer op; `steps/*_fuse9.txt`) runs all groups as one sequence: the scores of the next group are
computed during this group's last softmax, this group's last update and normalisation during the next group's first
softmax. Same jobs, same inputs; it needs a second Q buffer (taken from two buffers the tile-order path never used)
and a third rescale buffer. Same bits as variant 34 (`check_sm_*.txt`: 0 of 262,144 / 4,079,616 values differ;
two-pass masked check as before; whole layer and two-pass layer against the four ops: 0 differ). Cold, median of 3:

| | variant 34 | variant 37 |
|---|---|---|
| Waypoint attention | 373 us | 269 us (-27.9 %; variant 26: 553 us, -51 %) |
| Matrix-Game self / cross attention | 5,042 / 1,199 us | 4,393 / 1,070 us (-12.9 % / -10.8 %) |
| Waypoint layer, one op | 2.000 ms | 1.906 ms (-4.7 %; variant 26: 2.193 ms, -13.1 %) |
| Waypoint two passes, one op | 2.610 ms | 2.357 ms (-9.7 %) |
| Matrix-Game layer | 19.01 ms | 18.32 ms (-3.7 %; variant 26: 19.67 ms, -6.9 %) |
| 24 Waypoint layers (variant 26: 55.74 ms; phone up 2 h 21 min) | 51.62 ms | 49.01 ms (-5.1 %; variant 26: -12.1 %) |

Waypoint attention now: softmax 159 of 269 us (the threads compute all of that time: exponential 43 %, load + store
31 %, maxima 14 %, sums 11 %), waits for the matrix unit 25, fetch waits 22, finish 38 us. Matrix-Game self: the matrix
unit is busy 3.73 of 4.39 ms, so it sets the pace there.
Open: the output tiles of a group are zeroed on the main thread (Matrix-Game: 360 KB per group, part of 0.28 ms
"finish"); an update job with no previous output would skip that.

## Where variant 37 stands against the hardware (probes 38 - 45), step 10

Probes on the pipelined kernel (`steps/pipe_probe_*.txt`, output wrong on purpose; Waypoint attention, cold, 2 runs,
microseconds; "softmax" = the main thread's softmax phase):

| softmax replaced by | total | softmax phase |
|---|---|---|
| nothing (37) | 270 | 160 |
| no row sums (42) | 263 | 154 |
| row maxima, then P = S (41) | 236 | 102 |
| P = S (40) | 233 | 74 |
| threads woken, no work (39) | 231 | 24 |
| no softmax at all (38) | 228 | 11 |
| exponentials + sums on register values, no memory access (43) | 248 | 138 |

Measured, per score vector and thread (139,264 vectors per call): arithmetic alone 13.4 cycles with 8 threads, 13.1
with 4, 13.0 with 2 (scales with the threads, the vector units are not shared); reads and writes of the fast memory
alone (2 reads, 1 write, maximum) 9.2 cycles with 8 threads and 5.0 with 2 (shared: the cost per thread grows 1.8x);
the whole softmax 15.9 - 16.5 cycles with 8 threads, 15.1 with 2. The compiled loops hold 7 packets per vector (4
vectors: 4 for the maxima, 24 for the exponential; 3 multiplies, 2 float add / sub, 3 conversions per vector), so a
packet takes about 2 cycles. Probes that change the packing did not move it: sums kept in qf16 (44) 138 us, eight
exponentials per step (45) 133 us against 138 us.

Lower limits of the parts if each ran alone (Waypoint attention): vector threads 136 us (arithmetic 114), matrix unit
120 us busy, K / V fetch 112 us of waits (3.5 us per key block). They overlap, so the hardware would allow about
140 - 150 us (derived, not measured). Measured: 261 us after step 10. The difference is work of the main thread that
overlaps nothing: transfer calls 18, queue pushes 8, queue pops 17, per-group finish (rescale tiles, store, zeroing)
32, running maximum / sum and wake-ups 24, set-up 19 us.
Matrix-Game self-attention (probes: 1 - 2 cold passes): no softmax 3,434 - 3,518 us, measured 4,222 us after step 10;
the matrix unit is busy 3,728 us of it (3,343 us when the vector threads are idle: the fast memory is shared).

Step 10 (`hmx-queue.h`): a push to the matrix-unit queue made a kernel wake-up call each time; it is skipped while
the queue thread polls. Same bits (`check_sm_*.txt`, whole layer, two-pass layer). Cold, median of 3:

| | before | step 10 |
|---|---|---|
| Waypoint attention | 270 us | 261 us (-3.5 %) |
| Matrix-Game self / cross attention | 4,399 / 1,066 us | 4,222 / 1,069 us |
| Waypoint layer / two passes | 1.911 / 2.446 ms | 1.854 / 2.390 ms (-3.0 % / -2.3 %) |
| Matrix-Game layer | 18.18 ms | 17.89 ms (-1.6 %) |
| 24 Waypoint layers (phone up 2 h 53 min) | 48.90 ms | 47.38 ms (-3.1 %) |

Earlier softmax work (2026-12-14: row sums on the matrix unit, scores copied to the stack, strip order, zero-vector
skip) is either in this kernel or was measured slower; the one idea left from it, a one-pass softmax with the maximum
of the block before, changes rounding and needs an overflow fall-back (not done).

Step 11 (`fa-look.h`, pipelined path): the first output update of a group starts from an empty accumulator and does
not read the old output tiles, so they are no longer zeroed on the main thread (Matrix-Game: 360 KB per group). Same
bits (`check_sm_*.txt`, two-pass case). Cold, median of 3: Matrix-Game cross-attention 1,080 -> 924 us (-14.4 %), self
4,356 -> 4,206 us (-3.4 %), layer 18.01 -> 17.76 ms (-1.4 %); Waypoint attention 261 -> 257 us, layer 1.858 -> 1.855 ms.

## Linear layers against the hardware (`wm_ph.py`, `steps/lin_probe_*.txt`), steps 12 - 14

Phase timers in the linear kernels (`g_wm_ph` in wm-linear.h, shown by `wm_ph.py RAW`) and two probes (layout bits
4096 = no matrix products, 8192 = no weight fetch; results wrong on purpose). Cold, 2 runs, microseconds, after step 14.

Waypoint, the three linear ops of a layer (q,k,v | o | fused MLP), 91 MB through the transfer engine:

| | q,k,v | o | MLP | sum |
|---|---|---|---|---|
| as it runs | 285 | 173 | 970 | 1,428 |
| no matrix products (reading, conversion, activation, stores) | 276 | 168 | 956 | 1,400 |
| no weight fetch (matrix unit back to back, conversion, activation, stores) | 143 | 93 | 484 | 720 |
| neither (input conversion 55, stores 100, activation 57, op overhead) | 84 | 88 | 167 | 339 |
| matrix unit busy, back to back | 79 | 32 | 319 | 430 |

- Reading is the bound: the engine moves 73 - 74 GB/s while it runs (measured: q,k,v 16.8 MB in 230 us), so 91 MB
  need 1.24 ms (derived). The matrix unit needs 0.43 ms (measured, 2.4 ns per 32 x 32 x 32 block), the vector threads
  0.21 ms; both fit under the reading.
- Measured 1.43 ms as three ops, 1.37 ms inside the one-op layer: 10 - 15 % over the reading bound. What is left is
  time in which the engine has nothing queued: the two input conversions (55 us), the last store of the MLP (40 us),
  op overhead (about 20 us per op).
- Whole layer: 101 MB through the engine in 1.62 ms = 62 GB/s on average; at 73.5 GB/s all the time it would be
  1.37 ms (derived). The rest is mostly the attention: it computes for 0.26 ms and reads for 0.12 ms.

Matrix-Game, the six linear ops (2,640 rows):

| | q,k,v | o | xq | xo | up + GELU | down | sum |
|---|---|---|---|---|---|---|---|
| as it runs | 1,767 | 848 | 786 | 837 | 3,190 | 3,426 | 10,854 |
| matrix unit busy | 1,452 | 490 | 484 | 491 | 2,868 | 3,034 | 8,819 |
| no matrix products | 1,100 | 720 | 493 | 707 | 1,692 | 2,467 | 7,179 |
| neither | 831 | 614 | 378 | 602 | 1,399 | 1,088 | 4,912 |

- The matrix unit is the bound: 8.8 ms (measured; the same with no weight fetch, 2.6 ns per block). Reading,
  conversion and stores take 7.2 ms next to it.
- Measured 10.85 ms: 23 % over the bound (12.26 ms = 40 % before these steps). The matrix unit idles 2.0 ms: during
  the input conversion of a row block (3 ops x 0.25 ms), in o / xo where storing a chunk (51 us) takes longer than
  its products (41 us; 2 x 0.35 ms), at the row-block ends of down (0.4 ms).

Steps (same bits: the md5 of every step's full output, `wm-fast/dumpsum.sh`, against the library before; whole-layer
checks `check_layer_wp*.txt`). Cold, median of 3, each step against the library before it:

| step | Waypoint layer | Waypoint two passes | Matrix-Game layer |
|---|---|---|---|
| 12: GELU / SiLU as four chains side by side, the MLP's activation pass on all threads | 1.854 -> 1.721 ms | - | 17.74 -> 17.51 ms |
| 13: f32 + residual output through the transfer engine (from 256 rows), input conversion on all threads that fit | 1.706 -> 1.712 ms | 2.280 -> 2.165 ms | 17.45 -> 16.42 ms |
| 14: fused MLP: W2's first two chunks queued behind W1's last | 1.721 -> 1.669 ms | 2.187 -> 2.130 ms | - |
| all three, one series | 1.839 -> 1.673 ms (-9.0 %) | 2.379 -> 2.144 ms (-9.9 %) | 17.84 -> 16.33 ms (-8.5 %) |

24 Waypoint layers: 47.26 -> 42.86 ms (-9.3 %; 42.79, 42.86, 42.93; phone up 4 h 19 min, no free 4 MB or 2 MB block).

- Step 12: one Horner chain waits for every multiply and add: 100 - 130 cycles per vector on one thread; four chains
  share the waits (SiLU pass 208 -> 58 us). The compiler had dropped the fp16 conversion of the scaled input (it
  folds a conversion that a qf16 step follows), so the first four-chain version gave other bits; both versions now
  keep that value in qf16 in the source and give the bits of the old library.
- Step 13: a store through the cache reads every line before it writes it (16 MB out + 16 MB residual cost 49 MB of
  bus traffic, 0.85 ms). Through the engine: Matrix-Game o 1,178 -> 848 us. With 128 rows the engine's waits cost more
  than they save (+57 us per Waypoint layer), so the cache store stays below 256 rows.
- Measured and not kept: non-temporal vector stores (Matrix-Game store +25 %), 16 rows per step in the new store
  (-0.9 %, inside the spread).
- Trap: op param 14 of a matmul op is the matrix-unit power level (main.c). A probe switch put there set level 1 - 3:
  the matrix unit ran 8.7x slower (15 ns per block) for the rest of the session. The probes use layout bits now.

Not done at that point (same output; see the next section): the next row block's input converted while the matrix
unit works (Matrix-Game), a third weight buffer in o / xo, weights of o fetched while the attention computes.
Not done (output changes): 8-bit weights (halve the reading: Waypoint's bound 1.24 -> 0.62 ms); a residual stream in
fp16 tiles (no f32 conversion or store).

## Why the layer is not at the limit: one transfer engine per thread (step 15), and what is left

A hardware thread has ONE transfer engine: `dmlink` acts on the engine of the thread that calls it, a queue is only a
ring of descriptors, and the transfers of a thread complete in the order they were queued. A second queue used from
the same thread while the first has work never starts (first version of step 15: every Waypoint case hung). So the
thread that waits for its own transfers (the attention for K / V, an f32 conversion for its rows) cannot carry
weights for the next stage without waiting for them too.

Step 15 (`wm-linear.h`, `main.c`, one helper in `fa-look.h`): the matrix-unit thread gets a transfer queue of its
own. `wm_pre_fn` runs as a job of the matrix-unit queue and only queues transfers; the matrix job that reads such a
chunk waits for it on that thread. Used twice: the first two weight chunks of a row block travel during its f32
input conversion; in `wm_layer` the first two chunks of o and the first chunk of up (4.2 MB) travel during the
attention, into fast memory in front of the attention's (only when the attention keeps room for its largest blocks:
`hmx_fa_look_need`). Same bits (md5 of every step's output against the library before: Waypoint layer, two passes,
four ops; Matrix-Game eight ops). Cold, median of 3:

| | before (L58) | step 15 (L61) |
|---|---|---|
| Waypoint layer | 1.665 ms | 1.632 ms (-2.0 %) |
| Waypoint two passes | 2.135 ms | 2.115 ms (-0.9 %; only o's chunks fit next to its attention) |
| Matrix-Game layer | 16.26 ms | 15.96 ms (inside the spread: phase tables equal) |
| 24 Waypoint layers | 42.90 ms (42.78, 42.90, 42.95) | 41.73 ms (41.72, 41.73, 41.82) = -2.7 % |

The attention is 35 us slower next to the 4.2 MB (295 against 260 us untimed part: its key fetches share the bus),
the stages after it wait 95 us less for weights.

Where the Waypoint layer stands (L61, 1,632 us measured; bus rate 73.5 GB/s measured alone): the engine moves
101 MB and the cache stores about 6 MB more: 1,455 us if the bus never idled (derived). The 177 us between:

| the bus idles while | us (derived from the phase tables) | cause |
|---|---|---|
| the attention's main thread works alone (calls, pushes, pops, per-group finish, set-up) | about 100 | our code: one thread drives the pipeline; next step, in the attention files |
| an f32 input is converted (q,k,v; the MLP) and only two chunks fit ahead | about 40 | hardware: two weight buffers is what 8 MB leaves |
| the matrix unit starts a stage / a row block | about 40 | both |

Matrix-Game layer (16.0 - 16.3 ms): the matrix unit is busy 81 % of it (13.2 ms). Its idle time in the six linear
ops (2.0 of 10.8 ms):

| op | idle | cause |
|---|---|---|
| q,k,v / xq / up: input conversion, 240 us each | 0.72 ms | conversion is bus-bound (16 MB of f32 per op) and the matrix unit has no input yet. Converting the next row block during the products needs a second activation buffer (does not fit at 1,344 rows: 3 row blocks, weights read a third time) and a conversion that does not block the main thread. Estimate 0.4 ms (2.6 %); not built |
| o / xo | 0.7 ms | bus-bound, not matrix-bound: 50 MB (32 store, 9 weights, 8 input) = 0.68 - 0.71 ms against 0.84 - 0.90 measured. Tried: next row block's input fetched ahead (second buffer, 896 rows, layout bit 1024): same bits, 900 -> 886 us, the third weight read (+4.6 MB) eats the gain. Not kept. Hardware: 8 MB |
| down: stores of the last slab | 0.39 ms | bus-bound (three stores of 54 us per 30 us product) |

Not kept, measured: a second queue on the main thread (hangs, see above); look-ahead of o / xo's input (-1.6 % of
the op, -0.7 % of the layer, inside the spread).

Step 16 (`fa-look.h`, pipelined path): a group's result was stored before the next group's first output update,
because that update wrote the same tiles, and the main thread waited for the store. With a third O buffer (taken
only from fast memory that is left over, so the block sizes do not change) the update writes the spare and the store
is waited for with the next block's fetches. Same bits (all four step files against L48). Cold, 3 runs each:
Matrix-Game self-attention 4.120 - 4.129 -> 3.979 - 3.990 ms (-3.3 %), cross-attention 0.925 - 0.948 -> 0.905 - 0.928 ms,
layer 16.28 -> 15.91 ms (median; the attention's share is 0.16 ms, the rest is run-to-run spread). Waypoint
unchanged (layer 1.604 / 1.620 ms, 24 layers 41.73 / 41.75 ms: its stores are 32 KB per group).

## A slice of the feed-forward on the GPU next to the NPU (`gpu/clmega.c`): no net gain

Idea: the bus idles during the attention; the GPU copies part of the feed-forward weights into its on-chip memory
then, computes those hidden units from it, and the NPU reads that much less. `clmega.c` (stand-alone OpenCL, GPU
side only): copy-in, a filler kernel (the on-chip memory is lost when the GPU idles), up / SiLU / down for 128 tokens
with the tile kernel of `clmm.c`, copy-out as a check. OnePlus 15, weights 5.2 / 10.5 MB = 640 / 1,280 of the 8,192
hidden units.

| question | measured |
|---|---|
| on-chip content still there after copy-in, 0.4 ms of filler and the products | bursts of 1 - 3 ms: yes, GPU alone 520 of 520, next to the NPU 71 of 71 checked (every 64th). Bursts of 355 ms (first, slow version of the kernel): 58 of 60, two had words overwritten (1,050,360 and 1,824 of 2.6 M): another user of the GPU got in between. Self-check: a burst without the copy fails (41 of 41) |
| copy-in of 5.2 / 10.5 MB | 0.08 / 0.155 ms alone, 0.18 / 0.23 - 0.33 ms next to the NPU |
| GPU products, best form (weights read from the on-chip buffer, tile 8 x 4, input direction in 4 parallel segments) | alone 0.37 / 0.69 ms; next to the NPU 0.54 / 0.88 ms (99 %: 0.62 / 0.97) |
| same from an image (ordinary memory), tile 12 x 8, 4 segments | alone 0.36 / 0.63 ms |
| NPU layer with the GPU burst once per layer | 1.635 -> 1.662 ms (+27 us) / 1.703 ms (+68 us) |
| NPU layer with 2,048 hidden units fewer | 1.635 -> 1.416 ms: 0.107 us per hidden unit = 68 / 137 us for the slice |
| error of the GPU's y against double (fp16 sums) | 4e-3 (4 segments) to 9e-3 (1 segment) on its share |

Verdict: stop here. 640 units: the NPU saves 68 us and loses 27 us to the GPU next to it; the GPU's result (input
ready at 0.73 ms + hand-off 0.10 ms + 0.54 - 0.62 ms) arrives when the NPU's last slab is already storing, so it
needs a pass of its own to be added (1 MB read + store, 30 - 40 us): nothing is left. 1,280 units: the GPU is done
0.15 ms after the NPU. The limit is the GPU's time per hidden unit (0.84 us against 0.107 us on the NPU): at 128
tokens its work items are too few to fill it (the full-rate figure, 3.25 TFLOP/s, is for 2,640 tokens; here 1.6 -
2.1), so only a slice of a few percent fits the window, and the NPU, bound by the bus, gains little per unit.
Row split of Matrix-Game (derived, not run): NPU 16.3 ms and GPU about 126 ms (sum of ops) give 1.13x if neither
slowed the other; the NPU lost 1.7 - 4.2 % next to this small GPU load with on-chip weights and 7 - 16 % next to
matmuls that read ordinary memory (earlier section): 1.06x to 0.99x.

## How far the GPU is from its limit (`gpu/clshape.c`, `gpu/vk/`): the matrix extension doubles it

OnePlus 15 (Adreno 840), GPU alone, nobody else on the phone, GPU timeouts 0. All measured. Shape "up" = 2,640 rows
x 1,536 inputs x 8,960 outputs, "down" = 2,640 x 8,960 x 1,536 (Matrix-Game feed-forward).

Where the OpenCL tile kernel (12 x 8 outputs per work item, fp16 sums) loses half of the 6.5 TFLOP/s arithmetic
peak, up shape, parts removed one at a time (`ABL`):

| removed | ms | TFLOP/s |
|---|---|---|
| nothing | 21.75 | 3.34 |
| output writes | 21.61 | 3.36 |
| weight loads | 16.67 | 4.36 |
| activation loads | 17.74 | 4.10 |
| both loads | 15.50 | 4.69 |
| loads and writes (arithmetic of this kernel only) | 14.08 | 5.16 |
| fp32 sums instead of fp16 | 80.05 | 0.91 |

Of 21.75 ms: 11.2 ms is arithmetic at the peak, 2.9 ms the kernel's own form (96 running sums chained through 128
registers), 6.3 ms operand loads, 0.1 ms writes. Work groups are full from 384 rows on (3.25 - 3.37 TFLOP/s flat).
This kernel form ends at 3.3 - 3.4.

The driver reports `VK_KHR_cooperative_matrix` (`vk/vkcoop.c`: fp16 tiles 64 x {16, 32, 64}, 16 inputs per step, one
subgroup of 64 per tile). `vk/mm.comp` + `vk/vkmm.c` (host wall time, submit to idle; self-check with exact integers
passes; error against double 5.6e-3 up, 1.4e-2 down, the same as the OpenCL kernel):

| shape | OpenCL tile | matrix extension, one dispatch | in pieces of 8 row tiles | rows-first order |
|---|---|---|---|---|
| up | 21.74 ms (3.34) | 19.9 ms (3.72) | 11.96 ms (6.19); 8 x 16 tiles: 11.62 (6.37) | 12.51 (5.91) |
| down | 22.13 ms (3.28) | 12.63 ms (5.86) | 13.12 (5.64) | 12.26 (6.04) |
| 2,640 x 1,536 x 1,536 | | 3.0 - 3.2 ms (3.9 - 4.2) | | |

One big dispatch of the up shape walks the output columns first and reads the activations again per tile; pieces of
512 rows (`VK_ROWS=8`) or the other order (`-DSWAP`) fix it. Tiles 64 x 32 and 64 x 16 are slow (1.66 / 0.93). So a
matrix product on this GPU reaches 6.2 - 6.4 TFLOP/s, 1.9x the best kernel before. Other paths the driver reports:
`VK_ARM_tensors` without a graph extension is no compute path (`VK_QCOM_tile_memory_heap` is one, step 40); the
int8 matrix tiles change results (not tried).

Few rows (OpenCL kernel, kernel time):

| rows | 12 | 24 | 48 | 96 | 192 | 384 |
|---|---|---|---|---|---|---|
| down, plain | 1.86 | 1.87 | 2.14 | 2.44 | 2.51 | 3.44 |
| down, inputs in 16 segments, work group 64 x 1 | 0.40 | 0.44 | 0.52 | 0.96 | 1.86 | 3.68 |
| up, plain | 0.69 | 0.75 | 0.76 | 0.90 | 1.67 | 3.25 |

The 2 ms at few rows is one work item walking its 8,960 inputs in series (2,240 steps of 0.83 us) while the GPU is
not full (3,072 work items at 192 rows). It is not start-up (3 or 20 ms idle before every run: kernel time
unchanged, 2.40 / 2.40 / 2.44 ms at 96 rows; the host's wait grows by 0.6 - 0.9 ms) and not the weights (segments
read the same weights with 16x the work items). The matrix extension at 64 / 128 / 256 / 448 rows: up 0.70 / 1.07 /
1.36 / 2.27 ms, down 0.99 / 0.90 / 1.65 ms.

Attention on this path, per head: QK (2,640 x 128 x 5,248) 1.05 ms, PV (2,640 x 5,280 x 128) 0.98 ms, 3.4 - 3.7
TFLOP/s: 12 heads = 24.4 ms for the two products without the softmax (per head measured, x 12 derived); the OpenCL
attention took 36 ms, the NPU takes 4.0. Products with 128 inputs or outputs load and store every 8 steps.

Build: `glslang -V --target-env vulkan1.3 -S comp -DNT=64 mm.comp -o mm64.spv` (glslang 14 or newer; the NDK's
glslc does not know the extension), `clang vkmm.c -lvulkan -lm`. Run without `LD_LIBRARY_PATH=/vendor/lib64`.

## Shape curves of the NPU, the best row cut, and the split by kind of work (`shape_steps.py`, `gpu/clwork.c`)

OnePlus 15, cold passes at the full clock, library of step 16; nobody else on the phone. `shape_steps.py` writes one
step file per op and block-size family; every row count gets block sizes of its own.

NPU time against the row count (median of 2 runs, best family):

| rows | 32 | 672 | 1,344 | 1,360 | 2,016 | 2,208 | 2,304 | 2,640 |
|---|---|---|---|---|---|---|---|---|
| o (1,536 -> 1,536) | 0.099 | 0.259 | 0.443 | 0.491 | 0.668 | 0.722 | 0.749 | 0.842 |
| up (+ GELU) | 0.415 | 0.843 | 1.642 | 1.692 | 2.488 | 2.679 | 2.909 | 3.357 |
| down | 0.435 | 0.931 | 1.797 | 1.907 | 2.774 | 3.064 | 3.232 | 3.700 |
| self-attention, 5,280 keys | 0.51 | 1.15 | 2.05 | | 3.42 | 3.70 | 3.97 | 4.13 |

- Times move in steps of one tile (32 rows): up 656 -> 672 rows +1 us, 672 -> 688 +34 us.
- A row block costs the larger of one pass over the weights (0.43 ms for the 27.5 MB of up or down, the time at 32
  rows) and the matrix work (about 1.2 us per row): a block under about 350 rows is bound by the weight pass.
- With the block sizes tuned for 2,640 rows, the first row past a block edge costs a whole pass: up 1,344 -> 1,360
  +0.42 ms, down 672 -> 688 +0.41 ms and 1,344 -> 1,360 +0.43 ms, o +0.07 ms. With blocks chosen for the row count
  (equal blocks, or one block for the up to 2,240 rows) the same steps cost 0.05 - 0.11 ms.
- So rows taken away save in proportion only if the blocks are chosen again: down with 16.4 % fewer rows saves 12.4 %
  with the old sizes (3 blocks + 192 rows) and 17.2 % with equal blocks; the up saves 20.2 % (one pass instead of two).
- Fewer, larger row blocks at 2,640 rows do not help: down in 3 blocks (`mc 896 nc 256`, same sums) 3.569 against
  3.592 ms; in 2 blocks with more depth slabs (other rounding) 3.93 - 3.98 ms. Balanced blocks are bound by the
  matrix unit, the passes hide behind it.
- Fewer hidden units at 2,640 rows: -0.34 us per unit in the up, -0.30 in the down, fixed 0.34 / 0.87 ms: 20 % fewer
  units save 15 %.

Row cut of the feed-forward pair, both sides running at once (`vkmm` with `VK_FFN`: up, GELU, down, f32 residual for
the GPU's rows in one submit; error against double 1.5e-2 on those rows; median of 3 cold runs, GPU in a loop):

| NPU rows / GPU rows | NPU alone | NPU next to the GPU | GPU alone | GPU next to the NPU, median / 90 % | pair done after |
|---|---|---|---|---|---|
| 2,640 / 0 | 6.96 ms | | | | 6.96 ms |
| 2,208 / 448 | 5.81 | 6.05 | 5.00 (single runs 4.42) | 5.9 - 6.1 / 6.5 - 6.6 | 6.05 - 6.6 |
| 2,016 / 640 | 5.28 | 5.45 | 7.0 - 7.2 | 9.8 - 10.0 / 10.8 - 11.1 | 9.8 - 10.0 |

Best cut: 2,208 rows on the NPU (the up fits one row block), the last 432 on the GPU: 6.96 -> 6.05 ms, 13 % of the
pair and 5.7 % of the 16.2 ms layer, before two hand-offs (0.10 - 0.22 ms each, measured earlier), the norm of the
GPU's input rows and the GPU's slow runs: 1 - 4 % of the layer is left (derived). The cut by hidden units is worse:
the GPU's GELU and residual passes then cover all 2,640 rows (1,792 units: 6.50 ms alone against 5.86 ms on the
NPU). Costs: a second copy of the pair's weights in row order (55 MB per layer, 1.65 GB for 30 layers) and the
error above on a sixth of the rows. Not wired into the layer. The GPU's rate on these products is 5.5 - 6.3 TFLOP/s
against 21 - 22 on the NPU, so two perfect halves would give 1.27x on the pair; measured parts give 1.15x (the
NPU's weight passes stay, the NPU loses 4 % and the GPU 20 % next to each other, GPU clock unchanged at 1,200 MHz).
For 10 % of the layer the GPU would have to finish 720 rows in 5.2 ms next to the NPU, 1.9x its rate now and above
its arithmetic peak (derived).

Split by kind of work (NPU: matrix products only; GPU: conversion, residual, norm), `steps/mg2_worktype.txt`:

| op at 2,640 rows | as in the layer | product only, tiles in and out | saved |
|---|---|---|---|
| qkv | 1.798 | 1.650 | 0.148 |
| o + residual | 0.909 | 0.658 | 0.251 |
| xq | 0.820 | 0.641 | 0.179 |
| up + GELU | 3.206 | 3.049 | 0.157 |
| down + residual | 3.530 | 3.130 | 0.400 |

With xo as o: 1.39 ms of 16.2 ms is all a GPU could take off the NPU (the NPU's own change, input conversion in
the background, was estimated at 0.4 ms of it). `gpu/clwork.c`, the GPU's job for one row block of 1,344 rows
(residual add, sum of squares, scale, fp16 write; 33 MB moved): best 1.23 ms kernel, 1.81 ms for the host; the NPU
does the same in about 0.13 ms. One such GPU job every 2.7 ms next to the NPU: layer 16.22 -> 17.68 ms (+9.0 %;
down +14 %), next to matrix products on the GPU only +2.4 %. Verdict: no net gain, not combined with the row cut.
The GPU moves memory at 16 - 27 GB/s against the NPU's 73.5, the next matrix product waits for its result at three
places per layer, and this kind of GPU load is the one that slows the NPU most.

## Step 17: the next row block is converted while the matrix unit works on this one (`mg2_fuse11.txt`, `conv_blocks.txt`)

An op with f32 input (qkv, xq, up of Matrix-Game) converted each row block in one go, and the matrix unit waited. Now
a second input buffer is taken when it fits the fast memory (automatic, no layout bit), and the vector threads convert
the next block in small pieces between the column chunks of the current one (`wm_conv_piece`). Two buffers need
smaller row blocks: 3 x 896 or 4 x 672 rows instead of 2 x 1,344, so the weights are read once or twice more.
OnePlus 15, cold, nobody else on the phone; old = library of step 16 with `mg2_fuse9.txt` (7 runs), new (5 runs):

| op | old blocks | old ms | new blocks | new ms |
|---|---|---|---|---|
| qkv | 1,344 / 64 | 1.802 | 896 / 192 | 1.702 |
| xq | 1,344 / 128 | 0.822 | 896 / 192 | 0.706 |
| up + GELU | 1,344 / 128 | 3.253 | 672 / 256 | 3.131 |
| whole layer (sum of 8 ops) | | 16.17 | | 15.85 (-2.0 %) |

The Waypoint layer (128 rows, one block) does not use it: 1.619 ms (9 runs) against 1.612 (21 runs). Its runs fall in
two groups, near 1.57 and 1.62 ms, with any library; three runs per side are too few to see a 2 % change there.

Results are not bit-identical to step 16, on purpose. The fused RMS norm was inlined into the stock conversion; a
second inlined copy gave 1 of 4 million converted values one fp16 step away, although both copies do the same steps:
qf32 registers carry extra bits that a register copy or a spill drops, and the compiler places those differently in
each copy. The norm is now one routine that is never inlined, for two rows at a time (`mm_rms_norm_row2`), so every
path and block size gives the same bits: `conv_blocks.txt` runs each op with 6 block sizes, and all 6 outputs must have
one md5 (they do). Against step 16: 69 of 4,055,040 converted values differ by one step; both versions are equally
close to exact arithmetic (919 against 914 values off by more than half a step). Outputs: relative difference 1.5e-5
(qkv, xq, up) and 2.3e-4 for the whole Waypoint layer, the size of one fp16 rounding (2e-4).

Bit checks up to step 16 compared the first 4 million values of an output. Repeated for `mg2_fuse9.txt` with all
values (`WM_DUMP_N=24000000`): step 16 equals the reference library on all 8 ops.

## Step 18: block sizes of the two attentions (`mg2_fuse12.txt`)

The block chooser of the attention rounded the query rows down: 2,640 rows became a block of 2,624 and one of 16, and
the 16 rows cost a full round over all heads and keys. It now rounds up (tile-order rows are padded anyway), and it
counts the fast memory the pipelined path really takes (Q tiles of two groups, no fetched K / V rows): large key blocks
that fit were refused and silently replaced by the automatic choice. The block sizes in `mg2_fuse12.txt` are the best of
a sweep, given in params 12 / 13. OnePlus 15, cold, nobody else on the phone, 5 runs each, alternating:

| op | old blocks (rows x keys) | old ms | new blocks | new ms | error against exact, old -> new |
|---|---|---|---|---|---|
| cross-attention, 257 keys | 2,624 x 128 | 0.913 | 2,656 x 256 | 0.495 | 8.42e-4 -> 8.45e-4 |
| self-attention, 5,280 keys | 1,408 x 896 | 4.086 | 896 x 1,344 | 3.969 | 1.01e-3 -> 8.7e-4 |
| whole layer (8 ops) | | 15.87 | | 15.29 (-3.6 %) | |

Other sizes for the self-attention (3 runs): 672 x 1,792 3.94; 1,344 x 896 4.09; 896 x 1,536 4.39, 1,344 x 1,024 4.49
and 544 x 2,176 4.46 (no room left for the third output buffer, so the stores wait); 2,656 x 384 4.86. The matrix unit
is busy for 3.70 of the 3.92 ms. Waypoint: same bits as before (its rows are multiples of 32), 1.62 ms.
K and V may now be views into one wide q, k, v tensor (the step from one tile row to the next comes from nb[1]).

## Step 19: rows shared with the GPU from the attention's output to the next q, k, v (`gpu/vk/vklayer.c`): +5 % cold, a loss when it runs on

Where the 15.29 ms of the Matrix-Game layer go (step 18, phase timers, NPU alone):

| op | total ms | matrix unit busy | the rest: it waits |
|---|---|---|---|
| self-attention | 3.97 | 3.70 | 0.27 |
| down + residual | 3.53 | 3.03 | 0.49 |
| up + GELU | 3.13 | 2.87 | 0.26 |
| q, k, v | 1.69 | 1.47 | 0.22 |
| o + residual | 0.91 | 0.49 | 0.42 |
| xo + residual | 0.87 | 0.49 | 0.38 |
| xq | 0.70 | 0.49 | 0.21 |
| cross-attention | 0.50 | 0.23 | 0.26 |
| layer | 15.29 | 12.77 | 2.52 (16 %) |

So the NPU alone cannot get below 12.8 ms at these matrix rates (23 - 25.5 TFLOP/s), whatever the kernels do (derived).

Everything after the self-attention works row by row, so the GPU can take rows through the whole stretch o - residual -
norm - xq - cross-attention - xo - residual - norm - up - GELU - down - residual - norm - q, k, v with ONE hand-off each way
per layer (before: only up and down, two hand-offs for 6 ms of work). `vkseg.h` is that stretch in one Vulkan submit;
`vklayer.c` chains real layers, NPU alone against shared, on one block of memory (no copies). The NPU's graph is queued
once; it computes the attention of the GPU's rows first, signals, and waits inside the queue for the GPU's q, k, v
(`wm_handoff`, layout bit 1024).

GPU alone, 448 rows: 8.4 ms (6.1 TFLOP/s in the products); next to the NPU 14 ms, all of it slower, at an unchanged
1,200 MHz: both sides are at the memory. Cold, 4 chained layers, 12 rounds, NPU clock 2,035 MHz in every pass:

| GPU rows (16 are padding) | NPU alone | shared | GPU signal -> done |
|---|---|---|---|
| 320 | 15.63 ms per layer | 15.12 (-3.2 %) | 9.5 ms, idle at the end |
| 384 | 15.62 | 14.83 (-5.1 %) | 12.9 ms, balanced |
| 448 (4 rounds) | 15.58 | 15.30 (-1.8 %) | 14.4 ms, the NPU waits |

Back to back without pauses, each side in a run of its own (one run each, starts at 39.5 and 41.1 C), ms per layer:

| seconds | 0-5 | 5-10 | 10-15 | 15-20 | 20-25 | 25-30 | 30-35 |
|---|---|---|---|---|---|---|---|
| NPU alone | 19.84 | 21.09 | 21.66 | 21.89 | 22.05 | 22.34 | 22.57 |
| shared, 384 rows | 19.19 | 20.98 | 21.75 | 22.17 | 22.85 | 23.86 | 25.10 |

After about 10 s the GPU's heat costs the NPU more clock than the GPU's rows save: 11 % slower at 30 s. Alternating
passes of 60 ms had shown -13 % there: wrong, both sides then carry the GPU's heat. Compare long runs one side at a time.

Correct: after one layer the NPU's rows are bit-identical, the GPU's rows differ by 8.5e-4 (residual) and 3.5e-3 (q, k, v);
after 4 layers 1.5e-3 / 3.7e-3 on the GPU's rows and 1.7e-4 / 3.9e-4 on the NPU's; two shared runs give the same bits. The
error is the length of the fp16 partial sums: 448 rows against double, q k v: 7.6e-3 with one sum over all inputs, 4.0e-3 with
pieces of 512, 2.2e-3 with 128 (`KSEG`, no slower next to the NPU). The 1.5e-2 of the
older row cut (one sum over 8,960 inputs) fits that, other test data (derived).
Cost: a second copy of the weights in row order, 85 MB per layer, 2.5 GB for 30 layers. Verdict: not for the model.

Traps: the Adreno driver refuses a pipeline that loads and stores cooperative matrices through one binding (two bindings
to one buffer are fine); summing the pieces in f32 through element access hung the GPU once (one timeout, not used again).
Block sizes and row counts for a cut layer: `cut_steps.py`. Per-op NPU times of a run: `gpu/vk/npuops.py`.

## Step 20: one copy of the weights for the NPU and the GPU; what reading them twice costs

Question of the user: why are the weights read twice when the memory is shared, and which data layout avoids it.
Setup of step 19 (`vklayer`, rows of the stretch after the self-attention on the GPU), OnePlus 15, cold.

**One copy works.** `segmm.comp -DTILED` (`segmt.spv`) reads the NPU's own 32 x 32 tiles `[16 input pairs][32 outputs][2]`.
In a 16 x 64 cooperative matrix invocation l holds input l / 4 and outputs 16 j + 4 (l % 4) .. + 3 for j = 0 .. 3 (measured,
not in the specification, `gl_SubgroupInvocationID`, Adreno 840 only). So an invocation reads both inputs of a pair
together and uses them in two products, even inputs and odd inputs; `segel.comp` (push constant `perm`) writes the
activations in the order 0 2 .. 30 1 3 .. 31 to match. `TILED=segmt.spv` for `vkseg` and `vklayer`.

| GPU rows, weights | extra memory per layer | GPU alone | layer, 12 rounds (NPU alone in the same run) |
|---|---|---|---|
| 384, second copy | 85 MB | 8.0 ms | 14.84 (15.71): -5.5 % |
| 384, one copy | 2 MB (cross keys and values) | 9.4 | 15.19 (15.84): -4.1 % |
| 320, second copy | 85 MB | | 15.20 (15.87): -4.2 % |
| 320, one copy | 2 MB | 8.0 | 14.98 (15.71): -4.7 % |

Errors as in step 19 (GPU rows 1.5e-3 residual, 3.7e-3 q k v; the NPU's rows 1.7e-4 / 3.9e-4; two runs same bits).

**One copy saves space, not reads.** Both engines still load the weights into their own on-chip memory:

| probe next to the NPU | GPU steps | layer |
|---|---|---|
| 384 rows, tile order, the NPU's memory | 13.98 ms | -3.6 % |
| 384 rows, tile order, a buffer of the GPU's own | 14.05 | -3.1 % |
| 448 rows, normal | 14.09 | -3.0 % |
| 448 rows, weights always in the GPU's cache (`-DABL`, wrong results) | 11.72 | -11.0 % |
| 448 rows, no group of 64 rows reuses another's weights (`-DSHIFT`, wrong results) | 19.27 | +31 % |

- The groups of rows already share what the GPU has read; one read of 85 MB per layer remains and costs up to 8 points.
- No gain, removed: rows-first dispatch (-2.3 %), issuing the loads of 2 or 4 blocks before the products (+4.8, +3.2 %).
- Cut by hidden units instead of rows (derived, feed-forward pair, 17 % share): 55 MB of weight reads become 9, but the
  input for all rows (8 MB) and the partial sums, written and read again (16 MB fp16, 32 fp32), come on top: 34 - 50 MB,
  plus one more hand-off and the residual over all rows. No layout removes that; the measured version was slower (above).
- Left: fewer bytes per weight for the GPU's rows (8 bit). That changes the output. Not done.

Driver traps (Adreno 840): a write `m[4] = x` with a literal index into a 16 x 64 matrix is dropped (all 64 invocations;
the other 15 are fine) - fill the matrix with that value first; a loop over the elements is right but 10x slower; arrays
of cooperative matrices are refused (-13).

Back to back (heat) not measured for one copy; step 19 with two copies lost after 10 s and this GPU part is no faster.

## Step 21: residual stream in fp16 (`mg2_fuse13.txt`, the default from 2026-12-28 until step 27; changes the output)

Chosen by the user after this test. The fp32 form stays as `steps/mg2_fuse12.txt`. Why not bf16 (the official code's
type): the same bytes, 5 - 8 times the error, and the matrix unit has fp16 instructions only. Kernel: layout bits 128 + 4 + 16 add an fp16 residual in tile order to
the output tiles, 256 + 2 normalise an fp16 tile-order input in place. The fp32 paths give the same bits as before
(Matrix-Game steps and the Waypoint layer).

Speed, Matrix-Game layer, OnePlus 15, NPU alone:

| | fp32 residual | fp16 residual |
|---|---|---|
| cold, median of 4 runs each, alternating | 15.33 ms | 14.40 ms (-6.0 %) |
| o / xo / xq | 0.92 / 0.91 / 0.71 | 0.69 / 0.68 / 0.60 |
| down / up / q k v | 3.54 / 3.15 / 1.70 | 3.29 / 3.12 / 1.67 |
| back to back (whole layer as one graph, wall time), 0 - 5 s | 19.59 | 19.05 (-2.8 %) |
| 40 - 45 s | 22.24 | 21.62 (-2.8 %) |
| 55 - 60 s | 23.67 | 23.07 (-2.5 %) |
| passes in 60 s | 2,728 | 2,780 (+1.9 %) |

Back to back: two runs each in the order fp32, fp16, fp16, fp32, start at 38.4 - 39.5 C.
Error of one op against its fp32 form (`WM_CHECK=9`, `steps/check_r16.txt`): 2.1e-4 = one fp16 rounding; the ops that only
read the residual 2.3e-5.

Error in the real model (`res16_real.py`: Matrix-Game 2.0 weights, two pictures of its repository, 3 blocks of 3 denoising
steps, simulated on the server's CPU; the phone's arithmetic = fp16 inputs and outputs of the linear layers):
- Range: the largest residual value of 12 passes x 30 layers is 1,072 (picture 1); fp16 ends at 65,504.
- One pass on the exact run's inputs, error of the model's output: fp32 residual 0.05 - 0.12 %, fp16 residual 0.14 - 0.28 %,
  bf16 residual with everything else exact 1.1 - 2.1 %. It grows over the layers from 4e-4 to 1.8e-3 and does not run away.
- Whole runs, errors feeding into the next steps, against exact fp32:

| | latents after block 1 / 2 / 3 | frames, PSNR in dB |
|---|---|---|
| picture 1, fp32 residual (now) | 0.1 / 0.2 / 2.9 % | 56.9 / 52.5 / 32.6 |
| picture 1, fp16 residual | 0.3 / 0.5 / 4.2 % | 52.2 / 47.3 / 29.9 |
| picture 1, all bf16 (the official code's precision) | 3.1 / 7.8 / 31 % | 33.1 / 25.6 / 16.3 |
| picture 2, fp32 residual (now) | 0.1 / 0.6 / 0.3 % | 63.9 / 53.2 / 55.9 |
| picture 2, fp16 residual | 0.3 / 1.5 / 0.9 % | 56.6 / 47.5 / 48.3 |
| picture 2, all bf16 | 1.7 / 6.2 / 4.2 % | 44.1 / 35.8 / 36.2 |

A mix with fp32 in some layers was not tried: the error comes a little from every layer. Not covered: more than 3 blocks,
other pictures, the model's own scale and shift around the norm (the phone's test layer has an RMS norm only), the action
module's inner add (rounded once after both adds). The attention's own error is not part of the simulation.

## Step 22: convolutions of the decoders (`htp/wm-conv.h`, layout bit 2048; `gpu/vk/conv.comp`, `vkconv.c`)

Work of the decoders in steady state (official code, shapes only): Matrix-Game 2.0 (Wan 2.1 VAE) 11,415 G multiply-adds per
block of 12 pictures, 85 % of it in three causal 3 x 3 x 3 shapes (384 channels at 88 x 160, 192 at 176 x 320, 96 at
352 x 640); Waypoint-1.5 (taehv1_5) 23 G per latent frame (4 pictures), 3 x 3 with 64 - 512 inputs.

NPU kernel: nothing is unfolded in memory. A row or picture up or down is another tile address; only the one-pixel shifts
left and right are written by the vector threads. A ring of 5 picture rows slides down the picture, the weights (0.5 - 2.7 MB)
stay in fast memory. Same bits as the linear kernel on the unfolded picture in 6 shapes (`WM_CHECK=10`, `check_conv.txt`).
GPU: matrix extension, a zero border around the picture, a neighbour is another start address; error against double
3e-3 - 1.4e-2 (fp16 sums). One output picture, each engine alone, cold (`conv_decoders.txt`):

| shape | NPU | GPU | GPU / NPU | backend's own CONV_2D (one of the 3 pictures) |
|---|---|---|---|---|
| 384 -> 384, 3 x 3 x 3, 88 x 160 | 4.50 ms (24.9 TFLOP/s) | 21.1 ms (5.3) | 4.7x | 89 ms |
| 192 -> 192, 3 x 3 x 3, 176 x 320 | 4.37 (25.7) | 18.2 - 21.3 (5.3 - 6.1) | 4.2 - 4.9x | 89 ms |
| 96 -> 96, 3 x 3 x 3, 352 x 640 | 4.86 (23.1) | 33.9 (3.3); 128 outputs: 27.7 (5.4) | 7.0x | 114 ms |
| 384 -> 192, 3 x 3, 176 x 320 | 3.04 (24.5) | 12.3 (6.1) | 4.1x | |
| 128 -> 64, 3 x 3, 64 x 128 | 0.22 | 0.62 | 2.8x | 3.8 ms |
| 64 -> 64, 3 x 3, 128 x 256 | 0.39 | 0.78 | 2.0x | 6.4 ms |
| 256 -> 128, 3 x 3, 32 x 64 | 0.14 | 0.72 | 5.3x | |

Order matters on the GPU: output channels first, 8 picture rows per dispatch 18.2 ms; one dispatch or pixels first 45 - 48 ms.
Convolutions of a whole block (derived, times x counts): Matrix-Game about 0.94 s on the NPU, 4.1 - 5.1 s on the GPU, next to
1.73 s for the transformer (30 layers x 4 passes). A decoder on the GPU behind the NPU would be the slower stage there. Waypoint:
about 9 ms per latent frame on the NPU, about 27 ms on the GPU, next to 209 ms for the transformer.
Missing: bias, norm, SiLU, upsampling, attention, the picture cache, widths that are no multiple of 32 (44 x 80), long runs.

## Step 23: the decoder's convolutions with a half and a third of the products (`htp/wm-conv.h`, op param 4)

Same decoder, same weights, no training: fast algorithms (Winograd) that are exact in real arithmetic. On this NPU a row up or
down and a picture back are only other tile addresses; only steps along the row move pixels. So the fast algorithm is used
where it is cheap, not on the 3 x 3 square as usual:
- param 4 = 1: F(4,3) along the row only: 1/2 of the products, 6 sums per 4 pixels (the direct kernel writes 3 shifted copies).
- param 4 = 2: also F(2,3) along time, 2 output pictures from 4 input pictures: 1/3 of the products. Needs pictures in pairs:
  the video decoder makes 4 pictures per latent (2 at the 88 x 160 level), so the pair is always there; a picture decoder has none.

One output picture, NPU alone, cold, medians of two runs (`convx_decoders.txt`, `convp_decoders.txt`):

| shape | direct (step 22) | row (1/2) | row + time (1/3) | best |
|---|---|---|---|---|
| 192 -> 192, 3 x 3 x 3, 176 x 320 | 4.37 ms | 2.79 | 1.99 | 2.19x |
| 96 -> 96, 3 x 3 x 3, 352 x 640 | 4.86 | 2.55 | 2.01 | 2.42x |
| 384 -> 384, 3 x 3 x 3, 88 x 160 | 4.50 | 4.01 | 4.05 | 1.12x |
| 192 -> 384, 3 x 3 x 3, 88 x 160 | 2.35 | 1.98 | 1.44 | 1.63x |
| 384 -> 192, 3 x 3, 176 x 320 | 3.04 | 1.96 | - | 1.55x |
| 192 -> 96, 3 x 3, 352 x 640 | 3.17 | 1.77 | - | 1.79x |
| 64 -> 64, 3 x 3, 128 x 256 | 0.39 | 0.18 | - | 2.1x |
| 128 -> 64, 3 x 3, 64 x 128 | 0.22 | 0.10 | - | 2.2x |

384 channels gain little: 160 pixels are 1.25 tiles of blocks and cost 2, and fast memory holds the weights of only 32 - 64
outputs, so the input is read 6 - 12 times.
All convolutions of a decoder (derived, times x counts, 5 % / 24 % of the work in shapes not measured): Matrix-Game block of
12 pictures 0.94 -> 0.50 s, Waypoint latent frame 8.9 -> 7.2 ms.

Checks: `WM_CHECK=11` (`check_convx.txt`), 10 shapes on the phone against double precision, 6,000 samples each, half of them
at the picture's border: direct 2.1e-4, row 1.5 - 1.7e-3, row + time 2.2 - 2.3e-3 relative error, every value written.
`WM_CHECK=10` 6 of 6, Matrix-Game layer 14.4 ms (unchanged).
Accuracy on the real decoder (server CPU, fp16 rounding simulated, real latents, 32 x 48 crop, second block, against fp32):

| arithmetic | products | picture a: PSNR, 8-bit values equal, largest step | picture b |
|---|---|---|---|
| direct, fp16 (the official precision) | 1 | 70.1 dB, 94.8 %, 3 | 76.5 dB, 97.4 %, 1 |
| row | 1/2 | 66.7, 92.3 %, 3 | 72.6, 95.9 %, 2 |
| row + time (time in 95 of 198 calls) | 1/3 | 65.6, 91.2 %, 6 | 71.4, 95.3 %, 2 |
| for comparison: F(4,3) x F(4,3) in space | 1/4 | 61.0, 85.8 %, 11 | - |

Rounding a picture to 8 bits alone is 58.9 dB. The phone's rounding is a little coarser than the simulation (one convolution on
random data: 1.6e-3 / 2.3e-3 on the phone, 1.1e-3 / 1.9e-3 simulated); no picture was decoded on the phone yet. The decoder's output does
not go back into the model (the next block sees latents), so its error does not grow over a long run.
Not done: everything of the decoder that is no convolution (bias, norm, SiLU, upsampling, attention, picture cache).

## Step 24: norm, SiLU, bias and residual inside the decoder's convolution (`htp/wm-conv.h`, op param 5)

A residual block of the Wan decoder is twice RMS norm - SiLU - 3 x 3 x 3 convolution (+ bias), then + input. As steps of their own the
norm, the SiLU and the sum each read and write whole pictures. Now one op does all of it:
- the new pictures come raw, are normalised and activated once in fast memory and written back in passing: the next output channels
  and the next pictures read them there (the decoder's own picture cache);
- the bias is added to one of the 24 products (it reaches every output once), the residual when a result tile is written.

SiLU: 16 segments of a quadratic from a table (`silu_table.py`). The polynomial of the transformer kernels is too coarse here: with
it the decoded picture falls from 70.1 to 62.8 dB, with the table to 68.4 (direct convolutions, official fp16 = 70.1).

NPU alone, cold, ms per output picture, medians of two runs (`convf_decoders.txt`):

| shape | convolution alone | + norm, SiLU, bias | + residual as well |
|---|---|---|---|
| 192 -> 192, 176 x 320 | 2.01 | 2.28 | 2.32 |
| 96 -> 96, 352 x 640 | 1.92 | 2.82 | 2.98 |
| 384 -> 384, 88 x 160 | 4.01 | 4.11 | 4.13 |
| 192 -> 384, 88 x 160 | 1.41 | 1.55 | - |

Matrix-Game block of 12 pictures (derived, times x counts): 0.60 s with everything fused; the bare convolutions are 0.50 s, separate
passes would add at least 0.26 s (bytes / 67 GB/s, the rate the 96-channel kernel reaches), 0.76 s together.
What limits: 192 and 384 channels the matrix unit, 96 channels the vector threads (activation 40 cycles per vector and thread).
Two things made the difference: vector code written stage by stage over 2 - 8 vectors (chain by chain every step waits for the one
before it; the activation took 76 instead of 45 cycles), and the residual queued right behind the write-out of the same
buffer with the transfer's order bit (8.05 -> 5.95 ms per two pictures at 96 channels).

Checks: `WM_CHECK=12` (`check_convf.txt`) 13 of 13 against double precision: results 1.8 - 2.6e-3, activations written back 5.3e-4,
every value written, no other value touched, pixels of length 0.03 - 30. `WM_CHECK=10`, `11` 6 of 6 and 10 of 10. Layers unchanged
(14.40 / 1.63 ms).
Real decoder, all of it with the phone's arithmetic simulated on the server CPU (as step 23, against fp32): picture a 64.8 dB
(90.4 % of the 8-bit values equal, largest step 5), b 70.7 dB (94.8 %, 4); step 23 alone 65.6 / 71.4, official fp16 70.1 / 76.5.
Not done: upsampling, time_conv, 1 x 1 shortcuts, the middle attention, the head (3 outputs), 44 x 80 pictures, long runs.

## Step 25: the whole Matrix-Game decoder on the NPU, real pictures (`vae_export.py`, `wm_vae.cpp`, `vae_check.py`)

The official Wan 2.1 decoder with its own weights, streaming (picture caches, special first latent), 44 x 80 latents to 352 x 640
pictures. `vae_export.py` turns the checkpoint into transformed tile-order weights and a list of ops, `wm_vae.cpp` runs it on the
phone latent by latent, `vae_check.py` compares the pictures with the fp32 decoder. New in `htp/wm-conv.h`:
- the picture cache is a ring: the new pictures overwrite the oldest ones, nothing is moved (op param 6);
- nearest 2x upsampling inside the following convolution (op param 5, bit 16): each vector of the small picture is used twice, the
  large picture never exists in memory;
- 1 x 1 convolutions and the 3 x 1 x 1 time convolution with their bias (op param 4 = 3);
- pictures of width 80 are padded to 96, results beyond 80 are written as zeros (op param 7); the middle attention gets the
  3,520 pixels without the padding (op param 4 = 4) and then runs on the transformer's kernels.
The first 1 x 1 x 1 convolution (16 channels, 3,520 pixels) and the conversion to 8-bit RGBA run on the CPU (0.7 and 2 ms per latent).

Whole decoder, NPU, 6 latents = 21 pictures, medians of 5 cold starts (range +- 1 %), measured:

| latent | pictures | NPU ms | with the host's work |
|---|---|---|---|
| first | 1 | 115 | 117 |
| second (still at full clock) | 4 | 220 | 222 |
| third .. sixth | 4 each | 225, 231, 238, 242 | 228, 234, 241, 245 |

Block of 12 pictures (latents 2 - 4): 0.68 s, 56 ms per picture; step 24 had derived 0.60 s without what was missing. The time
grows inside a run because the heat limiter lowers the clock of the matrix-heavy ops within a second (2036 -> 1710 - 1830 MHz);
at full clock every op takes what it took alone. Share of one latent:

| part | ms | % |
|---|---|---|
| residual blocks 96 channels, 352 x 640 | 71.0 | 31 |
| residual blocks 192 channels, 176 x 320 | 61.1 | 27 |
| residual blocks 384 channels, 88 x 160 | 45.8 | 20 |
| residual blocks 384 channels, 44 x 80 | 13.8 | 6 |
| three upsampling convolutions | 18.1 | 8 |
| output convolution | 9.2 | 4 |
| 192 -> 384 with its shortcut, time convolution, attention, input | 8.8 | 4 |

Accuracy against the fp32 decoder: 65.0 dB (62.9 .. 68.1 per picture), 90.6 % of the 8-bit values equal, largest step 5; official
fp16 71.3 dB, 95.5 %, 5; the simulation of the phone's arithmetic had said 66.0 dB. Rounding to 8 bits alone is 58.9 dB.
A second scene (21 pictures): 70.2 dB (68.8 .. 72.2), 94.5 %, largest step 3.

Found on the way: the transfer engine's strides have 24 bits. A 192-channel picture of 176 x 320 is 21.6 MB, so fetching two new
pictures with one 2-D transfer silently read the second one from a wrong place (steps 23 and 24 timed such pictures, their
checks used small ones; same bytes, so the times stand). Large pictures are now moved one by one.

Run: `vae_export.py VAE.pth LATENTS.npy DIR`, DIR to the phone, `wm_vae DIR DIR/pics.f16`, `vae_check.py ref ..` and `cmp ..`.
Checks: `WM_CHECK=10`, `11`, `12` 6 of 6, 10 of 10, 13 of 13. Memory 2.5 GB (2.2 GB pictures and caches).
Not done: long runs, decoding next to the transformer in one process.

## Step 26: where the Matrix-Game layer is stuck: the matrix unit's own rate; results stored 9 cycles faster (`htp/hmx-utils.h`)

OnePlus 15, cold, 2,035 MHz. The matrix unit is busy for 12.7 - 13.0 of the layer's 14.2 - 14.4 ms. A probe with nothing but matrix
products on addresses in fast memory gives its rate, cycles per pair of tiles (32 x 32 x 32 products) for D pairs per output tile:

| D | 1 | 2 | 4 | 8 | 16 | 32 | 48 |
|---|---|---|---|---|---|---|---|
| clear, multiply, `mxmem(..):after.hf = acc` (before) | 18.2 | 10.8 | 7.69 | 6.12 | 5.63 | 5.23 | 5.12 |
| multiply, `cvt.hf = acc(2)`, `mxmem(..) = cvt` (now) | 21.0 | 10.5 | 5.25 | 5.04 | 5.00 | 4.94 | 4.93 |
| store of one output behind the next multiply | 20.0 | 10.0 | 5.13 | 5.05 | 5.00 | 4.94 | 4.93 |

- 4.93 cycles is the floor, 27 TFLOP/s: two outputs per weight instruction (`:deep`) 5.1 - 5.4 from D = 4 on, other addresses no change.
- The converting store gives the same bits as the old one. Rs must be 2: with 0 negative results become 0, with 258 half of the
  values are one step off. In the kernels the gain is smaller than in the probe, the old attention job had no clear to save.
- The vector threads slow the matrix unit: they share the bandwidth of the fast memory. Self-attention: Q K^T 6.0 and P V 5.5 cycles per
  pair, without the softmax 5.45 and 5.02. It does not matter WHERE the data lies: loads, stores or copies in 7 different megabytes
  cost the same (5.8 - 5.9 at D = 4, 5.2 - 5.4 at D = 42; one conflict case 6.3). So no data layout avoids it.
- Block sizes of the down layer: 7 combinations within 1 %.

| cold, 4 runs each, alternating (Waypoint before: 3) | before | now |
|---|---|---|
| Matrix-Game layer | 14.41 ms (14.29 - 14.45) | 14.16 (14.11 - 14.18), -1.8 % |
| Waypoint layer (bound by the memory bus) | 1.629 | 1.627 |
| decoder, latents 2 - 4 (3 runs) | 681 | 675, -1 % |

What a layer needs at 4.93 cycles per pair with nothing in the way (derived): 11.5 ms. Of the 14.16 ms about 1.2 are the shared fast
memory and 1.5 are times without a product to do (starts and ends of the 8 ops). Below 11.5 ms only fewer products help.

Same bits as before: every step of both layers (`dumpsum.sh`), 21 decoded pictures. `WM_CHECK=9` 6 of 6, `10` 6 of 6, `11` 10 of 10, `12` 13 of 13.

**Fewer products: 7 instead of 8 (Strassen), looked at, not built.** One level on the linear layers, exact in real arithmetic, a known method.
At most 1.09 ms of the layer for all six linear ops, 0.73 ms (5 %) for up and down (derived, before the extra sums and the smaller
blocks: 7 input blocks must be in fast memory instead of 4). Error with the real weights, server CPU, the phone's arithmetic
simulated as in step 21 (`res16_real.py`, variants s16 and sf), 3 blocks, frames against exact fp32, PSNR in dB by block:

| | picture 1 | picture 2 |
|---|---|---|
| fp16 as now | 52.2 / 47.3 / 29.9 | 56.6 / 47.5 / 48.3 |
| 7 products in up and down only | 50.1 / 41.6 / 32.6 | 56.5 / 48.0 / 51.0 |
| 7 products in all linear layers | 46.7 / 38.0 / 21.8 | 56.2 / 52.0 / 51.1 |
| all bf16 (the official code's precision) | 33.1 / 25.6 / 16.3 | 44.1 / 35.8 / 36.2 |

So only for up and down. One pass on the exact run's inputs: 1.7e-3 now, 1.7 - 2.0e-3 with 7 products in any form tried.

**8 bit.** The matrix unit needs the same 4.98 cycles per 2 KB of activations for ub x b and f8 x f8, twice the products per cycle (rate
only: the 64 x 32 tile was assumed, values not checked). That changes the output; its error in the model was not measured.

## Step 27: fp16 towards its floor: the matrix unit's idle time from 1.55 to 0.48 ms per layer (`mg2_fuse14.txt`, the default now)

No change of the bit width. Accounting from the event trace (`GGML_HEXAGON_PROFILE=3 GGML_HEXAGON_OPTRACE=16000`, 8 cold passes, medians, us). Floor =
4.93 cycles per pair of 2 KB tiles; idle = the matrix unit has no job.

| op | step 26 | now | floor | busy now | idle now | what changed |
|---|---|---|---|---|---|---|
| q, k, v | 1629 | 1507 | 1389 | 1489 | 16 | transposed k tiles leave through the transfer engine, no norm next to them |
| self-attention | 3908 | 3800 | 3184 | 3742 | 56 | block search, cache flush and unit hand-back gone |
| o, xo | 668, 661 | 544, 544 | 463 | 495 | 48 | weights stay in fast memory, second input buffer, residual added in the matrix unit |
| xq | 576 | 530 | 463 | 507 | 25 | weights stay, norm of the next block in the background |
| cross-attention | 508 | 349 | 173 | 221 | 132 | all keys in one block |
| up + GELU | 2985 | 2964 | 2702 | 2842 | 121 | first block handed over row tile by row tile |
| down | 3221 | 2974 | 2702 | 2940 | 33 | residual in the matrix unit, input fetched in shares |
| sum | 14158 | 13212 | 11539 | 12733 | 479 | |

Cold, alternating, 4 runs each, one graph per layer: 14.13 (13.93 - 14.13) -> 13.29 ms (13.29 - 13.29), -6.0 %. Waypoint layer 1.64 -> 1.64 (bound by the bus).

What is in the kernels:
- `main.c`: an op whose tensors all went through the transfer engine leaves nothing in the cache, so its output is not flushed (`g_op_direct`; the first such op
  after one that used the cache still flushes). Between ops of our kernels in one graph the matrix unit stays with its thread (`op_keeps_hmx`).
- `wm-linear.h`: weights that fit whole beside the row buffers are read once (`w_keep`; o read its 4.7 MB two or three times and was at the limit of the bus);
  a tile-order input has a second buffer, filled in shares with every job (`ahead`; in one piece it held up the weights queued behind it); an fp16 residual is a
  second product with the unit matrix inside the job (`res_mx`); the first block's rows are handed over as they arrive (`wm_ready`); the output buffers wait for their
  last store explicitly (`o_seq`).
- `worker-pool`: `worker_pool_start` / `worker_pool_finish`, jobs on the vector threads while the caller goes on.
- `fa-look.h`: one key block per group (Bc >= keys), used by the cross-attention.

Accuracy. The residual is rounded once instead of twice. Against double, every 97th row (`WM_CHECK=9` prints it): o 2.95e-4 -> 2.08e-4 = the best fp16 can do,
down 4.93e-4 -> 4.38e-4. Cross-attention in one block against exact arithmetic, 378 rows: 8.5e-4 -> 7.4e-4. The Matrix-Game decoder uses the new residual form too:
65.0 dB against fp32 as before, worst picture 62.9 -> 63.0. Everything else has the same bits as step 26: with the new residual form switched off the 8 outputs of the
layer (former block sizes) and the 21 decoded pictures are identical; Waypoint identical. `WM_CHECK=9` 8 of 8, `10` 6 of 6, `11` 10 of 10, `12` 13 of 13.

Two traps:
- A store nobody waited for (one key block, last group) left one transfer in the queue. Every later op then waited for the wrong transfer and computed on data that
  had not arrived: faster and wrong. Step-by-step comparison did not show it. `WM_DUMP` with `WM_ONE=1` now runs all steps as one graph twice, every output in memory of its own.
- Buffers the matrix unit reads must start on 2 KB: the low address bits are an offset inside the tile (the residual behind the 256 bytes of scales was read shifted).

What is left, 1.67 ms: 1.19 ms the matrix unit is busy but below its rate (self-attention 0.56, down 0.24, up 0.14, q k v 0.10; the first jobs' wait for their rows is
in it), 0.48 ms idle (cross-attention 0.13: its softmax takes longer than its products; up 0.12: GELU and norm share the vector threads).
Decoder, latents 2 - 4, 3 cold runs each, alternating: 695 (688 - 698) -> 690 ms (686 - 694), no more than the drift between runs.

After that commit: the pieces of the next block's norm are started, not waited for, and the rows are handed over by the same flags (`wm_conv_piece`). up 2964 -> 2906 us
in the trace, layer 13.27 (13.20 - 13.28) -> 13.19 ms (13.19 - 13.20) inside the NPU, 5 cold runs each, alternating, same bits. The host's time per pass
(13.83 / 13.87 ms, one layer per submission) does not show it.

**Why self-attention stays 0.6 ms above its floor: both units are nearly full.** Of 3.85 ms the products take 3.74 and the softmax on the vector threads 3.3 - 3.4.
Probes (variants 38 - 43), time inside the products: no softmax 3.33 ms, scores copied only 3.56, plus the pass for the row maxima 3.69, real 3.77.
Two ways to take the second read of the scores away, both slower, not in the branch:

| | products | softmax | attention |
|---|---|---|---|
| now | 3.74 ms | 3.3 - 3.4 | 3.85 - 3.9 |
| scores copied to cached memory in the maxima pass, second pass reads the copy | 3.52 | 3.90 | 4.31 |
| no maxima pass from the second key block on (maxima kept in registers; ceiling, no repair of rows that exceed the old maximum) | 3.59 | 3.56 - 3.66 | 3.97 - 4.07 |

Without any weight transfer (layout bit 8192) up is 30 us and down 72 us faster inside the products, q k v no faster: transfers are not what holds the linear layers.
So with these algorithms in fp16 the practical limit is an estimated 13.0 - 13.2 ms, not 11.5. Below that only fewer products help (step 26: 7 instead of 8 in the
feed-forward, at most 0.73 ms, derived).
Not measured: long runs.

## Step 28: the whole Matrix-Game 2.0 transformer with its real weights: against the unmodified backend, and how far from the limit

30 layers, 2640 tokens per block of 12 pictures, 3 denoising passes and one history pass per block, fp16, 362 ops per pass, 4290 MB in 9 buffers (more than the
NPU can map at once: 2 remaps per pass, 1.0 ms). `model_export.py` writes the program, `wm_model.cpp` runs it, `model_check.py` checks it; `stock_export.py` and `wm_stock.cpp` are the same model as
a plain ggml graph for the unmodified hexagon backend (upstream 80d05b1).

**Against the unmodified backend** (commit 5d7f56151, cold, 3 alternating rounds, median ms per denoising pass)

| | ours | unmodified | unmodified, frame attention rewritten for it |
|---|---|---|---|
| first block | 478 (475 - 480) | 1838 (1826 - 1849), 3.8x | 1290, 2.7x |
| with history | 550 (547 - 553) | 2196 (2174 - 2213), 4.0x | 1757, 3.2x |
| without pauses, per block 0 / 1 / 2 | 2090 / 2637 / 2734 | 7363 / 8780 / 8784 | |

Pictures against fp32, PSNR by block: ours 42.7 / 33.2 / 17.8, unmodified 43.6 / 34.7 / 18.4, fp16 simulated 52.2 / 47.3 / 29.9, bf16 (the official
precision) 33.1 / 25.6 / 16.3. Later blocks drift apart in every variant, so only the first block says something about accuracy.

**Since then** (same series method, both in turn)

| ms | commit 5d7f56151 | now | |
|---|---|---|---|
| denoising pass, first block | 474.6 (474 - 477) | 457.2 (456 - 459) | -3.7 % |
| denoising pass with history | 545.0 (540 - 549) | 529.3 (527 - 531) | -2.9 % |
| history pass | 546.6 | 513.9 | -6.0 % |
| without pauses, per block 0 / 1 / 2 (2 runs) | 2061 / 2607 / 2698 | 1976 / 2504 / 2597 | -4 % |

Against the unmodified backend that makes about 4.0x and 4.1x (derived: not the same series).

The parts, from shorter comparisons (single runs unless noted; they add up to more than the 15.7 of the final series):

| change | file | ms per pass with history |
|---|---|---|
| vector loops in the order of the memory's banks, transpose in registers | `wm-real.h`, `wm_transpose_pair` | 549.1 -> 544.8 (3 rounds) |
| norm of 64-column heads on transposed tiles (one sum per head, post bit 8) | `wm_norm_rope_t` | about -8 (a3 20.1 -> 13.2, a5 7.9 -> 6.3) |
| finished buffers stored one per job behind the weights, later norms on 3 threads | `wm_ext_late`, `WM_BG_NORM` | about -7, same bits |
| history pass ends after the last layer's q, k, v (nothing reads the rest) | `model_export.py` | -16 per block |

**How far from the limit** (denoising passes with history of one cold run, the phone cooler than in the series above, `GGML_HEXAGON_PROFILE=2`, ms). Floor = 4.93 cycles per pair of 2 KB tiles at 2036 MHz.

| | ms | whose |
|---|---|---|
| matrix products at the unit's measured top rate | 385.2 | floor |
| core clock below its top | 30.7 | chip |
| products running slower than the top rate | 52.2 | chip: about 24 the matrix unit's own limiter, about 30 the vector threads on the same memory (split derived) |
| no product to do | 48.3 | ours |
| host, start, remaps | about 6.5 | mostly the driver |
| whole pass | 523 (529 in the series) | |

So the floor is 73 - 74 % of the pass, and what fp16 with these algorithms can reach on this chip (about 474 ms, derived) about 90 %. By op, ms per pass:

| op | n | time | floor | clock | slow | idle |
|---|---|---|---|---|---|---|
| self-attention | 30 | 123.5 | 96.7 | 5.4 | 17.4 | 4.0 |
| down | 30 | 108.4 | 81.9 | 11.7 | 13.2 | 1.6 |
| up + GELU | 30 | 97.2 | 82.7 | 4.3 | 8.0 | 2.2 |
| q, k, v | 30 | 61.1 | 42.5 | 5.4 | 4.9 | 8.2 |
| xq, o, xo | 90 | 57.4 | 43.5 | 2.3 | 4.6 | 7.1 |
| action modules, linear | 90 | 41.9 | 31.8 | 0.7 | 4.6 | 6.0 |
| frame attention (vector threads only) | 15 | 11.2 | 0 | 0.2 | 0 | 11.0 |
| cross-attention | 30 | 11.1 | 5.8 | 0.5 | 0.2 | 4.6 |
| keyboard attention | 15 | 4.2 | 0.4 | 0.1 | 0.4 | 3.4 |

Where the idle time is (event trace of layer ops, a separate run): frame attention 11.0, gaps over 3 us inside ops 15.6 (row block boundaries; a softmax the products wait
for), before an op's first product 7.4, after its last 5.0, short gaps 3.1; about 6 not located. The 12.4 at the ends of ops can only go if the next op starts while
this one finishes: a row-wise pipeline across ops, not built.

**Fast memory works as 4 banks of 128 bytes** (probe, 8 threads, cycles per packet and thread; a thread issues one packet every 2 cycles)

| access | cycles |
|---|---|
| loads in address order; 4 neighbours, then 2 KB on | 2.3; 2.4 |
| loads 256 B / 512 B / 2 KB / 4 KB apart | 4.0 / 8.5 / 8.8 / 16 |
| load and store in one packet; in two | 4.4; 2.2 each |
| load from cached memory | 5.25 |

So a loop over tiles takes 4 neighbouring vectors before it goes to the next tile, and does not pair a load with a store.

Tried and dropped: votes for the bus and the core clock (from the same client they replace the clock vote, 588 ms; from another one no effect in 3 rounds);
caches in buffers of their own (aborts) and buffers of 128 / 256 MB (the first layers of a pass stay slow, 2 - 3 ms); other block sizes (4 sets); frame attention
with native multiply-accumulates (output wrong; why: step 29). A single run misled twice, by up to 8 ms: only alternating rounds count.

Stack trap: the compiler turned an 8-round loop in the calling thread into vector code with 6.9 KB of spills: crash 0x2701. Such loops carry a barrier, and
`llvm-objdump` shows the frame (`allocframe`).

Checks. Against exact arithmetic on the phone's own inputs (`model_check.py`; layers 0, 14 and 29): linear ops 1.3e-4 - 8.6e-4 (values of a3 1.0 - 3.2e-3),
attentions 0.9 - 2.0e-3, frames 2.5e-4, as before the changes. The latents move by rounding: error by frame 0.003 0.017 0.018 0.021 0.023 0.036 (before 0.003 0.010 0.013 0.016
0.018 0.045). The scheduling change alone, `mg2_fuse14`, `mg2_fuse13`, `waypoint_fuse9` and the 21 decoded pictures: same bits as before. Decoder 64.9 dB against
fp32 (65.0 before the new exponential of 5d7f56151). A fresh export equals the program that was measured (4320 op lines, 922 tensors). GPU timeouts 0.
Not measured: long runs, energy.

## Step 29: two ops as one stream: attentions with few keys and the projection behind them (`htp/wm-stream.h`, layout 16384)

The matrix unit's idle time between neighbouring ops (`pairs.py` on the event trace, us per layer): frame attention between a3 and a4 about 800, x-query -> cross-attention 68,
down -> next q k v 54, q k v -> attention 52, up -> down 43, all others below 50, o -> x-query 9. So the frame attention came first, not the pair o -> x-query.

The frame attention runs on the vector threads only, the projection behind it (a4) on the matrix unit only. Now one op does both: a block is a range of positions in all
three frames; when its 16 heads are done the matrix unit multiplies it while the threads are at the next block. The threads take units (32 positions of one head) from
one counter and never meet at a barrier. The attention's result never leaves fast memory. The same kernel runs the keyboard attention with a6: there all rows share 6 keys.

| us, median over 15 layers and 3 passes | separate ops | stream | what limits it now |
|---|---|---|---|
| frame attention + a4 | 663 + 405 = 1068 | 766 - 776 | the bus: 46.6 MB, 634 us at 73.5 GB/s (derived) |
| keyboard attention + a6 | 278 + 406 = 684 | 485 | the matrix unit, after 118 us until the first block is done |

Whole model, 3 alternating cold rounds, median ms (warmer phone than in step 28, battery 35 - 36 C):

| | separate | streams | |
|---|---|---|---|
| denoising pass, first block | 460.9 (459 - 463) | 454.4 (452 - 455) | -1.4 % |
| denoising pass with history | 533.7 (529 - 535) | 524.0 (517 - 528) | -1.8 % |
| history pass | 515.1 | 510.4 | -0.9 % |
| without pauses, per block 0 / 1 / 2 (2 runs) | 1984 / 2533 / 2628 | 1956 / 2495 / 2595 | -1.3 to -1.5 % |

Checks: the stream gives the bits of the separate ops of the same library (frame attention). Against exact arithmetic the residual stream after a4 and a6 has the error of a
correctly rounded fp16 result (2.20e-4 / 1.42e-4 in layer 0, 1.88e-4 / 1.30e-4 in layer 14: the same as the best possible to three digits). Latents, error by frame 0.003 0.011 0.013 0.014
0.014 0.018 (before 0.003 0.017 0.018 0.021 0.023 0.036). `mg2_fuse14`, `waypoint_fuse9` same bits. A fresh export gives the bits of the measured program. GPU timeouts 0.

The unit's own loops (one head, 32 positions; keyboard attention 594 -> 485 us): 4 neighbours of q stay in registers for all keys (q and a key in turn hit the same memory bank:
11 cycles per product measured), the six exponentials side by side, transposed straight into the result.

**The IEEE multiply-accumulates (`Vx.sf += vdmpy(Vu.hf,Vv.hf)` and the like) give 0 on this chip.** They assemble with `-mhvx-ieee-fp` and take their time, but with either loop on them the
a4 result was off by the size of the attention's whole contribution (1.4 %), and in the simulator (v81) all of them return 0 while qf32 is right. The compiler never emits them.
A speed probe does not show it: check values.

Block sizes (position tiles / columns): 4 / 256. For a6 2 / 256, 2 / 512, 3 / 256, 3 / 384, 1 / 512 take 2 - 28 % more cycles, for a4 all are within 2 %.

Not built: a3 in the same stream (q and the new k, v would not travel to memory and back: 16 of 46.6 MB; at most about 5 ms per pass, derived, and both weight matrices must share fast
memory); the ends of the other ops (about 7 ms per pass together at most).

## Step 30: weights beyond 4 GB, and the first real frame rate: transformer and decoder in one process (`wm_model DIR OUT BLOCKS VAE_DIR`)

An NPU session has 3.36 GB of 32-bit addresses. The transformer needs 4.28 GB, the decoder 2.47 GB. On v81 the transfer engine (and nothing else) takes 40-bit addresses, so tensors that only
the engine reads can live beyond 4 GB. That holds for the weights of the tile-order linear layers and of the convolutions, so the kernels change in one place (`wm_fetch_w`).

| MB | 32-bit range | beyond 4 GB |
|---|---|---|
| transformer (keys and values of the histories, activations, tables) | 1468 | 2816 |
| decoder (histories of the convolutions 1460, pictures 346) | 1806 | 302 |
| together, limit 3355 | 3274 | 3118 |

- Mapping: `HAP_mem_request` with `HAP_MEM_FLAGS_EXTENDED_MAP`, on the host `FASTRPC_MAP_FD_DELAYED_EXTENDED`; transfer descriptor type 10 with 8 more address bits. The layout of the descriptor and
  the calls were read in upstream llama.cpp (MIT, `htp/dma-queue.h`, `htp/main.c`, option `GGML_HEXAGON_DMA64`), which maps whole weight buffers that way; here a buffer is asked for with
  `ggml_backend_hexagon_alloc_extended` and an op that would read such a tensor in any other way fails instead of reading a wrong address. Before v81 the loader uses ordinary buffers.
- The decoder's pictures that live inside one latent now share memory (709 -> 346 MB, `vae_export.py`). Its graphs repeat every 6 latents, so a stream has no end.

Real pictures, OnePlus 15, NPU, 640 x 352, 3 denoising passes + history pass + decoder + conversion to 8-bit RGBA, wall time:

| | first block, 9 pictures | next blocks, 12 pictures |
|---|---|---|
| cold (6 s before every pass and latent, 3 runs) | 2367 ms (2364 - 2375), 3.80 pictures/s | 2760 ms (2749 - 2763), **4.35 pictures/s** |
| of it transformer / decoder / host | 1765 / 564 / 38 | 2034 / 681 / 45 |
| without pauses (2 runs, 3 blocks) | 2656 - 2660 ms, 3.38 pictures/s | 3379 - 3484 ms, 3.45 - 3.55 pictures/s |
| cold: start of the block to its first pictures | 1488 ms | 1800 ms |

What the mapping itself gives, cold, in turn: transformer alone 504.0 against 505.0 ms per pass with history (no difference); both programs 2775 / 2760 against 2790 / 2794 ms per block (-0.9 %).
Without it the session remaps buffers all the time and still works: the gain is address space, not speed.

Checks: latents and pictures have the bits of the separate runs, with and without the mapping. The 33 pictures of 9 latents against the official decoder (fp32, server CPU): 64.8 dB, worst picture 62.9.
A library built with `CFLAGS=-DWM_EXT_BITS=22` (a dividing line every 4 MB in place of 4 GB) gives the same bits for both programs. It found a real fault: a chunk cut in two is two transfers, and the
matrix unit's thread waited for one; such an op now takes the ordinary path. `mg2_fuse14`, `waypoint_fuse9` same bits as before. GPU timeouts 0.

Not done: the host's 45 ms per block could overlap with the NPU's work (1.6 %).

## Step 31: less computation: the first denoising pass over a quarter of the tokens (`WM_PASS1=quarter`, not the default)

The first pass of a block gets pure noise, and the next pass takes only 1 - sigma = 9 % of its result (the third takes 29 % of the second's). So it may be rough:

- Computed are 224 of the 880 tokens of each of the 3 frames (every 2nd line and column, and 4 more: 7 whole tiles a frame), 672 in place of 2640 rows in every op. They attend to the whole
  history and to each other; the control module's attention over the frames sees the block's own frames only (else the history of the 224 positions would have to be collected from the caches).
- Everywhere else: the last frame of the block before (first block: the given picture), plus what the computed tokens differ from it, spread by a gaussian (2 latent pixels).
- `WM_PASS1=skip` leaves the pass out: the last frame alone stands in for its result.

The kernels stay as they are, but for one: the attention takes two key runs of different length (op param 14), 2640 of the history and 672 of its own. `model_export.py` writes 3 more graphs.

OnePlus 15, NPU, transformer + decoder, 12 pictures of 640 x 352, wall time. Cold: 6 s before every pass, 3 runs in turn with "full" of the same series:

| first pass | cold, median | cold | without pauses (2 runs, 3 blocks) | the pass alone, cold |
|---|---|---|---|---|
| full | 2766 ms (series with skip: 2733) | 4.34 pictures/s | 3.41 - 3.59 | 513 ms |
| quarter | 2396 ms (2380 - 2399), -13.4 % | **5.01 pictures/s** | 4.02 - 4.20 | 136 ms |
| skip | 2221 ms (2220 - 2225), -18.7 % | 5.40 pictures/s | 4.32 - 4.49 | - |

**The video is not the same one**, so this is a choice, not a free gain. How far it is from the full model, 10 pictures of the model's own set, 33 pictures each, all on the phone, against the
distance of the full model with other noise:

| first pass | PSNR by block, median | block 3, mean | nearer than other noise (block 3) | sharpness | motion | camera travel, error per 4 pictures |
|---|---|---|---|---|---|---|
| full, other noise | 25.7 / 21.7 / 20.2 dB | 19.3 dB | - | 1.02 | 1.01 | 0.5 pixels |
| quarter | 34.8 / 25.2 / 22.4 dB | 23.0 dB | 8 of 10 | 1.00 | 1.00 | 0.2 |
| skip | 29.8 / 20.8 / 17.7 dB | 18.0 dB | 4 of 10 | 0.98 | 0.94 | 0.9 |

- Skipping makes the world move too little (motion 0.79 - 0.90 in 4 of 10 scenes): the last frame does not know the new action. The quarter pass does.
- 93 pictures (8 blocks, 2 scenes, server CPU, fp32): the distance levels off like that of other noise and the pictures stay clean. PSNR in block 8: quarter 13.6 / 20.4, other noise 11.8 / 19.4,
  skip 11.5 / 18.0 dB. In the forest scene the camera has got further forward than with the full model (enlargement 54 against 46 %; other noise 35, skip 58).
- Nobody has compared the videos side by side by eye in a blind test. PSNR only says how near the full model is, not which video is better.

Checks: `full` gives the bits of step 30 (latents, 2 blocks); the quarter pass on the phone against the same thing simulated in fp32: latents 0.003 - 0.03 off in the first two blocks, 0.12 in the
third (the model amplifies rounding: step 30's program does the same). The simulation with all 880 tokens equals the official forward pass (error 0). `mg2_fuse14` 8/8, `waypoint_fuse9` 4/4 same bits.
GPU timeouts 0.

Does not work (server CPU, fp32, real weights):

| left out | result |
|---|---|
| second pass over a quarter (first in full) | further off than the quarter in the first pass in 3 of 4 scenes |
| first pass a quarter, second a half / a quarter | latents 0.29 - 0.62 / 0.40 - 0.60 off at the end, against 0.20 - 0.54 with the first pass only |
| neurons of the feed-forward | 91 - 97 % of them carry 99 % of its energy |
| key tiles with next to no attention | about 2 % of the time at most (derived) |
| layers 10 - 19 in the first pass | further off than leaving out the whole pass |

## Step 32: a shorter history pass (`WM_HIST=short`, not the default; evaluation stopped after 2 of 10 scenes)

The history pass runs all 30 layers only to leave their keys and values behind. Changes the video, like step 31, so it stays off: picture quality must not change (user, 2026-12-29).

`WM_HIST=short`: layers 0 - 16 are computed (self-attention sees the block's own rows only), layer 17 up to its keys and values; those of layers 18 - 29 are linear maps of what goes into layer 17
(`hist_fit.py`, ridge regression on 6 - 8 scenes; `FIT=` and `HO=1` of `model_export.py`). On the phone a map is one more projection op, no new kernel.

OnePlus 15, transformer + decoder, 12 pictures, first pass a quarter (step 31), cold, one run each: a survey, not a series.

| history pass | ms of the pass | ms per block | pictures/s |
|---|---|---|---|
| full | 481 | 2365 | 5.07 |
| 17 layers + maps | 282 | 2169 | 5.53 |
| 14 layers + maps | 249 | 2116 | 5.67 |
| none (`WM_HIST=skip`): what the third pass leaves | - | 1850 | 6.49 |

Distance to the full model on the phone, block 3, scenes 0005 / 0009: other noise 17.5 / 22.0 dB, first pass a quarter 23.3 / 23.9, short history alone 22.9 / 20.6, both 21.8 / 20.8, a quarter and no
history pass 18.1 / 17.9 (blurred: sharpness 0.94). Phone against the simulation: 0.003 - 0.026 of the latents.

What the simulation says (server CPU, fp32, scene 0005, error of the latents of blocks 2 and 3):

| history | error |
|---|---|
| a quarter of the places, with or without weights for the missing ones | 0.44 - 0.70 |
| none computed, the third pass' stays | 0.31 - 0.41 |
| predicted from the third pass by linear maps (values 62 % off in place of 100 %) | 0.30 - 0.49: no better |
| 20 / 18 / 15 layers computed, the rest stays from the third pass | 0.18 - 0.27 / 0.27 - 0.37 / 0.33 - 0.44 |
| the same, the rest from linear maps | 0.10 - 0.16 / 0.15 - 0.21 / 0.19 - 0.30 |

Other cuts tried there: cross-attention or control module for every 4th token and interpolated (22.0 / 19.3 - 19.9 dB in blocks 2 / 3, no nearer than other noise: 19.7 / 18.8), ending the second pass early
with a linear read-out (its x0 30 - 37 % off at layer 21), own keys of the quarter pass weighted by the places they stand for (no difference).

Related: ScoutCache (arXiv 2611.21038) builds the cache from pooled tokens and fits a ridge regression for denoising updates; FlashForward (2609.32540) takes the cache from the denoising passes.

## Step 33: decoder convolutions with many channels: split by time sums, all outputs in one pass (`htp/wm-conv.h`, op param 4 = 5, 6)

Step 23's forms need the transformed input and the weights of an output block together in fast memory. With 384 channels that meant several passes over the outputs, each reading and transforming the
input again. The split form puts one time sum after the other through the matrix unit with its own quarter of the weights and all 384 outputs, so every picture row is transformed once.
5 = one new picture per call, 6 = two (then with F(2,3) in time). Same products, same arithmetic as before up to the order of rounding. Restrictions: 3 pictures deep, the ring keeps all pictures, with a residual n <= c.

## Step 34: 2x upsampling and its convolution in one, 9 products for 4 pixels (op param 4 = 7)

Nearest upsampling repeats every pixel, so the 3 x 3 convolution behind it is, along each axis, out[2i] = S s[i] + w- (s[i-1] - s[i]) and out[2i+1] = S s[i] + w+ (s[i+1] - s[i]) with S = w- + w0 + w+:
three products for two pixels, nine for four in the plane, on the small picture. Exact in real arithmetic. Fast memory and bus carry the small picture only.

## Step 35: host side, activation loop, and what the decoder is stuck on now

- `wm_model.cpp`: the next block's noise and conditions are read while the NPU works; tokens are converted by rows. Host 48 -> 22 ms per block, same bits.
- SiLU: |t| + 512 in fp16 rounds to halves, which gives the table index and the remainder in one step (two instructions and one constant less per vector). Same error against double, 0.5 % of the decoder.

NPU ms per latent (4 pictures), profile runs, by level:

| level | before | now | limited by |
|---|---|---|---|
| 384 channels, 44 x 80 | 13.7 | 11.7 | matrix unit, weights on the way in |
| 384 channels, 88 x 160 | 50.3 | 31.4 | matrix unit (its clock drops to 1.8 GHz) |
| 192 channels, 176 x 320 | 61.8 | 59.7 | matrix unit busy 4.1 of 4.9 ms per op, clock 1.8 - 1.9 GHz |
| 96 channels, 352 x 640 | 71.9 | 70.1 | vector threads (5.3 - 5.5 of 5.6 - 6.1 ms) and the bus (62 / 71 GB/s of about 73) |
| three upsamplings | 17.9 | 10.1 | |
| head | 9.2 | 8.7 | vector threads |

Whole model, 12 pictures of 640 x 352 per block, OnePlus 15, second block (with history):

| | before (step 30) | now | |
|---|---|---|---|
| cold, ms per block (before 3 runs, now 3; 6 s pause before every pass, in turn) | 2741 (2725 - 2745) | 2623 (2616 - 2626) | -4.3 % |
| pictures/s, cold | 4.38 | 4.58 | |
| transformer / decoder on the NPU / host | 2020 / 676 / 51 | 2008 / 592 / 25 | |
| first pictures of the block after | 1791 | 1727 | |
| without pauses (1 run / 2 runs) | 3294 (3.64 pictures/s) | 3131, 3171 (3.83, 3.78) | -4 % |

One of the three "now" runs has the library before the SiLU change (2616 ms).

Checks: `steps/check_convs.txt` 23/23, `steps/check_convf.txt` 13/13 (`WM_CHECK=12`, error against double 1.0e-3 - 2.6e-3). 21 pictures against the fp32 decoder 64.9 -> 64.3 dB (61.9 - 68.3 per picture), 90.2 %
of the 8-bit values equal, largest step 6; rounding to 8 bits alone is 58.9 dB. Latents of the transformer: same bits as before.

Tried, no gain:
- 192 channels in vertical strips of 128 pixels, so that all outputs fit in one pass and the input is transformed once: correct, 4.9 against 5.0 ms per op. The matrix unit is the limit there, not the second transform.
- 7 or 6 vector threads in place of 8: 96 channels 10 / 24 % slower, i.e. they are needed.
- Not built: a and b of a residual block in one stream at 96 channels. It saves a third of the traffic, but the vector threads are right behind the bus: at most about 6 ms per latent, 0.7 % of a block (derived).

**Where the transformer still waits** (one cold run with library L127, ms per pass with history: 505 = floor 375 + clock 27 + slower than its rate 50 + idle 52; about 10 of the 52 are products of the
streams a4 and a6, which the accounting counts as idle). The largest single item is q, k, v with 9.6. The event trace shows the gaps at the change of the row block, 4 - 18 us each, most of them ending with a
transfer: a column chunk there needs 0.59 MB of weights and stores 0.17 MB = 10.4 us at 73 GB/s, its products take 9.8 us (derived). So the bus is the limit, not the order of the work; larger row blocks do not
fit in fast memory. x-query: 4.7, cross-attention 4.7, self-attention 4.0, the head of a4 about 2: nothing left that is worth more than about 1 % by itself.

## Step 36: 7 products instead of 8 in the feed-forward, error on six scenes (`res16_real.py`, server CPU; not built)

Step 26 had two pictures. Now six scenes of 3 blocks with the real weights, the phone's fp16 arithmetic simulated, pictures (fp32 decoder) against the exact fp32 run, PSNR in dB:

| feed-forward | block 1 | block 2 | block 3 | lower than now in block 3 |
|---|---|---|---|---|
| one product per output (now) | 56.2 | 49.2 | 44.9 | - |
| 7 products, halves of the rows, final sums rounded once (`sf`) | 54.6 | 47.0 | 42.6 | 6 of 6 scenes, worst -4.2 |
| 7 products, neighbouring tiles as halves, every sum rounded (`tf`, nearest to a kernel) | 55.8 | 47.6 | 42.4 | 4 of 6 scenes, worst -7.8 |

- One product alone: error 2.5e-4 now, 5.2 - 5.8e-4 with 7 products (`sf`), 5.6 - 6.2e-4 (`tf`); Winograd's form 6.2 - 7.2e-4. At most 3.1 times the error of now in any of 600 products.
- One whole pass on the exact run's inputs: 1.31 - 3.56e-3 now, 1.33 - 3.76e-3 (`tf`). The other roundings hide it within a pass; over the blocks the model amplifies the difference.
- Scale: the official code's bf16 is at 33.1 / 25.6 / 16.3 and 44.1 / 35.8 / 36.2 dB (step 26), so 7 products would still be nearer to the exact model than the official precision.
- Speed (derived, nothing built): at most 0.73 ms of a 13.2 ms layer = 3.3 % of a block. Against that: 7 weight blocks in place of 4 = +1.24 GB of memory and +41 MB of reads per layer, 0.56 ms of bus time
  at 73 GB/s, plus the sums on the vector threads. What is left may be close to nothing.

## Step 37: 8-bit products: where the error comes from, other models, speed on the phone (first schemes; the one that works: step 38)

Weights s8 with one scale per output, inputs u8 with a scale and a zero point per token, exact sums, fp16 results (`res16_real.py`). fp32 is the reference; the official precision (bf16) is the bar.

**Cause.** A few channels of the residual stream are 20 - 40 times the rms and set the scale of the token. `any8.py` measures every linear layer of a model on a real input (server CPU). Medians over the layers;
own = share of the tokens whose range is set by one and the same channel; error of the product with 8-bit weights only / weights and inputs / the 32 widest inputs left in fp16:

| model | layers that read the residual stream | own | error, 1e-3 | layers that read inner results: error, 1e-3 |
|---|---|---|---|---|
| Matrix-Game 2.0 | cross-attention q | 99 % (channel 1188) | 8.4 / 29 / 11 | self-attention o 7.4 / 11 / 11 |
| | self-attention q | 20 % | 5.0 / 7.5 / 6.9 | |
| LingBot-World 2.0 1.3B | cross-attention q | 100 % (channel 1188) | 8.8 / 33 / 12 | self-attention o 7.7 / 12 / 11 |
| | self-attention q | 6 % | 5.2 / 7.4 / 7.0 | |
| Cosmos 3 Edge | q | 44 % | 5.6 / 17 / 7.3 | o 9.2 / 16 / 14 |
| | up | 63 % (1680) | 6.4 / 22 / 7.8 | down 10 / 16 / 13 |
| Waypoint 1.5 | q | 28 % | 6.5 / 10 / 8.4 | o 21 / 29 / 24 |
| V-JEPA 2 ViT-L | q | 100 % (407) | 5.6 / 13 / 5.3 | o 6.8 / 12 / 9.6 |
| DINOv2 ViT-S | q, k, v | 32 % | 6.2 / 11 / 5.5 | o 7.3 / 12 / 8.3 |
| Gemma 3 1B | q | 66 % (1038) | 6.8 / 26 / 6.4 | down 8.3 / 47 / 23 |
| SmolLM2 135M | q | 97 % (247) | 6.3 / 19 / 4.5 | down 9.1 / 25 / 19 |
| Llama 3.2 3B | q | 21 % | 4.0 / 11 / 6.8 | down 10 / 53 / 42 |

- Same cause everywhere for the layers that read the residual stream: strong in six models, medium in DINOv2, weak in Waypoint and Llama. In the layers that read inner results (o, down) no channel is always the widest:
  leaving 32 channels in fp16 helps little there.
- Matrix-Game 2.0 and LingBot-World 2.0 share the channel because they share the parent: cosine of the weights of the same layer 0.86 - 0.93, of neighbouring layers 0.00 - 0.02.
- Inputs: one real picture or text per model, one pass. The 32 channels were picked on half of the tokens and measured on the other half; for Matrix-Game they come from another scene. Language models: this repository's
  README, 1024 tokens. V-JEPA 2: a still picture that moves sideways. Cosmos 3 Edge: 9 frames of 256 x 448.
- Not new as an idea: outlier channels in 16 bit (LLM.int8()), outlier channels split into copies (OCS).

**Sensitivity**, one pass (scene 0005, block 2, second denoising step), error of the model's output, 1e-3: fp16 now 1.7, bf16 11.4, weights only 9.2, all linear layers of the 30 blocks in 8 bit 18.1,
the same with the 32 / 64 / 128 widest channels in fp16 13.9 / 13.5 / 13.9. One kind of layer alone (8 bit -> with 32 channels in fp16): down 9.6 -> 8.6, up 10.0 -> 8.1, cross-attention q 8.3 -> 2.2,
self-attention o 7.2 -> 8.4, q 5.5 -> 6.5, v 4.8 -> 4.4, k 3.8 -> 3.7, cross-attention o 1.9 -> 1.8.
Everything in 8 bit but self-attention o: 11.3, as bf16. **Wide channels in pieces** (n copies of the column, each with its share of the value; at most 32 more channels = one more tile, no fp16 part): 13.2, better
than leaving them in fp16.

**Free runs**, 3 blocks, 6 scenes planned, latents against fp32 in dB (mean of the 4 scenes finished, blocks 1 / 2 / 3): fp16 now 52.5 / 46.4 / 41.8, bf16 35.7 / 32.2 / 26.9, all 8 bit 27.9 / 24.3 / 19.7, with 32 channels in
fp16 30.7 / 24.8 / 21.2, self-attention o in fp16 as well 32.1 / 26.2 / 22.7. So the one-pass figure above is too kind: over whole runs the best of these schemes is still 4 - 6 dB behind bf16.

**Speed on the phone** (`htp/wm-probe8.h`, build with `-DHTP_PROBE_HMX8=ON`; the matrix unit alone, everything in fast memory, 2035 MHz, chains of 48 input tiles; the 2048 results of one output tile checked: all bits right):

| product | rows per tile | cycles per input tile | against fp16 |
|---|---|---|---|
| fp16 x fp16, fp16 out | 32 | 4.98 | 1 |
| u8 x s8, 16-bit out | 64 | 5.10 | 1.95 |
| the same + one tile of zero points | 64 | 5.20 | 1.91 |
| the same as 2 + 32 inputs in fp16 beside it | 64 | 6.15 | 1.62 |

- A 16-bit result is two stores of the same sum: high byte saturating with offset 128, low byte wrapping, the table loaded again between them. Exact only if the scales are powers of two (with a mantissa the
  carry between the two bytes is wrong in up to a third of the values; simulator).
- Tile of u8 inputs: 16 vectors of 4 rows, byte 4 c + r. Weight tile, 1 KB: 8 vectors of 4 inputs, byte 4 n + k.

## Step 38: 8-bit linear layers in the whole model: which rounding hurts, and a mix that stays above bf16 (`htp/wm-lin8.h`, `lin8_*.py`; not the default)

**Operator** (`htp/wm-lin8.h`, layout bit 32768): inputs minus the mean of every channel (one set per kind of pass), mixed by Hadamard steps across tiles of 32 channels, then u8 with a range per row (down projection:
9 slabs of the row); weights s8, one scale per output, rounded with GPTQ on six other pictures; exact 16-bit sums; norm, rotary embedding, GELU, residual as in fp16. The mixing replaces the "wide channels in fp16" of step 37.
Channel scales between the LayerNorm and the mixing fold into the LayerNorm's scale: free. Self-attention o has no 8-bit form that is good enough, it stays fp16 everywhere.

| one layer alone, ms, cold | fp16 | 8 bit |
|---|---|---|
| q, k, v | 2.05 | 1.44 |
| cross-attention q / o | 0.88 / 0.84 | 0.77 / 0.71 |
| up with GELU / down with residual | 3.2 - 3.4 / 3.3 - 3.4 | 2.0 / 2.2 |

**Where the error comes from.** 60 - 90 % of the squared error of an operator is the rounding of its inputs, not of its weights (exception: cross-attention o). Squared error of the model's output, first pass, scenes 0000 / 0005:
all 8 bit 38 - 66 / 21, only the weights in 8 bit 8.5 / 4, only the inputs 38 - 44 / 12 - 20. Up projections most, then down, then q k v; early layers more than late ones. On the exact run's inputs no pass is worse than bf16
(27 against 36, scene 0000): the damage is how the error travels through the later passes and blocks.

**Which pass** (only this pass in 8 bit, there the down projection still fp16; the other passes fp16; dB of the latents against all fp16, blocks 1 / 2 / 3, 7 scenes on the phone):

| 8 bit | change |
|---|---|
| denoising pass 1 | -0.7 / -1.3 / -1.5 |
| pass 2 | -4.3 / -5.0 / -3.3 |
| pass 3 | -5.9 / -4.5 / -2.4 |
| history pass | 0.0 / -1.2 / -1.3 |

The result of pass 1 is mixed with new noise before pass 2 (weight 1 - 0.909), so its error enters with a factor of 0.09.

**Mixes**, OnePlus 15, 20 samples (10 scenes x 2 noises, none of them used for the calibration), 3 blocks, dB of the latents minus those of the official bf16 (computed on the server; +- standard error, bf16 34.5 / 28.6 / 23.6 dB); time of the
transformer per block of 12 pictures, scene 0000, whole pipeline with decoder, cold (battery 33 C, clock not cut):

| 8 bit (self-attention o never) | minus bf16, blocks 1 / 2 / 3 | better than bf16, of 20 | ms per block | pictures/s |
|---|---|---|---|---|
| nothing: fp16, the default | +9.9 +-0.9 / +7.3 +-1.1 / +6.3 +-0.9 | 20 / 19 / 19 | 2023 - 2049 | 4.46 - 4.55 |
| pass 1 and history pass (`s03`) | +7.8 +-1.1 / +3.8 +-1.0 / +2.4 +-1.0 | 17 / 18 / 15 | 1792 - 1817 | 4.91 - 4.96 |
| **the same, and up, down of layers 20 - 29 in pass 2 (`s03n`)** | **+7.4 +-1.1 / +3.3 +-0.9 / +2.2 +-0.8** | 17 / 18 / 17 | **1764 - 1773** | **4.96 - 5.04** |
| pass 1, history, all of layers 20 - 29 in pass 2 (`s03k`) | +7.6 +-1.1 / +2.9 +-1.0 / +1.6 +-0.7 | 18 / 17 / 15 | 1761 - 1772 | 4.95 - 5.01 |
| pass 1, history, attention in pass 2 (`s03a1`) | +5.6 +-1.2 / +1.8 +-0.9 / +1.0 +-0.8 | 17 / 17 / 13 | 1769 - 1775 | 4.99 - 5.04 |
| all but up, down of layers 0 - 9 (`f10`) | +1.4 +-1.3 / -1.2 +-1.2 / -1.4 +-0.9 | 17 / 7 / 6 | 1644 - 1657 | 5.29 - 5.33 |
| everything (`all8`) | -1.1 +-1.2 / -3.2 +-1.0 / -2.7 +-0.9 | 13 / 4 / 6 | 1531 - 1559 | 5.51 - 5.61 |

Pictures (official decoder, fp32, server CPU), PSNR in dB against the exact run, same 20 samples:

| | blocks 1 / 2 / 3 | minus bf16 |
|---|---|---|
| bf16 | 42.1 / 36.3 / 31.3 | |
| fp16 | 50.8 / 42.9 / 37.1 | +8.7 +-0.7 / +6.6 +-0.9 / +5.9 +-0.8 |
| `s03` | 48.9 / 39.7 / 33.6 | +6.8 +-0.9 / +3.4 +-0.9 / +2.4 +-0.9 |
| **`s03n`** | **48.5 / 39.3 / 33.3** | **+6.5 +-0.9 / +2.9 +-0.8 / +2.1 +-0.7**, better in 18 / 18 / 14 of 20 |

- `s03n` is the choice: 13 % less time in the transformer than fp16, 10 % more pictures/s. Its latents are 2.5 / 4.0 / 4.1 dB below fp16, its pictures 2.3 / 3.7 / 3.8 dB, so it is not free: the default stays fp16.
- Single samples can be worse than bf16 (`s03n`: at worst -4.4 / -8.9 / -7.3 dB); the model amplifies any rounding, differently for every scene and noise. Fewer than about 10 samples do not rank two mixes.
- Memory: both forms of the weights are needed: 5.58 GB of weights in place of 4.29 GB (transformer).
- More 8 bit in pass 2 or 3 costs more than it brings (7 scenes, against `s03`): up, down of layers 10 - 29 in pass 2 -3.1 / -1.7 / -2.0, of all layers -5.1 / -4.4 / -3.2; of layers 20 - 29 in pass 3 -1.5 / -1.4 / -1.7.
- Did not help enough: 64 strongest input directions apart, 16-bit inputs for the 48 largest tokens (both better in one pass, not built), history pass nearly in fp16, fp16 for one of the three latent frames.

**Two faults of the operator**, only visible in the whole model on the chip: (1) a qf32 sum that the compiler keeps on the stack comes back wrong if its mantissa is 0: whole rows wrong when an input is exactly 0 (24 of 608 probe
rows, now 0; the simulator does not show it); (2) 16-bit sums need 16 times headroom over the calibration rows, not 2.

Files: `lin8_calib.py` (statistics, channel scales, GPTQ; self-check without arguments), `lin8_export.py` (one layer against numpy), `lin8_model.py` (one weight file, a small program per mix),
`scene_export.py` (other scenes for the same weights: 53 MB each instead of 5.5 GB, one run 9 s). The mixes as SPEC of `lin8_model.py prog`:

```
s03    8~^[03]\.;h~.
s03n   8~^[03]\.;8~^1\.2.\.(up|dn);h~.
s03k   8~^[03]\.;8~^1\.2.\.;h~.
```

## Step 39: 8 bit, a mean per 8 rows apart; 4 bit; attention in 8 bit (`wm-lin8.h` param 7 = 8, `lin8_*.py`, `wm-probe8.h`; not the default)

**A mean per 8 rows.** Neighbouring tokens are alike. The mean of every 8 rows is coded as an extra u8 row and the rows keep only their difference to it, with a smaller range and step; the product of the mean's row is added on
the way out. An eighth more matrix rows. `MEAN=1` in `lin8_export.py`, kind `m` in `lin8_model.py`. Squared error of the model's output in one pass: half of that without means.

Fault found on the way: the difference to the mean came as an unnormalised qf16 value into a product, which keeps only a few bits of it: reconstruction 0.35 - 0.6 steps instead of 0.29, single rows wrapped. The Hexagon simulator
showed it. Now the codes are taken from the bits of a hf value. Phone against numpy after that, relative error against exact: up 5.30 / 5.10e-3 (layer 4), 7.00 / 6.91e-3 (16), down 1.28 / 1.23e-3, 1.66 / 1.60e-3, xq 5.83 / 5.79e-3.

OnePlus 15, 20 samples, 3 blocks, dB of the latents minus bf16; transformer ms per block (medians, cold; first four rows 3 rounds of one series, last three 2 rounds of another):

| 8 bit | minus bf16, blocks 1 / 2 / 3 | ms per block | pictures/s |
|---|---|---|---|
| nothing (fp16, the default) | +9.9 / +7.3 / +6.3 | 2066 | 4.39 - 4.47 |
| `s03n` | +7.4 / +3.3 / +2.2 | 1789 | 4.90 - 4.97 |
| `s03n` with means | +8.5 / +3.8 / +2.7 | 1845 | 4.81 - 4.84 |
| everything, means everywhere | +1.8 / -0.3 / -0.2 | 1671 | 5.17 - 5.24 |
| everything, means in passes 2 and 3 | +0.7 / -1.1 / -1.1 | 1627 | 5.26 - 5.28 |
| everything, means there for up, down only | 0.0 / -1.9 / -1.8 | 1614 | 5.30 - 5.35 |
| everything, no means | -1.1 / -3.2 / -2.7 | 1584 | 5.38 - 5.42 |

- Means bring everything-in-8-bit up to bf16's level for 5 % more time. Worth it only there: `s03n` is above bf16 without them.
- 8 bit reaches 44 % of a block's time (feed-forward 30 %, q k v and cross q, o 15 %). The rest: decoder and host 24 %, self-attention 18 %, action modules and cross-attention 10 %.

**4 bit.** The matrix unit takes 4, 2 and 1 bit weights at the rate of 8 bit (5.06 - 5.1 cycles per input tile); only the form with two output sets is faster (5.39 cycles for both, 1.9x per product). Error per layer 6 - 8 times that of 8 bit.
Free runs, block 1, 6 scenes, dB minus bf16, 4 bit in pass 1 alone (8 bit with means: +14.6): cross-attention +10.0, feed-forward +4.2, all +1.5. Decoder with 8-bit weights 53.5 dB, 4 bit 25.2, now 64.3. No 4-bit kernel.

**Self-attention products in 8 bit** (simulated, one pass, scenes 0001 / 0005, error of the model's output, 1e-3; fp16 1.8 / 1.6, all linear layers in 8 bit with means 7.7 / 5.5): scores 7.7 / 5.1, probabilities times values 19.3 / 29.9, with the
mean of the values apart and a range per row and frame 10.5 / 8.4. As costly as all linear layers together, for at most about 54 ms per block (derived): the softmax fills the vector threads for 3.3 of the 3.85 ms. Not built.

**Why, by step** (`int8/a3d/cap.py`: scene 0005, block 2, second denoising pass, all 30 layers, 2640 queries x 5280 keys x 12 heads; error of the step's own output as a ratio of norms, median over the layers):

| step | 8 bit | what the kernel's form does |
|---|---|---|
| probabilities times values | 2.6 % (fp16 0.02 %) | one range per row: the largest probability (median 0.09) fills the 255 steps; 83 % of the probabilities round to 0 (3.8 % of the row's sum), another 10.5 % sit at 1 - 3 steps (11 % of the sum). Values in 8 bit alone: 0.5 % |
| the same, mean of the values apart / and a range per frame | 1.4 % / 0.9 % | what rounds to 0 then gives the mean; still 56 times fp16 |
| scores | 0.7 % of the attention's output | score error 0.029 against 0.0014 in fp16 (standard deviation); the softmax turns it into a factor on every probability, 1.5 % on average (weighted by probability) |
| output projection | 1.1 % (weights 0.7 %, inputs 0.9 %); q: 0.7 % | not large by itself. The largest input of a token sits in 254 different channels over a layer (10 % of the tokens in the most common one; cross-attention q: 99 % in channel 1188, 2.9 %), so no column can be taken out |

Page with 3D figures of one real row and of two operand tiles: artifact f639b1a8 (`int8/a3d/fig.py`, `page.html`, `make.py`; looked at once with the headless Chromium of the Playwright cache).

**Can the values that set a row's range be known before the multiply?** (question of the user; `int8/a3d/pred.py` on `RAWP=4,5,6,9 A3TAG=_p cap.py 0005 9 4,13,14,24`: the three denoising passes of block 2 and the second of block 3. Layers 4 / 14 / 24,
pass 5; the listed values of each row stay in fp16, the rest gets its own 8-bit range; simulation, one scene.)

| operand | largest against typical | 8 bit, and with the largest apart (places exact) | places predicted |
|---|---|---|---|
| probabilities, one row of 5280 | max / mean 146 / 455 / 1127 | 1.6 / 3.0 / 4.7 %; 8 keys apart 0.46 / 0.63 / 0.68 %; 32 keys 0.18 / 0.20 / 0.12 %; 128 keys 0.05 % | the row's 128 largest keys one denoising pass earlier hold 74 / 70 / 80 % of its 32 largest now: 0.44 / 1.23 / 2.80 % (one missed key keeps the range). Layer before 50 %: 1.44 %. 128 fixed keys 1.43 / 2.36 / 2.67 %. 5 x 5 places around the query in each frame 0.85 / 2.48 / 4.21 %. From the block before: 64 / 41 / 22 % |
| input of the output projection, 1536 per token | max / rms 4.6 / 4.4 / 4.9 (bell curve of 1536 numbers: 3.5) | 0.79 / 0.97 / 0.95 % (inputs alone); 16 apart 0.53 / 0.66 / 0.63 %; 64 apart 0.38 / 0.48 / 0.44 % | the token's 64 largest one pass earlier hold 73 / 84 / 74 % of its 16 largest: 0.61 / 0.69 / 0.72 %. 64 fixed channels 0.64 / 0.80 / 0.89 % |
| input of cross-attention q | max / rms 23 / 22 / 24; the largest value alone is 34 / 32 / 38 % of the token's energy | 1.65 / 2.96 / 4.09 %; the largest apart 0.64 / 1.07 / 1.57 % | one fixed channel is the largest in 98.4 / 99.7 / 93.7 % of the tokens: 0.64 / 1.07 / 1.58 %. 256 fixed channels 0.22 / 0.48 / 0.53 % |

- Probabilities: no prediction is needed, the softmax has written the row before the product and a compare finds the large keys (above max / 16: 122 / 31 / 9 per row, median). Prediction before the scores is not good enough, because the row's range
  is set by whatever large key the list misses. Without places: every probability as its part under max / 16 (fine step) plus the rest (coarse step), both u8: 0.60 / 0.48 / 1.01 %, for two products = the cost of the fp16 one.
  The 32 keys in fp16 are 0.6 % of the multiplies, but as gathers on the vector threads, which the softmax already fills (derived, not timed); the bound of about 13 ms per pass for both products stays. Not built.
- Output projection: there are no large values to predict; even 64 exact places per token only halve the input's share, and the weights' share (0.7 %) stays.
- Cross-attention q: predictable without looking at the data, which is what the wide channels of step 37 and the mixing of step 38 use.
- Page with the three ways computed step by step on one real row (flow diagrams, the sorted row, the rows a list fails on): artifact 564e7473 (`int8/a3d/fig2.py`, `miss.py`, `page2.html`, `make2.py`). Over the layer, the list of the pass
  before misses one of the row's 4 largest keys in 41 % of the rows, and these rows hold 89 % of the error that is left.

**Where the largest probabilities will be, from the inputs of the score product alone** (question of the user: a simpler mathematical or physical equivalent; `int8/a3d/mips.py`, layers 4 / 14 / 24, pass 5. The largest probability sits at the
largest q . k, so this is a search for the largest inner product. Each estimate names its 128 best keys per row; simulation.)

| estimate from q and the keys | multiplies against the full product | of the row's 32 largest keys found | the largest one found |
|---|---|---|---|
| norm of the key alone | none | 8 / 18 / 16 % | 12 / 29 / 28 % |
| 5 x 5 places around the query's place in every frame | none | 34 / 29 / 20 % | 54 / 37 / 38 % |
| the same, moved by the most common offset of each head and frame | none | 36 / 38 / 28 % | 56 / 58 / 65 % |
| signs of q and k only | none (bit counts) | 51 / 54 / 55 % | 74 / 70 / 82 % |
| first 8 of the 128 directions of the keys | 1/16 | 73 / 71 / 49 % | 88 / 89 / 71 % |
| first 16 | 1/8 | 94 / 92 / 70 % | 98.7 / 99.3 / 86 % |
| first 32 | 1/4 | 99 / 99 / 84 % | 100 / 100 / 89 % |
| keys averaged over 4 x 4 places / 2 x 2 places | 1/16, 1/4 | 71 / 56 / 38 %, 90 / 70 / 59 % | 86 / 73 / 50 %, 96 / 85 / 78 % |
| queries averaged over 2 x 2 places | 1/4 | 97 / 90 / 77 % | 99.7 / 98 / 97 % |
| the same product in 4 bit | all (a quarter of the fp16 time in the kernel's forms, derived) | 99.9 / 100 / 100 % | 100 % |

- The product itself at low precision is the estimate that works: 4 bit finds the places (score error 0.37 - 0.53 as a standard deviation, against a score span of about 21, median over the layers). Fewer directions work in the early layers only. What comes from the picture
  (norm, place, a common offset) does not: the most common offset holds for 12 - 13 % of the rows (median over heads and frames).
- What the places would buy (`int8/a3d/skip.py`): nothing can be left out at rounding level. To keep all but 1e-4 of a row's probability 82 / 75 / 68 % of its keys are needed (1e-3: 60 / 52 / 45 %); of the 32 x 32 tiles, 10 / 4 / 0.7 % can go
  (chosen from the 4-bit estimate with a margin: 7.6 / 2.3 / 0.2 %). The large probabilities are few and easy to find; the cost of the attention is in the many small ones, which can neither be rounded to 0 (the 8-bit error above) nor left out.
- Can the small ones be merged, as far-field sums are in physics? One score per cell of neighbouring keys, the cell's values summed (`int8/a3d/pool.py`; question of the user: what the softmax is for and whether there
  is a better algorithm; fp32 simulation, error of probabilities x values, layers 4 / 14 / 24; pairs = scores + exponentials against the full product):

| scores computed | pairs | error |
|---|---|---|
| the 128 largest keys only, the rest dropped | 2.4 % | 27 / 22 / 13 % |
| every key by its 2 x 2 cell | 25 % | 30 / 44 / 82 % |
| 2 x 2 cells + the 128 largest keys exact, places known (ideal) | 27 % | 3.1 / 4.5 / 3.1 % |
| 4 x 4 cells + the 128 largest keys exact, places known (ideal) | 9 % | 4.4 / 5.4 / 4.4 % |
| two stages: 2 x 2 cells, then the 128 best cells of each row exact | 35 % | 2.4 / 12.0 / 21.3 % |

  No: neighbouring keys do not have neighbouring scores. Even the ideal case is no better than plain 8-bit probabilities (1.6 / 3.0 / 4.7 %; 0.2 % with the 32 largest keys in fp16, fp16 0.01 %). No key frame can be
  left out either: the smallest share of a query frame's probability in one key frame is 3.3 / 5.5 / 7.6 %, the block before gets 13 - 34 / 33 - 43 / 41 - 48 %. What is left for the softmax is its own arithmetic
  (16 cycles per 64 scores, 13 of them arithmetic) or another function, which needs training.
- Range of the exponential's input d = s - m (`int8/a3d/srange.py`; base 2 as in the kernel, pass 5, layers 4 / 14 / 24, passes 4 and 6 about the same): scores -69 .. 72 / -62 .. 38 / -34 .. 29, row maximum
  17.7 / 16.2 / 17.9 (median), d from 0 down to -128 / -77 / -55, median -12.6 / -15.1 / -17.4. Share of the pairs (of the probability) by band: 0 .. -1: 0.2 / 0.07 / 0.05 % (27 / 23 / 44 %); -1 .. -4: 8.6 / 1.2 / 0.2 %
  (45 / 37 / 25 %); -4 .. -8: 21.9 / 10.7 / 2.9 % (25 / 32 / 19 %); -8 .. -15: 27.3 / 37.3 / 30.9 % (3.7 / 7.7 / 11.1 %); below -15: 42 / 51 / 66 % (0.05 / 0.13 / 0.40 %).
  The kernel's exponential returns 0 below -15, against the running maximum of the key blocks so far: it writes 31.5 / 43.6 / 56.6 % of the pairs as 0, with 0.03 / 0.10 / 0.26 % of the probability. That floor alone is an
  error of 0.05 / 0.16 / 0.37 % in probabilities x values: the "fp16 0.01 %" of the tables above is the rounding of the product's operands only, the kernel's own reference is this. The zeros are scattered (all-zero
  2 x 32 vectors 17 / 9.5 / 3.6 %, all-zero 32 x 32 tiles 5.6 / 1.6 / 0.0 %), so skipping them with the same bits saves little, as on 2026-12-14 in the other model (12 % of the vectors, rejected).

**The exponential from a table, on the phone** (question of the user: the range is small, so look it up, with the table stored the way this NPU likes; library L148, `steps/check_tab_mg.txt`,
`tab_probe_mg.txt`, `tab_addr_mg.txt`; the stand-alone attention op, Matrix-Game self-attention 2,640 x 5,280, cold, 3 runs, median and range, microseconds). The default stays variant 37.

| exponential | attention | softmax phase | matrix unit busy | output |
|---|---|---|---|---|
| 16 integer instructions (variant 37) | 4,864 (4,657 - 4,870) | 4,408 | 3,814 | reference |
| 64 KB table in fast memory, read by `vgather` and stored straight into P (46; the table of Hao et al., EuroSys '26) | 7,085 (7,001 - 7,144) | 6,647 | 5,344 | the same bits (0 of 4,079,616 differ) |
| two 16-entry tables in registers (`vlut16`: value and slope of 16 segments, 16 instructions, no memory; 58, `exp_lut_fit.py`) | 5,406 (5,228 - 5,416) | 4,970 | 3,780 | error 2.68e-6 of the signal against 2.63e-6 |

Cross-attention (2,640 x 257): 647 / 1,618 / 647 us. Both tables lose: the gather by 1.46 - 1.53x, the register tables by 11 %.
- The gather is one channel for the whole vector unit and it reads the fast memory. Softmax phase without row sums, 2 / 4 / 8 threads: arithmetic 11,222 / 6,229 / 3,874, gather 13,276 / 7,777 / 6,136 us:
  per thread the gather is 18 % behind, but it stops scaling (one vector per 4.8 cycles for all threads together; 8 threads of arithmetic make one per 3.0). And it takes the matrix unit's memory: its
  busy time goes from 3.81 to 5.38 ms (2 threads: 3.54 -> 4.18), which alone decides the total, so burst sizes were not tuned further.
- A thread waits for its gather: one gather per four vectors with arithmetic for the other three (56) is the slowest mix, 7,881 us with 8 threads and 27,315 with 2 (derived from the 2-thread times: a burst of four gathers
  costs a thread 83 cycles, a single gather followed by arithmetic about 118; the manual gives 24 - 48 packets of latency). Two per four (57): 7,170 / 23,503.
- Where the entries lie matters a lot, but nothing beats the plain 64 KB table with the real offsets (47: 6,136 us with 8 threads, 13,276 with 2). Every lane the same address (49): 167,733 / 167,741. The 64 lanes of
  one 128-byte line (50): 23,099 / 25,110. Spread evenly over 128 bytes (55): 23,855 / 28,548; over 512 bytes (54): 8,418 / 16,586; over 2 KB (53): 6,320 / 16,588; over 64 KB (52): 9,689 / 21,127. One 8-byte slot per
  lane, which the manual calls conflict-free: fixed (51) 7,691 / 16,534, with 7 data bits above (48) 6,424 / 16,620. So a table stored once per lane, or a small dense one, would be no faster.
- The register tables avoid the memory and keep the matrix unit at its speed, but the same 16 instructions take 11 - 12 % longer than with three multiplies (likely cause, not measured: `vlut16` uses the
  permute/shift resource of a packet, which the shifts of the exponential need too). Cross-attention error 5.06e-7 against 3.73e-7. Simulator check of that exponential against pow() over every fp16
  input (`exp_lut_check.c`, built like the other simulator tests): largest error 7.4e-4 (fa_exp2_int 6.1e-4), zero at the same inputs.
- The simulator cannot check the gather (no fast memory region: exception); it was checked on the phone only. GPU timeouts 0.
- Where the lookups land (simulation, scene 0005, pass 5, `claude-scratch/wm-fast/tab/page/tabmap.py`; index = fp16 pattern of s - running maximum, 32 rows of 2 KB by the exponent bits): layers 4 / 14 / 24:
  0.7 / 0.2 / 0.1 % in the 30 KB of |d| < 1, 67.8 / 56.2 / 43.2 % in the 7.75 KB of 1 <= |d| < 15, 31.5 / 43.6 / 56.7 % in the 26.25 KB of zeros; 8,992 / 5,815 / 8,024 of the 32,768 entries are touched at all.
  The 64 lookups of one gather (2 query rows x 32 keys) hit 62 different entries on 20 different 128-byte lines (median, all three layers; tenth to ninetieth percentile 13 - 29 lines): nothing for the hardware to merge.

**s - m as an integer** (question of the user: must s - m be a fraction, is an integer friendlier to the NPU; library L149, `steps/check_fix_mg.txt`, `fix_probe_mg.txt`, `exp_fix_sim.py`, `exp_lut_check.c`).
The kernel already makes it one: `fa_exp2_int` multiplies s - m by 2048 and converts to an integer; the integer part goes into the exponent field for free, only the 11 fraction bits cost (the cubic, 3 multiplies).
Variants 59 / 60 / 61 round the fraction to 0 / 4 / 5 bits and take the mantissa from a register table (`vlut16`, 16 entries per instruction; none for 0 bits), no multiply. Phone: stand-alone attention op,
Matrix-Game self-attention, cold, 3 runs, median, microseconds. Error: probabilities x values against the exact softmax, real scores, layers 4 / 14 / 24 (simulation, same running maximum and zero floor as the kernel).

| fraction bits of s - m | attention | softmax phase | matrix unit busy | error, layers 4 / 14 / 24 |
|---|---|---|---|---|
| 11, cubic (variant 37, now) | 4,868 | 4,408 | 3,813 | 0.05 / 0.16 / 0.37 % |
| 5, 32 mantissas, two lookups (61) | 5,108 (+5 %) | 4,665 | 3,795 | 0.08 / 0.19 / 0.39 % |
| 4, 16 mantissas, one lookup (60) | 4,636 (-4.7 %) | 4,193 | 3,808 | 0.14 / 0.25 / 0.45 % |
| 0, integer only: the result is a power of two (59) | 4,426 (-9 %) | 3,982 | 3,816 | 2.1 / 3.2 / 4.2 % |

- Integer only is the fastest form the exponential can take (9 instructions; the softmax phase then sits 0.17 ms above the matrix unit, as without row sums in variant 42), and it costs as much accuracy as
  8-bit probabilities did (2.6 %). 1 / 2 / 3 bits: 1.1 - 2.1 / 0.5 - 1.1 / 0.27 - 0.63 %; 6 and 7 bits equal the kernel now.
- One `vlut16` costs 0.21 ms of the softmax phase, the second one (`vlut16or` on the pair) another 0.47 ms, more than the three multiplies it replaces: 5 bits are slower than now.
- Cross-attention: 663 -> 626 / 634 / 653 us for 0 / 4 / 5 bits. On the check's test inputs (not real scores) the error is 4.9e-4 / 1.7e-4 / 4.3e-5 of the signal against 2.6e-6.
- Not the default: 4 bits change the result (error 1.2 - 2.8x of the kernel's own in this step), the effect on the pictures is not measured, and in the whole model the matrix unit, not the softmax,
  limits the attention (3.74 against 3.3 - 3.4 ms), so the gain there is smaller than in the stand-alone op (not measured).

**Scores scaled by the matrix unit, integer taken directly in the softmax** (idea of the user; library L150, `steps/pre_probe_mg.txt`, `mg2_fuse14_v60.txt`, `_v63.txt`, `_v62.txt`). The scale costs nothing: the scores
leave the matrix unit through its scale table (`hmx_init_column_scales`), so times 2^n is another constant there (exact in fp16 up to n = 8, above that the largest scores overflow), and the half step of the
rounding can ride on the row maximum. That removes two instructions per vector from variants 59 / 60 (the exponent add and the rounding shift; the fp16 -> integer convert stays: the matrix unit stores
float accumulators only as fp16, integer output exists only for 8-bit operands). Variants 62 / 63 are timing probes of exactly that loop (7 and 10 instructions, output wrong on purpose).

| softmax | stand-alone attention op, 4 runs | in the layer `mg2_fuse14`: self-attention / its softmax phase / matrix unit busy | layer, 3 runs |
|---|---|---|---|
| now (37) | 4,655 - 4,872 | 3,919 / 3,261 / 3,701 | 14.15 ms (14.14 - 14.68) |
| 4 fraction bits (60) | -3.3 to -4.4 % | 3,914 / 3,173 / 3,709 | 14.33 (14.10 - 14.44) |
| 4 bits on scaled scores (63, probe) | -4.6 to -6.6 % | 3,903 / 3,158 / 3,715 | 13.90 (13.52 - 14.38) |
| integer only on scaled scores (62, probe) | -10.9 to -14.3 % | 3,911 / 2,703 / 3,724 | 13.92 (13.88 - 14.05) |

- The softmax itself gets faster as expected (in the stand-alone op the integer probe's softmax phase, 3.60 - 3.69 ms, falls below the matrix unit's 3.80 ms).
- **In the layer it gives nothing**: with the tuned block sizes the softmax phase (3.26 ms) already ends before the matrix unit (3.70 ms), and the self-attention stays at 3.90 - 3.93 ms even when the softmax
  phase drops to 2.70 ms. Cross-attention 355 -> 345 / 340 / 320 us. The layer's differences (-0.25 ms at best) are inside its run-to-run spread (0.3 - 0.5 ms).
- So the exponential is not what limits the attention any more; the two products on the matrix unit are (scores and probabilities x values, 3.7 ms busy). Variants 59 - 63 stay experiments.

**Everything that could be done for the softmax before it runs** (request of the user; library L151, `steps/mg2_fuse14_v64.txt`, `_v65.txt`, `_v66.txt`, `max_ahead_sim.py`). Besides the scale, the one thing
the softmax computes that is not arithmetic on its own element is the row maximum: a whole extra read of the scores. If it were known before, the matrix unit could also subtract it (its bias table) and cut at the
floor (its positive-only store). Timing probes of that ladder in the layer `mg2_fuse14` (output wrong on purpose; cold, 3 runs, median, microseconds):

| softmax | self-attention | its softmax phase | matrix unit busy | cross-attention |
|---|---|---|---|---|
| now (37) | 3,933 | 3,257 | 3,692 | 356 |
| row maximum known before: no pass for it (64) | 3,802 | 2,816 | 3,664 | 319 |
| + scores scaled, 4 fraction bits (65) | 3,815 | 2,596 | 3,612 | 304 |
| + subtraction and floor by the matrix unit: 8 instructions left (66) | 3,794 | 2,139 | 3,619 | 291 |

- **Ceiling: -0.14 ms of self-attention (-3.5 %) and -0.065 ms of cross-attention, 0.2 ms of the 14.2 ms layer (-1.4 %)**, with a third of the softmax phase gone. The matrix unit's busy time moves from 3.69 to 3.62 ms
  and sets the attention's time (3.33 ms without any softmax, step 27). The layer's own time (14.21 -> 14.00 / 13.72 / 13.84 ms) does not resolve that inside its spread.
- And the maximum cannot be had before without error (real scores, pass 5, layers 4 / 14 / 24):
  - the same row one denoising pass earlier: off by 1.5 / 1.0 / 0.7 in the median but 9.3 / 7.2 / 4.9 at the 99th percentile (largest 17.6 - 19.6); used as the reference it costs 1.3 / 1.5 / 1.2 % of
    probabilities x values (2 lower: 0.9 / 0.9 / 1.2 %; the kernel's own floor: 0.05 / 0.16 / 0.37 %) and 0.02 - 0.09 % of the rows overflow fp16;
  - the running maximum of the key blocks before (exact in principle, tried in step 27 without repair): a later block's largest score is above it in 94 / 84 / 77 % of the rows, by 3.9 / 2.3 / 1.6 in the
    median and by more than fp16's headroom of 14 in 5.2 / 0.02 / 2.2 % of the rows, which would need the two-pass path again;
  - the bound from the norms of q and k: 13 - 20 above the maximum in the median (40 - 80 at the 99th percentile), useless.
- Nothing of this goes into the branch's default. Softmax-side work on Matrix-Game ends here: what is left of the attention is the matrix unit's two products.
- Which unit waits depends on the block sizes (`steps/blocks_probe_mg.txt`, the self-attention alone, 3 runs, microseconds: attention / softmax phase / matrix unit busy). Default blocks, as in all
  stand-alone probe files of this section (`tab_*`, `fix_*`, `pre_*`): 4,652 / 4,188 / 3,818, the matrix unit waits for the softmax, which is why the softmax changes showed 5 - 14 % there. The layer's
  blocks (896 query rows, 1,344 keys; step 27): 3,840 / 3,244 / 3,699, the softmax ends first. Same blocks with probe 66: 3,655 / 2,115 / 3,527. Attention experiments belong at the layer's block sizes.

**What else the matrix unit could take over from the vector threads** (question of the user; `steps/mg2_fuse14_nogelu.txt`, `_nonorm.txt`, `_novec.txt`: switches of the step file only, outputs
wrong on purpose; layer `mg2_fuse14`, cold, 3 runs, median and range, microseconds). In the default the matrix unit already does the score scale and the gates (its scale table), the biases and the
fp16 residual (one more product each, step 27); its row sums were tried and are not faster. Left on the vector threads: the norms on the way in, GELU, the softmax, and in the real model the q / k norm
and the rotary embedding. None of these is a product or a factor per column (a statistic of the row, a non-linear function, a rotation that depends on the token). What they cost at most:

| switched off | step | with it | without it |
|---|---|---|---|
| GELU | up | 3,003 (2,980 - 3,550) | 3,024 (2,955 - 3,042) |
| norm on the way in | q, k, v | 1,523 (1,522 - 1,534) | 1,597 (1,530 - 1,627) |
| | cross q | 568 (553 - 586) | 544 (530 - 546) |
| softmax down to 8 instructions (probe 66) | self-attention | 3,922 (3,867 - 3,949) | 3,821, 3,854 |
| | cross-attention | 363 (355 - 364) | 292, 293 |

- GELU and the norms cost nothing that can be measured: they run in the shadow of the matrix unit. Only the softmax shows (0.1 + 0.07 ms). The layer's own time does not resolve any of it: 13.76 / 13.97 /
  15.14 ms with everything, 13.94 / 14.27 with all of it switched off (up and down move by 0.3 - 0.5 ms between runs). One run was not started (another user's process on the phone); the 15.14 came right after.
- So in the fp16 layer this idea is used up: floor 11.54 of 13.21 ms (step 27), the rest is the matrix unit below its rate (1.19: memory shared with the softmax, weights at the bus's rate) and idle (0.48).
- Where the vector threads do limit: the decoder at 96 channels (norm + SiLU add 47 % to the bare convolution, step 24; both non-linear) and q, k, v with 8- or 4-bit products (step 42: up to 43 ms per pass).

**One 8-bit product as two 4-bit ones** (question of the user; weight = 16 x high half + low half, the same result bit for bit). The two 4-bit products cost 5.39 cycles per input tile, the 8-bit one 5.06: the unit has twice the 4-bit
products because it is the same hardware. (Later found: a plain store after `weight.n=mxmem():2x` gives low + 16 x high, which is exactly the 8-bit product; `cvt.ub=acc():sc0` / `:sc1` take the two halves apart, see step 41.)
- Who is busy in the 8-bit layers alone (`g_wm_ph`): up projection matrix unit 86 %, vector threads 80 %; down 82 / 65 %; q k v 67 / 76 %. Products twice as fast would make a layer at most 1.2 - 1.4x faster (derived).
- Low half only for the most important inputs (`lin8_split4.py`, weight error by the calibration statistics, GPTQ with the bits of each input): the inputs matter almost equally, a quarter of them holds 28 - 35 % of the energy (down projection without the mixing: 50 - 56 %).
  Error against full 8 bit, layers 4, 16, 25, feed-forward and q, mixed or not: none 11 - 13x, a quarter 9 - 13x, half 8 - 12x, three quarters 5.5 - 9.5x. No use.
- The split of the input instead (high 8 bits x s8 weights + low 8 bits x 4-bit weights) in passes 2 and 3, 8 bit in the others: +4.3 dB above bf16 in the simulation (block 1, 6 scenes) against +2.7 with row means there, for about the time
  of 8 bit with means everywhere and more (derived), which has +3.1. Nothing new on the curve; not built.
- 4-bit weights beside a small fp16 product (rank 32 - 256, the best one by the statistics; layers 4, 16, up projection and q): rank 64 costs 10 - 17 % of the 8-bit product and leaves 11 - 12x its error. No use.
- **4 bit alone, on the phone** (the low half dropped, rounding by GPTQ, no 4-bit kernel: the 8-bit one with weights of 16 x (-7 .. 7), which gives the same sums), 10 scenes, 33 pictures, latents, dB minus bf16 in blocks 1 / 2 / 3:

  | linear layers | blocks 1 / 2 / 3 |
  |---|---|
  | mixed 8 bit (s03n), 20 samples | +7.4 / +3.3 / +2.2 |
  | s03n, pass 1 in 4 bit | -1.5 / -5.5 / -5.3 |
  | all 8 bit, pass 1 in 4 bit | -3.8 / -6.2 / -6.5 |
  | all 8 bit, feed-forward in 4 bit | -14.6 / -14.1 / -11.0 |
  | all 4 bit | -15.7 / -15.7 / -12.1 |

  The pictures themselves (4 scenes decoded, picture 33) stay sharp and clean with all layers in 4 bit: gradient 0.97 - 1.00 of the exact run's, no noise or blocks; what differs is the position of the camera and small content
  (one scene of four visibly). The distance to the exact run says how far the video goes its own way, not how good it looks. The exact model with other noise is further away than all 4 bit in both scenes that have such a run
  (PSNR of the pictures by block: 27.1 / 19.7 / 18.8 other noise, 31.1 / 23.8 / 21.8 all 4 bit; 29.0 / 26.5 / 22.2 against 31.4 / 26.8 / 23.8). Sideways motion of the camera: 0.1 - 0.2 pixels per 4 pictures off in three scenes;
  the painting (scene 0000) 11.3 off (total 129 pixels against 66), there bf16 is 5.3 off too (109).
- 9 blocks (105 pictures), scene 0000: all 4 bit stays clean, block 9 against fp16: sharpness 19.8 / 20.5, contrast 73.6 / 74.4, mean 161.5 / 154.0, same way of the camera; what newly comes into view differs, as it does between fp16 and mixed 8 bit.
- The same with scenes 0005 and 0009 and with all 8 bit: no wear in 105 pictures in any of the three scenes, same way of the camera, new content differs in every variant. Sharpness in block 9, scenes 0000 / 0005 / 0009:
  fp16 20.5 / 14.1 / 9.2, mixed 19.8 / 14.3 / 9.5, all 8 bit 19.6 / 14.9 / 9.2, all 4 bit 19.8 / 14.5 / 9.6.
- Transformer in these runs without pauses, block 9, ms: fp16 2788 / 3302 / 3109, mixed 2461 / 2839 / 2755, all 8 bit 2260 / 2071 / 2056 (one run each, battery 36 - 38 C at the start): warm, all 8 bit is 1.2 - 1.6x as fast as fp16, cold 1.3x.
- So 4 bit in all linear layers passes for the eye and fails the bar "nearer to fp32 than bf16". Speed of a real 4-bit kernel: not measured; at most about 180 ms per block less than all 8 bit (vector threads become the limit),
  5.4 -> 5.9 pictures/s (derived).

## Step 40: the decoder's convolution on the GPU, in its on-chip memory (`gpu/vk/convw.comp`, `vkconvw.c`; a kernel test, not in the model)

Question of the user: pipeline, the GPU decodes a block while the NPU makes the next one. The decoder's last level (96 channels, 352 x 640) is 240 ms of about 2,700 per block on the NPU.

**On-chip memory.** The Vulkan driver of the Adreno 840 gives 14.9 MB of the GPU's own memory to compute shaders (`VK_QCOM_tile_memory_heap`, `mkchip` in `vkutil.h`; contents live within one submit). The fast algorithm of the NPU
(F(4,3) along the row, F(2,3) in time, a third of the products) runs over stripes of 8 rows in three stages, everything between them on chip. ms per picture and convolution, GPU alone:

| | 96 channels, 352 x 640 | 192 channels, 176 x 320 |
|---|---|---|
| direct (`conv.comp`, best tile) | 20.6 | 18.8 |
| fast, the three stages through DRAM | 29.0 | |
| **fast, on chip** | **13.5** | **9.8** |
| of this the products | 10.4 | 8.1 |

- Tiles 64 x 64: a step costs the same for 32 and 64 outputs (192 channels 17.6 against 9.4 ms). 96 outputs are two overlapping tiles.
- One shader for everything, with shared memory between: 72 - 92 ms.
- Driver rules found: a cooperative matrix may go into one product or one store only, and a shader holds two running sums of 64 x 32; anything more is refused with -13.

**Rounding.** The GPU rounds every product and every running sum to fp16 (nearest; a numpy model gives the same bits in all of 4 products of 16 - 288 inputs). Two changes, relative error on random data 1.5e-2 -> 5.2e-3 (NPU 2.3e-3, direct on the GPU 7e-3):
sums in pieces of 32 inputs, and weights scaled to about 1 (transformed they fell below fp16's normal range). Server simulation, that error as noise in the last level of the real decoder, 13 pictures of a 192 x 256 crop:
54.9 dB against the fp32 decoder, with the NPU's error everywhere 61.1, with 1.5e-2 46.5.

**Next to the NPU** (fp16 transformer without decoder, scene 0000, the 96-channel convolution in a loop):

| | transformer, ms per block (block 2; continuous: block 3) | GPU, ms per picture |
|---|---|---|
| cold, 4 s before every pass, NPU alone | 2062, 2094 | |
| cold, GPU always busy during the passes | 2127, 2106 (+1.8 %) | 16.6 (+23 %) |
| continuous, NPU alone | 2596, 2702, 2807 (later runs start warmer) | |
| continuous, GPU busy 40 % | 2845, 2941 (+9 %; +7 % after the drift) | 15.4 |
| continuous, GPU always busy | 3934 (+40 %) | 25.2 |

- Cold, the two hardly disturb each other. Continuous, the GPU's heat costs the NPU its clock within 5 s, as in step 19.
- The whole last level (6 convolutions, the one behind the upsampling, the head, norms) would keep the GPU busy 50 - 65 % of the time (derived), at 1,200 MHz even at 40 % load (read from the driver). It takes 240 ms cold, about 300 ms warm, off the NPU.
  So about +8 % pictures/s cold and nothing worth having in a continuous run (derived).
- Not done: norm, SiLU, residual, picture cache, upsampling, sharing the memory with the NPU.

## Step 41: the feed-forward part as one kernel with 4-bit weights (`htp/wm-mlp4.h`, `mlp4_export.py`; 4-bit mode of `wm-lin8.h`; not the default)

Request of the user: an int4 kernel at the hardware limit. A 4-bit product alone is no faster than an 8-bit one (step 39). What 4 bits give: two sets of 32 outputs from one pass over the inputs, and half the weight
bytes to read. That only pays when nothing else is in the way, and with up and down as two ops the hidden values (2,656 x 8,960) go to memory and back as fp16 and the vector threads are as busy as the matrix unit.

**The instruction** (simulator, every item bit for bit against C; `int8/hmx8/s10.c - s13.c` on the data disk):

- `weight.n=mxmem():2x` with tiles laid out as for s8 (`byte[in / 4 * 128 + out * 4 + in % 4]`, 1 KB per 32 inputs x 64 outputs): low half of a byte = outputs 0 - 31, high half = outputs 32 - 63, signed.
- Both sets leave with `cvt.ub=acc():sc0` / `:sc1`, each followed by the `:deep` store (`__builtin_HEXAGON_M8_mxmem_deep`; the plain store writes every other row pair only, and the header's macros for it are broken).
  A plain convert gives low + 16 x high = the 8-bit product.
- The operand of the convert: bit 0 keeps the sums, bit 1 = no clipping at 0 (low bytes), bits 13:12 = one of four bias sets (`bias=mxmem2(ptr | set)`).
- The sums are 16 times too large inside: biases x 16, scale exponent 4 lower. Output = floor((sum + bias) x m >> (31 - e)), 12 bits of m: about 1 % of the results differ by 1 from rounding to nearest.
  16 bits = a high byte and a low byte with different exponents: exact. The largest sums at 280 input tiles do not overflow.
- A 256-byte table per tile by 8 `vlut32` on the two halves: exact.

**The kernel** (layout bit 65536 alone): input rows -> LayerNorm, channel means, Hadamard mix, u8 with ONE fixed range; up: u8 x 4-bit tiles, the sums leave as u8 with a scale and bias per hidden unit;
GELU: a 256-byte table per 32 hidden units, in place; down: all 280 hidden tiles at once, 16 bits out; vector threads: x column factor + bias + residual. The hidden values never leave the 8 MB of fast memory, so
rows go in blocks of 576 and the weights (13.8 MB) are read once per block: 5 times. The matrix unit runs the whole op as one job of its queue and waits on counters; the main thread only moves data.

**Fixed ranges** (all roundings are done by the matrix unit, so no range can depend on the row). Ranges from full fp32 runs of six scenes (`lin8_calib.py ranges`), tested on rows of a seventh, layers 4, 9, 16, 25, error of the
feed-forward output: fixed ranges + table with exact weights 1.6 - 3.1 %; 4-bit weights alone 5.3 - 12.6 %; all together, with the hidden steps held in [0.02, 0.03]: 5.7 - 9.9 %. A free step per tile is worse (10 - 18 %):
units with large steps then dominate the 4-bit down weights. Ranges from 64 rows only cut large values (8 %).

**One layer on the phone** (layer 16, real rows, cold, 2,036 MHz; kernel against numpy 0.43 %, the simulator gave the same):

| feed-forward part | ms |
|---|---|
| fp16 | about 6.8 |
| 8 bit, two kernels (step 38), in the model | about 3.9 (from the whole-model difference below) |
| 4 bit, this kernel, op time | 1.67 - 1.73 |

Where the 1.7 ms go (`g_wm_ph`, medians of 12, two runs of the same setting):

| | ms |
|---|---|
| matrix unit busy | 1.37 - 1.40 |
| it waits for the first input rows | 0.06 |
| it waits for up weights | 0.03 - 0.06 |
| it waits for down weights | 0.18 - 0.23 |
| vector threads, summed over 7: input rows 1.2, table and output 2.4 | (3 threads: op time +2 %) |

- The memory bus carries 93 MB per call (weights 5 x 13.8, input, residual, output 8.2 each) = 1.27 ms at 73.5 GB/s (derived). In the down phase a job of 5.9 us needs 0.51 MB (weights, residual, store, and the
  next block's input rows) = 6.9 us of bus: the down phase is bound by the bus, the up phase leaves a third of it idle. Floor of this structure: about 1.55 - 1.6 ms (derived); we are 4 - 12 % above it.
- Buffers (9 settings, one run): more weight buffers for down, fewer or more input threads, 1 chunk per up job: 1.69 - 1.78 ms, inside the spread of the default (1.67, 1.73). Two output buffers only: 2.2 ms.
- What would lower the floor is more fast memory: 4 blocks instead of 5 need 8.5 MB, we have 8.3. Not built: the next block's input rows converted during the up phase (needs 0.9 MB more).

**Whole model** (OnePlus 15, scene 0000, 6 s before every pass, 3 runs interleaved, blocks 1 and 2, median of 6; phone awake, battery 33.1 - 34.5 C; `model/tm2.sh` on the data disk):

| | transformer, ms per block | pictures/s |
|---|---|---|
| all 8 bit (step 38) | 1,618 (1,600 - 1,625) | 5.25 |
| feed-forward in this kernel, rest 8 bit (`f4m`) | 1,345 (1,339 - 1,358) = -17 % | 5.92 = +13 % |
| also q k v, cross-attention q and o in 4 bit (`f4b`) | 1,299 (1,281 - 1,304) = -20 % | 6.07 = +16 % |

- A series 50 minutes earlier (same rule, the phone had just been in use): all 8 bit 1,595 ms, 5.31; `f4m` 1,337 ms, 5.98; the fused kernel with 8-bit weights (an option then, removed) 1,617 ms, 5.28.
- A phone that is asleep caps its CPU at 2.0 of 3.6 GHz, and the NPU's memory traffic gets slower with it: transformer +2 - 3 %, decoder 690 instead of 610 - 650 ms, 0.2 pictures/s less in every variant.
  Two series were lost to that; `tm2.sh` wakes the phone before every run and prints the cap.
- The 4-bit q k v and cross-attention layers give 46 ms per block, less than the single-layer times say (0.55 ms x 120 passes = 66 ms).
- With fp16 in the same series (2 runs each, 35 minutes later, battery 34.1 - 34.5 C, everything 2 - 3 % slower than in the table): fp16 2,140 ms, 4.23 pictures/s; all 8 bit 1,650, 5.13; `f4m` 1,375, 5.78;
  `f4b` 1,326, 5.96. `f4b` takes 0.62 of fp16's time in the transformer and gives 1.41 x its pictures/s; against all 8 bit 0.80 and 1.16 in both series.

Latents, dB minus bf16, blocks 1 / 2 / 3 (scenes 0000, 0005, 0009; all 8 bit on these three: +2.6 .. -4.1 in block 1):

| | blocks 1 / 2 / 3 |
|---|---|
| feed-forward 4 bit, old way (8-bit kernel, weights 16 x (-7 .. 7)) | -15.5 / -14.1 / -10.3 |
| feed-forward in this kernel (`f4m`) | -16.5 / -16.0 / -11.1 |
| the same, history pass with 8-bit weights | -16.5 / -16.1 / -11.1 (no help) |
| this kernel with 8-bit weights everywhere | -11.2 / -12.6 / -9.9 |
| q k v, cross-attention q and o in 4 bit, feed-forward 8 bit (`f4q`) | -11.0 / -12.0 / -9.4 |
| all of them in 4 bit (`f4b`) | -16.9 / -16.4 / -11.6 |

On 10 scenes (one noise each, +- standard error): `f4m` -16.2 +-1.0 / -15.7 +-1.1 / -11.8 +-1.5; `f4b` -17.0 +-0.9 / -16.6 +-1.0 / -12.7 +-1.4; everything in 4 bit the old way (step 39) -15.7 +-1.0 / -15.7 +-1.0 / -12.1 +-1.3.
Worst sample of `f4b`: -23.4 / -20.8 / -18.0. None of the 10 is better than bf16 in any block.

- The kernel costs about 1 dB over 4-bit weights done the old way: the weights are the error, not the fixed ranges. With 8-bit weights the fixed ranges are the error (10 dB below the 8-bit kernels) and the time is that of
  the 8-bit kernels (4.0 ms a layer): no use, the option was taken out again.
- Pictures (33 per scene, the model's own decoder on the server), PSNR in dB against the exact run, blocks 1 / 2 / 3:

| scene | all 8 bit | `f4m` | `f4b` |
|---|---|---|---|
| 0000 | 36.6 / 26.6 / 17.1 | 17.1 / 15.7 / 14.8 | 17.1 / 15.6 / 13.6 |
| 0005 | 39.7 / 26.5 / 25.9 | 29.7 / 21.8 / 20.7 | 28.7 / 21.1 / 20.5 |
| 0009 | 45.1 / 40.2 / 35.5 | 32.4 / 26.1 / 23.3 | 31.6 / 25.8 / 23.0 |

  Both 4-bit variants are sharp (0.97 - 1.02 of the exact run's gradient), mean colour within 2.8 of 255, same camera path. The content drifts earlier than with 8 bit; by eye no artefacts and no difference in quality
  (3 scenes, pictures 16 and 32 looked at).

**4-bit mode of the 8-bit kernel** (`wm-lin8.h` op param 4 = 4: q k v, cross-attention q and o; one range for all rows, two column tiles per product, no row means). Kernel against numpy on the phone: 0.03 - 0.45 %.
Single layer, 8 bit -> 4 bit: q k v 1.43 -> 1.20 ms, cross q 0.78 -> 0.60, cross o 0.71 -> 0.57.
A first run of the whole model gave NaN: the exporter wrote the range table as float64 (`f16()` of `model_export.py` rounds but keeps the type). The times measured with that table were wrong too (slower than 8 bit).

Files: `htp/wm-mlp4.h` (kernel; profile slots in its header), `wm-lin8.h` (shared 4-bit products and stores, 4-bit mode), `wm-probe8.h` call 3 (rates), `mlp4_export.py` (no arguments: self-check; `round`, `layer`, `check`,
`model`, `prog`), `lin8_calib.py ranges`, `lin8_export.py` / `lin8_model.py` (`BITS=4`, class `Lin4`).

## Step 42: how far the three precisions are from the limit of the chip (`model/budget2.py`, `model/lim.sh` on the data disk)

Question of the user: how far is the version we have from the hardware limit of the NPU. OnePlus 15, scene 0000, whole pipeline with decoder, 6 s before every pass, phone awake, 2,035 MHz, battery
30.2 - 32.9 C at the start, `GGML_HEXAGON_PROFILE=2` (costs nothing: fp16 2,122 - 2,125 ms per block with it, 2,118 - 2,125 without), 2 runs each in opposite order, second block (passes with history).

**Floor** = the matrix multiplies of a pass at the unit's top rate and nothing else: 4.93 cycles per multiply at 2,036 MHz (step 26). One multiply: fp16 32 rows x 32 inputs x 32 outputs, u8 x s8
64 x 32 x 32, 4 bit 64 x 32 x 64. The fused 4-bit kernel runs at that rate (564,480 multiplies = 1.37 ms; its unit is busy 1.37 - 1.40 ms, step 41).

| ms per pass | fp16 (the default) | all 8 bit | all 4 bit (`f4b`) |
|---|---|---|---|
| on the clock, two runs | 543, 530 | 419, 412 | 331, 331 |
| floor | 382 = 71 % | 264 = 64 % | 206 = 62 % |
| core clock below its top | 21 | 0.5 | 0 |
| matrix unit busy above the floor | 45 | 42 | 39 |
| matrix unit idle inside the ops | 83 | 104 | 83 |
| between ops | 5 | 6 | 4 |

Self-attention, its output projection and the action modules are fp16 in all three. By op, `f4b`, ms per pass (mean of the two runs):

| op | n | time | floor | busy above the floor | idle |
|---|---|---|---|---|---|
| self-attention (fp16) | 30 | 116.2 | 95.9 | 14.8 | 5.5 |
| feed-forward, one 4-bit kernel | 30 | 57.8 | 40.7 | 16.7 | 0.4 |
| q, k, v (4 bit) | 30 | 41.8 | 10.5 | 1.6 | 29.6 |
| action modules, linear (fp16) | 60 | 31.0 | 22.2 | 1.9 | 6.9 |
| self-attention o (fp16) | 30 | 19.3 | 14.6 | 1.0 | 3.8 |
| cross q (4 bit) | 30 | 14.8 | 3.5 | 1.6 | 9.8 |
| cross o (4 bit) | 30 | 14.0 | 3.5 | 0.5 | 10.0 |
| frame attention + projection | 15 | 13.6 | 4.8 | 0.1 | 8.7 |
| cross-attention | 30 | 10.7 | 5.7 | 0.0 | 5.0 |
| keyboard attention + projection | 15 | 7.9 | 4.8 | 0.5 | 2.6 |

- Self-attention is the largest item now: 35 % of the pass and 47 % of the floor, and 83 % of its own time is floor.
- The feed-forward kernel's unit counts as busy while it waits for weights (it polls), so its 16.7 are the waits of step 41 plus 0.2 ms per op that the kernel loses inside the model
  (1.93 ms against 1.67 - 1.73 alone).
- q, k, v and the two cross projections in 4 bit: the products are a quarter of the op. The rest is vector work: LayerNorm and u8 rows in, 12 M results per op to fp16 and the rotary embedding
  out. Reading their bytes takes 13.4 + 6.2 + 8.0 ms at 73.5 GB/s (derived), so at most 43 of the 71 ms could go, and only if q, k, v stayed in tiles for the attention.

Decoder, ms per block of 12 pictures (the same ops in all three; 6 runs): on the clock 634 - 697, of which the matrix unit is busy 389 - 390 (58 %).

| level | ops | time | matrix unit busy |
|---|---|---|---|
| 96 channels, 352 x 640 | 48 | 255 - 282 | 140 |
| 192 channels, 176 x 320 | 54 | 214 - 229 | 136 |
| 384 channels, 88 x 160 | 24 | 88 - 92 | 75 |
| 384 channels, 44 x 80, attention | 69 | 51 - 53 | 30 |
| head | 6 | 29 - 30 | 8 |

The two upper levels move by 40 ms between runs at the same busy time: they wait for the bus and the vector threads (step 35).

Whole block of 12 pictures (mean of blocks 1 and 2 of both runs):

| | fp16 | all 8 bit | `f4b` |
|---|---|---|---|
| ms per block, pictures/s | 2,850, 4.21 | 2,348, 5.12 | 2,013, 5.96 |
| floor: 4 passes + the decoder's busy time | 1,919, 6.25 | 1,447, 8.29 | 1,214, 9.89 |
| floor / now | 67 % | 62 % | 60 % |

With these products the chip gives at most 1.5x (fp16) to 1.65x (`f4b`) more, and only if nothing but products were left. The 800 ms of `f4b` above its floor, ms per block:

| | ms | whose |
|---|---|---|
| transformer: unit busy above the floor | 155 | chip: the softmax's vector threads share the fast memory (59); weights arrive at the bus's rate (67); rest 29 |
| transformer: unit idle inside ops | 330 | q k v, cross q, o 198 (vector work; at most 172 could go, derived); attentions on the vector threads 45; starts and ends of ops 86 |
| transformer: between ops | 14 | driver |
| decoder: unit not busy | 266 - 277 | vector threads and the bus at the two upper levels (200 - 235), head 21 |
| host | 20 - 26 | |

Reachable with what we know how to build (derived, not built): q k v and the cross projections at their bus time (-43 ms per pass at most), the feed-forward kernel at its stand-alone time (-6):
331 -> about 282 ms per pass, 1.17x in the transformer, 1.11x in pictures/s (6.6). The decoder's last level on the GPU: +8 % cold, nothing in a continuous run (step 40). Below the floor only
fewer products help: self-attention scores in 8 bit would take 24 ms per pass off it (their error: step 39).

**The phone is 4 - 6 % slower today than on 12-30** (fp16 2,023 - 2,049 ms per block then, 2,101 - 2,125 now; all 8 bit 1,531 - 1,559 then, 1,618 - 1,650 now). Not the code: the library of 12-29 (L128)
and today's (L145) in turn, fp16, two rounds: 2,101 - 2,113 (mean 2,107) against 2,118 - 2,131 (mean 2,125) (`model/tml.sh`). So 0.9 % is the code and the rest the phone; why it is slower was not found.

## Step 43: can the 4-bit error be repaired? Mixes, corrections and ranges: no (phone and server CPU; nothing built into the kernel)

Request of the user: repair the accuracy of int4, among others by extra work in part of the model. Latents on the phone, 3 blocks, dB against fp32; paired differences on the same scenes (`model/cmpb.py`).

**8 bit in part of the model** (5 - 6 scenes, minus all 8 bit, blocks 1 / 2 / 3, +-2; all 4 bit: -15.8 / -12.3 / -8.9 on 10 scenes):

| 4 bit in | blocks 1 / 2 / 3 |
|---|---|
| even layers / odd layers | -15.2 / -9.4 / -6.4, -14.1 / -9.7 / -6.8 |
| layers and passes as a checkerboard | -14.8 / -9.3 / -7.1 |
| 1 of 3 layers / 2 of 3 | -13.4 / -7.9 / -5.6, -15.0 / -10.0 / -7.8 |
| layers 0 - 9 / 10 - 19 / 20 - 29 only (block 1) | -12.5 / -15.0 / -10.1 |
| pass 1 / pass 2 / pass 3 / history pass only | -7.2 / -4.6 / -3.5, -12.3 / -7.6 / -5.7, -13.5 / -8.6 / -6.7, 0.0 / -4.3 / -3.9 |
| feed-forward of even layers only | -14.1 / -7.9 / -5.6 |
| q k v only / cross q, o only | -10.5 (block 1), -3.6 / -1.7 / -1.8 |

Any third of the model in 4 bit costs 10 - 15 dB; half of the layers back in 8 bit buys 1 - 3 dB. The error is not in one place.

**One layer, real rows** (server CPU, `int8/fix4/` on the data disk): up and down weights give half of the feed-forward error each; the worst quarter of column chunks holds a third of it; the 64 directions of most
error energy hold 13 - 16 % (256: 35 - 38 %). The mean of 8 neighbouring tokens with exact weights and 4 bit on the differences (+25 % products) takes 30 - 45 % of the error energy: 2 - 3 dB at most.

**Corrections in the directions a pass amplifies** (gradients through the fp32 model, `sens_bp.py`; whole model on the CPU with the kernel's arithmetic, `sim4.py`, which gives the stored reference in mode `exact`
and the phone's level in mode `plain`). Share of a layer's sensitivity in its top 64 directions: 100 % in layer 29, 91 % in 28, about 50 % in the middle (256: 80 - 99 %). Error of the first pass's output on the
exact model's input, scene 0009, relative and squared: 4 bit 5.6e-3; the whole feed-forward error removed in 64 / 128 / 256 directions 4.4 / 3.9 / 3.0e-3; what a kernel could add (down weights' error on its own
hidden values, 256 directions) 4.8e-3, with the up weights through the mean slope 4.1e-3. Not worth a kernel.

**The ranges of the hidden values.** In the same test, exact weights with nothing but the cut at the tile's range give 3.0e-3, and 4 bit with the cut-off part added back 2.5e-3: half of the first pass's error.
Two reasons: 26 - 43 hidden units per layer in layers 5 - 9 reach 16 - 23 where the largest range ends at 7.48, and 8,239 of the 8,400 tiles end below what their output step covers (median 2.3 - 2.5 of 4.93).
Both changed in the exporter and run on the phone, 10 scenes, feed-forward in 4 bit, minus the version of step 41:

| | blocks 1 / 2 / 3 |
|---|---|
| steps up to 0.1 for the tiles of the largest values, down weights rounded again | -0.7 / -0.8 / -0.8 (+-0.5 / 0.4 / 0.4) |
| every tile's range as far as its output step reaches (tables only, same weights) | +0.1 / -0.1 / 0.0 (+-0.1 / 0.1 / 0.2) |

No gain: the first has larger steps for some columns of the 4-bit down weights (first pass in the simulation 6.2e-3 against 5.6e-3). The second does lower the first pass's error (4.1e-3, -26 %; the cut alone
3.0 -> 1.0e-3), but the first pass carries about an eighth of the result's error: 4 bit in one pass alone costs 7.2 / 12.3 / 13.5 dB for passes 1 / 2 / 3 (table above), i.e. 5 / 17 / 22 times the error energy of 8 bit.
Neither is kept (the exporter is as in step 41). A single layer's error had rated the cut at a thirtieth to a hundredth of the weights' error (`clipstat.py`), the first pass alone at half of everything, the whole run at nothing: only the whole run counts.
Replacing single hidden units by exact ones makes the result worse (6.1 - 6.8e-3 for 32 - 128 units): the rounded down weights compensate each other.

**The third pass alone** (`sim5.py`: passes 1 and 2 exact, 4 bit in pass 3 only, error of its output on the exact model's input, scene 0009, relative and squared, 1e-3):

| | error | |
|---|---|---|
| 4-bit kernel | 2.25 | |
| exact up weights / exact down weights | 1.49 / 1.71 | -34 % / -24 % |
| exact weights, only the kernel's own roundings | 0.86 | 38 % of the error |
| of these: the cut at the ranges alone / u8 steps of the hidden values without the cut | 0.62 / 0.27 | |
| 4 bit with the cut-off part added back | 1.97 | -12 % |
| 4 bit in layers 0 - 9 / 10 - 19 / 20 - 29 only | 0.61 / 0.94 / 0.76 | they add up |
| whole feed-forward error removed in the 64 / 256 most amplified directions | 1.83 / 1.44 | -18 % / -36 % |

In the pass that decides most of the result the weights are 60 % of the error, spread evenly over the layers and over up and down; no single source to treat.

Why the dB hardly move: by the latents the feed-forward in 4 bit is about as far from the exact run (18.7 dB in block 1, 10 scenes) as the exact model with another noise seed (15.7 dB). The errors of a pass add up
(table above), the result does not follow: 4 bit in half of the layers is 0.6 dB better in block 1 than in all of them. The rounding has moved the run to another sample of the same scene, and a part of the error
taken away does not bring it back; that takes an error about 30 times smaller (8 bit).

## Step 44: 8 bit: what the matrix unit can prepare for the vector threads; the fused feed-forward with 8-bit weights (`htp/wm-mlp4.h` with `bits = 8`, `BITS=8 mlp4_export.py`, `mlp8_err.py`; not the default)

Request of the user: take 8 bit, and let the matrix unit prepare the work of the vector threads. OnePlus 15, layer 16, real rows, single ops (`wm_one`), 2,036 MHz, library L151 / L152.

**Where the 8-bit layer's time is** (step 38's kernels; `g_wm_ph`, one run of 8, us; thread time summed over the 7 vector threads):

| op | time | matrix unit's jobs | its floor | input rows, thread-ms | output tiles, thread-ms |
|---|---|---|---|---|---|
| q, k, v | 1,236 | 781 | 700 | 1.71 | 5.18 |
| cross q | 528 | 297 | 234 | 1.67 | 1.24 |
| cross o | 445 | 261 | 234 | 0.97 | 1.36 |
| up + GELU | 1,728 | 1,654 | 1,370 | 1.53 | 9.53 |
| down | 2,008 | 1,639 | 1,370 | 6.13 | 4.03 |
| sum | 5,945 | 4,632 | 3,908 | 12.0 | 21.3 |

- Unlike fp16 (above), here the vector threads limit: 33 thread-ms on 7 threads are 4.8 ms, more than the matrix unit's floor of 3.9. In q k v, cross q, cross o and up the op's time is the vector work
  divided by 7 plus a little; only down follows the matrix unit. 40 - 55 cycles per vector of 64 values on the way out (two byte tiles to 16 bits, to fp16, x row range, x column factor, + bias,
  GELU as a polynomial), 31 - 54 on the way in (LayerNorm, means, mixing, largest value, range, rounding).
- What the matrix unit can take: its output converter does a factor and a bias per column, rounding and clipping to u8. 16 bits (two stores) are exact only with factors that are powers of two
  (step 37), and a factor per row does not exist. So it can take the rounding only where 8 bits with a fixed range per column are enough, and then the vector threads need no fp16 at all: the hidden
  values of the feed-forward (u8 out of the up products, GELU as a table of 256 bytes, straight into the down products). That is the fused kernel of step 41, which had 4-bit weights only.

**The fused kernel with 8-bit weights** (`m4_ext_t.bits = 8`: a chunk of 64 outputs is two s8 tiles and two products, `m8_mul` / `m8_up` / `m8_down`; tables with the plain exponents; row blocks of 448, 6 weight
passes). Down weights rounded for the fixed hidden steps by GPTQ as for 4 bit (`BITS=8 mlp4_export.py round 16`: 0.44 % against 4.7 %). First run on the phone correct: kernel against numpy 0.47 %.

| feed-forward of one layer | ms | vector threads, thread-ms | error of its output (numpy, same rows) |
|---|---|---|---|
| two 8-bit kernels (step 38) | 3.74 (3.64 - 3.75, 3 runs) | 21.2 | 0.37 % (up alone 0.84 % of the hidden values, down alone 0.23 %) |
| **fused, 8-bit weights** | **3.36 (3.11 - 3.52, 5 runs)** | **3.9** | **0.99 %** |
| fused, 8-bit up, 4-bit down (numpy only) | - | | 2.0 % |
| fused, 4-bit up, 8-bit down (numpy only) | - | | 2.3 % |
| fused, 4 bit (step 41) | 1.78 - 1.80 | 3.5 | 2.9 % |

- **The matrix unit takes 81 % of the vector threads' work away, and the op gets 10 % faster.** The limit moves to the memory bus: the matrix unit is active 2.60 ms and waits 0.70 ms for weights
  (up 0.23, down 0.47): both matrices (27.5 MB) are read again for each of the 6 row blocks, 165 MB + 25 MB of rows per call = 2.6 ms at 73.5 GB/s, as long as the products themselves.
- Buffers (one run each): 2 weight buffers in place of 3 for up or down 3.5 - 4.4 ms; row blocks of 512 or 576 with fewer buffers (all that fits in the 8 MB) 4.2 - 4.4 ms. The exported setting is the best.
- The error is 2.7 times that of the two kernels: fixed ranges in place of a range per row and slab, u8 hidden values in place of fp16. Up and down weights in 4 bit cost about the same each.
- Products at the unit's rate would be 2.8 ms for this feed-forward, so 8 bit cannot go below about 0.75 of the two kernels whatever the vector threads do; the 4-bit kernel is fast because it has half the
  products and half the weight bytes. The 4-bit path of the kernel is unchanged (1.78 - 1.80 ms, same error against numpy).
- Not done: the whole model with this kernel (30 layers to round, a new tail; at most -0.4 ms of about 10.8 ms per 8-bit layer); q k v and the cross projections with a fixed input range (their
  LayerNorm rows are alike; saves the pass for the largest value, and one multiply on the way out).

## Step 45: 8 bit, the other linear layers: the vector threads' work moved to the matrix unit, and why the time does not follow (`wm-lin8.h` param 4 = 1 / 2, param 5 probes; `FIXED=1/2 lin8_export.py`, `lin8_fixed_err.py`; not the default)

Continues step 44 for q k v, cross q and up. OnePlus 15, layer 16, single ops, 2,036 MHz, libraries L153 - L155; every number a median of 8 calls, each setting run 2 - 5 times today (spread 3 - 5 %).

**Two changes, both checked against numpy on the phone** (kernel against numpy 0.22 - 0.43 %, as before):

- Fixed range (`FIXED=1`, param 4 = 1): one range for all input rows, as the 4-bit form has it: no pass for the largest value of a row. Its step covers all but 1e-4 of the mixed inputs of six scenes
  (`CUT`; of 1e-6 .. 1e-2 the best in layers 4 and 16).
- Lean output (`FIXED=2`, param 4 = 2): with a fixed range the range is a constant, so it goes into the column factors, and the bias goes into the sums of the matrix unit (its tables add a whole number per
  column; the headroom of 16 stays for the sums alone). The vector threads only join the two bytes, convert and multiply once. Same numbers as the fixed form (error 0.665 % against 0.666 %).

| layer 16 | input rows, thread-ms | output tiles, thread-ms | op, us | error of the output |
|---|---|---|---|---|
| q k v, range per row (step 38) | 1.68 | 5.65 | 1,279 - 1,309 | q 0.49 %, k 0.53 %, v 0.70 % |
| q k v, fixed range, lean | 1.20 | 4.96 | 1,288 - 1,291 | 0.67 %, 0.72 %, 0.95 % |
| cross q, range per row | 1.61 | 1.25 | 611 (540 with row blocks of 448) | 0.75 % |
| cross q, fixed range, lean | 1.16 | 1.08 | 549 - 606 (513 with row blocks of 768) | 1.03 % |
| up + GELU, range per row | 1.59 | 9.76 | 1,754 - 1,772 | 0.86 % |
| up + GELU, fixed range, lean | 1.13 | 8.48 | 1,688 - 1,703 | 1.26 % |

- **A third less input work and 12 - 15 % less output work, and the ops are not faster** (q k v 0, cross q inside the spread, up -4 %), for 1.4 times the error. Cross o loses too much with a fixed range
  (0.9 -> 3.9 %: its rows use 12 - 46 % of it) and is left out.
- 72 % of the output work of q k v is the norm over the 1,536 columns with the rotation and the transposed key tiles (3.5 of 4.96 thread-ms); the matrix unit cannot take it: the rotation depends on the token.

**Why: three limits at the same place** (timing probes, param 5; the output is wrong on purpose; us):

| layer 16 | as is | no output work | each weight buffer filled once | both | time of the matrix unit's jobs |
|---|---|---|---|---|---|
| q k v | 1,279 | 1,246 | 1,225 | **877** | 785 |
| cross q | 540 | 505 (lean form, from 606) | 532 | **388** | 290 |
| cross o | 515 | - | 449 | 439 | 260 |
| up + GELU | 1,772 | 1,684 | 1,755 | 1,676 | 1,618 |
| down | 2,018 | - | 1,841 | 1,895 | 1,638 |

- q k v and cross q are held by the vector threads and by the memory bus at once: taking either away changes nothing, both together give -31 % and -28 %, down to the matrix unit's own time. With no
  output work the main thread waits for weight transfers 86 % of the op.
- The bus: the 8 MB of fast memory hold row blocks of 384 - 448 rows, so the 7.1 MB of q k v weights are read 7 times: 50 MB, with rows and results 82 MB per call = 1.1 ms at 73.5 GB/s, against 0.79 ms of
  products. For the five ops of a layer 156 MB of weights (4 passes on average) and 193 MB of fp16 rows and results: 4.75 ms of bus for 5.95 ms of ops.
- Row blocks of q k v cannot grow: the norm needs all 48 column tiles of a part before a row tile is finished, so 6 output buffers stay in fast memory (2.4 MB at 384 rows). With a norm over one
  head (wrong, a probe: tiles are finished job by job) and row blocks of 896 - 1,024 the weight wait is gone (8 % of the op) and the op waits for the vector threads (1,301 - 1,334 us).
- Up and down follow the matrix unit already (its jobs are 1.62 - 1.64 ms of 1.77 - 2.02).
- All limits taken away at once: 5.28 ms for the five ops against 6.12 (-14 %); the jobs of the matrix unit are 4.59 ms.

What it means: in fp16 the matrix unit alone limits (step 27 and the probes after it); in 8 bit its products are 2.2 times faster and the vector threads, the bus and the fast memory all come within
15 - 40 % of it. Work moved to the matrix unit shows up in the time only where the bus has room too. Measured gains of steps 44 and 45 for a layer: feed-forward -0.38 ms (at 2.7 times its error); the rest inside the spread.
Not done: a q k v whose norm factors are applied in the attention (q's in the softmax scale, k's in the column factors of the score product), which would let its tiles leave job by job and its row blocks grow
(about -0.3 ms per layer, derived; changes two kernels and the key cache).

## Step 46: 8 bit: weights that fit stay in fast memory; what an exact transfer of q k v's and cross q's vector work could still give (`wm-lin8.h`, automatic; probe bit 8 = off)

Direction of the user (2027-01-01): move work between the units by exact transformations, not by lower accuracy. OnePlus 15, layer 16, single ops, 2,036 MHz, libraries L155 / L156, medians of 8 calls.

**Ceilings** (lean forms of step 45, probes of param 5, output wrong on purpose; us; two runs where two numbers):

| | as is | no norm / rotation | weights read once | both | + no output work at all | matrix unit's jobs |
|---|---|---|---|---|---|---|
| q k v | 1,226 - 1,270 | 1,232 | 1,082 - 1,118 | 886 - 888 | 873 | 783 |
| cross q | 605 - 606 | 518 | 500 | 395 - 398 | 384 | 262 |

- The converting pass of the lean form (1.4 thread-ms in q k v) is free: with the weights read once and no norm the ops are within 2 - 3 % of having no output work. What holds them is the weight traffic and
  the norm over all 1,536 columns (with rotation and transposed key tiles in q k v).

**Kept weights** (the one part of this that is a layout change only). When all weights of an op fit beside its other buffers, every column job gets a weight buffer of its own and the bus carries the
weights once instead of once per row block (`L8_MAX_W` = 8 column jobs, one slab; decided by what fits, falls back to 3 buffers in turn). Same bytes out as before (cross q and cross o compared whole).

| | weights re-read (probe 8) | kept |
|---|---|---|
| cross q, lean, row blocks of 384 | 601 - 613 | **494 - 498** (448 rows: 489; 640 rows: 537) |
| cross q, range per row | 611 (step 45) | 523 |
| cross o, row blocks of 640 | 605 | 491 - 492 |
| cross o, row blocks of 896 (exported; the weights do not fit there) | 442 - 527, two modes | - |

- Cross q: -18 % (-0.11 ms of a layer). Cross o: no gain over its exported blocks (768 rows with 3 output buffers 480, 576 x 256 478): its fp16 rows, residual and result are 24.5 MB on the bus against 2.4 - 7 MB
  of weights. q k v (7.1 MB of weights), up and down cannot keep theirs in 8 MB.
- Unchanged with L156: q k v, up, down (same error against numpy as before).

**Left, not built** (derived from the probes):
- q k v with the weights read once: jobs ordered part by part (the 3 weight buffers hold exactly one part), the u8 rows of the first part staged in normal memory for the other two (+12 MB of traffic
  against -42 MB): about -0.1 ms.
- Norm factors of q and k applied in the attention (step 45): q k v at most down to the 886 above minus what the rotation costs, which stays; cross q to about 400. Together about -0.3 ms of a 10.5 ms
  layer for a change of three kernels and the key cache.
- Looked at on paper, no: the Hadamard mixing folded into the weights of the op that writes the rows (the per-channel scale of the time embedding lies between and changes with the pass, so it would need
  a weight set per pass); the rotation folded into the weights (possible for the frame axis only, 44 of 128 columns of a head, so the vector pass stays).
- In fp16 nothing of this applies: the matrix unit is busy 12.7 of 13.2 ms (step 27), and switching the vector threads' work off gains at most 0.2 ms (above, step 39's section on the softmax).

**Can the product behind a vector step take its work? The score product and a factor per key** (second request of the user the same day: move work to the matrix op that follows). The one case with room is
the norm of q and k in front of the attention; the score product would have to apply a factor per key through its scale table. fp16 self-attention with the layer's blocks (896 query rows, 1,344 keys),
cold, 3 runs each, alternating with the default, us (`tab/attn_layer_blocks.txt` on the data disk; the table loaded was the same one, so the output is right):

| score product `fa_look_qk_deep` | self-attention | matrix unit busy |
|---|---|---|
| default: row tiles outside, key tiles inside, one scale table per job (L156) | 3,858 - 3,891 | 3,697 - 3,738 |
| a scale table for every output tile (probe L157) | 4,034 - 4,074 | 3,924 - 3,952 |
| key tiles outside, a scale table for every key tile (probe L158) | 3,762 - 3,800 | 3,587 - 3,595 |
| **key tiles outside, nothing else (L159, in the branch now)** | **3,776 - 3,845** | **3,586 - 3,595** |

- A table per output tile costs 0.19 ms, as much as the norm it would save. With the key tiles in the outer loop it is one load per 28 outputs and costs nothing that shows.
- **The loop order alone is a gain, in fp16 and with the same bits**: inside the layer `mg2_fuse14` (4 alternating runs) the self-attention goes from 3,888 - 3,944 to 3,798 - 3,868 us (median -0.11 ms, -2.8 %),
  the matrix unit's busy time from 3,689 - 3,744 to 3,547 - 3,637 (-0.17 ms). Cross-attention: busy 194 - 198 -> 184 - 189, its time stays (its softmax limits). All 8 step outputs of the layer have the
  same md5 with both libraries (`dumpsum.sh`). The layer's own time (13.87 - 14.56 against 13.86 - 14.62 ms, phone at 40 - 42 C) does not resolve it.
- It is about 1.7 cycles per output tile (derived from the busy time: 164,000 score tiles per layer): consecutive products with the same weight address are cheaper than with the same activation address.
  The cause inside the unit is not isolated. Where an output has many tile pairs it does not count: the same swap in probabilities x values (42 pairs per output) gives 3,742 - 3,798 against 3,768 - 3,832,
  nothing (two builds of the same source differ by as much); not kept. Linear layers (48 - 280 pairs per output): about 0.07 ms per layer (derived), not tried.
- Other vector steps and the product behind them, on paper: the division by the softmax's row sums is a factor per row and head, the product behind it (o) has factors per column only; GELU is not linear
  (the fused kernel's table is the only form, step 44); the exponential is not linear; LayerNorm's factor per row is already one with the row range of the 8-bit input.

## Step 47: 8 bit: the norm's row factor of q and k applied by the attention's matrix unit (`wm-lin8.h` post & 16 / 32, `fa-look.h` src[3] / src[4], `lin8_export.py` `LATE=`, `attn_fac_check.py`; opt-in)

RMSNorm is one factor per token: `y = x * rsqrt(mean x^2 + 1e-6) * w`. The score is bilinear, so the factor of a query row and of a key can be applied where the product is made, with no
change of the mathematics: `score = scale * a_i * b_j * (R_i (w_q x_i)) . (R_j (w_k z_j))`. In the 8-bit layer the factor is what makes a tile wait: the tiles of a row are finished only when all
column jobs of that row are there (`l8_post`, step 45). With post & 16 the layer finishes every column job by itself (sum of squares of its own tiles, rotary embedding, transposition) and only the
sums wait; the factors leave behind the m rows of the part's output tensor, whole row blocks of them:

| factor of | what the layer writes | what the attention does with it (`fa-look.h`, tile order) | cost in the attention |
|---|---|---|---|
| q (rows of the score) | a 32 x 32 diagonal tile per row tile (src[3], F16) | a matrix job per group in front of its first score job: `Q <- D Q`, in place | cross: 0 - +7 us, same bits as a factor inside q; self: +55 - +59 us |
| k (columns of the score) | a 256-byte output scale table per key tile = factor x score scale x log2(e) (post & 32; src[4], F32) | loads the table of the key tile in the score job (key tiles are the outer loop since step 46) | self: +1 - +10 us |

OnePlus 15, layer 16, real activations, cold (30 - 31 C, 2,035 - 2,041 MHz), library L163; one op, 8 repetitions, us (`kernel against numpy` of `lin8_export.py check`, which applies the factors it reads behind the rows):

| op | as before | factor left out | output work, units of 16 cycles | error against numpy |
|---|---|---|---|---|
| cross q | 494 - 518 (495) | 428 - 458 (439) | 139,000 -> 161,000; main waiting for output buffers 25,100 -> 2,600 | 3.98e-03, 3.98e-03 |
| q k v, k left out | 1,205 - 1,226 (1,206) | 1,221 - 1,261 (1,222) | 644,000 -> 582,000; waiting for weights 61,000 -> 87,000 | 2.16 / 2.37 / 3.12e-03 -> 2.16 / 2.41 / 3.12e-03 |
| q k v, q and k left out | the same | 1,090 - 1,243 (1,094) | -> 552,000; waiting for weights -> 115,000; for output buffers 52,600 -> 5,600 | 2.17 / 2.41 / 3.12e-03 |

The pair, producer and its attention in one graph (`attn_fac_check.py pair`), 16 repetitions a run, first start to last end on the NPU's clock, us; the error is against the layer's 8-bit arithmetic
in numpy followed by the exact attention:

| pair | as before | factors left out | difference per run | attention alone | error against numpy |
|---|---|---|---|---|---|
| cross q + cross-attention (257 keys) | 874, 877, 848 | 827, 812, 820 | -47, -65, -29 | 366 -> 372, 367 -> 364, 353 -> 370 | 1.44e-02 both; one against the other 2.47e-03 |
| q k v + self-attention (2,640 keys), k | 3,291, 3,309, 3,240, 3,283 | 3,277, 3,262, 3,314, 3,226 | -14, -47, +74, -56 | 1,886 - 1,898 -> 1,889 - 1,908 | 3.33e-03 -> 3.18e-03 |
| the same, q and k | 3,334, 3,326, 3,232 | 3,282, 3,319, 3,287 | -52, -7, +56 | 1,887 - 1,890 -> 1,945 - 1,946 | 3.33e-03 -> 3.19e-03 |

- **Cross q: a gain of 30 - 65 us per layer (3 - 7 % of the pair), rounding-level difference.** Its attention has room on the matrix unit (busy 23,400 -> 31,800 units, time unchanged).
- **Keys of the self-attention: free in the attention, nothing in q k v.** q k v's vector work falls by 10 %, its wait for weights rises by as much: it re-reads 48 MB of weights per op (step 46).
  The producer's time moves by +-40 us between runs in this context, more than the effect.
- **Queries of the self-attention: the factor stays in q k v.** The attention's matrix unit is what limits there (step 46), every product added shows: +55 - +59 us, as much as q k v gains.
- At the old block shape the move gives far less than my estimate before the build (-0.3 ms per 8-bit layer, from the probe with the norm work gone AND the weights read once, 887 us, step 46):
  it removes the wait and one multiply, not the sum of squares or the rotation, and q k v stays bound by its weights. The three pair rows above are at the old shape.
- Chip hazard met again (step 29's list): with the rotation in the same loop the 8 qf32 sums did not stay in registers, and 5 % of the partial sums came back as 2^106 (factor 0). The sums and the
  rotation are two loops now (`wm_sq_rope_impl`). The no-rotation form was right, which is how it was found.
- `wm_one`'s graph time (host clock) differed by +144 - +240 us between the two graphs in the first pair run and by -15 - +175 in the next, with nothing like it between the ops on the NPU's clock
  (3 - 6 us from one op's end to the next op's start). Not explained; every pair and layer number here is on the NPU's clock.
**With no part waiting for its rows the row block can grow, and that is where the time is.** The form as before needs an output buffer for every column job of a unit, which fixes
384 rows a block in 8 MB; cross q as before with 768 rows is slower (545 us). q k v with both factors left out, one op, 8 repetitions, us (all with the same errors against numpy):

| rows a block | columns a job | output buffers | q k v | wait for weights, units | note |
|---|---|---|---|---|---|
| 384 | 512 | 6 | 1,094 | 115,000 | the shape as before |
| 384 | 256 | 8 | 1,094 | 117,000 | |
| 512 | 256 | 6 | 1,153 | 94,500 | |
| 640 | 256 | 5 | 1,026 | 36,100 | |
| 704 | 256 | 5 | 1,006 | 45,500 | |
| **768** | **256** | **4** | **984 - 1,058** | **19,600** | **`LATE=qk` exports this**; weights read 4 times and not 7; matrix unit busy 869 of 984 us |
| 768 | 256 | 3 | 1,074 | 23,600 | main waits for output buffers |
| 768 / 832 / 896 | 256 | 5 / 4 / 3 - 4 | - | - | fast memory overflow |
| 512 / 640 | 512 | 4 / 3 | - | - | fast memory overflow |

Cross q with its factor left out: 384 rows 439 - 445, 640 rows 439, 832 rows 423, **768 rows with 4 output buffers 403 - 407** (`LATE=q` exports this). The pairs again with these shapes,
3 runs of 16 repetitions, NPU clock, us:

| pair | as before | factors left out | difference per run | producer | attention |
|---|---|---|---|---|---|
| **cross q + cross-attention** | 829, 864, 883 | 770, 777, 777 | **-58, -87, -106** | 476 - 508 -> 404 - 405 | 350 - 370 -> 362 - 366 |
| **q k v + self-attention (2,640 keys), q and k** | 3,194, 3,297, 3,343 | 3,035, 3,041, 3,049 | **-159, -257, -294** | 1,306 - 1,452 -> 1,088 - 1,098 | 1,884 - 1,892 -> 1,946 - 1,950 |

- Errors against numpy as in the table above (1.44e-02 both; 3.33e-03 -> 3.19e-03).
- Both pairs: about -0.34 ms per 8-bit layer (medians; -0.22 to -0.40 over the runs). The producers' time as before moves with the state of the bus (q k v 1,206 - 1,452 us over this step's runs);
  with the factors left out it is steady (1,088 - 1,098 in the pair).
- So the queries' factor goes to the attention as well, although it costs +58 us there: it is what lets q k v take the large block. q k v alone: 1,206 - 1,279 -> 984 - 1,058 us.
- The limit now: the matrix unit is busy 88 % of q k v, the vector threads' output work is 4.9 ms of thread time (7 threads: 0.70 ms), and 8 MB of fast memory allow no larger block.
**The whole layer with its 5,280 keys** (`attn_fac_check.py layer`, library L166): q k v, self-attention over two runs of 2,640 keys, o, cross q, cross-attention, cross o, up, down in one graph,
in both forms. An extra q k v in front writes the first run of keys and values, as the step before would; with the factors left out every run has its tables behind its rows inside the key tensor
(`fa-look.h`: src[4] = the first run's, the second run's stand one run further). o is fp16 and stands in with cross o's weights; only q k v -> attention and cross q -> attention pass data on,
the other ops read their own real inputs. Every key is there twice, so the exact attention over the keys once is the reference. 6 runs of 16 repetitions, 3 with each form first; medians, us:

| | q k v | self-attention | o | cross q | cross-attention | cross o | up | down | q k v start to down end (6 runs) |
|---|---|---|---|---|---|---|---|---|---|
| as before | 1,541 | 4,019 | 709 | 605 | 455 | 620 | 1,814 | 2,306 | 11,908 - 12,327 (mean 12,084) |
| factors left out | 1,199 | 4,178 | 712 | 463 | 458 | 621 | 1,822 | 2,300 | 11,614 - 11,946 (mean 11,782) |
| difference | -342 | +159 | | -142 | +3 | | | | per run -384, -386, -141, -404, +34, -532 |

- **The layer: 12.08 -> 11.78 ms, -0.30 ms (-2.5 %)**; the form that runs second in a program is the slower one by about 0.14 ms (as before first: -164 on average, factors first: -441).
- Errors against numpy: self-attention 3.46e-03 as before, 3.32e-03 with the factors left out (one against the other 1.27e-03); cross-attention 1.44e-02 both.
- The queries' factor costs more with 5,280 keys than in the pair (+159 against +58 us): the matrix unit's own time rises as before (453,700 -> 462,300 units, +67 us), the rest is waiting
  (key fetches 55,000 -> 63,500 units in the run looked at).
- **A parameter clash, found through this test and fixed**: the attention's op param 14 is the second run's key count in the two-run form (`fa-look.h`) and was also read as the switch of the
  level governors of 2026-12-13 (`main.c`). With 2,640 there a governor ran after every attention and lowered the matrix unit's level: its time +6.6 % (453,900 -> 484,300 units), and the ops
  after it slower as well (up +109 us). `main.c` ignores the governor switch in the two-run form now. The whole-model programs pass a key count there in the short fifth pass of later blocks
  (`model_export.py`: `keys2`), so they ran into it; whether that cost time in whole-model runs is not measured.
- Not done: the factors in the whole-model programs (`lin8_model.py` builds them with 8-bit linear layers, without `LATE`; the key and value caches there have no room behind a run yet),
  other layers than 16, the 4-bit and slab forms (refused: `ks > 1`), o in 8 bit, data passed on between all ops.

## Step 48: 8 bit, the feed-forward: where up and down wait, transfers of the last slab on the vector threads' engines, and the phone's memory clock (`wm-lin8.h` param 2 fields, probes 16 / 32; `lin8_export.py` dn)

Request of the user: 8 bit, the feed-forward first; exact changes, no accuracy given away. OnePlus 15, layer 16, real rows, 2,036 MHz, libraries L167 - L175 (L175 = the source). Every change of this step
leaves the numbers as they are: kernel against numpy as before (down 1.13e-03, up 4.27e-03, cross o 2.98e-04, q k v 2.16 - 3.12e-03, cross q 3.98e-03, both attentions of the layer test).

**How it was measured.** The same op and setting gives times up to 10 % apart in runs ten minutes apart (the two states below). So the settings of one comparison are graphs of one program and run
in turn (`int8/fr8/multi.py`, `int8/ab8.sh` on the data disk), 8 calls each, every setting twice. Numbers of different runs are not set against each other.

**Where the two ops wait** (phases; probe 32 = the matrix unit's idle time by the kind of job that follows):

| us | op | matrix unit's jobs | idle before a stream's first job | before the 36 jobs of the last slabs | before the other 288 jobs |
|---|---|---|---|---|---|
| down, 3 weight buffers | 2,129 | 1,646 | 11 | 239 | 179 |
| down, 6 weight buffers | 2,012 | 1,655 | 19 | 230 | 54 |
| up | 1,703 | 1,555 | - | - | - |

- Up follows the matrix unit (91 % busy); its main thread waits for output buffers, that is for the GELU of the vector threads.
- Down: a job is 5 us (14 row groups x 4 column tiles x 32 input tiles), and 9 slabs of 12 jobs make a row block. In the last slab every job needs its residual (229 KB) and leaves its result
  (229 KB) beside its weights (131 KB): 590 KB per 5 us on the main thread's engine = 118 GB/s, and 146 GB/s for the bus with the input rows of the next stream, against about 73.5 GB/s.

**What was tried on down** (us, medians of 8, one run per block of lines):

| setting | slow state | fast state |
|---|---|---|
| as before: 3 weight buffers, asked for 2 jobs ahead | 2,048 - 2,154 | 1,898 - 1,910 |
| 6 weight buffers, 5 ahead | 1,990 - 2,012 | 1,914 |
| and 3 or 4 jobs queued with the matrix unit | 1,982 - 1,990 | |
| 4 residual buffers, fetched 2 ahead by the main thread | 1,976 - 1,998 | |
| **results stored and residuals fetched by the vector threads, 4 weight + 4 residual buffers** (kept) | **1,978 - 1,983** | **1,866** |
| probe: no result stores after the first row block | 1,933 (idle before last-slab jobs 157) | |
| probe: no residual fetches after the first row block | 1,914 (96) | |
| probe: the rows arrive as bytes, no input work (16); and every weight buffer filled once (20) | 2,048; 1,825 (from 2,128) | |

- The thread that finishes a job's last piece stores the result and fetches the residual of the job `n_res` later on its own engine, and says so when the transfer is through (`st_job`, `r_job`);
  the main thread's engine carries weights only. That takes the queue away, not the bytes: idle before last-slab jobs 230 -> 190 us (fast state 172 -> 130). The two probes show the rest is
  the bus itself.
- More jobs queued with the matrix unit: nothing; the switch is gone again.
- In the layer (8 ops, 5,280 keys, `lyN` / `lyNS`: the old and the new setting of down in the two graphs, six runs): 2,248 -> 2,164, 2,287 -> 2,116, 2,267 -> 2,140, 1,974 -> 1,926,
  2,198 -> 2,061, 1,980 -> 1,930: **-103 us on average (-4.7 % of down, -0.9 % of the layer)**.
- Up with column jobs of 256: alone 1,703 -> 1,624 and 1,710 -> 1,660, in the layer +11, -12, +61, -8 us: not changed. More weight buffers for up: nothing (1,712).
- Op param 2 now holds three counts (output buffers + 16 x weight buffers + 4096 x residual buffers with slabs): `main.c` has other uses for params 12 - 15 of every op that is not the
  attention (12 an old ablation switch, 13 / 14 power levels, 15 = run the op that many times; found by a down that took 6.0 ms).

**The two states, and the phone's memory clock.** The NPU's clock is 2,036 MHz in both; the difference is in the transfers (main thread waits for weights 440 against 1,290 us).

**Corrected by step 49:** the fast state is the WiFi chip's PCIe link being awake. The loop rows of the table below were chance (programs in their first seconds, where the fast
state is frequent), and the reading "a memory clock that Android sets from the CPUs' traffic" is withdrawn: the DDR governor held at 3,187 MHz changes nothing.

| what ran on the phone's CPU beside the NPU | down alone, us | whole layer (factors left out), us |
|---|---|---|
| nothing | 1,970 - 2,066 mostly; 1,866 - 1,931 for some seconds now and then | 11,731; 11,573; 11,617 |
| a tight loop reading `/sys/devices/system/cpu/bus_dcvs/DDR/cur_freq` (readable without root) | 1,915 - 1,921, and 1,906 - 1,931 in the run after it | **10,542; 10,590 (-10.1 %, -8.5 %)** |
| a loop that spins without system calls | 2,014 - 2,112 | |
| a tight loop reading `/proc/uptime` | 1,855 - 1,865 (the run before it was fast too) | 11,355 |
| the DDR node read every 1 ms / 10 ms | 2,028 - 2,035 / 2,001 - 2,009 | |
| a memory copy (`dd bs=64M`) | 2,196 - 2,347 | |

- With the loop every op of the layer is faster: q k v 1,175 - 1,255 -> 1,043 - 1,046, self-attention 4,215 - 4,224 -> 3,900 - 3,929, cross o 642 - 644 -> 505 - 511, up 1,778 - 1,798 -> 1,697 - 1,702,
  down 2,140 - 2,164 -> 1,926 - 1,930. In the fast state 3 and 6 weight buffers are alike: the waits of the table above are waits for a slow bus.
- The phone's DDR governor (`bus_dcvs/DDR`, read only): 547 MHz idle, its traffic monitor goes up to 3,187 MHz, the hardware to 5,333 MHz. The vote the loop saw during a plain run of down:
  547 MHz 28 %, 3,187 MHz 50 %, between them 22 %; with the memory copy 3,187 MHz 98 % (and the NPU slower: the copy takes the bus).
- What the NPU can ask for itself (experiment in `main.c`, taken out again): a bus bandwidth request (`HAP_power_set_mips_bw`) of 30 - 1,000 GB/s gives 2,134 - 2,145 us against 2,065 with
  no request in the same run, 10 GB/s gives 3,254, **0 bytes gives 13.4 ms** (transfers 20 times slower: such a request is not "no request"). The compute-engine bus at its top corner
  (`HAP_power_set_CENG_bus`): 1,909 once, 2,086 and 2,118 in the two repeats against 2,088 - 2,109: no effect that holds. The session's own votes (bus corner at the top) are what the NPU gets.
- So the transfers of the NPU run at a memory clock that Android sets from the CPUs' traffic, and a layer is 8.5 - 10 % faster when that clock is up. Which knob it is exactly is not shown:
  the vote above is the CPU side's; the clock itself cannot be read here. Not done: the clock held up by a root write to the governor's lowest frequency (a kernel setting: the user's word).

**Where the 8-bit layer stands** (whole-layer test, 5,280 keys; runs of different days are not exact to each other): 12.08 ms before step 47, 11.78 with the norm factors in the attention,
11.55 - 11.63 today with down's new setting, 10.54 - 10.59 with the memory clock up. Matrix unit's jobs in up + down: 3.2 ms of 3.6 - 3.9 ms; the rest is the bus.

Not done: the whole model (these are op settings of `lin8_export.py`; `lin8_model.py` has its own lines for down), other layers than 16, a down whose rows arrive as bytes (the vector work would
move to up, which has none to spare: its threads are 82 % busy).

## Step 49: the fast state of the bus is the WiFi chip's PCIe link being awake; the DDR governor's floor does nothing (`int8/cond8.sh`, `tl8.sh`, `tl8.py`, `ev9.sh` on the data disk; no source change)

Request of the user: can the memory frequency be set and held; try it. Approved for the measurement: the lowest frequency of the DDR governor 547 -> 3,187 MHz as root, written back after.
OnePlus 15, 8-bit layer 16 with 5,280 keys (`lyN` / `lyNS`, library L175), 2,035 MHz, battery 100 %, 29.6 - 33.1 C. Cross o is the same op in both graphs of the program and shows the
state: 495 - 530 us in the fast state, 590 - 640 in the slow one, nothing between.

**1. The approved setting holds and does nothing.** `bus_dcvs/DDR/31091000.qcom,bwmon-ddr/min_freq` = 3187000: the governor's vote and the CPU side's DDR vote read 3,187 MHz in
348 of 348 samples of three runs; 547000 written back and read back after every script.

| layer, us (16 calls, 300 ms of rest) | as before | factors out |
|---|---|---|
| plain, two runs before | 10,974; 12,047 | 11,415; 10,630 |
| lowest DDR frequency 3,187 MHz, four runs | 11,058; 12,127; 11,938; 12,087 | 11,467; 11,412; 11,476; 10,580 |

The fast state comes as often as without (the 10.6 ms runs are graphs in the first seconds of a program). DDR sensor 33.3 -> 35.2 C over the four runs, 32.5 -> 34.5 C over the plain ones.

**2. Step 48's CPU loop does not hold either.** The loop beside one graph only, from the program's start, from before the pushes, or only until the start: the graphs it ran beside were fast
in 1 of 12. None of the loops raises the CPU side's DDR or LLCC vote (547 / 282 MHz in 50 of 50 samples each). The CPU side's DDR vote is 547 MHz in over 90 % of the samples of fast seconds too.

**3. What it is.** One program of 460 calls in 52 s, the time of every op of every call, and beside it the phone's kernel counters read 5 times a second (`tl8.sh`, `tl8.py`; read only):

- the state flips inside a call (the first ops slow, the next ones fast) and lasts from 5 ms to seconds; after the first 12 s of a program it is slow but for single calls;
- of all interrupt, memory, storage and CPU counters only the WiFi chip's interrupts (`pci0_wlan_ce_*`) separate fast seconds from slow ones: 16 - 30 per s against 0.
  Calls with a WiFi interrupt in the second before: fast 45 of 70 and 50 of 65; without one: 26 of 385 and 24 of 390 (two runs);
- shown by doing it (`ev9.sh`: a phone shell command for 10 s in the middle of the 52 s):

| beside the NPU for 10 s | fast calls in the window |
|---|---|
| pings to the phone's own WiFi gateway every 0.2 s | **61 of 61** |
| pings every 1 s | 66 of 80 (fast for 0.7 s after each ping, then slow) |
| nothing (the rest of those runs after second 12) | 14 of 216, 25 of 206 |
| a stream of reads from storage | 1 of 63 |
| screen captures one after another | 46 of 88, in the blocks where WiFi interrupts came |
| a wake key event; a 190 MB push over USB | none in the 10 s after each |

- the chip is a PCI device (`0000:01:00.0`, driver `cnss_pci`) with runtime power management `auto` and 500 ms of autosuspend: `suspended` when idle, `active` while pinging, `suspended` again
  0.5 - 1 s after the last packet. While it is awake the NPU's transfers are faster. Which vote of its driver does it (bus bandwidth of the PCIe path, a rail, the memory clock) is not shown.

Slow over fast by op (51 fast and 179 slow calls of one program): q k v 1.12 - 1.14, attention 1.03, o 1.04, cross q 1.10, cross-attention 1.11, cross o 1.21, up 1.03, down 1.10; the layer 1.077.
The ops that follow the matrix unit change least.

**4. With the link held awake** (`ping -i 0.2` from a shell on the phone beside the run; no root, no setting; 0.5 s and 1 s between pings do the same for the medians):

| | plain | with pings | |
|---|---|---|---|
| layer (factors out), us, graph 2 of the program | 11,498; 11,634; 11,341; 11,789 | 10,659; 10,688; 10,665; 10,706; 10,703 | **-7.6 %** |
| whole model, all 8 bit: transformer, ms per block of 4 passes (`model/lim.sh`) | 1,679.0; 1,664.9; 1,692.6; 1,686.6 | 1,595.0; 1,594.7; 1,596.9; 1,596.8 | **-5.0 %** (420.2 -> 399.0 ms per pass) |
| decoder, ms per block | 662.5; 657.5; 661.2; 664.9 | 617.4; 613.3; 620.8; 620.8 | -6.6 % |
| pictures per second | 5.08; 5.11; 5.05; 5.06 | 5.37; 5.39; 5.36; 5.37 | +5.8 % |

The spread between runs goes from 28 ms to 2 ms per block: much of the run-to-run difference of earlier steps was this.

**What follows.**
- Measuring: hold the link awake (or write down its state) in every comparison. Numbers of earlier steps that come from different programs carry up to 8 % of it; comparisons inside one
  program carry less, but the state flips inside programs too.
- Use: a packet every 0.5 s from the app holds it without root. The direct way is the device's `power/control` set to `on` (a root write to another system setting: not done, the user's word),
  or to find the vote and ask for it.
- Not measured: what the awake link costs in power; a phone with WiFi off or not connected (no packet to send: only the switch would do); other phones. Not explained: the fast state in a
  program's first seconds comes partly with no WiFi interrupt.
