// wm_one: runs every graph of a program (NAME.prog, NAME.bin in DIR) REPS times on the NPU, prints the times, then writes the named tensors.
// usage: wm_one DIR NAME REPS REST_MS [TENSOR ..]   -> DIR/TENSOR.out (raw)
#include <algorithm>
#include "wm_prog.h"

int main(int argc, char ** argv) {
    if (argc < 5) { fail("usage: wm_one DIR NAME REPS REST_MS [TENSOR ..]"); }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    wm_prog m;
    m.load(argv[1], argv[2]);
    printf("READY ops %zu, %.0f MB\n", m.n_ops, m.total / 1e6);
    for (auto & g : m.graphs) {
        std::vector<double> ms;
        for (int r = 0; r < atoi(argv[3]); r++) {
            usleep(1000 * atoi(argv[4]));
            const double t0 = now_ms();
            if (ggml_backend_graph_compute(m.be, g.gf[0]) != GGML_STATUS_SUCCESS) { fail("graph " + g.id); }
            ms.push_back(now_ms() - t0);
        }
        std::sort(ms.begin(), ms.end());
        printf("GRAPH %s median %.3f ms, least %.3f, largest %.3f\n", g.id.c_str(), ms[ms.size() / 2], ms[0], ms.back());
    }
    for (int i = 5; i < argc; i++) { m.save(argv[i], std::string(argv[1]) + "/" + argv[i] + ".out"); }
    printf("DONE\n");
    fflush(stdout);
    _exit(0);
}
