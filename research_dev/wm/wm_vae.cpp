// wm_vae: runs a video decoder on the NPU from the op list of vae_export.py (vae.prog, vae.bin, z.bin in DIR), latent by latent
// as a stream, and reports the time of every latent: host work in front, ops, host work behind (8-bit RGBA).
// usage: wm_vae DIR [PICTURES.f16]   PICTURES: all output pictures, fp16 [n, 3, 352, 640], clamped to [-1, 1]
// env VAE_DUMP="LATENT:TENSOR ..." writes DIR/d_LATENT_TENSOR.f16 after that latent (tile order). VAE_REPS: whole streams.
#include "wm_decoder.h"

int main(int argc, char ** argv) {
    if (argc < 2) {
        fail("usage: wm_vae DIR [PICTURES.f16]");
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argv[1];
    wm_decoder d;
    d.load(dir);
    const size_t       one = 16 * wm_decoder::ZW * wm_decoder::ZH;
    std::ifstream      zf(dir + "/z.bin", std::ios::binary | std::ios::ate);
    const size_t       n_lat = zf ? (size_t) zf.tellg() / 4 / one : 0;
    std::vector<float> z(n_lat * one);
    if (!n_lat || !zf.seekg(0) || !zf.read((char *) z.data(), (std::streamsize) (z.size() * 4))) { fail("z.bin"); }
    std::map<std::string, std::string> dump;
    if (const char * e = getenv("VAE_DUMP")) {
        std::istringstream is(e);
        for (std::string s; is >> s;) { dump[s] = ""; }
    }
    printf("READY latents %zu ops %zu buffers %zu, %.0f MB, %.0f of them beyond 4 GB\n", n_lat, d.m.n_ops, d.m.n_buf, d.m.total / 1e6, d.m.total_far / 1e6);

    FILE *    fo   = argc > 2 ? fopen(argv[2], "wb") : nullptr;
    const int reps = getenv("VAE_REPS") ? atoi(getenv("VAE_REPS")) : 1;
    for (int rep = 0; rep < reps; rep++) {
        if (rep) { d.reset(); }
        for (size_t l = 0; l < n_lat; l++) {
            const int pics = d.step(z.data() + l * one);
            printf("LATENT %d %zu pictures %d host_in %.2f npu %.2f host_out %.2f total %.2f ms\n", rep, l, pics, d.t_in, d.t_npu, d.t_out, d.t_in + d.t_npu + d.t_out);
            for (auto & x : dump) {
                const size_t c = x.first.find(':');
                if (rep == 0 && (size_t) atoi(x.first.c_str()) == l) {
                    d.m.save(x.first.substr(c + 1), dir + "/d_" + std::to_string(l) + "_" + x.first.substr(c + 1) + ".f16");
                }
            }
            if (fo && rep == 0) { d.write(fo); }
        }
    }
    if (fo) { fclose(fo); }
    printf("DONE\n");
    fflush(stdout);
    _exit(0);  // the NPU session is released by the process end
}
