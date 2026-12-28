# gen_steps.py: builds the step lines of the linear kernels (wm-linear.h) for wm_layer.cpp. Import and call lin() / mlp();
# run as a script for the self-check against the committed step files.
import os
EPS = 925353388  # float bits of 1e-6: epsilon of the RMS norm fused into the input conversion (layout bit 256), as the norm steps have it
def src(t, ne0, ne1):  # one source: type (0 f32, 1 fp16), 2-D shape, strides
    b = 2 if t else 4
    return f"{t} {ne0} {ne1} 1 1 {b} {b * ne0} {b * ne0 * ne1} {b * ne0 * ne1}"
def lin(k, n, rows, lay, mc, nc, name, act=0, ks=0):
    """dst = W x (+ residual with lay & 128). lay bits as in wm-linear.h; lay 0 = stock kernel."""
    pad = (rows + 31) // 32 * 32
    par = [0] * 16; par[6] = act; par[8] = lay; par[9] = ks; par[10] = mc if lay else 0; par[11] = nc if lay else 0
    par[0] = EPS if lay & 256 else 0
    out = f"29 1 {n} {pad} 1 1" if lay & 4 else f"29 0 {n} {rows} 1 1"
    s = [src(1, k, n), src(1, k, pad) if lay & 2 else src(0, k, rows)] + ([src(0, n, rows)] if lay & 128 else [])
    return f"{out} 16 {' '.join(map(str, par))} {len(s)} {' '.join(s)} {name}"
def mlp(k1, H, n2, rows, act, mc, nc1, nc2, ks, name, lay=9):
    """dst = W2 act(W1 x) (+ residual with lay & 128), f32 in and out."""
    par = [0] * 16; par[6] = act; par[7] = nc2; par[8] = lay; par[9] = ks; par[10] = mc; par[11] = nc1
    par[0] = EPS if lay & 256 else 0
    s = [src(1, k1, H), src(0, k1, rows), src(1, H, n2)] + ([src(0, n2, rows)] if lay & 128 else [])
    return f"29 0 {n2} {rows} 1 1 16 {' '.join(map(str, par))} {len(s)} {' '.join(s)} {name}"
def mlp_bytes(k1, H, n2, mc, nc1, nc2, ks):  # fast memory the fused MLP asks for (wm_mlp)
    Hs = H // ks
    return 2 * nc1 * k1 * 2 + 2 * nc2 * Hs * 2 + mc * k1 * 2 + mc * Hs * 2 + -(-n2 // nc2) * mc * nc2 * 2 + 16 * k1 * 4 + 16384
if __name__ == '__main__':
    W = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steps')
    L = {l.split()[-1]: l.strip() for f in ('mg2_tile.txt', 'waypoint_tile.txt', 'mg2_stock.txt') for l in open(os.path.join(W, f))}
    assert lin(1536, 1536, 2640, 21, 1344, 128, 'q_m2640_mc1344_nc128_lay21') == L['q_m2640_mc1344_nc128_lay21']
    assert lin(2048, 1024, 128, 21, 128, 128, 'kv_m128_mc128_nc128_lay21') == L['kv_m128_mc128_nc128_lay21']
    assert lin(1536, 1536, 2640, 0, 0, 0, 'q_m2640') == L['q_m2640']
    assert lin(8960, 1536, 2640, 3, 864, 64, 'down_m2640_ks8_mc864_nc64_lay3', ks=8) == L['down_m2640_ks8_mc864_nc64_lay3'], L['down_m2640_ks8_mc864_nc64_lay3']
    assert mlp(2048, 9216, 2048, 12090, 0, 512, 64, 64, 4, 'x').startswith('29 0 2048 12090 1 1 16 0 0 0 0 0 0 0 64 9 4 512 64 0 0 0 0 3 1 2048 9216 1 1 2 4096 37748736 37748736 0 2048 12090')
    print('gen_steps self-check OK')
