# gen_steps.py: builds the step lines of the linear kernels (wm-linear.h) for wm_layer.cpp. Import and call lin() / mlp();
# run as a script for the self-check against the committed step files.
import os
EPS = 925353388  # float bits of 1e-5: epsilon of the RMS norm fused into the input conversion (layout bit 256), as the norm steps have it
def src(t, ne0, ne1):  # one source: type (0 f32, 1 fp16), 2-D shape, strides
    b = 2 if t else 4
    return f"{t} {ne0} {ne1} 1 1 {b} {b * ne0} {b * ne0 * ne1} {b * ne0 * ne1}"
def lin(k, n, rows, lay, mc, nc, name, act=0, ks=0, tr=(0, 0)):
    """dst = W x (+ residual with lay & 128). lay bits as in wm-linear.h; lay 0 = stock kernel."""
    pad = (rows + 31) // 32 * 32
    par = [0] * 16; par[6] = act; par[8] = lay; par[9] = ks; par[10] = mc if lay else 0; par[11] = nc if lay else 0
    par[0] = EPS if lay & 256 else 0
    par[1], par[2] = tr  # with lay & 64: only these output columns are written transposed (the k part of q, k, v)
    out = f"29 1 {n} {pad} 1 1" if lay & 4 else f"29 0 {n} {rows} 1 1"
    s = [src(1, k, n), src(1, k, pad) if lay & 2 else src(0, k, rows)] + ([src(0, n, rows)] if lay & 128 else [])
    return f"{out} 16 {' '.join(map(str, par))} {len(s)} {' '.join(s)} {name}"
def conv(c, n, W, H, kt, nc, name, fast=0, fuse=0):
    """3 x 3 (kt 1) or causal 3 x 3 x 3 (kt 3) convolution, one output picture (wm-conv.h, layout bit 2048), tile order.
    fast 1: F(4,3) along the row, weights already transformed; 2: also F(2,3) in time, two output pictures from four.
    fuse (with fast): 1 norm + SiLU on the new pictures, written back; 2 on all pictures; 4 bias; 8 residual."""
    par = [0] * 16; par[1], par[2], par[3], par[4], par[5], par[8], par[11] = W, H, kt, fast, fuse, 2048, nc
    k, pics, out = (72, 4, 2) if fast == 2 else (kt * (18 if fast else 9), kt, 1)
    s = [src(1, k * c, n), src(1, c, pics * W * H)] + ([src(1, c + n, 1)] if fuse else [])
    s += ([src(1, c, out * W * H)] if fuse & 1 else []) + ([src(1, n, out * W * H)] if fuse & 8 else [])
    return f"29 1 {n} {out * W * H} 1 1 16 {' '.join(map(str, par))} {len(s)} {' '.join(s)} {name}"
def mlp(k1, H, n2, rows, act, mc, nc1, nc2, ks, name, lay=9):
    """dst = W2 act(W1 x) (+ residual with lay & 128), f32 in and out."""
    par = [0] * 16; par[6] = act; par[7] = nc2; par[8] = lay; par[9] = ks; par[10] = mc; par[11] = nc1
    par[0] = EPS if lay & 256 else 0
    s = [src(1, k1, H), src(0, k1, rows), src(1, H, n2)] + ([src(0, n2, rows)] if lay & 128 else [])
    return f"29 0 {n2} {rows} 1 1 16 {' '.join(map(str, par))} {len(s)} {' '.join(s)} {name}"
def attn26(heads, dk, rows, keys, name, br=0, bc=0, kv_heads=0, mask=0):
    """Attention on tile-order tensors (fa-look.h, variant 26): q and the output are F16 [heads * dk, rows padded to 32],
    k (tiles transposed) and v F16 [kv_heads * dk, keys padded to 32]; kv_heads 0 = heads. mask = h: two passes together,
    the first half of the rows does not see the last h keys, the second half not the first h."""
    import struct
    pad = lambda x: (x + 31) // 32 * 32
    par = [0] * 16; par[0] = struct.unpack('<i', struct.pack('<f', dk ** -0.5))[0]; par[3] = 10; par[4] = heads; par[5] = kv_heads or heads; par[6] = rows; par[7] = keys; par[8] = 26
    par[12] = br; par[13] = bc; par[15] = mask
    w = heads * dk; wk = par[5] * dk
    return f"74 1 {w} {pad(rows)} 1 1 16 {' '.join(map(str, par))} 3 {src(1, w, pad(rows))} {src(1, wk, pad(keys))} {src(1, wk, pad(keys))} {name}"
def layer(d, kw, H, rows, keys, heads, kv_heads, act, nc_qkv, nc_o, nc1, nc2, ks, name, mask=0):
    """A whole layer as ONE op (wm-linear.h, layout bit 512). Sources: the weights as one blob (q,k,v | o | up | down),
    x, key history, value history (this call's k, v become their last rows), an f32 scratch."""
    import struct
    par = [0] * 16; par[0] = EPS; par[1] = struct.unpack('<i', struct.pack('<f', (d // heads) ** -0.5))[0]; par[2] = mask
    par[3] = heads | kv_heads << 16; par[5] = keys; par[6] = act; par[7] = nc2; par[8] = 513; par[9] = ks; par[10] = nc_qkv; par[11] = nc1; par[12] = nc_o
    s = [src(1, d, 2 * d + 2 * kw + 2 * H), src(0, d, rows), src(1, kw, keys), src(1, kw, keys), src(0, d, rows)]
    return f"29 0 {d} {rows} 1 1 16 {' '.join(map(str, par))} {len(s)} {' '.join(s)} {name}"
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
    assert attn26(16, 128, 12090, 12209, 'x', 768, 832, kv_heads=8).startswith('74 1 2048 12096 1 1 16 1035273459 0 0 10 16 8 12090 12209 26 0 0 0 768 832 0 0 3 1 2048 12096 1 1 2 4096 49545216 49545216 1 1024 12224 1 1 2 2048 25034752 25034752 1 1024')
    assert layer(2048, 1024, 8192, 128, 2176, 32, 16, 3, 256, 256, 512, 256, 4, 'x').startswith('29 0 2048 128 1 1 16 925353388 1040187392 0 1048608 0 2176 3 256 513 4 256 512 256 0 0 0 5 1 2048 22528 1 1 2 4096 ')
    print('gen_steps self-check OK')
