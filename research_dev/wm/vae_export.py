# vae_export.py VAE.pth LATENTS.npy OUTDIR [N]: the Matrix-Game 2.0 video decoder (Wan 2.1 VAE, streaming) as a list of NPU ops
# for wm_vae.cpp and wm_model.cpp. Writes OUTDIR/vae.bin (weights, transformed for the fast convolutions, tile order, fp16), vae.prog (tensors
# and the ops of the first N latents; ring positions change with every latent, so each has its own ops) and z.bin.
# Latents [N, 16, 44, 80]. vae.prog lines:
#   T NAME TYPE NE0 NE1 PARENT OFFSET   PARENT: "W" = vae.bin, "-" = zeroed memory of its own, a tensor name = a view of it
#   L N                                 the ops of latent N follow
#   I TENSOR                            host: latent -> std, mean and the first 1 x 1 x 1 convolution, written to a picture of width 96
#   O NAME OP DST P0..P15 NS SOURCES
#   P TENSOR N                          host: N output pictures are ready
#   0 TENSOR                            host, after the ops of this latent: fill with zeros
import os, struct, sys
import numpy as np

EPS = struct.unpack('<i', struct.pack('<f', 1e-7))[0]
G = np.array([[1 / 4, 0, 0], [-1 / 6, -1 / 6, -1 / 6], [-1 / 6, 1 / 6, -1 / 6], [1 / 24, 1 / 12, 1 / 6], [1 / 24, -1 / 12, 1 / 6], [0, 0, 1]])  # F(4,3)
U = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]])  # F(2,3)
MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]

def tiles(w):  # [outputs, inputs] -> weight tiles
    n, k = w.shape
    return w.reshape(n // 32, 32, k // 32, 16, 2).transpose(0, 2, 3, 1, 4).ravel()
def fast_row(w):  # [n, c, t, 3, 3] -> [n, 6 * 3 * t * c], inputs ordered (point, dy, picture, channel)
    return np.einsum('px,nctyx->npytc', G, w).reshape(w.shape[0], -1)
def fast_pair(w):  # [n, c, 3, 3, 3] -> [n, 6 * 4 * 3 * c], inputs ordered (point, time sum, dy, channel)
    return np.einsum('px,ut,nctyx->npuyc', G, U, w).reshape(w.shape[0], -1)

def fast_split(w, pair):  # [n, c, 3, 3, 3] -> [passes * n, 6 * 3 * c]: wm-conv.h, param 4 = 5 or 6, the passes in the order of ws_row / ws_pair
    k = np.einsum('px,ut,nctyx->unpyc', G, U[[1, 2, 0, 3]] if pair else np.eye(3), w)
    return k.reshape(k.shape[0] * k.shape[1], -1)

def fast_up(w):  # [n, c, 1, 3, 3] -> [n, 9 * c]: wm-conv.h, param 4 = 7
    A = np.array([[1, 1, 1], [1, 0, 0], [0, 0, 1]]); return np.einsum('ry,px,nctyx->nrpc', A, A, w).reshape(w.shape[0], -1)

class Out:
    def __init__(s, d, name='vae'):
        s.f = open(os.path.join(d, name + '.bin'), 'wb'); s.at = 0; s.t = []; s.o = []; s.names = {}
    def weight(s, name, a, ne0, ne1, typ=1):
        a = np.asarray(a, np.float16 if typ else np.float32).ravel(); assert a.size == ne0 * ne1 and np.isfinite(a).all(), name
        s.f.write(a.tobytes()); s.t.append(f'T {name} {typ} {ne0} {ne1} W {s.at}'); s.names[name] = (ne0, ne1); s.at += a.nbytes
        s.f.write(bytes(-s.at % 4096)); s.at += -s.at % 4096
        return name
    def mem(s, name, ne0, ne1):
        s.t.append(f'T {name} 1 {ne0} {ne1} - 0'); s.names[name] = (ne0, ne1)
        return name
    def view(s, of, row, rows):  # rows [row, row + rows) of a tensor in tile order
        ne0, ne1 = s.names[of]; name = f'{of}@{row}+{rows}'; assert row % 32 == 0 and row + rows <= ne1, name
        if (row, rows) == (0, ne1): return of
        if name not in s.names: s.t.append(f'T {name} 1 {ne0} {rows} {of} {row * ne0 * 2}'); s.names[name] = (ne0, rows)
        return name
    def op(s, name, dst, par, srcs, op=29):
        p = [0] * 16
        for k, v in par.items(): p[k] = v
        s.o.append(f"O {name} {op} {dst} {' '.join(map(str, p))} {len(srcs)} {' '.join(srcs)}")

class Conv:  # a 3 x 3 (x 3) convolution with its bias, and with the norm in front of it when gamma is given
    def __init__(s, o, name, w, b, W, H, valid, nc, form, gamma=None, R=0):
        n, c = w.shape[:2]; n32 = -(-n // 32) * 32; c32 = -(-c // 32) * 32
        w = np.pad(w, [(0, n32 - n), (0, c32 - c)] + [(0, 0)] * (w.ndim - 2)); w = w if w.ndim == 5 else w[:, :, None]; s.kt = w.shape[2]
        s.o, s.name, s.W, s.H, s.valid, s.nc, s.form, s.norm, s.c, s.n = o, name, W, H, valid, nc, form, gamma is not None, c32, n32
        s.make = 2 if form in (2, 6) else 1
        t = fast_split(w, form == 6) if form in (5, 6) else (fast_pair if form == 2 else fast_up if form == 7 else fast_row)(w); o.weight(name + '.w', tiles(t), t.shape[1], t.shape[0])
        o.weight(name + '.gb', np.concatenate([gamma if s.norm else np.zeros(c32), np.pad(b, (0, n32 - n))]), c32 + n32, 1)
        if s.kt == 3:  # with one pass over the outputs the new pictures may overwrite the oldest ones
            s.R = R or (2 if s.norm and nc == n32 and form == 2 else s.kt + s.make - 1); s.pos = 0; o.mem(name + '.ring', c32, s.R * W * H)
    def __call__(s, dst, new, pics, res=None, up=False):
        """pics new pictures: raw in new (norm fused), else already at ring position pos; up: new holds half-size pictures."""
        o, sz = s.o, s.W * s.H
        for p in range(0, pics, s.make):
            fuse = 4 | (1 if s.norm else 0) | (8 if res else 0) | (16 if up else 0)
            par = {1: s.W, 2: s.H, 3: s.kt, 4: s.form, 5: fuse, 7: s.valid if s.valid != s.W else 0, 8: 2048, 11: s.nc}
            v = lambda t: o.view(t, p * sz, s.make * sz)
            if s.kt == 3:
                par[6] = (s.pos - 2) % s.R; x = s.name + '.ring'; got = min(s.make, pics - p); s.pos += got
                if got < s.make and s.R == 2:  # first latent: one picture; its unused partner took the place of an empty one
                    o.o.append(f'0 {o.view(x, (s.pos % 2) * sz, sz)}')
            else:
                small = -(-s.W // 64) * 32 * (s.H // 2) if up else sz; x = o.view(new, p * small, small)
            o.op(f'{s.name}', v(dst), par, [s.name + '.w', x, s.name + '.gb'] + ([v(new)] if s.norm else []) + ([v(res)] if res else []))

def one(o, name, w, b):  # 1 x 1 (x t) convolution, the bias as an input of its own
    n, c, t = w.shape[:3]; k = np.concatenate([w.reshape(n, c, t).transpose(0, 2, 1).reshape(n, t * c), b[:, None], np.zeros((n, 31))], 1)
    o.weight(name, tiles(k), t * c + 32, n)

def export(sd, z, out):
    assert z.shape[1:] == (16, 44, 80); n_lat = len(z); o = Out(out); D = {k: v.astype(np.float64) for k, v in sd.items()}
    d = lambda k: D['decoder.' + k]
    o.weight('in.a', np.concatenate([D['conv2.weight'].reshape(16, 16) * np.array(STD), (D['conv2.weight'].reshape(16, 16) @ np.array(MEAN) + D['conv2.bias'])[:, None]], 1), 17, 16, 0)
    S = [(96, 44, 80), (160, 88, 160), (320, 176, 320), (640, 352, 640)]; A = [w * h for w, h, _ in S]
    def block(name, key, st, form, nc, nc2=None, form2=None):
        r = lambda j: d(f'{key}.residual.{j}')
        g = lambda j: r(f'{j}.gamma').ravel()
        return Conv(o, name + 'a', r('2.weight'), r('2.bias'), *S[st], nc, form, g(0)), Conv(o, name + 'b', r('6.weight'), r('6.bias'), *S[st], nc2 or nc, form2 or form, g(3))
    conv1 = Conv(o, 'conv1', d('conv1.weight'), d('conv1.bias'), *S[0], 64, 1)
    mid0, mid2 = block('mid0', 'middle.0', 0, 5, 384), block('mid2', 'middle.2', 0, 5, 384)
    up = {i: block(f'up{i}', f'upsamples.{i}', 0, 5, 384) for i in (0, 1, 2)}
    for i in (4, 5, 6): up[i] = block(f'up{i}', f'upsamples.{i}', 1, 6, 384)
    for i in (8, 9, 10): up[i] = block(f'up{i}', f'upsamples.{i}', 2, 2, 96)
    for i in (12, 13, 14): up[i] = block(f'up{i}', f'upsamples.{i}', 3, 2, 96)
    one(o, 'up4.s', d('upsamples.4.shortcut.weight'), d('upsamples.4.shortcut.bias'))
    for i in (3, 7): one(o, f'up{i}.t', d(f'upsamples.{i}.time_conv.weight'), d(f'upsamples.{i}.time_conv.bias'))
    ups = {i: Conv(o, f'up{i}', d(f'upsamples.{i}.resample.1.weight'), d(f'upsamples.{i}.resample.1.bias'), *S[st], nc, 7) for i, st, nc in ((3, 1, 192), (7, 2, 192), (11, 3, 96))}
    head = Conv(o, 'head', d('head.2.weight'), d('head.2.bias'), *S[3], 32, 2, d('head.0.gamma').ravel())
    # middle attention: one head. The bias of k only adds the same number to all scores of a query, so it changes nothing; the
    # bias of v passes through the output projection and joins its bias
    qkv, qb = d('middle.1.to_qkv.weight').reshape(3, 384, 384), d('middle.1.to_qkv.bias').reshape(3, 384); gm = d('middle.1.norm.gamma').ravel()
    pw, pb = d('middle.1.proj.weight').reshape(384, 384), d('middle.1.proj.bias')
    for i, k in enumerate('qkv'): o.weight(f'at.{k}', tiles(qkv[i] * gm), 384, 384)
    o.weight('at.o', tiles(pw), 384, 384); o.weight('at.qb', qb[0], 384, 1); o.weight('at.b', pw @ qb[2] + pb, 384, 1); o.weight('at.0', np.zeros(384), 384, 1)
    T = 44 * 80; assert T % 32 == 0
    o.mem('ring0', 384, 3 * A[0]); o.mem('ring1', 384, 4 * A[1])
    # pictures that only live inside one latent share memory: x3 is made when all of the first group are done, h3 when x2 and h2
    # are, and out when h3 is
    small = [('at_' + t, 384, T) for t in ('x', 'r', 'q', 'qq', 'k', 'v', 'o', 'p')] + [
        ('x0', 384, A[0]), ('h0', 384, A[0]), ('t0', 384, 2 * A[0]), ('i1', 192, 2 * A[1]), ('h1', 384, 2 * A[1]), ('x1', 384, 2 * A[1]), ('t1', 384, 4 * A[1])]
    big = 96 * 4 * A[3] * 2; o.mem('tmp', 32, 2 * big // 64)
    for at, end, group in ((0, big, small), (0, big, [('x3', 96, 4 * A[3])]), (big, 2 * big, [('x2', 192, 4 * A[2]), ('h2', 192, 4 * A[2])]),
                           (big, 2 * big, [('h3', 96, 4 * A[3])]), (big, 2 * big, [('out', 32, 4 * A[3])])):
        for name, c, n in group:
            o.t.append(f'T {name} 1 {c} {n} tmp {at}'); o.names[name] = (c, n); at += -(-c * n * 2 // 4096) * 4096; assert at <= end, name
    pack = lambda name, dst, x, add, W, H, valid, back=0: o.op(name, dst, {1: W, 2: H, 3: 1, 4: 4, 5: back, 7: valid, 8: 2048, 11: 32}, [add, x])
    lin = lambda name, dst, w, x, lay, *res: o.op(name, dst, {0: EPS if lay & 256 else 0, 8: lay, 10: 1760, 11: 192}, [w, x, *res])
    def res(b, x, h, pics, dst=None):
        b[0](h, x, pics); b[1](dst or x, h, pics, res=x)
    tpos = [0, 0]
    def up3d(i, x, st, pics, slot):  # time convolution (from the second latent on), then nearest 2x and the 3 x 3 convolution
        j = st; ring, t = f'ring{j}', f't{j}'; R = o.names[ring][1] // A[j]
        dst = ('i1', 'x2')[j]
        if slot is None: ups[i](dst, x, pics, up=True); return pics
        for p in range(pics):
            o.op(f'up{i}.t', o.view(t, 2 * p * A[j], 2 * A[j]), {1: S[j][0], 2: S[j][1], 3: 3, 4: 3, 6: (slot + p - 2) % R, 8: 2048, 11: 32}, [f'up{i}.t', ring])
        ups[i](dst, t, 2 * pics, up=True); return 2 * pics
    for l in range(max(n_lat, 7)):  # from latent 1 on the ring positions repeat every 6 latents: wm_decoder.h goes on with these
        o.o.append(f'L {l}')
        ring = conv1.name + '.ring'; o.o.append(f'I {o.view(ring, conv1.pos % conv1.R * A[0], A[0])}')
        conv1('x0', None, 1)
        res(mid0, 'x0', 'h0', 1)
        pack('at.pack', 'at_x', 'x0', 'at.0', *S[0]); pack('at.packr', 'at_r', 'x0', 'at.b', *S[0])
        lin('at.q', 'at_q', 'at.q', 'at_x', 279); lin('at.k', 'at_k', 'at.k', 'at_x', 327); lin('at.v', 'at_v', 'at.v', 'at_x', 279)
        pack('at.qb', 'at_qq', 'at_q', 'at.qb', 32, T // 32, 32)
        o.op('at.sm', 'at_o', {0: struct.unpack('<i', struct.pack('<f', 384 ** -0.5))[0], 3: 10, 4: 1, 5: 1, 6: T, 7: T, 8: 37}, ['at_qq', 'at_k', 'at_v'], 74)
        lin('at.o', 'at_p', 'at.o', 'at_o', 151, 'at_r'); pack('at.unpack', 'x0', 'at_p', 'at.0', *S[0], 1)
        res(mid2, 'x0', 'h0', 1); res(up[0], 'x0', 'h0', 1); res(up[1], 'x0', 'h0', 1)
        def last(b, x, h, pics, st):  # the block in front of a time convolution writes into its ring; the first latent is not part of the history
            if not l: res(b, x, h, pics); return None
            s = tpos[st]; R = o.names[f'ring{st}'][1] // A[st]; tpos[st] = (s + pics) % R; assert s + pics <= R
            res(b, x, h, pics, o.view(f'ring{st}', s * A[st], pics * A[st])); return s
        n = up3d(3, 'x0', 0, 1, last(up[2], 'x0', 'h0', 1, 0))
        up[4][0]('h1', 'i1', n)
        for p in range(n): o.op('up4.s', o.view('x1', p * A[1], A[1]), {1: 160, 2: 88, 3: 1, 4: 3, 8: 2048, 11: 32}, ['up4.s', o.view('i1', p * A[1], A[1])])
        up[4][1]('x1', 'h1', n, res='x1'); res(up[5], 'x1', 'h1', n)
        n = up3d(7, 'x1', 1, n, last(up[6], 'x1', 'h1', n, 1))
        for i in (8, 9, 10): res(up[i], 'x2', 'h2', n)
        ups[11]('x3', 'x2', n, up=True)
        for i in (12, 13, 14): res(up[i], 'x3', 'h3', n)
        head('out', 'x3', n); o.o.append(f'P out {n}')
    open(os.path.join(out, 'vae.prog'), 'w').write('\n'.join(o.t + o.o) + '\n'); o.f.close()
    z.astype(np.float32).tofile(os.path.join(out, 'z.bin'))
    own = sum(o.names[t.split()[1]][0] * o.names[t.split()[1]][1] * 2 for t in o.t if t.split()[5] == '-')
    print(f'weights {o.at / 1e6:.0f} MB, memory {own / 1e6:.0f} MB, tensors {len(o.t)}, ops {sum(s[0] == "O" for s in o.o)}')

if __name__ == '__main__':
    import torch
    sd = {k: v.float().numpy() for k, v in torch.load(sys.argv[1], map_location='cpu', weights_only=True).items() if k.startswith(('decoder.', 'conv2.'))}
    z = np.load(sys.argv[2]); os.makedirs(sys.argv[3], exist_ok=True)
    export(sd, z[:int(sys.argv[4])] if len(sys.argv) > 4 else z, sys.argv[3])
