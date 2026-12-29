"""One 8-bit linear layer of Matrix-Game 2.0 for wm-lin8.h, next to its fp16 form, as a program for wm_one.cpp; and the check of what the phone wrote.
  lin8_export.py OUTDIR up|dn LAYER      l8.prog, l8.bin (graphs "8" and "16"), ref.npz: exact products and the integer arithmetic of the kernel in numpy
  lin8_export.py check OUTDIR            y8.out, y16.out against ref.npz
Rounded weights: GQ = files of gq4.py (mixed by rot.py), real input rows: INP = file of inp.py (pass 1), repeated to fill 2,640 rows."""
import os, sys, numpy as np
err = lambda a, r: float(np.linalg.norm(a - r) / np.linalg.norm(r))
def untile(t, n): r = len(t) // n; return t.reshape(r // 32, n // 32, 16, 32, 2).transpose(0, 2, 4, 1, 3).reshape(r, n)  # tile order -> rows
if __name__ == "__main__" and sys.argv[1] == "check":
    d = sys.argv[2]; z = np.load(d + "/ref.npz"); y0, y8 = z["y0"], z["y8"]; R = len(y0); f = lambda n: untile(np.fromfile(f"{d}/{n}.out", np.float16), y0.shape[1])[:R].astype(np.float64)
    a = f("y8"); b = f("y16") if os.path.exists(d + "/y16.out") else y0; print(f"against the exact product: fp16 kernel {err(b, y0):.2e}, 8-bit arithmetic in numpy {err(y8, y0):.2e}, 8-bit kernel {err(a, y0):.2e}; kernel against numpy {err(a, y8):.2e}, largest difference {np.abs(a - y8).max():.2e} (rms {np.sqrt((y8 ** 2).mean()):.2e})"); sys.exit()
import torch
from model_export import Layer, act, ext, gelu, tiles, f16, fbits, D, FF, M, MP, MC
from vae_export import Out
sys.path.insert(0, os.environ["GQDIR"]); from rot import rot
tiles8 = lambda w: w.reshape(w.shape[0] // 32, 32, w.shape[1] // 32, 8, 4).transpose(0, 2, 3, 1, 4)  # [outputs, inputs] s8 -> 1 KB tiles
dup = lambda a: np.repeat(np.asarray(a, np.float16), 2)

class Lin8:
    """W [n, k] fp16 weights, Q their rounded mixed form, q the order of the inputs (ffn.2) or None, mu [k] the channel means of the inputs, X real inputs (they set the shifts)"""
    def __init__(s, W, Q, q, mu, X, slabs, gate=None, bias=0):
        R = lambda a: rot(torch.from_numpy(np.ascontiguousarray(a)).float(), q).double().numpy(); s.mix = 32 if q is not None else 16; s.q, s.mu, s.slabs = q, mu, slabs
        sc = np.abs(R(W)).max(1) / 127; s.w = np.rint(Q / sc[:, None]).astype(np.int64); assert np.abs(s.w).max() <= 127 and err(s.w * sc[:, None], Q) < 1e-4
        s.K = s.w.shape[1] // slabs; s.R = lambda x: R(x - mu) * s.mix ** .5; u, r = s.quant(s.R(X)); S = s.sums(u); s.sh = np.maximum(np.ceil(np.log2(2 * np.abs(S).max((0, 1)) / 32767)), 0).astype(int); assert s.sh.max() <= 15
        s.off = np.stack([-128 * s.w[:, i * s.K:(i + 1) * s.K].sum(1) for i in range(slabs)]); g = 1 if gate is None else gate
        s.col = f16(2.0 ** s.sh * sc * s.mix ** -.5 / 127 * 64 * g); s.bias = f16((W @ mu + bias) * g); print(f"shifts {s.sh.min()} .. {s.sh.max()}, column factors {np.abs(s.col).min():.1e} .. {np.abs(s.col).max():.1e}")
    def quant(s, v):  # rows -> u - 128 [slab, row, K], ranges [slab, row]
        v = v.reshape(len(v), s.slabs, s.K).transpose(1, 0, 2); r = np.maximum(np.abs(v).max(-1), 2.0 ** -8); return np.rint(v * (127 / r)[..., None]).astype(np.int64), r
    def sums(s, u): return np.stack([(u[i].astype(np.float64) @ s.w[:, i * s.K:(i + 1) * s.K].T.astype(np.float64)) for i in range(s.slabs)])
    def run(s, x):
        u, r = s.quant(s.R(x)); return sum(np.floor((S + 2.0 ** (s.sh - 1) * (s.sh > 0)) / 2.0 ** s.sh) * s.col * (q[:, None] / 64) for S, q in zip(s.sums(u), r)) + s.bias
    def files(s, S=None):  # weight tiles, extras (l8_ext_t)
        n = len(s.w); h = np.zeros(32, np.int32); body = []; at = [128]
        def put(a): b = a.tobytes(); b += bytes(-len(b) % 128); body.append(b); at[0] += len(b); return at[0] - len(b)
        t = np.zeros((s.slabs, n // 32, 4, 32), np.uint32); sh = s.sh.reshape(-1, 32); t[:, :, 0] = (16 - sh) << 10 | 1 << 30; t[:, :, 2] = (24 - sh) << 10
        o = (s.off + np.where(s.sh > 0, 1 << np.maximum(s.sh - 1, 0), 0)).astype(np.int32).view(np.uint32).reshape(s.slabs, -1, 32); t[:, :, 1] = t[:, :, 3] = o
        mu = s.mu if s.q is None else np.concatenate([s.mu, np.zeros(256)])[s.q.numpy()]
        h[:3] = s.w.shape[1], n, s.mix; h[3] = put(dup(S)) if S is not None else 0; h[4], h[5], h[6], h[7] = put(dup(mu)), put(t), put(dup(s.col)), put(dup(s.bias))
        return tiles8(s.w.astype(np.int8)).tobytes(), h.tobytes() + b"".join(body)

if __name__ == "__main__":
    out, op, i = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True); GQ = os.environ["GQDIR"]; L = "%02d." % i; nm = L + ("ffn.0" if op == "up" else "ffn.2")
    z = torch.load(f"{GQ}/gq4_{i % 3}.pt", mmap=True); Q = z[nm].double().numpy(); q = z.get(("pl", nm)); mu = z["mu", 1, nm].double().numpy(); X = torch.load(f"{GQ}/inp_0005.pt")[1, nm].double().numpy()
    l = Layer(i); p = l.step(1); o = Out(out, "l8"); raw = lambda name, b: (o.f.write(b), o.t.append(f"T {name} 1 {len(b) // 2} 1 W {o.at}"), setattr(o, "at", o.at + len(b)), o.f.write(bytes(-o.at % 4096)), setattr(o, "at", o.at + -o.at % 4096))
    k0 = X.shape[1]; W = l.Wup if op == "up" else l.Wdn; rng = np.random.default_rng(0); idx = np.arange(M) % len(X); NC = int(os.environ.get("NC", "128")); nw = int(os.environ.get("NW", "6"))
    if op == "up":  # x0: rows whose LayerNorm x scale + shift are the real inputs; in some rows the first two tiles cancel (as a qf16 sum that gave inf on the chip, not in every row)
        S, T = p["S2"], None; e = l.mod + __import__("model_export").EMB[1][1]; x = (X - e[3]) / S; x = f16(x)[idx]; x[1::3, 32:64] = -x[1::3, :32]; n1 = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6) * S
        r = Lin8(W, Q, None, mu - e[3], X - e[3], 1, bias=l.bup + W @ e[3]); y0 = gelu(n1 @ W.T + l.bup + W @ e[3]); y8 = gelu(r.run(n1)); xt = act(x, MP); w8, ex = r.files(S); n = FF
        o.weight("w16", tiles(W), D, FF); raw("e16", ext(S=S, bias=p["b2"])); par = {0: fbits(1e-6), 1: nw, 2: 3, 6: 2, 8: 32768, 9: 1, 10: 2688, 11: NC}; k8 = D; x16 = xt; res = None
    else:
        x = f16(X)[idx]; r = Lin8(W, Q, q, mu, x[:len(X)], 9, gate=p["g2"], bias=l.bdn); res = f16(rng.standard_normal((M, D))); y0 = res + p["g2"] * (x @ W.T + l.bdn); y8 = res + r.run(x); w8, ex = r.files(); n = D
        o.weight("w16", tiles(W), FF, D); raw("e16", ext(bias=l.bdn, gate=p["g2"])); k8 = 9216; xt = act(np.concatenate([x, np.zeros((M, 256))], 1)[:, q.numpy()], MP); x16 = act(x, MP); par = {1: nw, 2: 3, 3: 1, 8: 32768, 9: 9, 10: 896, 11: NC}
    raw("w8", w8); raw("e8", ex); o.weight("x8", xt, k8, MP); o.weight("x16", x16, k0, MP); o.mem("y8", n, MP); o.mem("y16", n, MP); mc, nc = MC[op]
    if res is not None: o.weight("r", act(res, MP), n, MP)
    o.o.append("L 8"); o.op("lin8", "y8", par, ["w8", "x8"] + (["r"] if res is not None else ["e8"]) + ["e8"])
    o.o.append("L 16"); o.op("lin16", "y16", *(({0: fbits(1e-6), 3: 2, 6: 2, 8: 279, 10: mc, 11: nc}, ["w16", "x16", "e16"]) if res is None else ({3: 3, 8: 151, 9: 8, 10: mc, 11: nc}, ["w16", "x16", "r", "e16"])))
    o.f.close(); open(out + "/l8.prog", "w").write("\n".join(o.t + o.o) + "\n"); np.savez(out + "/ref.npz", y0=y0, y8=y8); print(f"8-bit arithmetic against the exact product {err(y8, y0):.2e}" + (f", without the residual {err(y8 - res, y0 - res):.2e}" if res is not None else ""))
