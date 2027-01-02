"""One 8-bit linear layer of Matrix-Game 2.0 for wm-lin8.h, next to its fp16 form, as a program for wm_one.cpp; and the check of what the phone wrote.
  lin8_export.py OUTDIR up|dn|xo|xq|qkv LAYER      l8.prog, l8.bin (graphs "8" and "16"), ref.npz: exact products and the integer arithmetic of the kernel in numpy
  lin8_export.py check OUTDIR            y8.out, y16.out against ref.npz
FIXED=1 (qkv, xq, up): 8-bit weights with one range for all input rows (kernel param 4 = 1; FIXED=2: the range in the column factors and the bias in the sums of the matrix unit, param 4 = 2), its step covers all but CUT (1e-4) of the mixed inputs of six scenes.
BITS=4 (up and dn: mlp4_export.py): 4-bit weights from GQDIR/w4_*.pt and one range for all input rows, from the histograms GQDIR/rng_*.pt.
MEAN=1: with the mean of every 8 rows apart (param 7).
LATE=q (xq) / k / qk (qkv): the norm's row factor of that part is not applied by the layer: it leaves behind the rows for the attention's matrix unit (wm-lin8.h post & 16; the check applies it).
GQDIR = folder with the files of lin8_calib.py: rounded weights, and real input rows (pass 1), repeated to fill 2,640 rows; INP = another file with whole passes (neighbouring rows are alike there, which row means need)."""
import os, sys, numpy as np
err = lambda a, r: float(np.linalg.norm(a - r) / np.linalg.norm(r))
def untile(t, n): r = len(t) // n; return t.reshape(r // 32, n // 32, 16, 32, 2).transpose(0, 2, 4, 1, 3).reshape(r, n)  # tile order -> rows
def untile_key(t, n): r = len(t) // n; return t.reshape(r // 32, n // 32, 16, 32, 2).transpose(0, 1, 3, 2, 4)[..., :].transpose(0, 1, 3, 4, 2).reshape(r // 32, n // 32, 32, 32).transpose(0, 3, 1, 2).reshape(r, n)  # transposed tiles
if __name__ == "__main__" and sys.argv[1] == "check":
    d = sys.argv[2]; z = np.load(d + "/ref.npz")
    for t in ("", "k", "v"):  # outputs of the parts
        if "y0" + t not in z: continue
        y0, y8 = z["y0" + t], z["y8" + t]; R = len(y0); n = y0.shape[1]; rd = lambda p: (untile_key if t == "k" else untile)(np.fromfile(f"{d}/{p}{t}.out", np.float16), n)[:R].astype(np.float64)
        a = rd("y8"); late = str(z["late"]) if "late" in z else ""
        if (t or "q") in late:  # the norm's row factors, left to the attention: behind the rows, as scale tables (keys) or diagonal tiles
            f = np.fromfile(f"{d}/y8{t}.out", np.uint16)[int(z["mp"]) * n:]; nrt = int(z["mp"]) // 32; i = np.arange(32)
            f = (f.view(np.uint32)[:nrt * 64].reshape(nrt, 64)[:, :32].astype(np.uint16).view(np.float16) / float(z["ks"]) if t == "k" else f[:nrt * 1024].view(np.float16).reshape(nrt, 16, 32, 2)[:, i // 2, i, i % 2]).reshape(-1)[:R]
            assert np.isfinite(f).all() and (f > 0).all(); a = a * f.astype(np.float64)[:, None]
        b = rd("y16") if os.path.exists(f"{d}/y16{t}.out") else y0; print(f"{t or 'y'} against the exact result: fp16 kernel {err(b, y0):.2e}, 8-bit arithmetic in numpy {err(y8, y0):.2e}, 8-bit kernel {err(a, y0):.2e}; kernel against numpy {err(a, y8):.2e}, largest difference {np.abs(a - y8).max():.2e} (rms {np.sqrt((y8 ** 2).mean()):.2e})")
    sys.exit()
import torch
import model_export as me
from model_export import Layer, act, ext, gelu, tiles, f16, fbits, D, FF, M, MP, MC
from vae_export import Out
from lin8_calib import rot
tiles8 = lambda w: w.reshape(w.shape[0] // 32, 32, w.shape[1] // 32, 8, 4).transpose(0, 2, 3, 1, 4)  # [outputs, inputs] s8 -> 1 KB tiles
dup = lambda a: np.repeat(np.asarray(a, np.float16), 2)
KS = 128 ** -.5 * 1.44269504  # what the attention multiplies its scores by (fa-look.h): in the scale tables of keys whose norm factor is left to it (LATE)

class Lin8:
    """W [n, k] fp16 weights, Q their rounded mixed form, q the order of the inputs (ffn.2) or None, mu [k] the channel means of the inputs, X real inputs (they set the shifts: 16 times the largest sum of these rows fits in 16 bits; with 2 times some tokens of the real run did not, and 3 more bits of shift add 0.3 % to the error)"""
    def __init__(s, W, Q, q, mu, X, slabs, gate=None, bias=0, like=None):  # like: another one with the same weights
        R = lambda a: rot(torch.from_numpy(np.ascontiguousarray(a)).float(), q).double().numpy(); s.mix = 32 if q is not None else 16; s.q, s.mu, s.slabs = q, mu, slabs
        if like: s.w, sc = like.w, like.sc
        else:
            sc = np.maximum(np.abs(R(W)).max(1) / 127, 1e-30); s.w = np.rint(Q / sc[:, None]).astype(np.int64); assert np.abs(s.w).max() <= 127 and err(s.w * sc[:, None], Q) < 1e-4
        s.sc = sc
        s.K = s.w.shape[1] // slabs; s.R = lambda x: R(x - mu) * s.mix ** .5; u, r = s.quant(s.R(X)); S = s.sums(u); s.sh = np.maximum(np.ceil(np.log2(np.maximum(16 * np.abs(S).max((0, 1)) / 32767, 1e-9))), 0).astype(int); assert s.sh.max() <= 15
        s.off = np.stack([-128 * s.w[:, i * s.K:(i + 1) * s.K].sum(1) for i in range(slabs)]); g = 1 if gate is None else gate
        s.col = f16(2.0 ** s.sh * sc * s.mix ** -.5 / 127 * 64 * g); s.bias = f16((W @ mu + bias) * g)
    def quant(s, v):  # rows -> u - 128 [slab, row, K], ranges [slab, row]
        v = v.reshape(len(v), s.slabs, s.K).transpose(1, 0, 2); r = np.maximum(np.abs(v).max(-1), 2.0 ** -8); return np.rint(v * (127 / r)[..., None]).astype(np.int64), r
    def sums(s, u): return np.stack([(u[i].astype(np.float64) @ s.w[:, i * s.K:(i + 1) * s.K].T.astype(np.float64)) for i in range(s.slabs)])
    def coded(s, u, r): return sum(np.floor((S + 2.0 ** (s.sh - 1) * (s.sh > 0)) / 2.0 ** s.sh) * s.col * (q[:, None] / 64) for S, q in zip(s.sums(u), r))
    def run(s, x):
        v = s.R(x); y = s.bias
        if os.environ.get("MEAN"):  # the rounded mean of every 8 rows apart, as one more row; the last row tile is filled up with zeros
            m = np.concatenate([v, np.repeat(s.R(0 * x[:1]), -len(v) % 32, 0)]).reshape(-1, 8, v.shape[1]).mean(1); u, r = s.quant(m); up = lambda t: np.repeat(t, 8, 0)[:len(v)]
            v = v - up((u * (r / 127)[..., None]).transpose(1, 0, 2).reshape(m.shape)); y = y + up(s.coded(u, r))
        return s.coded(*s.quant(v)) + y
    def files(s, S=None, parts=(), rope=0, dh=0, ks=KS):  # weight tiles, extras (l8_ext_t); parts as in model_export.ext
        n = len(s.w); h = np.zeros(32, np.int32); body = []; at = [128]
        def put(a): b = a.tobytes(); b += bytes(-len(b) % 128); body.append(b); at[0] += len(b); return at[0] - len(b)
        t = np.zeros((s.slabs, n // 32, 4, 32), np.uint32); sh = s.sh.reshape(-1, 32); t[:, :, 0] = (16 - sh) << 10 | 1 << 30; t[:, :, 2] = (24 - sh) << 10
        o = (s.off + np.where(s.sh > 0, 1 << np.maximum(s.sh - 1, 0), 0)).astype(np.int32).view(np.uint32).reshape(s.slabs, -1, 32); t[:, :, 1] = t[:, :, 3] = o
        mu = s.mu if s.q is None else np.concatenate([s.mu, np.zeros(256)])[s.q.numpy()]
        h[:3] = s.w.shape[1], n, s.mix; h[3] = put(dup(S)) if S is not None else 0; h[4], h[5], h[6], h[7] = put(dup(mu)), put(t), put(dup(s.col)), put(dup(s.bias))
        h[8], h[9], h[10] = len(parts), rope, dh; h.view(np.float32)[30] = ks
        for i, (c0, c1, src, post, nd, iw) in enumerate(parts): h[11 + 6 * i:17 + 6 * i] = c0, c1, src, post, nd, 0 if iw is None else put(dup(iw))
        return tiles8(s.w.astype(np.int8)).tobytes(), h.tobytes() + b"".join(body)

def steps4(Q):  # rounded 4-bit weights as floats: step per output x (-7 .. 7) -> whole numbers, steps
    m = np.abs(Q).max(1, keepdims=True); st = np.ones_like(m); bad = np.ones(len(Q), bool)
    for k in (7, 6, 5, 4): t = np.maximum(m / k, 1e-30); ok = (np.abs(Q / t - np.rint(Q / t)).max(1) < 2e-3) & bad; st[ok] = t[ok]; bad &= ~ok
    assert not bad.any(), int(bad.sum()); return np.rint(Q / st), st[:, 0]

def step_in(GQ, i, op, cut=1e-6):  # step of the mixed inputs: 127 of them cover all but the share cut of the values over six scenes
    import torch; h = sum(torch.load(f"{GQ}/rng_{c}.pt", mmap=True)["in", p, f"{i:02d}.{op}"][1] for c in "ab" for p in range(4)); return float(((h.cumsum(0) / h.sum()) < 1 - cut).sum() + 1) / 64 / 127

class Lin4(Lin8):
    """4-bit weights, one range for all rows (step si of the mixed inputs); Q as Lin8 gets it"""
    def __init__(s, W, Q, q, mu, X, slabs, si=None, like=None, **kw):
        import types; assert q is None and slabs == 1; s.si = like.si if like else si
        if like is None: w, sc = steps4(Q); like = types.SimpleNamespace(w=w.astype(np.int64), sc=sc)
        super().__init__(W, Q, q, mu, X, slabs, like=like, **kw); assert s.sh.max() <= 12
    def quant(s, v): return np.clip(np.rint(v / (4 * s.si)), -128, 127).astype(np.int64)[None], np.full((1, len(v)), 4 * s.si * 127)
    def files(s, *a, **kw):
        from mlp4_export import nib; _, x = super().files(*a, **kw); x = bytearray(x); h = np.frombuffer(x, np.int32, 32); sh = s.sh.reshape(-1, 32); t = np.frombuffer(x, np.uint32, 4 * s.w.shape[0], h[5]).reshape(-1, 4, 32)
        t[:, 0] = (12 - sh) << 10 | 1 << 30; t[:, 2] = (20 - sh) << 10; t[:, 1] *= 16; t[:, 3] *= 16; h[29] = len(x); x = bytes(x) + np.array([1 / (4 * s.si)] * 64 + [4 * s.si * 127 / 64] * 64, np.float16).tobytes(); return nib(s.w).tobytes(), x  # f16() here rounds but stays float64

class LinF(Lin8):
    """8-bit weights, one range for all rows"""
    def __init__(s, *a, si=None, like=None, lean=False, **kw):
        assert a[2] is None and a[5] == 1; s.si = getattr(like, "si", si); s.lean = lean; super().__init__(*a, like=like, **kw)
        if lean:  # y = floor((sum + B + half) / 2^sh) * col: B the bias in units of the sums; the headroom of 16 is for the sums alone
            g = 1 if kw.get("gate") is None else kw["gate"]; uc = s.sc * s.mix ** -.5 * g * 4 * s.si; s.B = np.rint((a[0] @ a[3] + kw.get("bias", 0)) * g / uc); S = np.abs(s.sums(Lin4.quant(s, s.R(a[4]))[0])).max((0, 1))
            s.sh = np.maximum(np.ceil(np.log2(np.maximum((16 * S + np.abs(s.B)) / 32767, 1e-9))), 0).astype(int); assert s.sh.max() <= 15; s.col = f16(2.0 ** s.sh * uc); s.bias = 0 * s.bias; s.off = s.off + s.B
    def quant(s, v): u, r = Lin4.quant(s, v); return u, 0 * r + 64 if s.lean else r
    def coded(s, u, r): return super().coded(u, r) if not s.lean else np.floor((s.sums(u)[0] + s.B + 2.0 ** (s.sh - 1) * (s.sh > 0)) / 2.0 ** s.sh) * s.col
    def files(s, *a, **kw): w, x = super().files(*a, **kw); x = bytearray(x); np.frombuffer(x, np.int32, 32)[29] = len(x); return w, bytes(x) + np.array([1 / (4 * s.si)] * 64 + [4 * s.si * 127 / 64] * 64, np.float16).tobytes()

if __name__ == "__main__":
    out, op, i = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True); GQ = os.environ["GQDIR"]; L = "%02d." % i; nm = L + dict(up="ffn.0", dn="ffn.2", xo="cross_attn.o", xq="cross_attn.q", qkv="self_attn.q")[op]
    z = torch.load(f"{GQ}/gq_{i % 3}.pt", mmap=True); F = z["f", nm].double().numpy() if ("f", nm) in z else 1; Q = np.concatenate([z[n].double().numpy() for n in ([nm, L + "self_attn.k", L + "self_attn.v"] if op == "qkv" else [nm])]); q = z.get(("pl", nm)); mu = z["mu", 1, nm].double().numpy(); X = torch.load(os.environ.get("INP", f"{GQ}/inp_0005.pt"), mmap=True)[1, nm].double().numpy()
    if B4 := os.environ.get("BITS") == "4":
        import functools; Lin8 = functools.partial(Lin4, si=step_in(GQ, i, nm[3:])); z4 = torch.load(f"{GQ}/w4_{i % 3}.pt", mmap=True); Q = np.concatenate([z4[n].double().numpy() for n in ([nm, L + "self_attn.k", L + "self_attn.v"] if op == "qkv" else [nm])])
    if FX := bool(os.environ.get("FIXED")): import functools; assert not B4 and op in ("qkv", "xq", "up"); Lin8 = functools.partial(LinF, si=step_in(GQ, i, nm[3:], float(os.environ.get("CUT", "1e-4"))), lean=os.environ["FIXED"] == "2")
    l = Layer(i); p = l.step(1); o = Out(out, "l8"); raw = lambda name, b: (o.f.write(b), o.t.append(f"T {name} 1 {len(b) // 2} 1 W {o.at}"), setattr(o, "at", o.at + len(b)), o.f.write(bytes(-o.at % 4096)), setattr(o, "at", o.at + -o.at % 4096))
    G = lambda n: me.g(f"blocks.{i}.{n}"); W = np.concatenate([G(n[3:] + ".weight") for n in (nm, L + "self_attn.k", L + "self_attn.v")]) if op == "qkv" else {"up": l.Wup, "dn": l.Wdn, "xo": l.Wxo, "xq": G("cross_attn.q.weight")}[op]
    k0 = X.shape[1]; rng = np.random.default_rng(0); idx = np.arange(M) % len(X); hard = lambda x: len(X) < M and (x.__setitem__((slice(1, None, 3), slice(32, 64)), -x[1::3, :32]), x.__setitem__((slice(2, None, 3), 5), 0)); NC = int(os.environ.get("NC", "128")); nw = int(os.environ.get("NW", "7")); more = {}; res = None; LATE = os.environ.get("LATE", "")
    if op == "up":  # x0: rows whose LayerNorm x scale + shift are the real inputs; in some rows the first two tiles cancel or an input of the first tile is 0 (sums of such rows went wrong on the chip)
        S, T = p["S2"], None; e = l.mod + me.EMB[1][1]; x = (X - e[3]) / S; x = f16(x)[idx]; hard(x); n1 = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6) * S
        r = Lin8(W / F, Q, None, (mu - e[3]) * F, (X - e[3]) * F, 1, bias=l.bup + W @ e[3]); y0 = gelu(n1 @ W.T + l.bup + W @ e[3]); y8 = gelu(r.run(n1 * F)); xt = act(x, MP); w8, ex = r.files(S * F); n = FF
        o.weight("w16", tiles(W), D, FF); raw("e16", ext(S=S, bias=p["b2"])); par = {0: fbits(1e-6), 1: nw, 2: 3, 6: 2, 8: 32768, 9: 1, 10: 896, 11: NC}; k8 = D; x16 = xt
    elif op == "dn":
        x = f16(X)[idx]; r = Lin8(W, Q, q, mu, x[:len(X)], 9, gate=p["g2"], bias=l.bdn); res = f16(rng.standard_normal((M, D))); y0 = res + p["g2"] * (x @ W.T + l.bdn); y8 = res + r.run(x); w8, ex = r.files(); n = D
        o.weight("w16", tiles(W), FF, D); raw("e16", ext(bias=l.bdn, gate=p["g2"])); k8 = 9216; xt = act(np.concatenate([x, np.zeros((M, 256))], 1)[:, q.numpy()], MP); x16 = act(x, MP); par = {1: nw, 2: 3 + 16 * 4 + 4096 * 4, 3: 1, 8: 32768, 9: 9, 10: 896, 11: NC}
    elif op == "xo":
        x = f16(X)[idx]; r = Lin8(W, Q, None, mu, x[:len(X)], 1, bias=l.bxo); res = f16(rng.standard_normal((M, D))); y0 = res + x @ W.T + l.bxo; y8 = res + r.run(x); w8, ex = r.files(); n = D
        o.weight("w16", tiles(W), D, D); raw("e16", ext(bias=l.bxo)); k8 = D; xt = x16 = act(x, MP); par = {1: nw, 2: 4, 3: 1, 8: 32768, 9: 1, 10: 896, 11: 192}
    else:  # rows whose LayerNorm x scale + shift are the real inputs, as for up; then the norm (and rotary embedding) of the outputs
        if op == "xq": S, sh, gate, wb, W16, b16 = l.Sx, G("norm3.bias"), G("cross_attn.norm_q.weight"), G("cross_attn.q.bias"), l.Wxq, l.bxq; parts = lambda k, v, late="": [(0, D, 0, 1 + 16 * ("q" in late), D, l.ux ** .5)]; rope = lambda n: {}
        else:
            e = l.mod + me.EMB[1][1]; S, sh, W16, b16 = p["S1"], e[0], l.Wqkv, p["b1"]; gate = np.concatenate([G("self_attn.norm_q.weight"), G("self_attn.norm_k.weight"), np.ones(D)]); wb = np.concatenate([G(f"self_attn.{c}.bias") for c in "qkv"])
            ND = int(os.environ.get("ND", D))  # timing probe: ND=128, the norm over one head (wrong): the tiles of a job are finished without waiting for the other jobs of the part
            parts = lambda k, v, late="": [(0, D, 0, 3 + 16 * ("q" in late), ND, l.uq ** .5), (D, 2 * D, k, 7 + 48 * ("k" in late), ND, l.uk ** .5), (2 * D, 3 * D, v, 0, 0, None)]; rope = lambda n: dict(rope=n, dh=128); more = dict(k="key", v="act")
        x = f16((X - sh) / S)[idx]; hard(x); n1 = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6) * S; n = W.shape[0]
        r = Lin8(W / F, Q, None, (mu - sh) * F, (X - sh) * F, 1, gate=gate, bias=wb + W @ sh); a0, a8 = (n1 @ W.T + wb + W @ sh) * gate, r.run(n1 * F); w8, ex = r.files(S * F, parts=parts(2, 4, LATE), **rope(5)); c, s = me.rope(3)
        fin = lambda a: [me.rms(a, l.ux)] if op == "xq" else [me.rot(me.rms(b, u).reshape(M, 12, 128), c[:, None], s[:, None]).reshape(M, D) for b, u in ((a[:, :D], l.uq), (a[:, D:2 * D], l.uk))] + [a[:, 2 * D:]]
        print(f"before the norm {err(a8, a0):.2e}"); (y0, *m0), (y8, *m8) = fin(a0), fin(a8); xt = x16 = act(x, MP); k8 = D; par = {0: fbits(1e-6), 1: nw, 2: 6, 8: 32768, 9: 1, 10: 384, 11: 512 if op == "qkv" else 256}
        if set(LATE) >= ({"q", "k"} if op == "qkv" else {"q"}): par.update({2: 4, 10: 768, 11: 256})  # no part waits for its rows: larger row blocks (q k v reads its weights 4 times and not 7); best of the shapes that fit 8 MB
        o.weight("w16", tiles(W16), D, n); raw("e16", ext(S=S, bias=b16, parts=parts(3, 4), **rope(5)))
    raw("w8", w8); raw("e8", ex); o.weight("x8", xt, k8, MP); o.weight("x16", x16, k0, MP); no = D if more else n; mc, nc = MC[op]
    for t in ["y8", "y16"]: o.mem(t, no, MP + 64 * (t == "y8" and bool(LATE))); [o.mem(t + c, D, MP + 64 * (t == "y8" and bool(LATE))) for c in more]  # LATE: room for the factors behind the rows
    if more: o.weight("rope", me.rope_tab(c, s), 256, MP)
    if res is not None: o.weight("r", act(res, MP), n, MP)
    par[7] = int("MEAN" in os.environ); par[4] = 4 * B4 or int(os.environ.get("FIXED") or 0); par[5] = int(os.environ.get("PROBE", 0))
    o.o.append("L 8"); o.op("lin8", "y8", par, ["w8", "x8", "r" if res is not None else "y8k" if more else "e8", "e8"] + (["y8v", "rope"] if more else []))
    o.o.append("L 16"); o.op("lin16", "y16", *(({0: fbits(1e-6), 3: 2, 6: 2 * (op == "up"), 8: 279, 10: mc, 11: nc}, ["w16", "x16", "e16"] + (["y16k", "y16v", "rope"] if more else [])) if res is None else ({3: 3, 8: 151, 9: 8 * (op == "dn"), 10: mc, 11: nc}, ["w16", "x16", "r", "e16"])))
    o.f.close(); open(out + "/l8.prog", "w").write("\n".join(o.t + o.o) + "\n"); np.savez(out + "/ref.npz", y0=y0, y8=y8, late=LATE, mp=MP, ks=KS, **({"y0k": m0[0], "y8k": m8[0], "y0v": m0[1], "y8v": m8[1]} if more else {})); print(f"8-bit arithmetic against the exact product {err(y8, y0):.2e}" + (f", without the residual {err(y8 - res, y0 - res):.2e}" if res is not None else ""))
