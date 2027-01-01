"""The feed-forward part of Matrix-Game 2.0 with 4-bit weights (BITS=8: 8-bit ones, in round and layer) for wm-mlp4.h: weights, tables, the integer arithmetic of the kernel in numpy, and the check of what the phone wrote.
  mlp4_export.py                        self-check of the arithmetic on a small made-up layer
  mlp4_export.py round LAYER ..         GQDIR/m4_LL.pt: 4-bit weights of ffn.2 for hidden values in fixed u8 steps (GPTQ; those of ffn.0 come from GQDIR/w4_*.pt, rounded in the mixed basis)
  mlp4_export.py layer OUTDIR LAYER     m4.prog, m4.bin for wm_one.cpp (graph "4"), ref.npz
  mlp4_export.py check OUTDIR           y4.out against ref.npz
  mlp4_export.py model TAIL             TAIL.bin, TAIL.txt: weights and the tables of all four kinds of pass for the 30 layers, to go behind the model.bin of a program; qkv, xq, xo in 4 bit too
  mlp4_export.py prog IN.prog OUT.prog REGEX TAIL.txt START   what matches "STEP.LL.op" runs in 4 bit, op = mlp (up and dn become one op), qkv, xq, xo (8 bit in IN); START = where TAIL.bin begins in model.bin
GQDIR: gq_*.pt (channel scales, means), w4_*.pt, rng_a.pt, rng_b.pt (largest hidden values and a histogram of the mixed inputs over six scenes), inp_0005.pt (real inputs); HESS = the statistics files.
Hidden units go in the order of their largest value, 32 with one range per tile. Steps of their u8 form after the activation: at least .02, at most .03: with a free step per tile the units with
large steps set the range of the 4-bit down weights alone, and those lost more than the finer steps gave."""
import os, sys, numpy as np
LO, STEP, OFF = -3.0, (.02, .03), .17  # smallest hidden value kept; limits of the step after the activation; the activation is never below -OFF
err = lambda a, r: float(np.linalg.norm(a - r) / np.linalg.norm(r))
gelu = lambda x: .5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x ** 3)))
f16 = lambda a: np.asarray(a, np.float16); dup = lambda a: np.repeat(f16(a), 2)

def had(x, g=16):  # lin8_calib.had without its factor g ** -.5
    n = x.shape[-1]; s = x.shape; t = x.reshape(-1, n // 32 // g, g, 32); d = 1
    while d < g: t = t.reshape(-1, n // 32 // g, g // d // 2, 2, d, 32); t = np.stack([t[:, :, :, 0] + t[:, :, :, 1], t[:, :, :, 0] - t[:, :, :, 1]], 3); d *= 2; t = t.reshape(-1, n // 32 // g, g, 32)
    return t.reshape(s)

def ranges(top):  # largest value per hidden unit -> order, per tile: upper end before the activation, step after it
    o = np.argsort(top, kind="stable"); T = top[o].reshape(-1, 32).max(1); so = np.clip((gelu(T) + OFF) / 255, *STEP); return o, np.clip(T, .1, 255 * so - OFF), so

def words(M, B, k=16):  # output converter: floor((sum + B) M) as 32 scales, 32 biases per column tile; the sums of 4-bit products are k = 16 times as large inside, with 8-bit weights k = 1. 12 bits of scale
    e = np.floor(np.log2(M)).astype(int); m = np.minimum(np.rint(M / 2.0 ** (e - 11)).astype(np.int64), 4095); x = 35 - int(np.log2(k)) - (11 - e); assert m.min() >= 2048 and x.min() >= 0 and x.max() < 32
    b = np.rint(k * B).astype(np.int64); assert np.abs(b).max() < 2 ** 30
    v = (x << 10 | (m >> 1 & 1023) | (m & 1) << 31).astype(np.uint32); return np.stack([v.reshape(-1, 32), b.astype(np.int32).view(np.uint32).reshape(-1, 32)], 1), m * 2.0 ** (e - 11), b / k

def nib(w):  # [n, k] -8 .. 7 -> 1 KB tiles of 64 outputs x 32 inputs: outputs 0 .. 31 in the low halves
    n, k = w.shape; t = (w.reshape(n // 64, 2, 32, k // 32, 8, 4) & 15).astype(np.uint8); return (t[:, 0] | t[:, 1] << 4).transpose(0, 2, 3, 1, 4)

class Mlp4:
    """qu [n, k], su [n]: up weights in the mixed basis and their steps (hidden units in the order o); qd [k, n], sd [k]: down weights for the hidden u8 values; f channel scales, si step of the mixed inputs;
    T, so as from ranges(); mu [k] means of the inputs (after LayerNorm x S, without the shift), mg [n] means of the hidden values; var [k]: variance of the down sums in units of qd x u8"""
    def __init__(s, qu, su, qd, sd, f, si, T, so, S, mu, base, mg, base_d, gate, var, bits=4):
        s.bits = bits; k = 16 if bits == 4 else 1; s.k, s.n = qu.shape[1], qu.shape[0]; s.qu, s.qd = qu.astype(np.int64), qd.astype(np.int64); up = lambda a: np.repeat(a, 32); t, st, so = up(T), up((T - LO) / 255), up(so)
        s.S, s.mu, s.r = f16(S * f), f16(mu * f), f16([1 / (4 * si)] * 64)
        s.tu, s.mU, s.bU = words(si * su / st, -128 * s.qu.sum(1) + (base - LO) / (si * su) + .5 * st / (si * su), k)
        s.lut = np.clip(np.floor((gelu(LO + np.arange(256) * ((T - LO) / 255)[:, None]) + OFF) / so[::32, None] + .5), 0, 255).astype(np.uint8)
        q = (mg + OFF) / so; m = s.qd @ q; s.sh = np.maximum(np.ceil(np.log2(np.maximum(64 * np.sqrt(var), 1) / 32767)), 0).astype(int); assert s.sh.max() <= (8 if bits == 4 else 14); b = np.rint(k * (-m + np.where(s.sh > 0, 2.0 ** (s.sh - 1), 0))) / k; s.bD = b
        w = lambda e, x=0: np.stack([((e - s.sh) << 10 | x).astype(np.uint32).reshape(-1, 32), (k * b).astype(np.int32).view(np.uint32).reshape(-1, 32)], 1); s.td = np.stack([w(16 - int(np.log2(k)), 1 << 30), w(24 - int(np.log2(k)))], 1)
        s.col = f16(64 * 2.0 ** s.sh * sd * gate); s.bias = f16(base_d * gate); s.gate = gate
    def quant(s, x):  # rows after LayerNorm (no scale) -> u8
        return np.clip(np.rint(had(x * s.S - s.mu) * s.r[0]), -128, 127) + 128
    def hidden(s, u): c = np.clip(np.floor((u @ s.qu.T.astype(np.float64) + s.bU) * s.mU), 0, 255).astype(int); return s.lut[np.arange(s.n) // 32, c]
    def down(s, h): return np.clip(np.floor((h.astype(np.float64) @ s.qd.T.astype(np.float64) + s.bD) / 2.0 ** s.sh), -32768, 32767)
    def run(s, x): return s.down(s.hidden(s.quant(x))) * (s.col.astype(np.float64) / 64) + s.bias
    def weights(s): t = nib if s.bits == 4 else lambda w: w.astype(np.int8).reshape(w.shape[0] // 32, 32, w.shape[1] // 32, 8, 4).transpose(0, 2, 3, 1, 4); return t(s.qu).tobytes() + t(s.qd).tobytes()  # 8 bit: 1 KB tiles of 32 outputs, as lin8_export.tiles8
    def ext(s):  # m4_ext_t and its tables
        h = np.zeros(32, np.int32); h[:2] = s.k, s.n; body = []; at = 128; L = s.lut.reshape(-1, 2, 2, 64).transpose(0, 1, 3, 2)
        for i, a in enumerate((dup(s.S), dup(s.mu), s.tu, L, s.td, dup(s.col), dup(s.bias), s.r)): b = a.tobytes(); b += bytes(-len(b) % 128); h[2 + i] = at; body.append(b); at += len(b)
        h[10] = s.bits; return h.tobytes() + b"".join(body)

def check():
    r = np.random.default_rng(0); k, n = 512, 1024; Wu, Wd = r.normal(0, .06, (n, k)), r.normal(0, .06, (k, n)); x = r.normal(0, 1, (400, k)); f = np.ones(k); bu = r.normal(-.5, .3, n); hid = x @ Wu.T + bu; o, T, so = ranges(hid.max(0))
    R = had(Wu[o]) / 4; su = np.abs(R).max(1) / 7; qu = np.rint(R / su[:, None]); D = Wd[:, o] * np.repeat(so, 32); sd = np.abs(D).max(1) / 7; qd = np.rint(D / sd[:, None]); g = gelu(hid)[:, o]; y = g @ Wd[:, o].T; q = (g + OFF) / np.repeat(so, 32)
    m = Mlp4(qu, su, qd, sd, f, 4.5 / 127, T, so, 1, 0 * f, bu[o], g.mean(0), Wd[:, o] @ g.mean(0), np.ones(k), (qd @ np.cov(q.T) * qd).sum(1)); e = err(m.run(x), y); hu = R.astype(float); best = gelu(had(x) / 4 @ (qu * su[:, None]).T + bu[o])
    e4 = err((best - g.mean(0)) @ (qd * sd[:, None] / np.repeat(so, 32)).T + Wd[:, o] @ g.mean(0), y); print("4-bit weights %.3f, with all the roundings of the kernel %.3f" % (e4, e)); assert e < 1.1 * e4 and len(m.weights()) == k * n and m.sh.max() > 0
    w = r.integers(-8, 8, (128, 64)); t = nib(w).astype(int); assert (t[1, 1, 2, 5, 3] & 15 ^ 8) - 8 == w[64 + 5, 32 + 2 * 4 + 3] and (t[0, 0, 0, 0, 0] >> 4 ^ 8) - 8 == w[32, 0]

def rounded(i, bits=int(os.environ.get("BITS", "4"))):  # down weights of layer i
    import torch, model_export as me; torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("T", "24"))); GQ = os.environ["GQDIR"]; A = [torch.load(f, mmap=True) for f in os.environ["HESS"].split(":")]; nm = f"{i:02d}.ffn.2"
    H = sum(a["H"][nm] for a in A).double(); N = 0
    for p in range(4): S, k = [sum(a["MU"][p, nm][j] for a in A) for j in (0, 1)]; H -= torch.outer(S, S) / k; N += k
    top = torch.stack([torch.load(f"{GQ}/rng_{c}.pt", mmap=True)["hid", p, f"{i:02d}.ffn.0"][0] for c in "ab" for p in range(4)]).amax(0).double().numpy(); o, T, so = ranges(top); sc = torch.from_numpy(np.repeat(so, 32)).float(); O = torch.from_numpy(o)
    W = torch.from_numpy(np.asarray(me.g(f"blocks.{i}.ffn.2.weight"), np.float32))[:, O] * sc; H = H.float()[O][:, O] / sc / sc[:, None]; K = len(o); X = H.double(); X.diagonal().add_(X.diagonal().mean() * .01); p = X.diagonal().argsort(descending=True)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(X[p][:, p])), upper=True).float(); del X; best = None
    lim = 7.5 if bits == 4 else 127.5
    for clip in (.7, .55, .4) if bits == 4 else (1,):  # share of the largest weight that the range covers, per output the best one counts
        s = W.abs().amax(1, keepdim=True) * clip / lim; V = W[:, p].clone(); Q = torch.zeros_like(V)
        for a in range(0, K, 128):
            b = min(a + 128, K); D = torch.zeros_like(V[:, a:b])
            for j in range(a, b): q = (V[:, j:j + 1] / s).round().clamp(-lim - .5, lim - .5); e = (V[:, j:j + 1] - q * s) / U[j, j]; Q[:, j:j + 1] = q; D[:, j - a:j - a + 1] = e; V[:, j:b] -= e @ U[j:j + 1, j:b]
            V[:, b:] -= D @ U[a:b, b:]
        R = torch.zeros_like(Q); R[:, p] = Q; E = R * s - W; e = ((E @ H) * E).sum(1)
        if best is None: best = [e, R, s]
        else: c = e < best[0]; best = [torch.where(c, e, best[0]), torch.where(c[:, None], R, best[1]), torch.where(c[:, None], s, best[2])]
    e, Q, s = best; torch.save(dict(q=Q.to(torch.int8), s=s[:, 0], o=O, T=T, so=so, var=((Q @ H) * Q).sum(1) / N), f"{GQ}/m{bits}_{i:02d}.pt"); print(nm, bits, "bit %.2e" % float((e.sum() / ((W @ H) * W).sum()) ** .5), flush=True)

class Source:  # everything of layer i; step(t) -> Mlp4
    def __init__(s, i, bits=4):
        import torch, model_export as me; s.bits = bits; GQ = os.environ["GQDIR"]; n8 = lambda t: t.double().numpy(); L = f"{i:02d}."; s.l = me.Layer(i); s.me = me; s.i = i; Z = torch.load(f"{GQ}/gq_{i % 3}.pt", mmap=True); s.m = torch.load(f"{GQ}/m{bits}_{i:02d}.pt", weights_only=False)
        A = [torch.load(f, mmap=True)["MU"] for f in os.environ["HESS"].split(":")]; s.f = n8(Z["f", L + "ffn.0"]); s.mu = [n8(Z["mu", t, L + "ffn.0"]) for t in range(4)]; s.mg = [n8(sum(a[t, L + "ffn.2"][0] for a in A) / sum(a[t, L + "ffn.2"][1] for a in A)) for t in range(4)]
        from lin8_export import steps4, step_in; s.si = step_in(GQ, i, "ffn.0"); Q = n8((torch.load(f"{GQ}/w4_{i % 3}.pt", mmap=True) if bits == 4 else Z)[L + "ffn.0"])
        s.qu, s.su = steps4(Q) if bits == 4 else (lambda t: (np.rint(Q / t), t[:, 0]))(np.abs(Q).max(1, keepdims=True) / 127)
    def step(s, t):
        l, m, o = s.l, s.m, s.m["o"].numpy(); e = l.mod + s.me.EMB[t][1]; Wu, Wd = l.Wup.astype(np.float64), l.Wdn.astype(np.float64); s.shift, s.scale, s.gate = e[3], 1 + e[4], e[5]
        return Mlp4(s.qu[o], s.su[o], m["q"].numpy(), m["s"].double().numpy(), s.f, s.si, m["T"], m["so"], s.scale, s.mu[t] - e[3], (Wu @ s.mu[t] + l.bup)[o], s.mg[t][o], Wd @ s.mg[t] + l.bdn, e[5], m["var"].double().numpy(), s.bits)

def files(i):
    from lin8_model import layer; s = Source(i); m = [s.step(t) for t in range(4)]
    return [(f"m{i:02d}.w", m[0].weights())] + [(f"m{i:02d}.e{t}", m[t].ext()) for t in range(4)] + [("m" + n[1:].replace(".w8", ".w4"), b) for n, b, _, _ in layer(i, 4)]

def program(src, dst, rx, tail, start):
    import re; out = []; use = set(); step = 0; count = {}; f1 = np.array([1e-6], np.float32).view(np.int32)[0]
    for l in open(src).read().split("\n"):
        w = l.split(); step = int(w[1]) if w and w[0] == "L" else step; m = re.fullmatch(r"l(\d\d)\.(up|dn|qkv|xq|xo)", w[1]) if w and w[0] == "O" else None; mlp = m and m[2] in ("up", "dn")
        if m and not mlp and w[21].endswith(".w8") and re.search(rx, f"{step}.{m[1]}.{m[2]}"):
            w[8] = "4"; s = w[21:] = ["m" + a[1:].replace(".w8", ".w4") if re.match(r"[lk]\d\d\.\w+\.(w8|x\d)$", a) else a for a in w[21:]]; assert sum(a[0] == "m" for a in s) >= 2; use |= set(s); count[m[2]] = count.get(m[2], 0) + 1; l = " ".join(w)
        elif mlp and step < 4 and re.search(rx, f"{step}.{m[1]}.mlp"):
            if m[2] == "up": x = w[22]; continue
            assert w[3] == x == w[23]; s = [f"m{m[1]}.w", x, x, f"m{m[1]}.e{step}"]; use |= set(s); count["mlp"] = count.get("mlp", 0) + 1; p = {0: f1, **PAR}; l = " ".join(["O", f"l{m[1]}.mlp", "29", x] + [str(p.get(j, 0)) for j in range(16)] + ["4"] + s)
        out.append(l)
    new = [t[:6] + [str(int(t[6]) + int(start))] for t in (l.split() for l in open(tail)) if t[1] in use]; assert len(new) == sum(a[0] == "m" and a[1:3].isdigit() for a in use); k = max(i for i, l in enumerate(out) if l.startswith("T ")) + 1; out[k:k] = [" ".join(t) for t in new]
    need = {a for l in out if l.startswith("O ") for a in l.split()[21:]}; out = [l for l in out if not (re.match(r"T [lk]\d\d\.(up|upo|dn|qkv|xq|xo)\.", l) and l.split()[1] not in need)]; open(dst, "w").write("\n".join(out)); print(dst, count)

PAR = {1: 7, 2: 3, 4: 3, 8: 65536, 9: 3, 10: 576, 11: 2, 12: 5}; PAR8 = {10: 448}  # 8-bit weights take twice the fast memory: 7 groups of rows
if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: check()
    elif a[0] == "round": [rounded(int(i)) for i in a[1:]]
    elif a[0] == "prog": program(*a[1:])
    elif a[0] == "model":
        from concurrent.futures import ProcessPoolExecutor
        with open(a[1] + ".bin", "wb") as f, open(a[1] + ".txt", "w") as t, ProcessPoolExecutor(5) as ex:
            for r in ex.map(files, range(30)):
                for n, b in r: t.write(f"T {n} 1 {len(b) // 2} 1 W {f.tell()}\n"); f.write(b); f.write(bytes(-len(b) % 4096))
    elif a[0] == "check":
        z = np.load(a[1] + "/ref.npz"); y0, y4, r = z["y0"], z["y4"], z["r"]; from lin8_export import untile
        y = untile(np.fromfile(a[1] + "/y4.out", np.float16), y0.shape[1])[:len(y0)].astype(np.float64); print(f"without the residual: 4-bit arithmetic in numpy against the exact result {err(y4 - r, y0 - r):.3f}, kernel against the exact result {err(y - r, y0 - r):.3f}, kernel against numpy {err(y - r, y4 - r):.2e} (largest difference {np.abs(y - y4).max():.2e}, rms of the output {np.sqrt(np.mean((y0 - r) ** 2)):.2e})"); sys.exit(err(y - r, y4 - r) > 2e-2)
    else:
        import torch; from model_export import act, fbits, D, M, MP; from vae_export import Out
        out, i = a[1], int(a[2]); os.makedirs(out, exist_ok=True); b = int(os.environ.get("BITS", "4")); s = Source(i, b); m = s.step(1); l = s.l; X = torch.load(os.environ["GQDIR"] + "/inp_0005.pt", mmap=True)[1, f"{i:02d}.ffn.0"].double().numpy(); x = f16((X - s.shift) / s.scale)[np.arange(M) % len(X)]
        x[1::5] *= 1.5; n1 = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.astype(np.float64).var(-1, keepdims=True) + 1e-6); res = f16(np.random.default_rng(0).standard_normal((M, D))); y0 = res + s.gate * (gelu((n1 * s.scale + s.shift) @ l.Wup.T + l.bup) @ l.Wdn.T + l.bdn); y4 = res + m.run(n1)
        o = Out(out, "m4"); raw = lambda name, b: (o.f.write(b), o.t.append(f"T {name} 1 {len(b) // 2} 1 W {o.at}"), setattr(o, "at", o.at + len(b)), o.f.write(bytes(-o.at % 4096)), setattr(o, "at", o.at + -o.at % 4096)); raw("w4", m.weights()); raw("e4", m.ext())
        o.weight("x4", act(x, MP), D, MP); o.weight("r", act(res, MP), D, MP); o.mem("y4", D, MP); o.o.append("L 4"); o.op("mlp4", "y4", {0: fbits(1e-6), **PAR, **(PAR8 if b == 8 else {}), **{int(k): int(v) for k, v in (p.split("=") for p in os.environ.get("PAR", "").split())}}, ["w4", "x4", "r", "e4"])
        o.f.close(); open(out + "/m4.prog", "w").write("\n".join(o.t + o.o) + "\n"); np.savez(out + "/ref.npz", y0=y0, y4=y4, r=res); print(f"layer {i}: {b}-bit arithmetic against the exact result, without the residual {err(y4 - res, y0 - res):.3f}")
