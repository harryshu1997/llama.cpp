"""Row factors of q and k applied by the attention's matrix unit (fa-look.h: src[3] diagonal tiles, src[4] scale tables)
against q and k that carry their factors: a program for wm_one.cpp and the check of what the phone wrote.
  attn_fac_check.py export DIR self|cross   DIR/l8.prog, l8.bin: graph "0" = the factors inside q and k (as before),
                                            graph "1" = left out of them (cross: q only, the keys are the text)
  attn_fac_check.py pair DIR LATE REF        the producer too: the 8-bit layer of lin8_export.py with the factors left out (folder LATE, LATE=q / k / qk)
                                            and its attention = graph "1", the pair as before (folder REF) = graph "0"; self-attention: the 2,640 keys of the step
  attn_fac_check.py layer DIR QKV_LATE QKV_REF XQ_LATE XQ_REF XO UP DN
                                            the whole layer with its 5,280 keys, as before = graph "0", factors left out = graph "1": q k v (8 bit), self-attention over two
                                            runs of keys (an extra q k v in front writes the first run, as the step before would), o (fp16, stands in with cross o's weights),
                                            cross q, cross-attention, cross o, up, down (8 bit). Only q k v -> attention and cross q -> attention pass data on; the other ops read
                                            their own real inputs. Outputs A0 A1 XA0 XA1
  attn_fac_check.py check DIR               y0.out, y1.out against each other and against the attention in numpy; layer: the four outputs, and the times of out.raw"""
import sys, os, re, numpy as np
D, H, M, MP, SCALE = 1536, 12, 2640, 2656, np.float32(128 ** -.5)
f16 = lambda a: np.asarray(a, np.float16)
tile = lambda x: np.ascontiguousarray(x.reshape(x.shape[0] // 32, 16, 2, x.shape[1] // 32, 32).transpose(0, 3, 1, 4, 2))    # [row tile][column tile][16][32][2]
tile_t = lambda x: np.ascontiguousarray(x.reshape(x.shape[0] // 32, 32, x.shape[1] // 32, 16, 2).transpose(0, 2, 3, 1, 4))  # every tile transposed (keys)
untile = lambda t, n: t.reshape(-1, n // 32, 16, 32, 2).transpose(0, 2, 4, 1, 3).reshape(-1, n)
err = lambda a, r: float(np.linalg.norm(a - r) / np.linalg.norm(r))

def data(kind):
    nk = 5280 if kind == "self" else 257; nkp = -(-nk // 32) * 32; rng = np.random.default_rng(1)
    rows = lambda n, pad: np.concatenate([rng.standard_normal((n, D)) * rng.uniform(2, 20, (n, 1)), np.zeros((pad - n, D))])  # rows before their norm
    q, k, v = f16(rows(M, MP)), f16(rows(nk, nkp)), f16(rng.standard_normal((nkp, D)))
    fac = lambda x: f16(1 / np.sqrt((x.astype(np.float64) ** 2).mean(1) + 1e-6))  # 1 / rms, as fp16: what the tiles and tables can hold
    a, b = fac(q), fac(k) if kind == "self" else np.ones(nkp, np.float16)
    return nk, nkp, q, k, v, a, b

def exact(q, k, v, nk):  # rows x D in float64 -> the attention's output
    o = np.zeros((M, D))
    for h in range(H):
        c = slice(h * 128, h * 128 + 128); s = q[:M, c] @ k[:nk, c].T * float(SCALE); p = np.exp(s - s.max(1, keepdims=True)); o[:, c] = p / p.sum(1, keepdims=True) @ v[:nk, c]
    return o

def ops(i, kind, nk, src, pre=()):  # graph i: what runs before the attention, and the attention
    par = [int(np.float32(SCALE).view(np.int32)), 0, 0, 10, H, H, M, nk, 37, 0, 0, 0] + ([896, 1344] if kind == "self" else [MP, 320]) + [0, 0]
    return [f"L {i}", *pre, f"O a{i} 74 y{i} " + " ".join(map(str, par)) + f" {len(src)} " + " ".join(src)]

if sys.argv[1] == "layer":
    d, ql, qr, xl, xr, xo, up, dn = sys.argv[2:10]; blob, T, size = [], [], [0]; sc = int(np.float32(SCALE).view(np.int32))
    line = lambda f, name="lin8": re.search(rf"^O {name} .*$", open(f + "/l8.prog").read(), re.M).group(0).split()
    def add(name, typ, ne0, ne1, x):
        pad = -size[0] % 4096; blob.append(bytes(pad) + x); T.append(f"T {name} {typ} {ne0} {ne1} W {size[0] + pad}"); size[0] += pad + len(x)
    def take(f, p, names):  # the weights and inputs of folder f under the prefix p
        pr = open(f + "/l8.prog").read(); b = open(f + "/l8.bin", "rb")
        for n in names:
            _, _, typ, ne0, ne1, par, off = re.search(rf"^T {n} .*$", pr, re.M).group(0).split(); assert par == "W", n
            b.seek(int(off)); add(p + n, typ, ne0, ne1, b.read((2 if typ == "1" else 4) * int(ne0) * int(ne1)))
    lin = lambda name, dst, o, p, ren={}: " ".join(["O", name, o[2], dst] + o[4:21] + [ren.get(n, p + n) for n in o[21:]])
    att = lambda name, dst, self, k2, src: " ".join(map(str, ["O", name, 74, dst, sc, 0, 0, 2 if self else 10, H, H, M, M if self else 257, 37, 0, 0, 0] + ([896, 1344] if self else [MP, 320]) + [k2, 0, len(src)] + src))
    take(xo, "o.", ["w8", "e8", "x8", "r", "w16", "e16", "x16"]); take(up, "u.", ["w8", "e8", "x8"]); take(dn, "d.", ["w8", "e8", "x8", "r"]); nk, nkp, _, k, v, _, _ = data("cross")
    add("kn", 1, D, nkp, tile_t(k).tobytes()); add("v", 1, D, nkp, tile(v).tobytes()); T += [f"T {n} 1 {D} {MP} - 0" for n in ("O", "XO", "DN")] + [f"T H 1 8960 {MP} - 0"]; G = []
    for g, (qf, xf) in enumerate(((qr, xr), (ql, xl))):
        take(qf, f"q{g}.", ["w8", "e8", "x8", "rope"]); take(xf, f"x{g}.", ["w8", "e8", "x8"]); R = MP + 64 * g; q, x = f"q{g}.", f"x{g}."  # g = 1: every run of rows has its factors behind it
        T += [f"T {n}{g} 1 {D} {r} - 0" for n, r in (("Q", R), ("K", 2 * R), ("V", 2 * R), ("A", MP), ("XQ", R), ("XA", MP))] + [f"T {c}{g}{h} 1 {D} {R} {c}{g} {i * R * D * 2}" for c in "KV" for i, h in enumerate("ab")]
        if g: T += [f"T dq 1 1024 {MP // 32} Q1 {MP * D * 2}", f"T kt 0 64 {-(-MP // 256) * 8} K1 {MP * D * 2}", f"T xdq 1 1024 {MP // 32} XQ1 {MP * D * 2}"]
        G += [f"L {g}"] + [lin(n + str(g), f"Q{g}", line(qf), q, {"y8k": f"K{g}{h}", "y8v": f"V{g}{h}"}) for n, h in (("qkvh", "a"), ("qkv", "b"))]
        G += [att(f"attn{g}", f"A{g}", True, M * g, [f"Q{g}", f"K{g}", f"V{g}"] + ["dq", "kt"] * g), lin(f"o{g}", "O", line(xo, "lin16"), "o."), lin(f"xq{g}", f"XQ{g}", line(xf), x)]
        G += [att(f"xattn{g}", f"XA{g}", False, 0, [f"XQ{g}", "kn", "v"] + ["xdq"] * g), lin(f"xo{g}", "XO", line(xo), "o."), lin(f"up{g}", "H", line(up), "u."), lin(f"dn{g}", "DN", line(dn), "d.")]
    open(d + "/l8.bin", "wb").write(b"".join(blob)); open(d + "/l8.prog", "w").write("\n".join(T + G) + "\n"); open(d + "/kind", "w").write(f"layer {os.path.abspath(qr)} {os.path.abspath(xr)}")
elif sys.argv[1] == "pair":
    d, late, ref = sys.argv[2:5]; pl, pr = (open(x + "/l8.prog").read() for x in (late, ref)); bl, br = (open(x + "/l8.bin", "rb").read() for x in (late, ref))
    line = lambda p, n: re.search(rf"^T {n} .*$", p, re.M).group(0); ol = re.search(r"^O lin8 .*$", pl, re.M).group(0).split(); src = ol[21:]; kind = "self" if "rope" in src else "cross"
    e = line(pr, "e8").split(); blob = [bl, bytes(-len(bl) % 4096), br[int(e[6]):int(e[6]) + 2 * int(e[3]) * int(e[4])]]; at = lambda: sum(map(len, blob))
    h = np.frombuffer(bl, np.int32, 32, int(line(pl, "e8").split()[6])); lq, lk = bool(h[14] & 16), kind == "self" and bool(h[20] & 16); assert lq or lk, "no factor is left out in " + late
    prog = [line(pl, n) for n in dict.fromkeys(src + ["y8"])] + [f"T e8r 1 {e[3]} {e[4]} W {len(bl) + -len(bl) % 4096}"] + [f"T {n} 1 {D} {MP} - 0" for n in ("r8", "y0", "y1")]
    prog += [f"T dq 1 1024 {MP // 32} y8 {MP * D * 2}"]  # the factors: behind the rows (wm-lin8.h). No views of the rows: the NPU flushes its cache for a source that no op of the batch wrote (main.c)
    if kind == "self":
        prog += [f"T {n} 1 {D} {MP} - 0" for n in ("r8k", "r8v")] + [f"T kt 0 64 {-(-MP // 256) * 8} y8k {MP * D * 2}"]
        a0, a1, nk = ["r8", "r8k", "r8v"], ["y8", "y8k", "y8v", "dq" if lq else "-"] + ["kt"] * lk, M
    else:
        nk, nkp, _, k, v, _, _ = data(kind)
        for n, x in (("kn", tile_t(k)), ("v", tile(v))):
            blob.append(bytes(-at() % 4096)); prog.append(f"T {n} 1 {D} {nkp} W {at()}"); blob.append(x.tobytes())
        a0, a1 = ["r8", "kn", "v"], ["y8", "kn", "v", "dq"]
    old = ["lin8r", ol[2], "r8"] + re.search(r"^O lin8 .*$", pr, re.M).group(0).split()[4:21] + [dict(y8k="r8k", y8v="r8v", e8="e8r").get(n, n) for n in src]  # REF's own block sizes
    prog += ops(0, kind, nk, a0, ["O " + " ".join(old)]) + ops(1, kind, nk, a1, [" ".join(ol)])
    open(d + "/l8.bin", "wb").write(b"".join(blob)); open(d + "/l8.prog", "w").write("\n".join(prog) + "\n"); open(d + "/kind", "w").write(kind + " " + os.path.abspath(ref))
elif sys.argv[1] == "export":
    d, kind = sys.argv[2:4]; nk, nkp, q, k, v, a, b = data(kind); n64 = lambda x: x.astype(np.float64)
    dq = np.zeros((MP // 32, 16, 32, 2), np.float16); t = np.arange(32); dq[:, t // 2, t, t % 2] = a.reshape(-1, 32)  # row t, depth t of tile [row pair][depth][row parity]
    kt = np.zeros((-(-nkp // 256) * 8, 64), np.uint32); kt[:nkp // 32, :32] = f16(n64(b) * float(SCALE * np.float32(1.44269504))).view(np.uint16).reshape(-1, 32)  # fp16 in the low half, as the gate tables of wm-real.h
    T = [("qn", tile(f16(n64(q) * n64(a)[:, None]))), ("kn", tile_t(f16(n64(k) * n64(b)[:, None]))), ("v", tile(v)), ("q", tile(q)), ("k", tile_t(k)), ("dq", dq), ("kt", kt)]
    prog, at = [], 0
    with open(d + "/l8.bin", "wb") as f:
        for n, x in T:
            prog.append(f"T {n} {int(x.dtype == np.float16)} {x.size // (x.size // (D if x.size % D == 0 and n not in ('dq', 'kt') else 1024 if n == 'dq' else 64))} {x.size // (D if n not in ('dq', 'kt') else 1024 if n == 'dq' else 64)} W {at}")
            f.write(x.tobytes()); f.write(bytes(-x.nbytes % 4096)); at += x.nbytes + -x.nbytes % 4096
    prog += [f"T y{i} 1 {D} {MP} - 0" for i in (0, 1)] + ops(0, kind, nk, ["qn", "kn", "v"]) + ops(1, kind, nk, ["q", "k", "v", "dq"] + ["kt"] * (kind == "self"))
    open(d + "/l8.prog", "w").write("\n".join(prog) + "\n"); open(d + "/kind", "w").write(kind)
else:
    d = sys.argv[2]; kind, *ref = open(d + "/kind").read().split(); n64 = lambda x: x.astype(np.float64)
    if kind == "layer":
        rd = lambda n: untile(np.fromfile(f"{d}/{n}.out", np.float16), D)[:M].astype(np.float64); z, zx = (np.load(r + "/ref.npz") for r in ref); nk, nkp, _, k, v, _, _ = data("cross")
        for n, r in (("A", exact(z["y8"], z["y8k"], z["y8v"], M)), ("XA", exact(zx["y8"], n64(k), n64(v), nk))):  # every key twice gives the attention over the keys once
            y = [rd(n + g) for g in "01"]; print(f"{'self' if n == 'A' else 'cross'}-attention against numpy: as before {err(y[0], r):.2e}, factors left out {err(y[1], r):.2e}; one against the other {err(y[1], y[0]):.2e}")
        ops = [(m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))) for m in re.finditer(r"-> ([a-z]+)([01])\|.*?usec (\d+) cycles (\d+) start (\d+)", open(d + "/out.raw", errors="replace").read())]
        med = lambda x: sorted(x)[len(x) // 2]; names = ("qkv", "attn", "o", "xq", "xattn", "xo", "up", "dn"); t = {g: [med([o[2] for o in ops if o[:2] == (n, g)]) for n in names] for g in "01"}
        span = {g: med([(b[4] + b[3] - a[4]) * a[2] / a[3] for a, b in zip(ops, ops[7:]) if a[:2] == ("qkv", g) and b[:2] == ("dn", g)]) for g in "01"}  # first start to last end, NPU clock
        print("us            " + "".join(f"{n:>7s}" for n in names) + "    sum   qkv start to dn end\n" + "\n".join(f"{'as before   ' if g == '0' else 'factors out '} " + "".join(f"{x:7d}" for x in t[g]) + f"{sum(t[g]):7d} {span[g]:9.0f}" for g in "01"))
        sys.exit()
    nk, nkp, q, k, v, a, b = data(kind)
    y = [untile(np.fromfile(f"{d}/y{i}.out", np.float16), D)[:M].astype(np.float64) for i in (0, 1)]
    if ref:  # pair: the layer's 8-bit arithmetic in numpy (lin8_export.py), then the attention
        z = np.load(ref[0] + "/ref.npz"); r = exact(z["y8"], z["y8k"], z["y8v"], M) if kind == "self" else exact(z["y8"], n64(k), n64(v), nk)
    else:
        r = exact(n64(f16(n64(q) * n64(a)[:, None])), n64(f16(n64(k) * n64(b)[:, None])), n64(v), nk)
    print(f"against numpy: factors inside q and k {err(y[0], r):.2e}, applied by the matrix unit {err(y[1], r):.2e}; one against the other {err(y[1], y[0]):.2e}, largest difference {np.abs(y[1] - y[0]).max():.2e} (values up to {np.abs(r).max():.2f})")
