"""Row factors of q and k applied by the attention's matrix unit (fa-look.h: src[3] diagonal tiles, src[4] scale tables)
against q and k that carry their factors: a program for wm_one.cpp and the check of what the phone wrote.
  attn_fac_check.py export DIR self|cross   DIR/l8.prog, l8.bin: graph "0" = the factors inside q and k (as before),
                                            graph "1" = left out of them (cross: q only, the keys are the text)
  attn_fac_check.py pair DIR LATE REF        the producer too: the 8-bit layer of lin8_export.py with the factors left out (folder LATE, LATE=q / k / qk)
                                            and its attention = graph "1", the pair as before (folder REF) = graph "0"; self-attention: the 2,640 keys of the step
  attn_fac_check.py check DIR               y0.out, y1.out against each other and against the attention in numpy"""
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

if sys.argv[1] == "pair":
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
    d = sys.argv[2]; kind, *ref = open(d + "/kind").read().split(); nk, nkp, q, k, v, a, b = data(kind); n64 = lambda x: x.astype(np.float64)
    y = [untile(np.fromfile(f"{d}/y{i}.out", np.float16), D)[:M].astype(np.float64) for i in (0, 1)]
    if ref:  # pair: the layer's 8-bit arithmetic in numpy (lin8_export.py), then the attention
        z = np.load(ref[0] + "/ref.npz"); r = exact(z["y8"], z["y8k"], z["y8v"], M) if kind == "self" else exact(z["y8"], n64(k), n64(v), nk)
    else:
        r = exact(n64(f16(n64(q) * n64(a)[:, None])), n64(f16(n64(k) * n64(b)[:, None])), n64(v), nk)
    print(f"against numpy: factors inside q and k {err(y[0], r):.2e}, applied by the matrix unit {err(y[1], r):.2e}; one against the other {err(y[1], y[0]):.2e}, largest difference {np.abs(y[1] - y[0]).max():.2e} (values up to {np.abs(r).max():.2f})")
