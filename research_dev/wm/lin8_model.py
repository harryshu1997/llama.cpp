"""Whole-model programs with 8-bit linear layers (wm-lin8.h) from the fp16 program of model_export.py.
  lin8_model.py build IN_DIR OUT_DIR             OUT_DIR/model.bin = the fp16 tensors, then every layer's 8-bit weights and tables; all.txt = the lines of the new tensors
  lin8_model.py prog IN_DIR OUT_DIR NAME SPEC    OUT_DIR/NAME.prog. SPEC: "8~REGEX;m~REGEX;h~REGEX;.." on "STEP.LL.op" (STEP 0 .. 2 = denoising pass, 3 = history pass; op qkv xq xo up dn),
                                                 the first match counts, no match = fp16;
                                                 m = 8 bit with the mean of every 8 rows apart, for all but xo
GQDIR = folder with gq_0.pt .. gq_2.pt (rounded weights, channel scales, means of every pass, order of the hidden units) and inp_0005.pt (real inputs, they set the shifts), all from lin8_calib.py.
In a pass where dn is 8 bit, up (8 bit then) writes the hidden units in the order dn wants, 8 tiles of zeros included (upo)."""
import os, re, sys, numpy as np
D, FF, NW = 1536, 8960, 7; OPS = ("qkv", "xq", "xo", "up", "dn")

def layer(i, bits=8):  # [(name, bytes, ne0, ne1)] of layer i; bits 4: qkv, xq, xo with 4-bit weights and one range for the inputs
    import torch, functools, model_export as me; from lin8_export import Lin8, Lin4, step_in; from model_export import Layer, tiles
    GQ = os.environ["GQDIR"]; torch.set_num_threads(8); Z = torch.load(f"{GQ}/gq_{i % 3}.pt", mmap=True); INP = torch.load(GQ + "/inp_0005.pt", mmap=True); np64 = lambda t: t.double().numpy(); res = []
    Z4 = torch.load(f"{GQ}/w4_{i % 3}.pt", mmap=True) if bits == 4 else None; l = Layer(i); n = f"l{i:02d}."; nm = lambda o: "%02d.%s" % (i, o); G = lambda o: me.g(f"blocks.{i}.{o}"); e = [l.mod + me.EMB[t][1] for t in range(4)]
    F = {o: np64(Z["f", nm(o)]) for o in ("self_attn.q", "cross_attn.q", "ffn.0")}; Q = lambda o: np64((Z if bits == 8 else Z4)[nm(o)])  # channel scales, folded into the scale after the LayerNorm; weights rounded for them
    def put(o, W, Wr, q, inp, slabs, step):  # step(t): shift of the inputs, gate, bias, scale, more arguments of files()
        X = np.concatenate([np64(INP[p, nm(inp)]) for p in (1, 2) if (p, nm(inp)) in INP]); r = None; f = F.get(inp, 1); L8 = Lin8 if bits == 8 else functools.partial(Lin4, si=step_in(GQ, i, inp))
        for t in range(4):
            sh, gate, bias, S, more = step(t); r = L8(W / f, Wr, q, (np64(Z["mu", t, nm(inp)]) - sh) * f, (X - sh) * f, slabs, gate=gate, bias=bias + W @ (sh * np.ones(W.shape[1])), like=r); b, x = r.files(None if S is None else S * f, **more)
            res.append((f"{n}{o}.x{t}", x, len(x) // 2, 1)); t or res.append((f"{n}{o}.w8", b, len(b) // 2 // len(r.w), len(r.w)))
    parts = [(0, D, 0, 3, D, l.uq ** .5), (D, 2 * D, 2, 7, D, l.uk ** .5), (2 * D, 3 * D, 4, 0, 0, None)]; three = lambda s: np.concatenate([G(f"self_attn.{c}.{s}") for c in "qkv"])
    gq = np.concatenate([G("self_attn.norm_q.weight"), G("self_attn.norm_k.weight"), np.ones(D)])
    put("qkv", three("weight"), np.concatenate([Q("self_attn." + c) for c in "qkv"]), None, "self_attn.q", 1, lambda t: (e[t][0], gq, three("bias"), 1 + e[t][1], dict(parts=parts, rope=5, dh=128)))
    put("xq", G("cross_attn.q.weight"), Q("cross_attn.q"), None, "cross_attn.q", 1, lambda t: (G("norm3.bias"), G("cross_attn.norm_q.weight"), G("cross_attn.q.bias"), l.Sx, dict(parts=[(0, D, 0, 1, D, l.ux ** .5)])))
    put("xo", l.Wxo, Q("cross_attn.o"), None, "cross_attn.o", 1, lambda t: (0, None, l.bxo, None, {}))
    if bits == 4: return res
    pl = Z["pl", nm("ffn.2")]; wide = lambda a: np.concatenate([a, np.zeros((len(pl) - FF,) + a.shape[1:])])[pl.numpy()]
    put("up", l.Wup, Q("ffn.0"), None, "ffn.0", 1, lambda t: (e[t][3], None, l.bup, 1 + e[t][4], {}))
    put("upo", wide(l.Wup), wide(Q("ffn.0")), None, "ffn.0", 1, lambda t: (e[t][3], None, wide(l.bup), 1 + e[t][4], {}))
    put("dn", l.Wdn, Q("ffn.2"), pl, "ffn.2", 9, lambda t: (0, e[t][5], l.bdn, None, {}))
    assert all(len(b) == 2 * x * y for _, b, x, y in res); return res

if __name__ == "__main__":
    src, out = sys.argv[2:4]; lines = open(src + "/model.prog").read().split("\n")
    if sys.argv[1] == "build":
        import shutil; from concurrent.futures import ProcessPoolExecutor
        os.makedirs(out, exist_ok=True); shutil.copyfile(src + "/model.bin", out + "/model.bin"); os.path.exists(out + "/host.bin") or os.link(src + "/host.bin", out + "/host.bin"); new = []
        with open(out + "/model.bin", "ab") as f, ProcessPoolExecutor(4) as ex:
            f.write(bytes(-f.tell() % 4096))
            for i, res in enumerate(ex.map(layer, range(30))):
                for name, b, x, y in res: new.append(f"T {name} 1 {x} {y} W {f.tell()}"); f.write(b); f.write(bytes(-len(b) % 4096))
                print("layer", i, "%.0f MB" % (f.tell() / 1e6), flush=True)
        open(out + "/all.txt", "w").write("\n".join(new) + "\n"); sys.exit()
    name, spec = sys.argv[4:6]; pick = lambda n: next((r.split("~")[0] for r in spec.split(";") if re.search(r.split("~")[1], n)), "h"); f1 = str(np.array([1e-6], np.float32).view(np.int32)[0])
    use = {(o, t, i): pick(f"{t}.{i:02d}.{o}").strip("h") for o in OPS for t in range(4) for i in range(30)}; wide = {k[1:] for k in use if k[0] == "dn" and use[k]}; assert not any(v == "m" and k[0] == "xo" for k, v in use.items()), "no row means for xo"; assert all(use["up", t, i] for t, i in wide), "8-bit dn needs 8-bit up in the same pass"
    PAR = dict(qkv={0: f1, 2: 6, 10: 384, 11: 512}, xq={0: f1, 2: 6, 10: 448, 11: 256}, xo={2: 4, 3: 1, 10: 896, 11: 192}, up={0: f1, 2: 3, 6: 2, 10: 896, 11: 128}, dn={2: 3, 3: 1, 9: 9, 10: 896, 11: 128})
    ops = []; n8 = 0; keep = True
    for l in lines:
        w = l.split()
        if not w or w[0] == "T": continue
        if w[0] == "L": step = int(w[1]); keep = step < 4  # without the graphs for a quarter of the tokens
        if not keep: continue
        m = re.fullmatch(r"l(\d\d)\.(qkv|xq|xo|up|dn)", w[1]) if w[0] == "O" else None
        if m:
            i, o = int(m[1]), m[2]; s = w[21:]; n = w[1]
            if (step, i) in wide: s = ["h9" if a == "h" else a for a in s]; w[3] = w[3].replace("h", "h9") if w[3] == "h" else w[3]
            if use[o, step, i]:
                k = f"l{i:02d}." + ("upo" if o == "up" and (step, i) in wide else o); x = f"{k}.x{step}"; s = [k + ".w8", s[1], s[3] if o == "qkv" else s[2] if o in ("xo", "dn") else x, x] + (s[4:6] if o == "qkv" else []); p = {1: NW, 7: int(use[o, step, i] == "m"), 8: 32768, 9: 1, **PAR[o]}; p.update({2: 5} if o == "qkv" and p[7] else {}); n8 += 1
                w = w[:4] + [str(p.get(j, 0)) for j in range(16)] + [str(len(s))]
            l = " ".join(w[:21] + s)
        ops.append(l)
    T = [l for l in lines if l.startswith("T ")] + ["T h9 1 9216 2656 - 0"] + open(out + "/all.txt").read().split("\n")[:-1]; used = {a for l in ops if l[:1] == "O" for a in [l.split()[3], *l.split()[21:]]}
    T = [l for l in T if l.split()[1] in used or not re.match(r"l\d\d\.|h9", l.split()[1]) or l.split()[5] == "-" or l.split()[5] == "D"]; T = [l for l in T if l.split()[1] != "h9" or "h9" in used]
    first = next(k for k, l in enumerate(ops) if l[0] == "L"); open(f"{out}/{name}.prog", "w").write("\n".join(ops[:first] + T + ops[first:]) + "\n"); W = sum(int(l.split()[3]) * int(l.split()[4]) * 2 for l in T if l.split()[5] == "W")
    miss = used - {l.split()[1] for l in T}; assert not miss, sorted(miss)[:5]; print(f"{name}: {n8} 8-bit ops in 12 graphs, weights {W / 1e6:.0f} MB")
