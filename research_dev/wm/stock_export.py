"""stock_export.py OUTDIR COND.pt BLOCKS: the same model as model_export.py for wm_stock.cpp, which runs it as an ordinary ggml graph on an
unmodified llama.cpp: plain F16 weight matrices, F32 vectors. stock.idx: NAME TYPE NE0 NE1 OFFSET (into stock.bin); tensors named "b0.*" belong to block 0.
Nothing is folded into the weights; the scales (1 + e) and shifts of every step are summed beforehand, so the graph has no op for them.
The rows of q and k are reordered within a head (even, then odd dimensions): ggml's three-axis rotary op pairs dimension i with i + 64."""
import sys, os
import numpy as np, torch, model_export as E
from model_export import g, L, M, D, S1, EMB, TS, SIG, Layer, context, silu
out, cond, blocks = sys.argv[1], torch.load(sys.argv[2]), int(sys.argv[3]); os.makedirs(out, exist_ok=True)
f = open(out + "/stock.bin", "wb"); idx = [f"S {blocks} " + " ".join(map(repr, SIG))]; at = 0
def put(name, a, half=False):  # a [rows, columns] or a vector
    global at
    a = np.atleast_2d(a).astype(np.float16 if half else np.float32); assert np.isfinite(a).all(), name
    idx.append(f"{name} {int(half)} {a.shape[1]} {a.shape[0]} {at}"); f.write(a.tobytes()); f.write(bytes(-a.nbytes % 128)); at += a.nbytes + -a.nbytes % 128
P = np.arange(D).reshape(12, 64, 2).transpose(0, 2, 1).ravel()  # even, odd dimensions of every head
cm, ck = [cond[n][0].double().numpy() for n in ("mouse_cond", "keyboard_cond")]; ctx = context(cond)
pad = lambda c: np.concatenate([np.repeat(c[:1], 12, 0), c]); win = lambda c, fr: np.stack([pad(c)[4 * i:4 * i + 12].ravel() for i in fr])
put("emb.w", g("patch_embedding.weight").reshape(D, 144), True); put("emb.b", g("patch_embedding.bias")); put("head.w", g("head.head.weight"), True); put("head.b", g("head.head.bias"))
for t in range(4): e = g("head.modulation")[0] + EMB[t][0]; e[1] += 1; put(f"head.e{t}", e)
i = np.arange(64); own = np.concatenate([10000. ** (-2 * np.arange(n) / (2 * n)) for n in (22, 21, 21)]); put("ropef", 10000. ** (-2 * i / 128) / own)
for i in range(L):
    n = f"l{i:02d}."; G = lambda s: g(f"blocks.{i}." + s); l = Layer(i)
    for a, s, p in (("q", "self_attn.q", P), ("k", "self_attn.k", P), ("v", "self_attn.v", None), ("o", "self_attn.o", None), ("xq", "cross_attn.q", None), ("xo", "cross_attn.o", None), ("up", "ffn.0", None), ("dn", "ffn.2", None)):
        w, b = G(s + ".weight"), G(s + ".bias"); put(n + a + ".w", w if p is None else w[p], True); put(n + a + ".b", b if p is None else b[p])
    put(n + "q.n", G("self_attn.norm_q.weight")[P]); put(n + "k.n", G("self_attn.norm_k.weight")[P]); put(n + "xq.n", G("cross_attn.norm_q.weight")); put(n + "n3.w", G("norm3.weight")); put(n + "n3.b", G("norm3.bias"))
    xk, xv = l.cross(ctx); put(n + "xk", xk, True); put(n + "xv", xv, True)
    for t in range(4): e = l.mod + EMB[t][1]; e[1] += 1; e[4] += 1; put(f"{n}e{t}", e)
    if l.act:
        A = lambda s: G("action_model." + s)
        for a, s in (("a1", "mouse_mlp.0"), ("a2", "mouse_mlp.2")): put(n + a + ".w", A(s + ".weight"), True); put(n + a + ".b", A(s + ".bias"))
        put(n + "a2.n", A("mouse_mlp.3.weight")); put(n + "a2.nb", A("mouse_mlp.3.bias"))
        for a, s in (("a3", "t_qkv"), ("a4", "proj_mouse"), ("a5", "mouse_attn_q"), ("a6", "proj_keyboard")): put(n + a + ".w", A(s + ".weight"), True)
        for b in range(blocks): k, v = l.keyboard_kv(ck, np.arange(max(0, 3 * b - 3), 3 * b + 3)); put(f"b{b}.{n}kk", k, True); put(f"b{b}.{n}kv", v, True)
for b in range(blocks): put(f"b{b}.mouse", win(cm, range(3 * b, 3 * b + 3)).repeat(S1, 0))
open(out + "/stock.idx", "w").write("\n".join(idx) + "\n"); f.close(); print(f"{at / 1e6:.0f} MB, {len(idx) - 1} tensors")
