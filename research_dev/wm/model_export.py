"""Matrix-Game 2.0, the whole transformer with its real weights, as a list of NPU ops for wm_model.cpp.
  model_export.py OUTDIR COND.pt BLOCKS     model.bin (weights in tile order, fp16), model.prog (tensors, ops), host.bin (what the CPU side needs)
  model_export.py check CAPDIR LAYERS       no files: the folded arithmetic below in f64 against layers captured from the official code (res16_real.py, CAP=4)

What is folded so that one kernel does norm, scale, shift, projection, bias, gate and residual (exact, up to the rounding of the stored tables):
  W (S n(x) + T) + b      = W (S n(x)) + b',  b' = b + W T: only the scale S touches the rows, the shift is in the bias (each time step has its own)
  w_q * rms(W x + b)      : w_q goes into W and b, the mean square is taken with u = 1 / w_q^2
  rotary embedding        : a table of cos / sin per row and head dimension, the same for all heads
model.prog: the line format of vae_export.py; PARENT "D" = a tensor the host fills before every block (offset in the block's part of host.bin).
Graphs "L t phase": t = pass 0..3 of a block, phase 0 = first block (one key segment), 1 / 2 = later blocks writing the second / first half of the caches.
t = 4: the first pass over a quarter of the tokens (line "I": which ones of a frame), WM_PASS1=quarter in wm_model.cpp; the control module's attention
over the frames then sees the block's own frames only, self-attention the whole history.
t = 5: a history pass that ends in layer N (WM_HIST=short), whose keys and values are the last computed ones; those of the layers behind it are linear maps of what goes
into layer N there. FIT = the maps, fitted by hist_fit.py (w: {layer: [1536 + 1, 3072]}, n: N). HO=1: self-attention there sees the block's own rows only."""
import os, struct, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
from safetensors import safe_open
torch.set_num_threads(int(os.environ.get("T", "16")))
MG = "/mnt/data_h16t/zs89458/wm-a6000"; REPO = MG + "/src/Matrix-Game/Matrix-Game-2"
F = safe_open(MG + "/models/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors", "pt")
g = lambda n: F.get_tensor("model." + n).double().numpy()
L, M, MP, D, FF, S1 = 30, 2640, 2656, 1536, 8960, 880  # layers, rows, rows padded to whole tiles, width, hidden width, rows per frame
f16 = lambda a: np.asarray(a, np.float16).astype(np.float64)
silu = lambda x: x / (1 + np.exp(-x)); gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
fbits = lambda x: struct.unpack("<i", struct.pack("<f", x))[0]

sys.path.insert(0, REPO); sys.dont_write_bytecode = True
from utils.scheduler import FlowMatchScheduler
sch = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True); sch.set_timesteps(1000, training=True)
TS = torch.cat((sch.timesteps, torch.tensor([0.])))[1000 - torch.tensor([1000, 666, 333])].tolist() + [0.0]  # as the pipeline (warp_denoising_step), then the history pass
SIG = [float(sch.sigmas[(sch.timesteps - t).abs().argmin()]) for t in TS]

def time_emb(t):
    s = t * 10000.0 ** (-np.arange(128) / 128); x = np.concatenate([np.cos(s), np.sin(s)])
    x = g("time_embedding.2.weight") @ silu(g("time_embedding.0.weight") @ x + g("time_embedding.0.bias")) + g("time_embedding.2.bias")
    return x, (g("time_projection.1.weight") @ silu(x) + g("time_projection.1.bias")).reshape(6, D)
EMB = [time_emb(t) for t in TS]

def rope(start):  # cos, sin [M, 128] of the self-attention for a block that starts at latent frame start
    ang = lambda pos, dim: np.outer(pos, 10000.0 ** (-np.arange(0, dim, 2) / dim))
    f, h, w = np.meshgrid(np.arange(3) + start, np.arange(22), np.arange(40), indexing="ij")
    a = np.concatenate([ang(f.ravel(), 44), ang(h.ravel(), 42), ang(w.ravel(), 42)], 1).repeat(2, 1)
    return np.cos(a), np.sin(a)
def rope_a(frames):  # [frames, 64] of the control module: only the first 8 dimensions turn
    a = np.concatenate([np.outer(frames, 256.0 ** (-np.arange(0, 8, 2) / 8)), np.zeros((len(frames), 28))], 1).repeat(2, 1)
    return np.cos(a), np.sin(a)
def rot(x, c, s):  # x [..., dims], pairs (even, odd)
    y = np.empty_like(x); y[..., 0::2] = x[..., 0::2] * c[..., 0::2] - x[..., 1::2] * s[..., 0::2]; y[..., 1::2] = x[..., 1::2] * c[..., 1::2] + x[..., 0::2] * s[..., 1::2]
    return y
rms = lambda x, u=1.0: x / np.sqrt((x * x * u).mean(-1, keepdims=True) + 1e-6)

class Layer:
    """weights of layer i as the kernels take them; W are already rounded to fp16"""
    def __init__(s, i):
        b = f"blocks.{i}."; G = lambda n: g(b + n); s.i = i; s.act = i < 15
        nq, nk, nx = G("self_attn.norm_q.weight"), G("self_attn.norm_k.weight"), G("cross_attn.norm_q.weight")
        s.Wqkv = f16(np.concatenate([nq[:, None] * G("self_attn.q.weight"), nk[:, None] * G("self_attn.k.weight"), G("self_attn.v.weight")]))
        s.bqkv = np.concatenate([nq * G("self_attn.q.bias"), nk * G("self_attn.k.bias"), G("self_attn.v.bias")]); s.uq, s.uk, s.ux = nq ** -2, nk ** -2, nx ** -2
        s.Wo, s.bo = f16(G("self_attn.o.weight")), G("self_attn.o.bias")
        s.Wxq = f16(nx[:, None] * G("cross_attn.q.weight")); s.Sx = G("norm3.weight"); s.bxq = nx * G("cross_attn.q.bias") + s.Wxq @ G("norm3.bias")
        s.Wxo, s.bxo = f16(G("cross_attn.o.weight")), G("cross_attn.o.bias")
        s.Wup, s.bup, s.Wdn, s.bdn = f16(G("ffn.0.weight")), G("ffn.0.bias"), f16(G("ffn.2.weight")), G("ffn.2.bias"); s.mod = G("modulation")[0]
        if s.act:
            A = lambda n: G("action_model." + n); w = A("mouse_mlp.0.weight"); s.W1, s.W1m, s.b1 = f16(w[:, :D]), w[:, D:], A("mouse_mlp.0.bias")
            s.W2, s.b2, s.S3 = f16(A("mouse_mlp.2.weight")), A("mouse_mlp.2.bias"), A("mouse_mlp.3.weight")
            s.W3 = f16(A("t_qkv.weight")); s.b3 = s.W3 @ A("mouse_mlp.3.bias"); s.W4 = f16(A("proj_mouse.weight"))
            s.W5, s.W6, s.kkv = f16(A("mouse_attn_q.weight")), f16(A("proj_keyboard.weight")), A("keyboard_attn_kv.weight")
            s.ke = [A(f"keyboard_embed.{n}") for n in ("0.weight", "0.bias", "2.weight", "2.bias")]
    def step(s, t):  # what depends on the time step: scale and bias of q, k, v; gate; scale and bias of up; gate
        e = s.mod + EMB[t][1]
        return dict(S1=1 + e[1], b1=s.bqkv + s.Wqkv @ e[0], g1=e[2], S2=1 + e[4], b2=s.bup + s.Wup @ e[3], g2=e[5])
    def cross(s, ctx):
        G = lambda n: g(f"blocks.{s.i}.cross_attn.{n}")
        return rms(ctx @ G("k.weight").T + G("k.bias")) * G("norm_k.weight"), ctx @ G("v.weight").T + G("v.bias")
    def mouse_bias(s, cond, start):  # [3 frames, 1024]
        p = np.concatenate([np.repeat(cond[:1], 12, 0), cond]); return np.stack([s.b1 + s.W1m @ p[4 * f:4 * f + 12].ravel() for f in range(start, start + 3)])
    def keyboard_kv(s, cond, frames):  # k (turned), v [frames, 1024]
        p = np.concatenate([np.repeat(cond[:1], 12, 0), cond]); e = silu(p @ s.ke[0].T + s.ke[1]) @ s.ke[2].T + s.ke[3]
        kv = np.stack([e[4 * f:4 * f + 12].ravel() for f in frames]) @ s.kkv.T; c, sn = rope_a(frames)
        return rot(rms(kv[:, :1024].reshape(-1, 16, 64)), c[:, None], sn[:, None]).reshape(-1, 1024), kv[:, 1024:]

def context(cond):
    x = cond["visual_context"][0].double().numpy(); P = lambda n: g("img_emb.proj." + n)
    ln = lambda x, w, b: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * w + b
    x = ln(x, P("0.weight"), P("0.bias")) @ P("1.weight").T + P("1.bias")
    x = torch.nn.functional.gelu(torch.from_numpy(x)).numpy()  # the exact GELU here, not the tanh form
    return ln(x @ P("3.weight").T + P("3.bias"), P("4.weight"), P("4.bias"))

def soft(q, k, v):  # [..., rows, dims], one attention
    a = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1]); a = np.exp(a - a.max(-1, keepdims=True)); return a / a.sum(-1, keepdims=True) @ v

def ref_layer(l, x, t, start, K, V, xk, xv, mk, mv, cm, ck):
    """layer l in f64 with the folded tables. K, V [keys, D], mk, mv [880, 6, 1024]: the caches; the last 3 frames are replaced by this pass"""
    p = l.step(t); ln = lambda x, eps=1e-6: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)
    H = lambda a, n: a.reshape(a.shape[0], n, -1).transpose(1, 0, 2); U = lambda a: a.transpose(1, 0, 2).reshape(a.shape[1], -1)
    y = (ln(x) * p["S1"]) @ l.Wqkv.T + p["b1"]; c, s = rope(start); R = lambda a, u: rot(rms(a, u).reshape(M, 12, 128), c[:, None], s[:, None]).reshape(M, D)
    q, k, v = R(y[:, :D], l.uq), R(y[:, D:2 * D], l.uk), y[:, 2 * D:]; K = np.concatenate([K[:-M], k]); V = np.concatenate([V[:-M], v])
    x = x + p["g1"] * (U(soft(H(q, 12), H(K, 12), H(V, 12))) @ l.Wo.T + l.bo)
    q = rms((ln(x) * l.Sx) @ l.Wxq.T + l.bxq, l.ux); x = x + U(soft(H(q, 12), H(xk, 12), H(xv, 12))) @ l.Wxo.T + l.bxo
    if l.act:
        h = gelu(x @ l.W1.T + l.mouse_bias(cm, start).repeat(S1, 0)) @ l.W2.T + l.b2; y = (ln(h, 1e-5) * l.S3) @ l.W3.T + l.b3
        c, s = [a.repeat(S1, 0)[:, None] for a in rope_a(np.arange(start, start + 3))]; R = lambda a: rot(rms(a.reshape(M, 16, 64)), c, s)
        T = lambda a: a.reshape(3, S1, 16, 64).transpose(1, 2, 0, 3)  # [positions, heads, frames, 64]
        P = lambda c, new: np.concatenate([c.reshape(S1, 6, 16, 64).transpose(0, 2, 1, 3)[:, :, :3], T(new)], 2)
        a = soft(T(R(y[:, :1024])), P(mk, R(y[:, 1024:2048])), P(mv, y[:, 2048:].reshape(M, 16, 64))); x = x + a.transpose(2, 0, 1, 3).reshape(M, 1024) @ l.W4.T
        kk, kv = l.keyboard_kv(ck, np.arange(start - 3, start + 3)); q = R(x @ l.W5.T)
        x = x + U(soft(q.transpose(1, 0, 2), H(kk, 16), H(kv, 16))) @ l.W6.T
    y = gelu((ln(x) * p["S2"]) @ l.Wup.T + p["b2"]) @ l.Wdn.T + l.bdn
    return x + p["g2"] * y

if __name__ == "__main__" and sys.argv[1] == "check":
    cond = torch.load(sys.argv[2] + "/cond.pt"); cm, ck = [cond[n][0].double().numpy() for n in ("mouse_cond", "keyboard_cond")]; ctx = context(cond)
    for i in map(int, sys.argv[3].split(",")):
        d = torch.load("%s/cap_%02d.pt" % (sys.argv[2], i)); n = lambda t: t[0].flatten(1).double().numpy(); l = Layer(i); xk, xv = l.cross(ctx); er = lambda a, r: np.linalg.norm(a - r) / np.linalg.norm(r)
        y = ref_layer(l, d["x"][0].double().numpy(), 0, 3, n(d["kv"]["k"]), n(d["kv"]["v"]), xk, xv, *[d["mouse"][c].flatten(2).double().numpy() for c in "kv"], cm, ck); r = d["y"][0].double().numpy()
        print(f"layer {i}: folded arithmetic against the official code, error {er(y, r):.1e} of the output, {er(y - d['x'][0].double().numpy(), r - d['x'][0].double().numpy()):.1e} of what the layer adds;",
              f"cross keys {er(xk, n(d['cross']['k'])):.1e}", *([f"keyboard keys {er(l.keyboard_kv(ck, np.arange(6))[0], n(d['keyboard']['k'])):.1e}"] if l.act else []), f"time table {er(EMB[0][1], d['e'][0, 0].double().numpy()):.1e}", flush=True)
    sys.exit()

# ---- files for the phone ----
from vae_export import Out, tiles
MC = {k: tuple(map(int, v.split("/"))) for k, v in dict(qkv="448/192", hx="448/192", o="448/192", xq="544/192", xo="448/192", up="672/320", dn="672/384", a1="448/256", a2="672/256",
      a3="896/256", a4="4/256", a5="448/256", a6="4/256", emb="896/192", head="896/64", **dict(x.split("=") for x in os.environ.get("MC", "").split())).items()}  # row / column block of every projection; a4, a6: position tiles / column block of the stream (wm-stream.h)
def inner(b): return b.reshape(*b.shape[:2], 16, 2, 32).transpose(0, 1, 2, 4, 3).astype(np.float16)  # [row tile, column tile, 32, 32] -> tiles
def cut(a, rows): a = np.pad(a, [(0, rows - len(a)), (0, 0)]); return a.reshape(rows // 32, 32, -1, 32).transpose(0, 2, 1, 3)
act = lambda a, rows: inner(cut(a, rows)); key = lambda a, rows: inner(cut(a, rows).transpose(0, 1, 3, 2))  # activations; keys for the attention
SEL = sorted([y * 40 + x for y in range(0, 22, 2) for x in range(0, 40, 2)] + [21 * 40 + x for x in (9, 19, 29, 39)]); Q1 = len(SEL); QM = 3 * Q1  # 224 a frame = 7 tiles
HO = int(os.environ.get("HO", "0"))
def rope_tab(c, s, reps=1, tile=None, rows=MP):  # [rows, dims] -> per row tile the cosines, then -sin | +sin; tile = key: transposed tiles
    n = len(c) * reps; r = np.zeros((rows, c.shape[1])); co, si = r.copy(), r.copy(); co[:n], si[:n] = c.repeat(reps, 0), s.repeat(reps, 0); si[:, ::2] *= -1
    return np.concatenate([(tile or act)(co, rows), (tile or act)(si, rows)], 1)
two = lambda b: np.stack([f16(b), b - f16(b)], -1).astype(np.float16)  # high and low part
def ext(S=None, bias=None, gate=None, parts=(), rope=0, dh=0, frame=S1):
    """wm_ext_t of wm-real.h with its tables; parts: (c0, c1, source, post, columns per norm, 1 / w or None)"""
    h = np.zeros(32, np.int32); body = []; at = [128]
    def put(a):
        b = a.tobytes(); b += bytes(-len(b) % 128); body.append(b); at[0] += len(b); return at[0] - len(b)
    if S is not None: h[0] = put(S.astype(np.float32))
    if bias is not None: b = np.atleast_2d(bias); h[1], h[2], h[3] = put(two(b)), len(b), frame if len(b) > 1 else M
    if gate is not None: h[4] = put(gate.astype(np.float16).view(np.uint16).astype(np.uint32))
    h[5] = len(parts)
    for i, (c0, c1, src, post, nd, iw) in enumerate(parts): h[6 + 6 * i:12 + 6 * i] = c0, c1, src, post, nd, 0 if iw is None else put(iw.repeat(2).astype(np.float16))
    h[24], h[25] = rope, dh
    return h.tobytes() + b"".join(body)

def export(out, cond, blocks):
    o = Out(out, "model"); cm, ck = [cond[n][0].double().numpy() for n in ("mouse_cond", "keyboard_cond")]; ctx = context(cond); layers = []
    dyn = [bytearray() for _ in range(blocks)]
    def raw(name, b):
        o.f.write(b); o.t.append(f"T {name} 1 {len(b) // 2} 1 W {o.at}"); o.at += len(b); o.f.write(bytes(-o.at % 4096)); o.at += -o.at % 4096
    def host(name, per_block, cols=0):  # a tensor the host fills before every block
        at = len(dyn[0]); z = len(per_block[0]) // 2; o.t.append(f"T {name} 1 {cols or z} {z // cols if cols else 1} D {at}")
        for d, b in zip(dyn, per_block): assert len(d) == at and len(b) == len(per_block[0]), name; d += b
    W = lambda name, w: o.weight(name, tiles(w), w.shape[1], w.shape[0])
    start = [3 * b for b in range(blocks)]; fit = torch.load(os.environ["FIT"]) if "FIT" in os.environ else None
    for n, c in (("x", D), ("q", D), ("a", D), ("h", FF), ("m1", 1024), ("m2", 1024), ("mq", 1024), ("in", 160), ("out", 64)): o.mem(n, c, MP)
    host("rope", [rope_tab(*rope(s)).tobytes() for s in start]); host("ropea", [rope_tab(*rope_a(np.arange(s, s + 3)), S1, key).tobytes() for s in start])
    at = np.concatenate([np.array(SEL) + f * S1 for f in range(3)]); o.mem("ins", 160, QM)
    host("ropes", [rope_tab(*[a[at] for a in rope(s)], rows=QM).tobytes() for s in start]); host("ropeas", [rope_tab(*rope_a(np.arange(s, s + 3)), Q1, key, QM).tobytes() for s in start])
    w = g("patch_embedding.weight").reshape(D, 144); W("emb.w", np.pad(w, [(0, 0), (0, 16)])); raw("emb.e", ext(bias=g("patch_embedding.bias")))
    w = f16(g("head.head.weight")); W("head.w", w); md = g("head.modulation")[0]
    for t in range(4): e = md + EMB[t][0]; raw(f"head.e{t}", ext(S=1 + e[1], bias=g("head.head.bias") + w @ e[0]))
    for i in range(int(os.environ.get("LAYERS", L))):
        l = Layer(i); n = f"l{i:02d}."; layers.append(l); xk, xv = l.cross(ctx)
        for a, w in (("qkv", l.Wqkv), ("o", l.Wo), ("xq", l.Wxq), ("xo", l.Wxo), ("up", l.Wup), ("dn", l.Wdn)): W(n + a + ".w", w)
        o.weight(n + "xk", key(xk, 288), D, 288); o.weight(n + "xv", act(xv, 288), D, 288)
        raw(n + "xq.e", ext(S=l.Sx, bias=l.bxq, parts=[(0, D, 0, 1, D, l.ux ** .5)])); raw(n + "xo.e", ext(bias=l.bxo))
        for t in range(4):
            p = l.step(t); raw(f"{n}qkv.e{t}", ext(S=p["S1"], bias=p["b1"], parts=[(0, D, 0, 3, D, l.uq ** .5), (D, 2 * D, 3, 7, D, l.uk ** .5), (2 * D, 3 * D, 4, 0, 0, None)], rope=5, dh=128))
            raw(f"{n}o.e{t}", ext(bias=l.bo, gate=p["g1"])); raw(f"{n}up.e{t}", ext(S=p["S2"], bias=p["b2"])); raw(f"{n}dn.e{t}", ext(bias=l.bdn, gate=p["g2"]))
        o.mem(n + "k", D, 2 * MP); o.mem(n + "v", D, 2 * MP)
        if l.act:
            for a, w in (("a1", l.W1), ("a2", l.W2), ("a3", l.W3), ("a4", l.W4), ("a5", l.W5), ("a6", l.W6)): W(n + a + ".w", w)
            raw(n + "a2.e", ext(bias=l.b2)); raw(n + "a3.e", ext(S=l.S3, bias=l.b3, parts=[(0, 1024, 0, 15, 64, None), (1024, 2048, 3, 15, 64, None), (2048, 3072, 4, 4, 64, None)], rope=5, dh=64))
            host(n + "a1.e", [ext(bias=l.mouse_bias(cm, s)) for s in start]); host(n + "a1.es", [ext(bias=l.mouse_bias(cm, s), frame=Q1) for s in start])
            kb = [l.keyboard_kv(ck, np.tile(np.arange(max(0, s - 3), s + 3), 1 + (s == 0))) for s in start]  # the first block has 3 frames: twice, the average over them is the same
            host(n + "kk", [key(k, 32).tobytes() for k, v in kb], 1024); host(n + "kv", [act(v, 32).tobytes() for k, v in kb], 1024); raw(n + "a5.e", ext(parts=[(0, 1024, 0, 15, 64, None)], rope=3, dh=64))
            o.mem(n + "mk", 1024, 2 * MP); o.mem(n + "mv", 1024, 2 * MP)
        if fit and i in fit["w"]:
            w = fit["w"][i].double().numpy(); p = layers[fit["n"]].step(3); e = layers[fit["n"]].mod + EMB[3][1]; W(n + "hx.w", w[:D].T)
            raw(n + "hx.e", ext(S=p["S1"], bias=w[D] + f16(w[:D].T) @ e[0], parts=[(0, D, 3, 7, D, l.uk ** .5), (D, 2 * D, 4, 0, 0, None)], rope=5, dh=128))
        print("layer", i, "%.0f MB" % (o.at / 1e6), flush=True)
    def lin(name, dst, lay, srcs, ext=0, ks=0, act=0, eps=0.):
        mc, nc = MC[name.split(".")[-1]]; mc = max(mc, QM) if t == 4 else mc; o.op(name, dst, {0: fbits(eps) if eps else 0, 3: ext, 6: act, 8: lay, 9: ks, 10: mc, 11: nc}, srcs)
    att = lambda name, dst, srcs, keys, seg, br, bc, keys2=0: o.op(name, dst, {0: fbits(128 ** -.5), 3: seg, 4: 12, 5: 12, 6: m, 7: keys, 8: 37, 12: br, 13: bc, 14: keys2}, srcs, 74)
    stream = lambda name, qkv, frame, seg: o.op(name, X, {1: frame, 6: m, 7: seg, 8: 16384, 10: MC[name[-2:]][0], 11: MC[name[-2:]][1]}, qkv + [name + ".w", X])
    for t, te in enumerate((0, 1, 2, 3, 0, 3) if fit else (0, 1, 2, 3, 0)):  # te: time step
        m, mp, s1, es = (M, MP, S1, "") if t != 4 else (QM, QM, Q1, "s")  # rows, padded, rows per frame, tables
        X, Q, A, H1, M1, M2, MQ, OUT = [o.view(a, 0, mp) for a in ("x", "q", "a", "h", "m1", "m2", "mq", "out")]
        for ph in range(3):  # 0 the first block, 1 / 2 later ones that write the second / first half
            o.o.append(f"L {t} {ph}"); R = lambda a: o.view(a, (ph == 1) * MP, mp)
            lin("emb", X, 23, ["emb.w", "in" + es, "emb.e"], 2)
            for l in layers:
                n = f"l{l.i:02d}."
                lin(n + "qkv", Q, 279, [n + "qkv.w", X, f"{n}qkv.e{te}", R(n + "k"), R(n + "v"), "rope" + es], 2, eps=1e-6)
                if t == 5 and l.i == fit["n"]:
                    for j in sorted(fit["w"]): lin(f"l{j:02d}.hx", Q, 279, [f"l{j:02d}.hx.w", X, f"l{j:02d}.hx.e", R(f"l{j:02d}.k"), R(f"l{j:02d}.v"), "rope"], 2, eps=1e-6)  # Q is not written
                    break
                if te == 3 and l is layers[-1]: break  # the history pass only leaves keys and values
                both = ph and not (t == 5 and HO)  # history and own rows
                att(n + "attn", A, [Q, n + "k", n + "v"] if both else [Q, R(n + "k"), R(n + "v")], M if ph == 1 else m, 2 if both else 0, min(896, mp), 1344, 0 if t != 4 or not ph else m if ph == 1 else M)
                lin(n + "o", X, 151, [n + "o.w", A, X, f"{n}o.e{te}"], 3)
                lin(n + "xq", Q, 279, [n + "xq.w", X, n + "xq.e"], 2, eps=1e-6); att(n + "xattn", A, [Q, n + "xk", n + "xv"], 257, 0, mp, 320)
                lin(n + "xo", X, 151, [n + "xo.w", A, X, n + "xo.e"], 3)
                if l.act:
                    lin(n + "a1", M1, 23, [n + "a1.w", X, n + "a1.e" + es], 2, act=2); lin(n + "a2", M2, 23, [n + "a2.w", M1, n + "a2.e"], 2)
                    lin(n + "a3", MQ, 279, [n + "a3.w", M2, n + "a3.e", R(n + "mk"), R(n + "mv"), "ropea" + es], 2, eps=1e-5); hist = ph and t != 4
                    stream(n + "a4", [MQ, n + "mk", n + "mv"] if hist else [MQ, R(n + "mk"), R(n + "mv")], s1, 2 if hist else 1)  # attention over the frames, projection, add
                    lin(n + "a5", MQ, 23, [n + "a5.w", X, n + "a5.e", "ropea" + es], 2); stream(n + "a6", [MQ, n + "kk", n + "kv"], 0, 0)  # .. to the 6 keyboard keys
                lin(n + "up", H1, 279, [n + "up.w", X, f"{n}up.e{te}"], 2, act=2, eps=1e-6); lin(n + "dn", X, 151, [n + "dn.w", H1, X, f"{n}dn.e{te}"], 3, ks=8)
            if te != 3: lin("head", OUT, 279, ["head.w", X, f"head.e{te}"], 2, eps=1e-6)
    torch.manual_seed(0); z = torch.randn(1, 16, 3 * blocks, 44, 80); cc = cond["cond_concat"][0].float()  # the draws of res16_real.py
    like = torch.empty(16, 3, 44, 80).transpose(0, 1)  # the official loop draws for a transposed tensor, which fills it in another order
    with open(os.path.join(out, "host.bin"), "wb") as f:
        for b in range(blocks):
            for a in (z[0, :, 3 * b:3 * b + 3].transpose(0, 1), torch.randn_like(like), torch.randn_like(like), cc[:, 3 * b:3 * b + 3].transpose(0, 1)): f.write(a.contiguous().numpy().tobytes())
            f.write(dyn[b])
    head = [f"S {blocks} {len(dyn[0])} " + " ".join(map(repr, SIG)), "I " + " ".join(map(str, SEL))]
    open(os.path.join(out, "model.prog"), "w").write("\n".join(head + o.t + o.o) + "\n"); o.f.close()
    own = sum(int(x.split()[3]) * int(x.split()[4]) * 2 for x in o.t if x.split()[5] == "-")
    print(f"weights {o.at / 1e6:.0f} MB, memory {own / 1e6:.0f} MB, host tables per block {len(dyn[0]) / 1e6:.1f} MB, tensors {len(o.t)}, ops per pass {sum(s[0] == 'O' for s in o.o) // sum(s[0] == 'L' for s in o.o)}, sigmas {SIG}, steps {TS}")

if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True); export(sys.argv[1], torch.load(sys.argv[2]), int(sys.argv[3]))
