"""Checks a phone run of wm_model against the model's own arithmetic in f64.
  model_check.py list PASS LAYER            the WM_DUMP list the next form needs (run with WM_SPLIT=1)
  model_check.py ops DIR COND.pt PASS LAYER every op of that layer, recomputed from what the phone itself fed into it: relative error of each result
  model_check.py lat A.f32 REF.pt           latents against the reference (file of the official code, or another run's .f32), per latent frame
An fp16 result that is right to the last bit has an error of about 2e-4 to 4e-4."""
import sys
OPS = "qkv:q qkv:k qkv:v attn:a o:x xq:q xattn:a xo:x a1:m1 a2:m2 a3:mq a3:mk a3:mv fattn:ma a4:x a5:mq kattn:ma a6:x up:h dn:x".split()
if sys.argv[1] == "list":
    p, i = int(sys.argv[2]), int(sys.argv[3]); n = f"l{i:02d}."; prev = f"l{i - 1:02d}.dn" if i else "emb"
    act = i < 15; print(" ".join([f"{p}:{prev}:x"] + [f"{p}:{n}{o.split(':')[0]}:{n if o.split(':')[1] in ('k', 'v', 'mk', 'mv') else ''}{o.split(':')[1]}" for o in OPS if act or not (o[0] == "a" and o[1].isdigit() or o[0] in "fk")])); sys.exit()
import numpy as np
if sys.argv[1] == "lat":
    a = np.fromfile(sys.argv[2], np.float32).reshape(-1, 16, 44, 80)
    if sys.argv[3].endswith(".pt"):
        import torch; r = torch.load(sys.argv[3])[0].transpose(0, 1).float().numpy()
    else: r = np.fromfile(sys.argv[3], np.float32).reshape(-1, 16, 44, 80)
    print("error of the latents by frame:", " ".join("%.3f" % (np.linalg.norm(a[i] - r[i]) / np.linalg.norm(r[i])) for i in range(len(a))), " largest value", abs(a).max()); sys.exit()
import torch, model_export as E
from model_export import *
d, p, i = sys.argv[2], int(sys.argv[4]), int(sys.argv[5]); n = f"l{i:02d}."; prev = f"l{i - 1:02d}.dn" if i else "emb"; blk, t = p // 4, p % 4
def get(op, name, cols, rows=MP):  # tile order -> [rows, cols]
    a = np.fromfile(f"{d}/d_{p}_{op}_{name}.f16", np.float16).astype(np.float64); return a.reshape(-1, cols // 32, 16, 32, 2).transpose(0, 2, 4, 1, 3).reshape(-1, cols)
def keys(op, name, D=D): a = np.fromfile(f"{d}/d_{p}_{op}_{name}.f16", np.float16).astype(np.float64); return a.reshape(-1, D // 32, 16, 32, 2).transpose(0, 3, 1, 2, 4).reshape(-1, D)
def show(op, a, r):
    a = a[:len(r)]; e = np.linalg.norm(a - r) / np.linalg.norm(r); w = np.unravel_index(np.nanargmax(abs(a - r)), r.shape); print(f"{op:10s} error {e:.2e}  worst at {w}: {a[w]:.5g} for {r[w]:.5g}", "" if e < 2e-3 else "   <<<<", flush=True)
cond = torch.load(sys.argv[3]); cm, ck = [cond[c][0].double().numpy() for c in ("mouse_cond", "keyboard_cond")]; l = Layer(i); pp = l.step(t); start = 3 * blk
seg = [0, 1] if blk else [0]; now = blk % 2; H = lambda a, h: a.reshape(a.shape[0], h, -1).transpose(1, 0, 2); U = lambda a: a.transpose(1, 0, 2).reshape(a.shape[1], -1)
ln = lambda x, eps=1e-6: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps); f = np.float16
rows = lambda a, s: a[s * MP:s * MP + M]
x = get(prev, "x", D)[:M]; y = (ln(x) * pp["S1"]) @ l.Wqkv.T + pp["b1"]; c, s = rope(start); R = lambda a, u: rot(rms(a, u).reshape(M, 12, 128), c[:, None], s[:, None]).reshape(M, D)
q, k, v = get(n + "qkv", "q", D)[:M], keys(n + "qkv", n + "k"), get(n + "qkv", n + "v", D)
show("q", q, R(y[:, :D], l.uq)); show("k", rows(k, now), R(y[:, D:2 * D], l.uk)); show("v", rows(v, now), y[:, 2 * D:])
K, V = [np.concatenate([rows(b, j) for j in seg]) for b in (k, v)]; a = get(n + "attn", "a", D)[:M]; show("attention", a, U(soft(H(q, 12), H(K, 12), H(V, 12))))
xo = get(n + "o", "x", D)[:M]; show("o", xo, x + pp["g1"] * (a @ l.Wo.T + l.bo)); show(" o alone", xo - x, pp["g1"] * (a @ l.Wo.T + l.bo)); x = xo
q = get(n + "xq", "q", D)[:M]; show("xq", q, rms((ln(x) * l.Sx) @ l.Wxq.T + l.bxq, l.ux)); xk, xv = l.cross(context(cond))
a = get(n + "xattn", "a", D)[:M]; show("xattention", a, U(soft(H(q, 12), H(f16(xk), 12), H(f16(xv), 12)))); xo = get(n + "xo", "x", D)[:M]; show("xo", xo, x + a @ l.Wxo.T + l.bxo); x = xo
if l.act:
    m1 = get(n + "a1", "m1", 1024)[:M]; show("a1", m1, gelu(x @ l.W1.T + l.mouse_bias(cm, start).repeat(S1, 0))); m2 = get(n + "a2", "m2", 1024)[:M]; show("a2", m2, m1 @ l.W2.T + l.b2)
    y = (ln(m2, 1e-5) * l.S3) @ l.W3.T + l.b3; c, s = [b.repeat(S1, 0)[:, None] for b in rope_a(np.arange(start, start + 3))]; R = lambda b: rot(rms(b.reshape(M, 16, 64)), c, s).reshape(M, 1024)
    q, k, v = keys(n + "a3", "mq", 1024)[:M], keys(n + "a3", n + "mk", 1024), keys(n + "a3", n + "mv", 1024); show("a3 q", q, R(y[:, :1024])); show("a3 k", rows(k, now), R(y[:, 1024:2048])); show("a3 v", rows(v, now), y[:, 2048:])
    T = lambda b: b.reshape(-1, S1, 16, 64).transpose(1, 2, 0, 3); a = get(n + "fattn", "ma", 1024)[:M]
    show("frames", a, soft(T(q), T(np.concatenate([rows(k, j) for j in seg])), T(np.concatenate([rows(v, j) for j in seg]))).transpose(2, 0, 1, 3).reshape(M, 1024))
    xo = get(n + "a4", "x", D)[:M]; show("a4", xo, x + a @ l.W4.T); x = xo; kk, kv = l.keyboard_kv(ck, np.arange(max(0, start - 3), start + 3)); q = get(n + "a5", "mq", 1024)[:M]; show("a5", q, R(x @ l.W5.T)); q = q.reshape(M, 16, 64)
    a = get(n + "kattn", "ma", 1024)[:M]; show("keyboard", a, U(soft(q.transpose(1, 0, 2), H(kk, 16), H(kv, 16)))); xo = get(n + "a6", "x", D)[:M]; show("a6", xo, x + a @ l.W6.T); x = xo
h = get(n + "up", "h", FF)[:M]; show("up", h, gelu((ln(x) * pp["S2"]) @ l.Wup.T + pp["b2"])); xo = get(n + "dn", "x", D)[:M]; show("down", xo, x + pp["g2"] * (h @ l.Wdn.T + l.bdn)); show(" down alone", xo - x, pp["g2"] * (h @ l.Wdn.T + l.bdn))
