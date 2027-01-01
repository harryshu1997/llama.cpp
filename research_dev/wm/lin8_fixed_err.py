"""GQDIR=.. lin8_fixed_err.py LAYER ..: what one input range for all rows costs in the 8-bit linear layers (numpy model of wm-lin8.h, real rows of scene 0005, pass 1).
Error of each op's output against the exact one, with a range per row (the kernel of step 38) and with the fixed step of lin8_export.step_in (what the 4-bit form uses)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_export as me, lin8_export as l8
from model_export import Layer, gelu, M, D
GQ = os.environ["GQDIR"]; err = l8.err; f16 = lambda a: np.asarray(a, np.float16); inp = torch.load(f"{GQ}/inp_0005.pt", mmap=True)
class Fix(l8.Lin8):
    def __init__(s, *a, si, **kw): s.si = si; super().__init__(*a, **kw)
    def quant(s, v): return np.clip(np.rint(v / (4 * s.si)), -128, 127).astype(np.int64)[None], np.full((1, len(v)), 4 * s.si * 127)
t = Fix.__new__(Fix); t.si = .5; u, r = t.quant(np.array([[1., -300., 2.9]])); assert u.tolist() == [[[0, -128, 1]]] and r[0, 0] == 254  # steps of 4 si = 2, clipped at -128
ln = lambda x: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)
def main(layers):
  for i in layers:
      L = "%02d." % i; z = torch.load(f"{GQ}/gq_{i % 3}.pt", mmap=True); l = Layer(i); p = l.step(1); G = lambda n: me.g(f"blocks.{i}.{n}"); e = l.mod + me.EMB[1][1]; c, s = me.rope(3)
      def two(nm, fin, exact, rows, *a, **kw):  # -> error per output with row ranges, with the fixed step; share of clipped inputs
          si = l8.step_in(GQ, i, nm[3:]); r = l8.Lin8(*a, **kw); f = Fix(*a, si=si, like=r, **kw); y0 = fin(exact); v = f.R(rows); clip = float((np.abs(v / (4 * si)) > 127.5).mean()); own = np.abs(v).max(-1) / (4 * si * 127)
          return [(err(a8, a0), err(af, a0)) for a0, a8, af in zip(y0, fin(r.run(rows)), fin(f.run(rows)))], clip, (float(np.median(own)), float(own.min()), float(own.max())), float((f.col.astype(np.float64) * 4 * si * 127 / 64).min())
      def show(op, names, res):
          er, clip, own, cmin = res; print(f"layer {i} {op}: " + ", ".join(f"{n} {a:.4f} -> {b:.4f}" for n, (a, b) in zip(names, er)) + f"; rows use {own[0]:.2f} of the fixed range (least {own[1]:.2f}, most {own[2]:.2f}), clipped {clip:.1e}; smallest column factor x range {cmin:.1e}", flush=True)
      nm = L + "self_attn.q"; F = z["f", nm].double().numpy(); X = inp[1, nm].double().numpy(); S, sh = p["S1"], e[0]; W = np.concatenate([G(f"self_attn.{k}.weight") for k in "qkv"]); wb = np.concatenate([G(f"self_attn.{k}.bias") for k in "qkv"])
      gate = np.concatenate([G("self_attn.norm_q.weight"), G("self_attn.norm_k.weight"), np.ones(D)]); Q = np.concatenate([z[L + f"self_attn.{k}"].double().numpy() for k in "qkv"]); n1 = ln(f16((X - sh) / S)[np.arange(M) % len(X)].astype(np.float64)) * S
      fin = lambda a: [a] + [me.rot(me.rms(b, u).reshape(M, 12, 128), c[:, None], s[:, None]).reshape(M, D) for b, u in ((a[:, :D], l.uq), (a[:, D:2 * D], l.uk))] + [a[:, 2 * D:]]
      show("q k v", ["before the norm", "q", "k", "v"], two(nm, fin, (n1 @ W.T + wb + W @ sh) * gate, n1 * F, W / F, Q, None, (z["mu", 1, nm].double().numpy() - sh) * F, (X - sh) * F, 1, gate=gate, bias=wb + W @ sh))
      nm = L + "cross_attn.q"; F = z["f", nm].double().numpy(); X = inp[1, nm].double().numpy(); S, sh, gate, wb, W = l.Sx, G("norm3.bias"), G("cross_attn.norm_q.weight"), G("cross_attn.q.bias"), G("cross_attn.q.weight"); n1 = ln(f16((X - sh) / S)[np.arange(M) % len(X)].astype(np.float64)) * S
      show("cross q", ["before the norm", "q"], two(nm, lambda a: [a, me.rms(a, l.ux)], (n1 @ W.T + wb + W @ sh) * gate, n1 * F, W / F, z[nm].double().numpy(), None, (z["mu", 1, nm].double().numpy() - sh) * F, (X - sh) * F, 1, gate=gate, bias=wb + W @ sh))
      nm = L + "cross_attn.o"; X = inp[1, nm].double().numpy(); x = f16(X)[np.arange(M) % len(X)].astype(np.float64); W = l.Wxo
      show("cross o", ["out"], two(nm, lambda a: [a], x @ W.T + l.bxo, x, W, z[nm].double().numpy(), None, z["mu", 1, nm].double().numpy(), f16(X), 1, bias=l.bxo))
      nm = L + "ffn.0"; F = z["f", nm].double().numpy(); X = inp[1, nm].double().numpy(); S = p["S2"]; W = l.Wup; n1 = ln(f16((X - e[3]) / S)[np.arange(M) % len(X)].astype(np.float64)) * S
      show("up", ["before GELU", "after"], two(nm, lambda a: [a, gelu(a)], n1 @ W.T + l.bup + W @ e[3], n1 * F, W / F, z[nm].double().numpy(), None, (z["mu", 1, nm].double().numpy() - e[3]) * F, (X - e[3]) * F, 1, bias=l.bup + W @ e[3]))
if __name__ == "__main__": main(map(int, sys.argv[1:]))
