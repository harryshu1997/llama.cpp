"""GQDIR=.. HESS=.. mlp8_err.py LAYER (needs GQDIR/m8_LL.pt and m4_LL.pt: mlp4_export.py round): error of the feed-forward output (no residual) on the rows of the layer export, numpy models of the kernels:
two 8-bit kernels (row ranges, fp16 hidden values), and the fused kernel (fixed ranges, u8 hidden values, table) with 8 / 4-bit up and down weights."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_export as me, mlp4_export as m4, lin8_export as l8
from model_export import M
i = int(sys.argv[1]); GQ = os.environ["GQDIR"]; L = "%02d." % i; err = m4.err; gelu = m4.gelu; inp = torch.load(GQ + "/inp_0005.pt", mmap=True)
S = {b: m4.Source(i, b) for b in (8, 4) if os.path.exists(f"{GQ}/m{b}_{i:02d}.pt")}; s = S[8]; l = s.l; e = l.mod + me.EMB[1][1]; shift, scale, gate = e[3], 1 + e[4], e[5]
X = inp[1, L + "ffn.0"].double().numpy(); x = m4.f16((X - shift) / scale)[np.arange(M) % len(X)]; x[1::5] *= 1.5
n1 = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.astype(np.float64).var(-1, keepdims=True) + 1e-6); h0 = gelu((n1 * scale + shift) @ l.Wup.T + l.bup); y0 = gate * (h0 @ l.Wdn.T + l.bdn)
def fused(bu, bd):
    a, b = S[bu], S[bd]; m, o = b.m, b.m["o"].numpy(); Wu, Wd = l.Wup.astype(np.float64), l.Wdn.astype(np.float64)
    return m4.Mlp4(a.qu[o], a.su[o], m["q"].numpy(), m["s"].double().numpy(), a.f, a.si, m["T"], m["so"], scale, a.mu[1] - shift, (Wu @ a.mu[1] + l.bup)[o], a.mg[1][o], Wd @ a.mg[1] + l.bdn, gate, m["var"].double().numpy(), 8).run(n1)
for bu, bd in ((8, 8), (8, 4), (4, 8), (4, 4)):
    if bu in S and bd in S: print(f"layer {i} fused, up {bu} bit, down {bd} bit: {err(fused(bu, bd), y0):.4f}", flush=True)
z = torch.load(f"{GQ}/gq_{i % 3}.pt", mmap=True); nu, nd = L + "ffn.0", L + "ffn.2"; F = z["f", nu].double().numpy(); p = l.step(1)
up = l8.Lin8(l.Wup / F, z[nu].double().numpy(), None, (z["mu", 1, nu].double().numpy() - shift) * F, (X - shift) * F, 1, bias=l.bup + l.Wup @ shift)
X2 = inp[1, nd].double().numpy(); dn = l8.Lin8(l.Wdn, z[nd].double().numpy(), z.get(("pl", nd)), z["mu", 1, nd].double().numpy(), m4.f16(X2), 9, gate=p["g2"], bias=l.bdn)
h8 = gelu(up.run(n1 * scale * F)); print(f"layer {i} two 8-bit kernels: up {err(h8, h0):.4f}, down on exact hidden values {err(dn.run(h0), y0):.4f}, both {err(dn.run(h8), y0):.4f}; gate equal {np.allclose(p['g2'], gate)}")
