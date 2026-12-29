"""Linear maps for Matrix-Game 2.0's short history pass (WM_HIST=short, README step 32): the pass is computed up to the keys and values of layer N; those of every
layer behind it are predicted from what goes into layer N's q, k, v. Fitted by ridge regression on runs of the official code (CPU, fp32).
  hist_fit.py sum N COND.pt SUM.pt [BLOCKS]    one scene (COND.pt of res16_real.py cond): X'X, X'Y over all blocks; about 75 s per block and 14 GB
  hist_fit.py solve FIT.pt SUM.pt..            FIT.pt for FIT= of model_export.py
  hist_fit.py test FIT.pt SUM.pt               relative error by layer on a scene, the constant part taken off"""
import os, sys, torch
what, a = sys.argv[1], sys.argv[2:]
if what == "sum":
    N, cond, out, nb = int(a[0]), torch.load(a[1]), os.path.abspath(a[2]), int(a[3]) if len(a) > 3 else 3
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "res16_real.py")).read(); sys.argv = ["res16_real.py", "free", "ref", str(nb)]
    exec(compile(src[:src.index("def patch(i, b):")], "res16_real.py", "exec"))  # the official model as g, its pipeline as pipe
    calls = [0]; now = {}; A = torch.zeros(1537, 1537, dtype=torch.float64); C = {l: torch.zeros(1537, 3072, dtype=torch.float64) for l in range(N + 1, 30)}; S = {l: torch.zeros(2, 3072, dtype=torch.float64) for l in C}
    keep = lambda n: lambda m, i, o: now.__setitem__(n, o[0].flatten(1).double()) if calls[0] % 4 == 3 else None
    g.model.blocks[N].self_attn.register_forward_pre_hook(lambda m, i: now.__setitem__("x", torch.cat([i[0][0], torch.ones(2640, 1)], 1).double()) if calls[0] % 4 == 3 else None)
    for l in C: s = g.model.blocks[l].self_attn; s.norm_k.register_forward_hook(keep(("k", l))); s.v.register_forward_hook(keep(("v", l)))  # keys before the rotary embedding
    def count(m, i, o):
        if calls[0] % 4 == 3:  # the history pass
            x = now["x"]; A.add_(x.T @ x)
            for l in C: y = torch.cat([now["k", l], now["v", l]], 1); C[l] += x.T @ y; S[l] += torch.stack([y.sum(0), (y * y).sum(0)])
        calls[0] += 1; print("pass", calls[0], "of", 4 * nb, flush=True)
    g.model.head.register_forward_hook(count); torch.manual_seed(0)
    with torch.no_grad(): pipe.inference(noise=torch.randn(1, 16, 3 * nb, 44, 80), conditional_dict=cond, return_latents=True, mode="universal")
    torch.save(dict(n=N, a=A, c=C, s=S), out)
elif what == "solve":
    D = [torch.load(f) for f in a[1:]]; A = sum(d["a"] for d in D); R = 3e-3 * A.diagonal()[:-1].mean() * torch.eye(1537, dtype=torch.float64); R[-1, -1] = 0; F = torch.linalg.cholesky(A + R)
    torch.save(dict(n=D[0]["n"], w={l: torch.cholesky_solve(sum(d["c"][l] for d in D), F).float() for l in D[0]["c"]}), a[0])
else:
    W, d = torch.load(a[0]), torch.load(a[1]); m = d["a"][-1, -1]
    for l, w in W["w"].items():
        w = w.double(); e = d["s"][l][1] - 2 * (w * d["c"][l]).sum(0) + (w * (d["a"] @ w)).sum(0); v = d["s"][l][1] - d["s"][l][0] ** 2 / m
        print("layer %d: keys %.2f, values %.2f" % (l, (e[:1536].sum() / v[:1536].sum()) ** .5, (e[1536:].sum() / v[1536:].sum()) ** .5))
