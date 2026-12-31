"""Weights and tables of the 8-bit linear layers of Matrix-Game 2.0, for lin8_model.py. Runs beside res16_real.py and its cond_SCENE.pt files (server CPU).
  lin8_calib.py                       self-check
  lin8_calib.py stats OUT.pt SCENE..  second moments of the inputs of every linear layer over a fp32 run (2 blocks a scene) and their channel means in every kind of pass
  lin8_calib.py inputs SCENE          inp_SCENE.pt: 128 real input rows per layer of the passes 1 and 2 (they set the shifts)
  lin8_calib.py ranges OUT.pt SCENE..  for fixed ranges (4-bit kernels), after round, over a fp32 run (2 blocks a scene), by kind of pass: ("hid", pass, "LL.ffn.0") the largest value of every hidden unit
                                      before the activation; ("in", pass, name) largest and histogram (bins of 1/64) of the mixed inputs of q, cross q, cross o, ffn.0. mlp4_export.py wants rng_a.pt, rng_b.pt
  lin8_calib.py round PART/OF STATS.pt ..   gq_PART.pt for the layers with number % OF = PART: "LL.name" rounded weights (mixed basis), "f" channel scales, "mu" means, "pl" order of the
                                      hidden units. lin8_model.py wants OF = 3
Weights are rounded with GPTQ (Frantar et al. 2022), one scale per output. The inputs are mixed by Hadamard steps before their rounding, so that no channel sets the range alone."""
import os, sys, time, torch
torch.set_grad_enabled(False); HERE = os.path.dirname(os.path.abspath(__file__)); CK = "/mnt/data_h16t/zs89458/wm-a6000/models/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors"
SCALED = ("self_attn.q", "cross_attn.q", "ffn.0")  # layers behind a LayerNorm: the channel scales fold into its scale and cost nothing

def had(x, g):  # Hadamard steps across groups of g tiles of 32 channels, orthogonal
    n = x.shape[-1]; s = x.shape; t = x.reshape(-1, n // 32 // g, g, 32); d = 1
    while d < g: t = t.reshape(-1, n // 32 // g, g // d // 2, 2, d, 32); t = torch.stack([t[:, :, :, 0] + t[:, :, :, 1], t[:, :, :, 0] - t[:, :, :, 1]], 3); d *= 2; t = t.reshape(-1, n // 32 // g, g, 32)
    return t.reshape(s) * g ** -.5

def place(e, g):  # order in which every group that is mixed holds about the same energy (sorted, dealt out like a snake)
    n = len(e); o = e.argsort(descending=True).reshape(g, n // g); o[1::2] = o[1::2].flip(1); return o.T.reshape(n // 32 // g, 32, g).permute(0, 2, 1).reshape(-1)

def rot(x, q=None):  # 48 tiles: groups of 16; hidden units: 280 tiles and 8 of zeros in the order q, groups of 32
    return had(x, 16) if x.shape[-1] == 1536 else had(torch.cat([x, x.new_zeros(*x.shape[:-1], 256)], -1)[..., q], 32)

def scales(H, Ws):  # channel scales after which the rounding error of the inputs, equal in all channels after the mixing, does the least harm in the outputs of Ws
    sd = H.diagonal().clamp(min=0).sqrt(); a2 = sum(W.double().pow(2).sum(0) / ((W.double() @ H) * W.double()).sum() for W in Ws); f = (a2.sqrt() / sd.clamp(min=1e-2 * sd.max())).sqrt()
    return (f * (sd.pow(2).sum() / (sd * f).pow(2).sum()).sqrt()).to(torch.float16).float()

def gptq(W, H, damp=.01, B=128):  # W [N, K], H [K, K] -> W rounded to multiples of its scale per output
    s = W.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127; p = H.diag().argsort(descending=True); W = W[:, p].clone().double(); H = H[p][:, p].double(); K = W.shape[1]
    H = H + torch.eye(K, dtype=H.dtype) * H.diag().mean() * damp; U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True); Q = torch.zeros_like(W)
    for a in range(0, K, B):
        b = min(a + B, K); D = torch.zeros_like(W[:, a:b])
        for i in range(a, b):
            q = (W[:, i:i + 1] / s).round().clamp(-127, 127) * s; e = (W[:, i:i + 1] - q) / U[i, i]; Q[:, i:i + 1] = q; D[:, i - a:i - a + 1] = e; W[:, i:b] -= e @ U[i:i + 1, i:b]
        W[:, b:] -= D @ U[a:b, b:]
    R = torch.zeros_like(Q); R[:, p] = Q; return R.float()

def check():
    torch.manual_seed(0); e = torch.rand(9216); q = place(e, 32); assert sorted(q.tolist()) == list(range(9216)); z = e[q].reshape(9, 32, 32).sum(1); assert z.max() / z.min() < 1.05
    for n in (8960, 1536): x, y = torch.randn(5, n), torch.randn(7, n); assert torch.allclose(rot(x, q) @ rot(y, q).T, x @ y.T, atol=1e-3)
    c = torch.ones(1536); c[7] = 30; x = torch.randn(3000, 1536) * c; W = torch.randn(64, 1536) / c; f = scales((x.T @ x).double(), [W])
    def rnd(x): lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True); s = (hi - lo) / 255; return ((x - lo) / s).round() * s + lo
    a, b, d = [float((rnd(X) @ V.T - x @ W.T).norm() / (x @ W.T).norm()) for X, V in ((x, W), (rot(x), rot(W)), (rot(x * f), rot(W / f)))]; print("one wide channel, inputs in 8 bit: plain %.1e, mixed %.1e, scales too %.1e" % (a, b, d)); assert d < .8 * b < .8 * a
    x = torch.randn(4000, 256) @ torch.randn(256, 256) * torch.linspace(.1, 3, 256) + 1; W = torch.randn(64, 256); t = x[2000:]; e = lambda Q: float(((Q - W) @ t.T).norm() / (W @ t.T).norm()); s = W.abs().amax(1, keepdim=True) / 127
    a, b = e((W / s).round() * s), e(gptq(W, x[:2000].T @ x[:2000])); print("weights in 8 bit: plain %.1e, gptq %.1e" % (a, b)); assert b < .7 * a

def model(scene, blocks):  # res16_real.py up to where it makes its noise: its names, and the rest of its source
    os.environ.update(TAG="_" + scene, AT="99"); s = open(HERE + "/res16_real.py").read(); i = s.index('c = torch.load(HERE + "/cond%s.pt"'); sys.argv = ["x", "forced", str(blocks)]; G = {"__file__": HERE + "/res16_real.py", "__name__": "real"}
    exec(compile(s[:i], "res16_real.py", "exec"), G); L = [l for b in G["g"].model.blocks for m in (b.self_attn, b.cross_attn, b.ffn) for l in m.modules() if isinstance(l, torch.nn.Linear)]; return G, L, s[i:]

def stats(out, scenes):
    out = os.path.abspath(out)  # res16_real.py changes the folder
    G, L, _ = model(scenes[0], 2); n = G["npass"]; H, MU = {}, {}
    def add(l, a):
        x = a[0].reshape(-1, a[0].shape[-1])
        if x.shape[0] < 880: return
        if l.name not in H: H[l.name] = torch.zeros(x.shape[1], x.shape[1])
        H[l.name].addmm_(x.T, x); m = MU.setdefault((n[0] % 4, l.name), [0, 0]); m[0] = m[0] + x.sum(0).double(); m[1] += x.shape[0]
    for l in L:
        if l.name.split(".", 1)[1] in ("self_attn.q", "cross_attn.q", "cross_attn.o", "ffn.0", "ffn.2"): l.register_forward_pre_hook(add)  # k, v: as q
    for sc in scenes: n[0] = 0; torch.manual_seed(int(sc)); G["pipe"].inference(noise=torch.randn(1, 16, 6, 44, 80), conditional_dict=torch.load(HERE + f"/cond_{sc}.pt"), return_latents=True, mode="universal"); print("scene", sc, flush=True)
    torch.save(dict(H=H, MU=MU), out)

def inputs(scene):
    G, L, rest = model(scene, 1); n = G["npass"]; C = {}
    def f(l, a):
        x = a[0].reshape(-1, a[0].shape[-1])
        if x.shape[0] >= 880 and n[0] in (1, 2): C[n[0], l.name] = x[torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(n[0]))[:128]].half()
        if n[0] > 2: torch.save(C, HERE + f"/inp_{scene}.pt"); print("ok", len(C)); sys.stdout.flush(); os._exit(0)
    for l in L: l.register_forward_pre_hook(f)
    exec(compile(rest, "res16_real.py", "exec"), G)

def ranges(out, scenes):
    out = os.path.abspath(out); GQ = {k: v for p in range(3) for k, v in torch.load(f"{os.path.dirname(out)}/gq_{p}.pt", mmap=True).items() if isinstance(k, tuple)}; G, L, _ = model(scenes[0], 2); n = G["npass"]; R = {}
    def add(l, a, o):
        x = a[0].reshape(-1, a[0].shape[-1]); p = n[0] % 4
        if x.shape[0] < 880: return
        if l.name.endswith("ffn.0"): m = R.setdefault(("hid", p, l.name), [torch.full((o.shape[-1],), -9.)]); m[0] = torch.maximum(m[0], o.reshape(-1, o.shape[-1]).amax(0))
        v = rot((x - GQ["mu", p, l.name]) * GQ.get(("f", l.name), 1)).abs(); m = R.setdefault(("in", p, l.name), [0., torch.zeros(8192, dtype=torch.double)]); m[0] = max(m[0], float(v.max())); m[1] += torch.histc(v, 8192, 0, 128).double()
    for l in L:
        if l.name.split(".", 1)[1] in ("self_attn.q", "cross_attn.q", "cross_attn.o", "ffn.0"): l.register_forward_hook(add)
    for sc in scenes: n[0] = 0; torch.manual_seed(int(sc)); G["pipe"].inference(noise=torch.randn(1, 16, 6, 44, 80), conditional_dict=torch.load(HERE + f"/cond_{sc}.pt"), return_latents=True, mode="universal"); print("scene", sc, flush=True)
    torch.save(R, out)

def rounded(part, files):
    from safetensors import safe_open
    torch.set_num_threads(int(os.environ.get("T", "32"))); A = [torch.load(f, mmap=True) for f in files]; w = safe_open(CK, "pt"); K = {k.split("blocks.")[1][:-7]: k for k in w.keys() if "blocks." in k and k.endswith(".weight")}; O = {}; t0 = time.time(); part, of = map(int, part.split("/"))
    for n in A[0]["H"]:
        L, r = n.split(".", 1)
        if int(L) % of != part or r == "self_attn.o": continue  # self-attention o stays fp16
        H = sum(a["H"][n] for a in A).double()
        for p in range(4): S, k = [sum(a["MU"][p, n][j] for a in A) for j in (0, 1)]; H -= torch.outer(S, S) / k; O["mu", p, n] = (S / k).float()
        Ws = {q: w.get_tensor(K[f"{int(L)}.{q}"]).to(torch.float16).float() for q in (("self_attn.q", "self_attn.k", "self_attn.v") if r == "self_attn.q" else (r,))}; f = 1
        if r in SCALED: f = O["f", n] = scales(H, Ws.values()); H = H * f * f[:, None]
        H = H.float(); pl = None
        if r == "ffn.2": pl = O["pl", n] = place(torch.cat([H.diagonal(), H.new_zeros(256)]), 32)
        H = rot(rot(H, pl).T, pl)
        for q, W in Ws.items(): O[f"{L}.{q}"] = gptq(rot(W / f, pl), H); print(f"{L}.{q} {time.time() - t0:.0f} s", flush=True)
    torch.save(O, f"{HERE}/gq_{part}.pt")

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: check()
    elif a[0] == "stats": stats(a[1], a[2:])
    elif a[0] == "inputs": inputs(a[1])
    elif a[0] == "ranges": ranges(a[1], a[2:])
    elif a[0] == "round": rounded(a[1], a[2:])
    else: sys.exit(__doc__)
