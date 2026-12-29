"""Matrix-Game 2.0, real weights and a real picture, on the CPU: what does a coarser residual do?

  real.py cond                 picture -> cond.pt (VAE + CLIP), once
  real.py forced  BLOCKS       reference run in f32; beside it, on the reference's inputs and caches, one shadow residual
                               stream per variant through all 30 layers: error by layer and of the model's output
  real.py free V  BLOCKS       a run of its own in variant V: latents to lat_V.pt (errors feed into the next steps)
Variants: residual / everything else.  ref f32/f32; r16 fp16/f32; rbf bf16/f32; p32 f32/fp16 (the phone now); p16 fp16/fp16; bfa bf16/bf16 (what the official code runs in, weights apart).
w16 / s16: p16 with 7 block products instead of 8 in all linear layers (Winograd / Strassen form), wf / sf: in the feed-forward only, qf / tf: sf with every
final sum rounded / with neighbouring tiles of rows as halves too (VS=p16,sf picks the variants of "forced"); real.py test = self-check of that product.
OPS=1 with "forced": error of every feed-forward product alone, to ops.pt.
"everything else fp16" = inputs and outputs of all linear layers of the block, weights fp16 in all variants.
"""
import os, sys, types, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("T", "16")))
REPO = "/mnt/data_h16t/zs89458/wm-a6000/src/Matrix-Game/Matrix-Game-2"; CK = "/mnt/data_h16t/zs89458/wm-a6000/models/Matrix-Game-2.0"
TAG = os.environ.get("TAG", ""); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(REPO); sys.path.insert(0, REPO); sys.dont_write_bytecode = True
def fa(q, k, v, *a, **kw):  # flash_attn: [B, L, heads, C]
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
stub = types.ModuleType("flash_attn"); stub.flash_attn_func = fa; import importlib.machinery; stub.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None); sys.modules["flash_attn"] = stub
torch.cuda.current_device = lambda: "cpu"
import wan.modules.causal_model as cm, wan.modules.model as mm, wan.modules.attention as at, wan.modules.action_module as am
at_new = lambda q, k, v, *a, **kw: fa(q, k, v)
for m in (cm, mm, at, am):
    for n in ("attention", "flash_attention", "flash_attn_func"):
        if hasattr(m, n): setattr(m, n, at_new)
from omegaconf import OmegaConf
cfg = OmegaConf.load("configs/inference_yaml/inference_universal.yaml")
what = sys.argv[1]
if what == "cond":
    from PIL import Image
    from torchvision.transforms import v2
    from wan.vae.wanx_vae import get_wanx_vae_wrapper
    from utils.conditions import Bench_actions_universal
    import wan.vae.wanx_vae_src.clip as vc, wan.vae.wanx_vae_src.attention as va
    for m in (vc, va):
        for n in ("attention", "flash_attention"):
            if hasattr(m, n): setattr(m, n, at_new)
    nf = 9; torch.manual_seed(0)
    img = Image.open("demo_images/universal/%s.png" % os.environ.get("IMG", "0000") + "").convert("RGB"); w, h = img.size; th, tw = 352, 640
    nw, nh = (w, int(w * th / tw)) if h / w > th / tw else (int(h * tw / th), h)
    img = img.crop(((w - nw) / 2, (h - nh) / 2, (w + nw) / 2, (h + nh) / 2))
    x = v2.Compose([v2.Resize(size=(352, 640), antialias=True), v2.ToTensor(), v2.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])(img)[None, :, None].float()
    vae = get_wanx_vae_wrapper(CK, torch.float32); vae.requires_grad_(False); vae.eval()
    with torch.no_grad():
        c = vae.encode(torch.cat([x, torch.zeros_like(x).repeat(1, 1, 4 * (nf - 1), 1, 1)], 2), device="cpu", tiled=True, tile_size=[44, 80], tile_stride=[23, 38])
        mask = torch.ones_like(c); mask[:, :, 1:] = 0; ctx = vae.clip.encode_video(x)
    a = Bench_actions_universal((nf - 1) * 4 + 1)
    torch.save(dict(cond_concat=torch.cat([mask[:, :4], c], 1).float(), visual_context=ctx.float(), mouse_cond=a["mouse_condition"][None].float().cpu(),
                    keyboard_cond=a["keyboard_condition"][None].float().cpu()), HERE + "/cond%s.pt" % TAG)
    print("cond ok", c.shape, ctx.shape); sys.exit()

H = lambda t: t.to(torch.float16).to(torch.float32)
B = lambda t: t.to(torch.bfloat16).to(torch.float32)
# one level of a 7-product matrix multiply, rounded as the phone would: the sums of the inputs and of the weights stored in fp16, each
# product rounded once by the matrix unit, the final sums made in wider numbers and rounded once. form "w" Winograd, "s" Strassen
# form "q": "s" with every one of the final sums rounded to fp16; "t": "q" with neighbouring tiles of 32 rows as the two halves (short last tile: zeros)
def lin7(x, W, form, h, perm=None):
    if form == "t":
        L = x.shape[-2]; n = -(-L // 64) * 2; y = F.pad(x, (0, 0, 0, n * 32 - L)).unflatten(-2, (n // 2, 2, 32)).transpose(-4, -3).flatten(-4, -2)
        return lin7(y, W, "q", h).unflatten(-2, (2, n // 2, 32)).transpose(-4, -3).flatten(-4, -2)[..., :L, :]
    if perm is not None: x, W = x[..., perm], W[:, perm]
    M, K, N = x.shape[-2] // 2, W.shape[1] // 2, W.shape[0] // 2; mul = lambda a, b: h(a @ b.T)
    A11, A12, A21, A22 = x[..., :M, :K], x[..., :M, K:], x[..., M:, :K], x[..., M:, K:]
    B11, B21, B12, B22 = W[:N, :K], W[:N, K:], W[N:, :K], W[N:, K:]  # W is [N, K]: B = W^T
    if form == "w":
        P1, P2 = mul(A11, B11), mul(A12, B21); P3 = mul(h(A12 - A21 - A22 + A11), B22); P4 = mul(A22, h(B22 - B12 + B11 - B21))
        P5, P6, P7 = mul(h(A21 + A22), h(B12 - B11)), mul(h(A21 + A22 - A11), h(B22 - B12 + B11)), mul(h(A11 - A21), h(B22 - B12))
        U = P1 + P6; C = (P1 + P2, U + P5 + P3, U + P7 - P4, U + P7 + P5)
    else:
        M1, M2, M3, M4 = mul(h(A11 + A22), h(B11 + B22)), mul(h(A21 + A22), B11), mul(A11, h(B12 - B22)), mul(A22, h(B21 - B11))
        M5, M6, M7 = mul(h(A11 + A12), B22), mul(h(A21 - A11), h(B11 + B12)), mul(h(A12 - A22), h(B21 + B22))
        r = h if form == "q" else lambda t: t
        C = (r(r(r(M1 + M4) - M5) + M7), M3 + M5, M2 + M4, r(r(r(M1 - M2) + M3) + M6))
    return torch.cat([torch.cat([C[0], C[1]], -1), torch.cat([C[2], C[3]], -1)], -2)
if what == "test":
    a, w = torch.randn(1, 64, 96, dtype=torch.float64), torch.randn(128, 96, dtype=torch.float64); y = a @ w.T
    for f in "wsqt": print(f, "no rounding", float((lin7(a, w, f, lambda t: t) - y).norm() / y.norm()), " rounded", float((lin7(H(a.float()), H(w.float()), f, H) - y).norm() / y.norm()), " one product", float((H(H(a.float()) @ H(w.float()).T) - y).norm() / y.norm()))
    sys.exit()
VAR = dict(ref=(None, False), r16=(H, False), rbf=(B, False), p32=(None, True), p16=(H, True), bfa=(B, B), w16=(H, "w"), s16=(H, "s"), wf=(H, "wf"), sf=(H, "sf"), qf=(H, "qf"), tf=(H, "tf"))
ops16 = [False]; OPS = [] if os.environ.get('OPS') else None
def step(b, x, v, kw):
    """one layer of variant v: the block's forward with the residual rounded after every add"""
    R, ops16[0] = VAR[v]; R = R or (lambda t: t)
    e, gs = kw["e"], kw["grid_sizes"]; nfr, fl = e.shape[1], x.shape[1] // e.shape[1]
    e = (b.modulation.unsqueeze(1) + e).chunk(6, dim=2); un = lambda t: t.unflatten(1, (nfr, fl))
    y = b.self_attn((un(b.norm1(x)) * (1 + e[1]) + e[0]).flatten(1, 2), kw["seq_lens"], gs, kw["freqs"], kw["block_mask"], kw["kv_cache"], kw["current_start"], kw["cache_start"])
    x = R(x + (un(y) * e[2]).flatten(1, 2)); mid = x
    x = R(x + b.cross_attn(b.norm3(x), kw["context"], crossattn_cache=kw["crossattn_cache"]))
    if b.action_model is not None:  # two adds inside, rounded once here
        ops, ops16[0] = ops16[0], False
        x = R(b.action_model(x, gs[0], gs[1], gs[2], kw["mouse_cond"], kw["keyboard_cond"], kw["block_mask_mouse"], kw["block_mask_keyboard"], is_causal=True,
              kv_cache_mouse=kw["kv_cache_mouse"], kv_cache_keyboard=kw["kv_cache_keyboard"], start_frame=kw["current_start"] // fl,
              use_rope_keyboard=kw["use_rope_keyboard"], num_frame_per_block=kw["num_frame_per_block"]))
        ops16[0] = ops
    y = b.ffn((un(b.norm2(x)) * (1 + e[4]) + e[3]).flatten(1, 2))
    x = R(x + (un(y) * e[5]).flatten(1, 2)); ops16[0] = False
    return x

from utils.wan_wrapper import WanDiffusionWrapper
from pipeline import CausalInferencePipeline
from safetensors.torch import load_file
g = WanDiffusionWrapper(**cfg.model_kwargs, is_causal=True); g.load_state_dict(load_file(CK + "/base_distilled_model/base_distill.safetensors"))
g = g.to(torch.float32).eval().requires_grad_(False)
for b in g.model.blocks:
    for m in (b.self_attn, b.cross_attn, b.ffn):
        for l in m.modules():
            if isinstance(l, torch.nn.Linear):
                l.weight.data = H(l.weight.data)
                l.register_forward_pre_hook(lambda l, a: ((ops16[0] if callable(ops16[0]) else H)(a[0]),) if ops16[0] else None)
                l.register_forward_hook(lambda l, a, o: (ops16[0] if callable(ops16[0]) else H)(o) if ops16[0] else None)
                l.is_ffn = m is b.ffn; l.name = '%02d.%s' % (list(g.model.blocks).index(b), 'up' if l.weight.shape[0] > l.weight.shape[1] else 'down')
                def f7(x, l=l, plain=l.forward):
                    f = ops16[0]
                    if OPS is not None and not f and l.is_ffn and npass[0] in SHADOW:
                        y, w = plain(x) - (0 if l.bias is None else l.bias), l.weight; X = H(x)
                        OPS.append((npass[0], l.name, float(x.abs().max()), *[err(z, y) for z in (H(X @ w.T), *(H(lin7(X, w, k, H)) for k in "swqt"))]))
                        return y if l.bias is None else y + l.bias
                    if not isinstance(f, str) or (f[1:] == "f" and not l.is_ffn) or x.shape[-2] % 2 or x.shape[-2] < 64: return plain(x)
                    y = lin7(x, l.weight, f[0], H); return y if l.bias is None else y + l.bias
                l.forward = f7
pipe = CausalInferencePipeline(cfg, device="cpu", generator=g, vae_decoder=lambda x, *c: (x.float()[:, :1, :1], list(c)))
nb = int(sys.argv[-1]); mode = sys.argv[2] if what == "free" else None; state = {}; stats = []; t0 = time.time(); npass = [0]
vs = os.environ.get("VS", "r16,rbf,p32,p16").split(",")
def err(a, r): return float((a - r).double().norm() / r.double().norm())
def patch(i, b):
    def fwd(x, **kw):
        kw.setdefault("cache_start", None)
        if what == "free":
            if i == 0 and VAR[mode][0]: x = VAR[mode][0](x)
            y = step(b, x, mode, kw)
            if os.environ.get("CAP") and npass[0] == int(os.environ["CAP"]):  # everything layer i read and wrote in this pass, for model_check.py
                c = lambda d: {n: t.clone() for n, t in d.items() if torch.is_tensor(t)}
                torch.save(dict(x=x, y=y, e=kw["e"], start=kw["current_start"], kv=c(kw["kv_cache"]), cross=c(kw["crossattn_cache"]), mouse=c(kw["kv_cache_mouse"]),
                                keyboard=c(kw["kv_cache_keyboard"])), "%s/cap%s_%02d.pt" % (HERE, TAG, i))
            return y
        go = npass[0] in SHADOW
        if go:
            for v in vs:
                if i == 0: state[v] = (VAR[v][0] or (lambda t: t))(x)
                state[v] = step(b, state[v], v, kw)
        y = step(b, x, "ref", kw)
        rms = y.pow(2).mean(-1).sqrt()
        stats.append((npass[0], i, float(y.abs().max()), float(rms.median()), float(rms.max()), *[err(state[v], y) if go else 0 for v in vs]))
        return y
    b.forward = fwd
for i, b in enumerate(g.model.blocks): patch(i, b)
SHADOW = {4 * nb - 4, 4 * nb - 3, 4 * nb - 2, 4 * nb - 1} | {2}
hf = g.model.head.forward
def head(x, e):
    y = hf(x, e)
    if what == "forced" and npass[0] in SHADOW: print("pass", npass[0], "output error", {v: "%.2e" % err(hf(state[v], e), y) for v in vs}, flush=True)
    print("pass", npass[0], "done %.0f s" % (time.time() - t0), flush=True); npass[0] += 1
    return y
g.model.head.forward = head
c = torch.load(HERE + "/cond%s.pt" % TAG); torch.manual_seed(0); noise = torch.randn(1, 16, 3 * nb, 44, 80)
with torch.no_grad(): lat = pipe.inference(noise=noise, conditional_dict=c, return_latents=True, mode="universal")
torch.save(lat, f"{HERE}/lat{TAG}_{mode or 'forced'}.pt")
if OPS: torch.save(OPS, HERE + "/ops%s.pt" % TAG)
if stats:
    torch.save(stats, HERE + "/stats%s.pt" % TAG); print("largest |residual| over all passes", max(s[2] for s in stats))
    print("layer | max | median rms | " + " | ".join(vs) + "   (last pass with t = 333 of the last block)")
    for s in [s for s in stats if s[0] == 4 * nb - 2]: print(s[1], "| %.1f | %.2f |" % (s[2], s[3]), " | ".join("%.2e" % q for q in s[5:]))
