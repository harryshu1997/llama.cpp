"""Matrix-Game 2.0, real weights and a real picture, on the CPU: what does a coarser residual do?

  real.py cond                 picture -> cond.pt (VAE + CLIP), once
  real.py forced  BLOCKS       reference run in f32; beside it, on the reference's inputs and caches, one shadow residual
                               stream per variant through all 30 layers: error by layer and of the model's output
  real.py free V  BLOCKS       a run of its own in variant V: latents to lat_V.pt (errors feed into the next steps)
Variants: residual / everything else.  ref f32/f32; r16 fp16/f32; rbf bf16/f32; p32 f32/fp16 (the phone now); p16 fp16/fp16; bfa bf16/bf16 (what the official code runs in, weights apart).
w16 / s16: p16 with 7 block products instead of 8 in all linear layers (Winograd / Strassen form), wf / sf: in the feed-forward only, qf / tf: sf with every
final sum rounded / with neighbouring tiles of rows as halves too (VS=p16,sf picks the variants of "forced"); real.py test = self-check of that product.
OPS=1 with "forced": error of every linear layer alone with every kind of 8-bit product, to ops.pt, and the largest input per channel, to calib.pt (needed by m, 1, 2, 4, p, q).
8-bit variants "8K~REGEX;K~REGEX": kind K (see q8, h = stay fp16) for the first pattern that matches a layer name "LL.self_attn.q" .. "LL.ffn.2"; "81~." = everything with the 32 widest channels
in fp16. AT = passes whose output error "forced" prints.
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
OPS = None
# 8-bit products of the matrix unit, simulated: weights s8 with one scale per output, inputs u8 with a scale and zero point per token ("s": symmetric), the sum exact, the result in fp16
def qw(W): s = W.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127; return (W / s).round() * s
def qa(x):
    lo, hi = x.amin(-1, keepdim=True).clamp(max=0), x.amax(-1, keepdim=True).clamp(min=0); s = (hi - lo).clamp(min=1e-12) / 255; z = (-lo / s).round()
    return (((x / s).round() + z).clamp(0, 255) - z) * s
def qs(x): s = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127; return (x / s).round() * s
def e4m3(x):  # 8-bit float, 1 + 3 bits of mantissa, every row scaled to the top of its range by a power of two
    k = 2 ** torch.floor(torch.log2(448 / x.abs().amax(-1, keepdim=True).clamp(min=1e-12))); y = x * k; st = 2 ** (torch.floor(torch.log2(y.abs().clamp(min=2 ** -6))) - 3)
    return (y / st).round().clamp(-15, 15) * st / k
CAL = torch.load(HERE + "/calib.pt") if os.path.exists(HERE + "/calib.pt") else None  # largest |input| of every channel, scene 0001
def split(c, extra):  # pieces per channel so that the largest piece is smallest, with at most `extra` more channels
    lo, hi = 0., float(c.max())
    for _ in range(40):
        t = (lo + hi) / 2; lo, hi = (lo, t) if t > 0 and float((c / t).ceil().clamp(min=1).sum()) - len(c) <= extra else (t, hi)
    return (c / hi).ceil().clamp(min=1)
def q8(x, l, k):
    """k: w = weights only; a, s = both; m = both, channels levelled first (the factor moves into the weights); 1 / 2 / 4 = a, but the 32 / 64 / 128 widest channels stay fp16; e = 8-bit float"""
    W = l.weight; c = getattr(l, "c8", {}); l.c8 = c
    if k not in c:
        if k == "m": f = (CAL[l.name].clamp(min=1e-6) / W.abs().amax(0).clamp(min=1e-6)).sqrt(); f = f / f.log().mean().exp(); c[k] = (qw(W * f), f)
        elif k in "pq": c[k] = (qw(W), split(CAL[l.name], 32), CAL[l.name].argsort(descending=True)[:32], W)
        elif k in "124": i = CAL[l.name].argsort(descending=True); n = 32 * int(k); hi, lo = i[:n], i[n:].sort()[0]; c[k] = (W[:, hi], qw(W[:, lo]), hi, lo)
        else: c[k] = e4m3(W) if k == "e" else qw(W)
    q = c[k]
    if what == "forced": del c[k]  # many kinds side by side: no copies of the weights
    if k == "m": return qa(x / q[1]) @ q[0].T
    if k in "pq":  # all 8 bit: wide channels in pieces (n copies of the column, each with its share of the value); q: one more copy for the lost bits of the 32 widest columns' weights
        n = q[1]; v = x / n; lo, hi = v.amin(-1, keepdim=True).clamp(max=0), v.amax(-1, keepdim=True).clamp(min=0); st = (hi - lo).clamp(min=1e-12) / 254; y = ((x / st).round() * st) @ q[0].T
        if k == "q":
            i = q[2]; r = (q[3] - q[0])[:, i]; sc = q[3].abs().amax(1, keepdim=True) / 127 / 64; y = y + ((x[..., i] / 64 / st).round() * st * 64) @ ((r / sc).round().clamp(-127, 127) * sc).T
        return y
    if k in "124": return x[..., q[2]] @ q[0].T + qa(x[..., q[3]]) @ q[1].T
    return dict(w=lambda t: t, a=qa, s=qs, e=e4m3)[k](x) @ q.T
if what == "test":
    x = torch.randn(1, 64, 96) * torch.linspace(.2, 3, 96); l = torch.nn.Linear(96, 128, bias=False); l.weight.requires_grad_(False); l.name = "t"; CAL = {"t": x.abs().amax((0, 1))}; y = x @ l.weight.T
    print({k: "%.1e" % float((q8(x, l, k) - y).norm() / y.norm()) for k in "wasm12epq"}); assert float((qa(x) - x).abs().max()) <= float((x.amax(-1) - x.amin(-1)).max()) / 255 * .51
    a, w = torch.randn(1, 64, 96, dtype=torch.float64), torch.randn(128, 96, dtype=torch.float64); y = a @ w.T
    for f in "wsqt": print(f, "no rounding", float((lin7(a, w, f, lambda t: t) - y).norm() / y.norm()), " rounded", float((lin7(H(a.float()), H(w.float()), f, H) - y).norm() / y.norm()), " one product", float((H(H(a.float()) @ H(w.float()).T) - y).norm() / y.norm()))
    sys.exit()
VAR = dict(ref=(None, False), r16=(H, False), rbf=(B, False), p32=(None, True), p16=(H, True), bfa=(B, B), w16=(H, "w"), s16=(H, "s"), wf=(H, "wf"), sf=(H, "sf"), qf=(H, "qf"), tf=(H, "tf"))
import re
class Var(dict):
    def __missing__(s, v): return (H, v)
VAR = Var(VAR); PICK = {}
def pick(v, name):
    if (v, name) not in PICK: PICK[v, name] = next((r.split("~")[0] for r in v[1:].split(";") if re.search(r.split("~")[1], name)), None)
    return PICK[v, name]
ops16 = [False]; OPS = [] if os.environ.get('OPS') else None; OPC = {}; KIND = "wase" + ("m124" if CAL else "")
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
                l.is_ffn = m is b.ffn; l.name = '%02d.%s' % (list(g.model.blocks).index(b), {id(z): n for n, z in b.named_modules()}[id(l)])
                def f7(x, l=l, plain=l.forward):
                    f = ops16[0]
                    if x.shape[-2] < 880: return plain(x)
                    b = 0 if l.bias is None else l.bias
                    if OPS is not None and not f and npass[0] in SHADOW:
                        y, w = plain(x), l.weight; X = H(x); a = x.abs().amax((0, 1)); OPC[l.name] = torch.maximum(OPC.get(l.name, a), a)
                        OPS.append((npass[0], l.name, float(a.max()), float(x.pow(2).mean().sqrt()), {k: err(z, y - b) for k, z in [("p", H(X @ w.T)), ("b", B(B(x) @ B(w).T))] + [(k, H(q8(X, l, k))) for k in KIND]}))
                        return y
                    if isinstance(f, str) and f[0] != "8" and (f[1:] != "f" or l.is_ffn) and x.shape[-2] % 2 == 0: return lin7(x, l.weight, f[0], H) + b
                    if not isinstance(f, str) or f[0] != "8" or pick(f, l.name) in (None, "h"): return plain(x)
                    return q8(x, l, pick(f, l.name)) + b
                l.forward = f7
pipe = CausalInferencePipeline(cfg, device="cpu", generator=g, vae_decoder=lambda x, *c: (x.float()[:, :1, :1], list(c)))
nb = int(sys.argv[-1]); mode = sys.argv[2] if what == "free" else None; state = {}; stats = []; t0 = time.time(); npass = [0]
vs = os.environ.get("VS", "p16").split(",")
LIN = ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.o", "ffn.0", "ffn.2"]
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
                if "~" in v and not any(pick(v, "%02d.%s" % (a, n)) not in (None, "h") for a in range(i + 1) for n in LIN): state[v] = state["p16"]; continue  # as p16 so far
                state[v] = step(b, state[v], v, kw)
        y = step(b, x, "ref", kw)
        rms = y.pow(2).mean(-1).sqrt()
        stats.append((npass[0], i, float(y.abs().max()), float(rms.median()), float(rms.max()), *[err(state[v], y) if go else 0 for v in vs]))
        return y
    b.forward = fwd
for i, b in enumerate(g.model.blocks): patch(i, b)
SHADOW = set(int(z) for z in os.environ.get("AT", "5").split(","))
hf = g.model.head.forward
def head(x, e):
    y = hf(x, e)
    if what == "forced" and npass[0] in SHADOW: [print("E", npass[0], v, "%.3e" % err(hf(state[v], e), y), flush=True) for v in vs]
    print("pass", npass[0], "done %.0f s" % (time.time() - t0), flush=True); npass[0] += 1
    if what == "forced" and npass[0] > max(SHADOW): os._exit(0)
    return y
g.model.head.forward = head
c = torch.load(HERE + "/cond%s.pt" % TAG); torch.manual_seed(0); noise = torch.randn(1, 16, 3 * nb, 44, 80)
with torch.no_grad(): lat = pipe.inference(noise=noise, conditional_dict=c, return_latents=True, mode="universal")
torch.save(lat, f"{HERE}/lat{TAG}_{mode or 'forced'}.pt")
if OPS: torch.save(OPS, HERE + "/ops%s.pt" % TAG); torch.save(OPC, HERE + "/calib%s.pt" % TAG)
if stats:
    torch.save(stats, HERE + "/stats%s.pt" % TAG); print("largest |residual| over all passes", max(s[2] for s in stats))
    print("layer | max | median rms | " + " | ".join(vs) + "   (last pass with t = 333 of the last block)")
    for s in [s for s in stats if s[0] == 4 * nb - 2]: print(s[1], "| %.1f | %.2f |" % (s[2], s[3]), " | ".join("%.2e" % q for q in s[5:]))
