"""any8.py MODEL..: is it one channel that spoils 8-bit inputs in other models too? Every linear layer of a model on a real input (server CPU, fp32):
wide = largest input over rms; own = share of tokens whose largest value sits in the op's commonest channel (its number behind it);
relative error of the result: w weights s8 per output, a inputs u8 per token as well, 1 = the 32 widest channels stay fp16 (picked on the first half of the tokens, measured on the second)"""
import sys, os, re, glob, collections; os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
import numpy as np, torch; torch.set_num_threads(int(os.environ.get("T", "10"))); torch.set_grad_enabled(False)
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(HERE + "/res16_real.py").read(); i = src.index("# 8-bit products of the matrix unit"); exec(src[i:src.index("CAL = ", i)])
R = collections.OrderedDict(); HF = lambda t: t.to(torch.float16).float()
def hook(name, W):
    role = re.sub(r"\d+", "*", name)
    def f(m, a, out=None):
        x = a[0].detach().reshape(-1, a[0].shape[-1]).float()
        if x.shape[0] < 64 or x.shape[1] < 128 or len([z for z in R.get(role, []) if z[0] == name]) >= 2: return
        x = x[torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(0))[:2048]]; n = x.shape[0] // 2; w = W(m).float(); cal, x = x[:n], x[n:]
        y = x @ w.T; e = lambda z: float((HF(z) - y).norm() / y.norm().clamp(min=1e-12)); o = cal.abs().amax(0).argsort(descending=True); h, lo = o[:32], o[32:]
        t, c = x.abs().argmax(1).unique(return_counts=True); k = int(c.argmax()); q = qw(w)
        R.setdefault(role, []).append((name, float(x.abs().max() / x.pow(2).mean().sqrt()), float(c[k]) / x.shape[0], int(t[k]), e(x @ q.T), e(qa(x) @ q.T), e(x[:, h] @ w[:, h].T + qa(x[:, lo]) @ qw(w[:, lo]).T)))
    return f
def watch(m):
    for n, l in m.named_modules():
        if isinstance(l, torch.nn.Linear): l.register_forward_pre_hook(hook(n, lambda m: m.weight))
def report(name):
    print(f"== {name}\n{'op':44s}   n  wide  own (channel)     w      a      1", flush=True); A = []
    for r, v in R.items():
        md = lambda j: float(np.median([z[j] for z in v])); ch = collections.Counter(z[3] for z in v).most_common(1)[0]; A += v
        print(f"{r[-44:]:44s} {len(v):3d} {md(1):5.0f} {100 * md(2):4.0f}% ({ch[0]} in {100 * ch[1] // len(v)}%)  " + " ".join("%.1e" % md(j) for j in (4, 5, 6)))
    big = [z for z in A if z[2] > .5]; g = lambda s, j: float(np.exp(np.mean([np.log(max(z[j], 1e-9)) for z in s]))) if s else 0
    print(f"SUM {name}: ops {len(A)}, one channel sets the range of most tokens in {100 * len(big) // len(A)}%; error w {g(A, 4):.1e} a {g(A, 5):.1e} 1 {g(A, 6):.1e}; in those ops a {g(big, 5):.1e} 1 {g(big, 6):.1e}", flush=True); R.clear()
HUB = os.path.expanduser("~/.cache/huggingface/hub/"); snap = lambda n: sorted(glob.glob(HUB + "models--" + n + "/snapshots/*/config.json"))[-1][:-12]
IMG = "/mnt/data_h16t/zs89458/wm-a6000/src/Matrix-Game/Matrix-Game-2/demo_images/universal/0005.png"; TXT = open("/home/myid/zs89458/Documents/llama.cpp-release/README.md").read()
def llm(n):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    p = snap(n); m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float32).eval(); watch(m); m(AutoTokenizer.from_pretrained(p)(TXT, return_tensors="pt").input_ids[:, :1024])
def dino(n):
    import timm; from PIL import Image; m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True).eval(); watch(m)
    from torchvision.transforms import v2; s = m.default_cfg["input_size"][-1]; m(v2.Compose([v2.Resize((s, s)), v2.ToTensor(), v2.Normalize((.485, .456, .406), (.229, .224, .225))])(Image.open(IMG).convert("RGB"))[None])
def vjepa(n):
    from transformers import AutoModel; from PIL import Image; m = AutoModel.from_pretrained(snap(n), torch_dtype=torch.float32).eval(); watch(m)
    x = torch.tensor(np.asarray(Image.open(IMG).convert("RGB").resize((256, 256)))).float().permute(2, 0, 1) / 255; x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
    m(pixel_values_videos=torch.stack([x.roll(4 * i, 2) for i in range(16)])[None], skip_predictor=True)
if __name__ == "__main__":
    for n in sys.argv[1:]: (dino if "dino" in n else vjepa if "vjepa" in n else llm)(n); report(n)
