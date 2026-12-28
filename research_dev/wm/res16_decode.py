"""dec.py TAG V...: decode lat<TAG>_V.pt with the model's VAE on the CPU, PSNR of the frames against lat<TAG>_ref by block; frames to png"""
import os, sys; os.environ["CUDA_VISIBLE_DEVICES"] = ""; sys.argv, a = [sys.argv[0], "cond_none", "0"], sys.argv[1:]
import torch, numpy as np; from PIL import Image
torch.set_num_threads(int(os.environ.get("T", "16")))
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = "/mnt/data_h16t/zs89458/wm-a6000/src/Matrix-Game/Matrix-Game-2"; os.chdir(REPO); sys.path.insert(0, REPO)
import types, importlib.machinery; st = types.ModuleType("flash_attn"); st.flash_attn_func = None; st.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None); sys.modules["flash_attn"] = st
torch.cuda.current_device = lambda: "cpu"
from wan.vae.wanx_vae_src import WanVAE
vae = WanVAE(pretrained_path="/mnt/data_h16t/zs89458/wm-a6000/models/Matrix-Game-2.0/Wan2.1_VAE.pth").to(torch.float32).eval().requires_grad_(False)
F = {}
for v in ["ref"] + a[1:]:
    with torch.no_grad(): y = vae.decode(torch.load(f"{HERE}/lat{a[0]}_{v}.pt").float(), device="cpu", tiled=False)
    y = (y[0] if y.dim() == 5 else y).float().clamp(-1, 1); F[v] = ((y + 1) * 127.5).round().permute(1, 2, 3, 0).numpy()  # [frames, H, W, 3]
    n = F[v].shape[0]
    for t in (n // 3 - 1, n - 1): Image.fromarray(F[v][t].astype(np.uint8)).save(f"{HERE}/f{a[0]}_{v}_{t:02d}.png")
    d = ((F[v] - F["ref"]) ** 2).reshape(n, -1).mean(1); e = [slice(0, 9), slice(9, 21), slice(21, 33)]
    print(a[0] or "1", v, "frames", n, "PSNR by block", [round(float(10 * np.log10(255 ** 2 / max(d[s].mean(), 1e-9))), 1) for s in e], flush=True)
