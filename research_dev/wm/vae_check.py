# vae_check.py ref REPO VAE.pth LATENTS.npy REF.npy    fp32 pictures of the official Matrix-Game 2.0 decoder (server CPU)
# vae_check.py cmp REF.npy PICTURES.f16                pictures of wm_vae (phone) against them; fails below 60 dB
# (rounding the reference itself to 8 bits costs 58.9 dB)
import sys, types
import importlib.util as iu
import numpy as np

if sys.argv[1] == 'ref':
    import torch
    R, pth, lat, out = sys.argv[2:6]; torch.set_grad_enabled(False)
    for p in ('wan', 'wan.modules'):  # the packages without their __init__ files, which load the whole model
        m = types.ModuleType(p); m.__path__ = [f'{R}/{p.replace(".", "/")}']; sys.modules[p] = m
    sp = iu.spec_from_file_location('vb3', f'{R}/demo_utils/vae_block3.py'); vb = iu.module_from_spec(sp); sp.loader.exec_module(vb)
    d = vb.VAEDecoderWrapper().eval(); sd = torch.load(pth, map_location='cpu', weights_only=True)
    d.load_state_dict({k: v for k, v in sd.items() if k.startswith(('decoder.', 'conv2.'))}); d = d.float()
    z = torch.from_numpy(np.load(lat)).float()[None]; cache = [None] * 55; pics = []
    for i in range(z.shape[1]):
        o, cache = d(z[:, i:i + 1], *cache); pics.append(o[0].numpy())
    np.save(out, np.concatenate(pics))
else:
    ref = np.load(sys.argv[2]).clip(-1, 1); x = np.fromfile(sys.argv[3], np.float16).reshape(-1, *ref.shape[1:]).astype(np.float32)
    assert x.shape == ref.shape, (x.shape, ref.shape)
    db = [10 * np.log10(4 / np.mean((a - b) ** 2)) for a, b in zip(x, ref)]; q = lambda a: np.round((a + 1) * 127.5).astype(int); e = np.abs(q(x) - q(ref))
    print(f'{len(x)} pictures: PSNR {10 * np.log10(4 / np.mean((x - ref) ** 2)):.1f} dB ({min(db):.1f} .. {max(db):.1f}), 8-bit equal {100 * (e == 0).mean():.1f} %, largest step {e.max()}: {"PASS" if min(db) > 60 else "FAIL"}')
    sys.exit(0 if min(db) > 60 else 1)
