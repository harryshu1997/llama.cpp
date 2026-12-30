"""Another scene for a program that model_export.py (and lin8_model.py) wrote already: the weights stay, only what depends on the scene is written.
  scene_export.py OUTDIR BLOCKS NAME=COND.pt ..     OUTDIR/NAME.host = its host.bin, OUTDIR/NAME.x = keys and values of the cross-attention (l00.xk, l00.xv, l01.xk, ..)
  scene_export.py prog PROG AT OUT                  PROG with the l??.xk / l??.xv at byte AT of model.bin, AT + 884736, .. (NAME.x appended to model.bin there)
"""
import re, shutil, sys, tempfile
SZ = 288 * 1536 * 2  # bytes of one of them, a multiple of 4096

def move(text, at):
    n = [0]
    def f(m): n[0] += 1; return f"{m[1]}{at + (2 * int(m[2]) + (m[3] == 'v')) * SZ}"
    text = re.sub(r"(?m)^(T l(\d\d)\.x([kv]) 1 1536 288 W )\d+$", f, text); assert n[0] == 60, n
    return text

if __name__ == "__main__":
    if sys.argv[1] == "prog": open(sys.argv[4], "w").write(move(open(sys.argv[2]).read(), int(sys.argv[3]))); sys.exit()
    import torch, model_export as me
    class Scene(me.Out):
        def weight(s, name, a, ne0, ne1, typ=1):
            if name[4:] in ("xk", "xv"): assert a.size == ne0 * ne1; x.write(a.tobytes())
    me.Out = Scene; me.tiles = lambda w: None; me.print = lambda *a, **k: None
    for a in sys.argv[3:]:
        name, cond = a.split("="); d = tempfile.mkdtemp(dir=sys.argv[1])
        with open(f"{sys.argv[1]}/{name}.x", "wb") as x: me.export(d, torch.load(cond), int(sys.argv[2])); assert x.tell() == 60 * SZ
        shutil.move(d + "/host.bin", f"{sys.argv[1]}/{name}.host"); shutil.rmtree(d); print(name, flush=True)
