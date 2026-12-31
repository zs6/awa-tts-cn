import sys, time, torch
sys.path.insert(0, "/content/awa-cn")
import importlib.util
spec = importlib.util.spec_from_file_location("tv", "/content/awa-cn/train_vocoder.py")
tv = importlib.util.module_from_spec(spec); spec.loader.exec_module(tv)
try:
    import soundfile
    print("soundfile ok")
except Exception as e:
    print("no soundfile:", e)
dev = torch.device("cuda")
G = tv.Generator().to(dev)
D = torch.nn.ModuleList([tv.MPD(), tv.MSD()]).to(dev)
print("G params", sum(p.numel() for p in G.parameters()), "D params", sum(p.numel() for p in D.parameters()))
optG = torch.optim.AdamW(G.parameters(), lr=2e-4); optD = torch.optim.AdamW(D.parameters(), lr=2e-4)
scaler = torch.amp.GradScaler("cuda")
m = torch.randn(16, 64, 32, device=dev)
w = torch.randn(16, 8192, device=dev)
t0 = time.time()
for it in range(10):
    optD.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        with torch.no_grad():
            yg = G(m)
        outs_r = [d(w.unsqueeze(1)) for d in D]; outs_f = [d(yg.detach()) for d in D]
        loss_d = sum(((ar - 1) ** 2).mean() + (af ** 2).mean() for dr, df in zip(outs_r, outs_f) for ar, af in zip(dr, df))
    scaler.scale(loss_d).backward(); scaler.step(optD)
    optG.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        yg = G(m)
        outs_f = [d(yg) for d in D]
        loss_g = sum(((af - 1) ** 2).mean() for df in outs_f for af in df)
        mp = tv.torch_logmel(yg.squeeze(1))
        T = min(mp.shape[-1], m.shape[-1])
        loss_g = loss_g + 45 * torch.nn.functional.l1_loss(mp[..., :T], m[..., :T])
    scaler.scale(loss_g).backward(); scaler.step(optG); scaler.update()
dt = time.time() - t0
print("10 iters", round(dt, 2), "s ->", round(10 / dt, 2), "it/s")
print("out len", yg.shape)
