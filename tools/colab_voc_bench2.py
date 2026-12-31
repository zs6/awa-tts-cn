import sys, time, importlib.util, torch
sys.path.insert(0, "/content/awa-cn")
spec = importlib.util.spec_from_file_location("tv", "/content/awa-cn/train_vocoder.py")
tv = importlib.util.module_from_spec(spec); spec.loader.exec_module(tv)
dev = torch.device("cuda")
print("torch", torch.__version__, torch.cuda.get_device_name(0))
G = tv.Generator().to(dev)
mpd = tv.MultiPeriodDiscriminator().to(dev)
msd = tv.MultiScaleDiscriminator().to(dev)
print("G", sum(p.numel() for p in G.parameters()), "D", sum(p.numel() for p in mpd.parameters()) + sum(p.numel() for p in msd.parameters()))
optG = torch.optim.AdamW(G.parameters(), lr=2e-4, betas=(0.8, 0.99))
optD = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), lr=2e-4, betas=(0.8, 0.99))
scaler = torch.amp.GradScaler("cuda")
for B in [16, 12, 8]:
    m = torch.randn(B, 64, 32, device=dev)
    w = torch.randn(B, 8192, device=dev)
    y = w.unsqueeze(1)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        for it in range(5):
            optD.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                yg = G(m)
                yg_mel = tv.torch_logmel(yg.squeeze(1))
                T = min(yg_mel.shape[-1], m.shape[-1])
                loss_mel = torch.nn.functional.l1_loss(yg_mel[..., :T], m[..., :T]) * 45
                pr, pg, fr, fg = mpd(y, yg.detach())
                sr_, sg_, fsr, fsg = msd(y, yg.detach())
                ld = tv.discriminator_loss(pr, pg) + tv.discriminator_loss(sr_, sg_)
            scaler.scale(ld).backward(); scaler.step(optD); scaler.update()
            optG.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pr, pg, fr, fg = mpd(y, yg)
                sr_, sg_, fsr, fsg = msd(y, yg)
                lg = tv.generator_loss(pg) + tv.generator_loss(sg_) + tv.feature_loss(fr, fg) + tv.feature_loss(fsr, fsg) + loss_mel
            scaler.scale(lg).backward(); scaler.step(optG); scaler.update()
        dt = time.time() - t0
        print("B=%d: mem %.2f GB, %.2fs/it -> %.2f it/s" % (B, torch.cuda.max_memory_allocated() / 1e9, dt / 5, 5 / dt), flush=True)
    except RuntimeError as e:
        print("B=%d: FAIL %s" % (B, str(e)[:120]), flush=True)
