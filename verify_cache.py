import os, sys, time
sys.path.insert(0, ".")
import torch
import numpy as np

p = "data/acoustic_cache.pt"
print("file MB:", round(os.path.getsize(p) / 2**20, 1))
c = torch.load(p, map_location="cpu", weights_only=False)
tot = 0
for k, v in c.items():
    mb = v.numel() * v.element_size() / 2**20
    tot += mb
    print(f"  {k:6s} {str(tuple(v.shape)):16s} {str(v.dtype):14s} {mb:7.1f} MB")
print("sum tensors MB:", round(tot, 1))
u = len(c["p_off"]) - 1
frames = int(c["f_off"][-1])
print("utts", u, "phones", len(c["ids"]), "frames", frames, "hours", round(frames * 256 / 24000 / 3600, 2))
print("ids range", int(c["ids"].min()), int(c["ids"].max()), "pit range", int(c["pit"].min()), int(c["pit"].max()))
print("d sum == frames:", int(c["d"].sum()) == frames, "| d min/max", int(c["d"].min()), int(c["d"].max()))
print("f0 range", round(float(c["f0"].min()), 2), round(float(c["f0"].max()), 2), "| voiced frac", round(float((c["f0"] > -1.3).float().mean()), 3))
print("sh range", round(float(c["sh"].min()), 2), round(float(c["sh"].max()), 2), "| sn range", round(float(c["sn"].min()), 2), round(float(c["sn"].max()), 2))
print("nan f0/sh/sn:", bool(torch.isnan(c["f0"]).any()), bool(torch.isnan(c["sh"]).any()), bool(torch.isnan(c["sn"]).any()))
print("phones per utt avg", round(len(c["ids"]) / u, 1), "| frames per utt avg", round(frames / u, 1))

# loader check (also reports Mel-DCT basis floor)
from common import StratifiedAcousticCache
t0 = time.time()
cache = StratifiedAcousticCache(p, 24, 12, torch.device("cpu"))
print("loader ok in", round(time.time() - t0, 1), "s | train/val:", len(cache.train_idx), len(cache.val_idx))

# slice first N utts for quick experiments
def slice_cache(n, out):
    pe = int(c["p_off"][n]); fe = int(c["f_off"][n])
    s = dict(
        ids=c["ids"][:pe].clone(), pit=c["pit"][:pe].clone(), d=c["d"][:pe].clone(), raw=c["raw"][:pe].clone(),
        p_off=c["p_off"][: n + 1].clone(), f_off=c["f_off"][: n + 1].clone(),
        f0=c["f0"][:fe].clone(), sh=c["sh"][:fe].clone(), sn=c["sn"][:fe].clone(),
    )
    torch.save(s, out)
    print(f"slice {n} utts -> {out}: {os.path.getsize(out)/2**20:.1f} MB, {fe} frames ({fe*256/24000/3600:.2f} h)")

slice_cache(3000, "data/acoustic_cache_3k.pt")
