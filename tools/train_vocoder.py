#!/usr/bin/env python3
"""Train a compact HiFi-GAN-V2 style neural vocoder on our 64-band log-mel features.

Input:  log-mel64 (natural-log amplitude, 0..12k mel, hop 256 @ 24 kHz)  -- same convention
        as the acoustic model's combined sh64/sn32 features.
Output: 24 kHz waveform.
Run on Colab T4: python train_vocoder.py --wav-dir data/voc_wav --steps 20000
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, HOP, NFFT, NMEL = 24000, 256, 512, 64
MEL_MAX = math.log1p(12000.0 / 700.0)
POS = np.log1p(np.linspace(0.0, 12000.0, NMEL) / 700.0) / MEL_MAX * (NFFT // 2)
WIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
WIN_T = torch.from_numpy(WIN.astype(np.float32))


def _build_interp_matrix():
    W = np.zeros((NMEL, NFFT // 2 + 1), dtype=np.float32)
    for b, p in enumerate(POS):
        i0 = int(math.floor(p)); i1 = min(i0 + 1, NFFT // 2); a = p - i0
        W[b, i0] += 1 - a; W[b, i1] += a
    return W


INTERP_T = torch.from_numpy(_build_interp_matrix())


def logmel_np(wav):
    T = len(wav) // HOP
    xp = np.pad(wav, (NFFT // 2, NFFT // 2 + HOP), mode="reflect")
    idx = np.arange(T)[:, None] * HOP + np.arange(NFFT)[None, :]
    mag = np.abs(np.fft.rfft(xp[idx] * WIN[None, :], axis=1))
    L = np.log(mag + 1e-6).astype(np.float32)
    i0 = np.floor(POS).astype(int); i1 = np.minimum(i0 + 1, NFFT // 2); a = (POS - i0).astype(np.float32)
    return ((1 - a) * L[:, i0] + a * L[:, i1]).astype(np.float32)


def torch_logmel(wav):
    # wav: [B, N] -> [B, 64, T]
    x = F.pad(wav, (NFFT // 2, NFFT // 2), mode="reflect")
    spec = torch.stft(x, n_fft=NFFT, hop_length=HOP, win_length=NFFT, window=WIN_T.to(wav.device),
                      center=False, return_complex=True, pad_mode="reflect")
    mag = spec.abs()
    lm = torch.log(mag + 1e-6)
    return torch.matmul(INTERP_T.to(wav.device), lm)


# ---------------- HiFi-GAN V2 generator ----------------
class ResBlock(nn.Module):
    def __init__(self, ch, k, dil):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(ch, ch, k, 1, dilation=d, padding=(k * d - d) // 2) for d in dil])

    def forward(self, x):
        for c in self.convs:
            y = F.leaky_relu(x, 0.1)
            y = c(y)
            x = x + y
        return x


class Generator(nn.Module):
    def __init__(self, in_ch=NMEL, ch=128, up_rates=(8, 8, 2, 2), up_ks=(16, 16, 4, 4),
                 res_ks=(3, 7, 11), res_dil=((1, 3, 5), (1, 3, 5), (1, 3, 5))):
        super().__init__()
        self.num_k = len(res_ks)
        self.conv_pre = nn.Conv1d(in_ch, ch, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        c = ch
        for i, (u, k) in enumerate(zip(up_rates, up_ks)):
            self.ups.append(nn.ConvTranspose1d(c, c // 2, k, u, padding=(k - u) // 2))
            c = c // 2
            for j in range(self.num_k):
                self.resblocks.append(ResBlock(c, res_ks[j], res_dil[j]))
        self.conv_post = nn.Conv1d(c, 1, 7, 1, padding=3)

    def forward(self, x):
        # x: [B, 64, T] normalized
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = None
            for j in range(self.num_k):
                y = self.resblocks[i * self.num_k + j](x)
                xs = y if xs is None else xs + y
            x = xs / self.num_k
        x = F.leaky_relu(x, 0.1)
        x = self.conv_post(x)
        return torch.tanh(x)


# ---------------- discriminators ----------------
class MPD(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.convs = nn.ModuleList()
        for p in periods:
            self.convs.append(nn.Sequential(
                nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0)), nn.LeakyReLU(0.1),
                nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0)), nn.LeakyReLU(0.1),
                nn.Conv2d(128, 256, (5, 1), (3, 1), padding=(2, 0)), nn.LeakyReLU(0.1),
                nn.Conv2d(256, 256, (5, 1), (3, 1), padding=(2, 0)), nn.LeakyReLU(0.1),
                nn.Conv2d(256, 1, (3, 1), 1, padding=(1, 0)),
            ))
        self.periods = periods

    def forward(self, x):
        outs = []
        for p, conv in zip(self.periods, self.convs):
            B, C, T = x.shape
            if T % p:
                x = F.pad(x, (0, p - T % p), mode="reflect")
            xp = x.reshape(B, C, -1, p).transpose(2, 3)
            outs.append(conv(xp))
        return outs


class MSD(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(3):
            ch = [32, 64, 128][i]
            self.convs.append(nn.Sequential(
                nn.Conv1d(1, ch, 15, 1, padding=7), nn.LeakyReLU(0.1),
                nn.Conv1d(ch, ch, 41, 4, groups=4, padding=20), nn.LeakyReLU(0.1),
                nn.Conv1d(ch, ch, 41, 16, groups=16, padding=20), nn.LeakyReLU(0.1),
                nn.Conv1d(ch, ch, 41, 4, groups=4, padding=20), nn.LeakyReLU(0.1),
                nn.Conv1d(ch, ch, 41, 1, groups=1, padding=20), nn.LeakyReLU(0.1),
                nn.Conv1d(ch, 1, 5, 1, padding=2),
            ))

    def forward(self, x):
        outs = []
        for i, conv in enumerate(self.convs):
            y = x
            if i > 0:
                y = F.avg_pool1d(y, 4, 2, 1, count_include_pad=False)
            outs.append(conv(y))
        return outs


def load_dataset(wav_dir, cache_path=None, limit=0):
    files = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))
    if limit:
        files = files[:limit]
    mels, wavs = [], []
    for p in files:
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w[:, 0]
        if sr != SR:
            continue
        if len(w) < 2048:
            continue
        mels.append(logmel_np(w))
        wavs.append(w)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, **{f"m{i}": m for i, m in enumerate(mels)}, n=len(mels))
        np.savez(cache_path.replace(".npz", "_wav.npz"), **{f"w{i}": w for i, w in enumerate(wavs)})
    return mels, wavs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default="/content/awa-cn/data/voc_wav")
    ap.add_argument("--out-dir", default="/content/awa-cn/out_voc")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)

    cache = os.path.join(a.out_dir, "voc_dataset.npz")
    wcache = cache.replace(".npz", "_wav.npz")
    if os.path.exists(cache) and os.path.exists(wcache):
        zm = np.load(cache); zw = np.load(wcache); n = int(zm["n"])
        mels = [zm[f"m{i}"] for i in range(n)]; wavs = [zw[f"w{i}"] for i in range(n)]
    else:
        mels, wavs = load_dataset(a.wav_dir, cache, a.limit)
    print("utts", len(mels), "frames", sum(len(m) for m in mels), flush=True)
    allm = np.concatenate(mels, 0)
    mel_mean = allm.mean(0).astype(np.float32)
    mel_std = allm.std(0).astype(np.float32) + 1e-4
    np.savez(os.path.join(a.out_dir, "mel_stats.npz"), mean=mel_mean, std=mel_std)

    G = Generator().to(dev)
    nparams = sum(p.numel() for p in G.parameters())
    print("G params", nparams, flush=True)
    D = nn.ModuleList([MPD(), MSD()]).to(dev)
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        G.load_state_dict(ck["G"])
        print("resumed from", a.resume, "step", ck.get("step"), flush=True)
    optG = torch.optim.AdamW(G.parameters(), lr=a.lr, betas=(0.8, 0.99))
    optD = torch.optim.AdamW(D.parameters(), lr=a.lr, betas=(0.8, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    mean_t = torch.from_numpy(mel_mean).to(dev)
    std_t = torch.from_numpy(mel_std).to(dev)
    seg_frames = a.seg // HOP
    n = len(wavs)
    step = 0
    t0 = time.time()
    G.train(); D.train()
    while step < a.steps:
        idx = np.random.randint(0, n, size=a.batch)
        mb = np.zeros((a.batch, NMEL, seg_frames), dtype=np.float32)
        wb = np.zeros((a.batch, a.seg), dtype=np.float32)
        for bi, ui in enumerate(idx):
            T = len(mels[ui])
            if T <= seg_frames + 1:
                f0 = 0
            else:
                f0 = np.random.randint(0, T - seg_frames - 1)
            mb[bi] = mels[ui][f0:f0 + seg_frames].T
            st = f0 * HOP
            seg = wavs[ui][st:st + a.seg]
            wb[bi, :len(seg)] = seg
        m = torch.from_numpy(mb).to(dev)
        w = torch.from_numpy(wb).to(dev)
        mn = (m - mean_t[None, :, None]) / std_t[None, :, None]
        # ---- D step ----
        optD.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            with torch.no_grad():
                yg = G(mn)
            yr = w.unsqueeze(1)
            yf = yg.detach()
            outs_r = [d(yr) for d in D]
            outs_f = [d(yf) for d in D]
            loss_d = 0.0
            for dr, df in zip(outs_r, outs_f):
                for a_r, a_f in zip(dr, df):
                    loss_d = loss_d + ((a_r - 1.0) ** 2).mean() + (a_f ** 2).mean()
        scaler.scale(loss_d).backward()
        scaler.step(optD)
        # ---- G step ----
        optG.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            yg = G(mn)
            yf = yg
            outs_f = [d(yf) for d in D]
            loss_g = 0.0
            loss_fm = 0.0
            for df, dr in zip(outs_f, outs_r):
                for a_f, a_r in zip(df, dr):
                    loss_g = loss_g + ((a_f - 1.0) ** 2).mean()
                    loss_fm = loss_fm + F.l1_loss(a_f, a_r.detach())
            # differentiable mel loss (predict logmel from generated wav)
            mel_pred = torch_logmel(yg.squeeze(1))  # [B,64,T']
            Tp = min(mel_pred.shape[-1], m.shape[-1])
            loss_mel = F.l1_loss(mel_pred[..., :Tp], m[..., :Tp])
            loss_g = loss_g + 45.0 * loss_mel + 2.0 * loss_fm
        scaler.scale(loss_g).backward()
        scaler.step(optG)
        scaler.update()
        step += 1
        if step % 50 == 0:
            print(f"step {step} d={loss_d.item():.3f} g={loss_g.item():.3f} mel={loss_mel.item():.4f} fm={loss_fm.item():.3f} ({time.time()-t0:.0f}s, {step/(time.time()-t0):.2f} it/s)", flush=True)
        if step % 1000 == 0 or step == a.steps:
            torch.save({"step": step, "G": G.state_dict(), "args": vars(a)}, os.path.join(a.out_dir, f"voc_step{step}.pt"))
            G.eval()
            with torch.no_grad():
                vm = torch.from_numpy(mels[0].T).unsqueeze(0).to(dev)
                vn = (vm - mean_t[None, :, None]) / std_t[None, :, None]
                vw = G(vn).squeeze().cpu().numpy()
            sf.write(os.path.join(a.out_dir, f"val_step{step}.wav"), vw, SR)
            G.train()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
