#!/usr/bin/env python3
"""HiFi-GAN V2 vocoder on 64-band log-mel (24 kHz), following the official
jik876/hifi-gan recipe (config_v2.json):

  * Generator: ResBlock1 (dilated convs1 + dilation-1 convs2, LeakyReLU 0.1),
    upsample rates (8,8,2,2), kernels (16,16,4,4), initial channel 128,
    resblock kernels (3,7,11) x dilations (1,3,5), weight_norm, tanh output.
  * Discriminators: MultiPeriodDiscriminator (periods 2,3,5,7,11, MPD channels
    32/128/512/1024/1024) + MultiScaleDiscriminator (3 scales, MSD channels
    128/128/256/512/1024/1024/1024/1024, first scale spectral-norm), both
    returning intermediate feature maps.
  * Losses: LSGAN adversarial (sum over sub-discriminators), feature matching
    over ALL intermediate maps (x2), mel L1 (x45).
  * Optim: AdamW lr 2e-4, betas (0.8, 0.99); lr decay 0.999 per "epoch".
  * AMP fp16 with GradScaler on CUDA.

Resume modes:
  * --resume <new-format ckpt>  : full resume (G, MPD, MSD, optimizers, step)
  * --resume <legacy voc_step*.pt> : warm start G weights from the earlier
    simplified-recipe checkpoint (plain convs, ResBlock.convs -> convs1).
"""
import argparse, glob, math, os, time
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

SR, HOP, NFFT, NMEL = 24000, 256, 512, 64
LRELU = 0.1
MEL_MAX = math.log1p(12000.0 / 700.0)
WIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
WIN_T = torch.from_numpy(WIN.astype(np.float32))
POS = np.log1p(np.linspace(0.0, 12000.0, NMEL) / 700.0) / MEL_MAX * (NFFT // 2)

_HAS_WN = hasattr(torch.nn.utils, "weight_norm")


def wnorm(conv):
    return torch.nn.utils.weight_norm(conv) if _HAS_WN else conv


def snorm(conv):
    return torch.nn.utils.spectral_norm(conv)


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


# ---------------- Generator (official HiFi-GAN V2 / ResBlock1) ----------------
def init_weights(m, mean=0.0, std=0.01):
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        m.weight.data.normal_(mean, std)
        if m.bias is not None:
            m.bias.data.zero_()


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class ResBlock1(nn.Module):
    def __init__(self, ch, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            wnorm(nn.Conv1d(ch, ch, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d)))
            for d in dilation])
        self.convs1.apply(init_weights)
        self.convs2 = nn.ModuleList([
            wnorm(nn.Conv1d(ch, ch, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1)))
            for _ in dilation])
        self.convs2.apply(init_weights)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU)
            xt = c2(xt)
            x = xt + x
        return x


class Generator(nn.Module):
    def __init__(self, in_ch=NMEL, init_ch=128, upsample_rates=(8, 8, 2, 2),
                 upsample_kernels=(16, 16, 4, 4), res_kernels=(3, 7, 11),
                 res_dils=((1, 3, 5), (1, 3, 5), (1, 3, 5))):
        super().__init__()
        self.num_kernels = len(res_kernels)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = wnorm(nn.Conv1d(in_ch, init_ch, 7, 1, padding=3))
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernels)):
            self.ups.append(wnorm(nn.ConvTranspose1d(init_ch // (2 ** i), init_ch // (2 ** (i + 1)),
                                                     k, u, padding=(k - u) // 2)))
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = init_ch // (2 ** (i + 1))
            for k, d in zip(res_kernels, res_dils):
                self.resblocks.append(ResBlock1(ch, k, d))
        self.conv_post = wnorm(nn.Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def forward(self, x):
        # x: [B, 64, T] normalized
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x, LRELU)
        x = self.conv_post(x)
        return torch.tanh(x)


# ---------------- Discriminators (official MPD / MSD) ----------------
class DiscriminatorP(nn.Module):
    def __init__(self, period, kernel_size=5, stride=3):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            wnorm(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            wnorm(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            wnorm(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            wnorm(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(get_padding(5, 1), 0))),
            wnorm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(2, 0))),
        ])
        self.conv_post = wnorm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, LRELU)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([DiscriminatorP(p) for p in (2, 3, 5, 7, 11)])

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r); fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g); fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(nn.Module):
    def __init__(self, use_spectral_norm=False):
        super().__init__()
        nf = snorm if use_spectral_norm else wnorm
        self.convs = nn.ModuleList([
            nf(nn.Conv1d(1, 128, 15, 1, padding=7)),
            nf(nn.Conv1d(128, 128, 41, 2, groups=4, padding=20)),
            nf(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20)),
            nf(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20)),
            nf(nn.Conv1d(512, 1024, 41, 4, groups=16, padding=20)),
            nf(nn.Conv1d(1024, 1024, 41, 1, groups=16, padding=20)),
            nf(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        self.conv_post = nf(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for l in self.convs:
            x = l(x)
            x = F.leaky_relu(x, LRELU)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            DiscriminatorS(use_spectral_norm=True), DiscriminatorS(), DiscriminatorS()])
        self.meanpools = nn.ModuleList([nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)])

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i - 1](y)
                y_hat = self.meanpools[i - 1](y_hat)
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r); fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g); fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl - gl))
    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        loss = loss + torch.mean((1 - dr) ** 2) + torch.mean(dg ** 2)
    return loss


def generator_loss(disc_outputs):
    loss = 0
    for dg in disc_outputs:
        loss = loss + torch.mean((1 - dg) ** 2)
    return loss


# ---------------- data ----------------
def load_dataset(wav_dir, cache_path=None, limit=0):
    files = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))
    if limit:
        files = files[:limit]
    mels, wavs = [], []
    for p in files:
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w[:, 0]
        if sr != SR or len(w) < 2048:
            continue
        mels.append(logmel_np(w))
        wavs.append(w)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, **{f"m{i}": m for i, m in enumerate(mels)}, n=len(mels))
        np.savez(cache_path.replace(".npz", "_wav.npz"), **{f"w{i}": w for i, w in enumerate(wavs)})
    return mels, wavs


def warm_start_generator(G, old_sd):
    """Load legacy simplified-recipe weights (plain convs, ResBlock.convs)."""
    loaded = 0
    miss = []

    def assign_conv(mod, w, b=None):
        nonlocal loaded
        if w is None:
            miss.append("weight")
            return
        with torch.no_grad():
            if hasattr(mod, "weight_g") and hasattr(mod, "weight_v"):
                dims = list(range(1, w.dim()))
                g = w.norm(dim=dims, keepdim=True).clamp_min(1e-12)
                mod.weight_g.copy_(g)
                mod.weight_v.copy_(w / g)
            elif hasattr(mod, "weight") and mod.weight.shape == w.shape:
                mod.weight.copy_(w)
            else:
                miss.append("shape")
                return
            if b is not None and mod.bias is not None and mod.bias.shape == b.shape:
                mod.bias.copy_(b)
            loaded += 1
    assign_conv(G.conv_pre, old_sd.get("conv_pre.weight"), old_sd.get("conv_pre.bias"))
    for i in range(len(G.ups)):
        assign_conv(G.ups[i], old_sd.get(f"ups.{i}.weight"), old_sd.get(f"ups.{i}.bias"))
    for i in range(len(G.resblocks)):
        rb = G.resblocks[i]
        for j in range(len(rb.convs1)):
            ow = old_sd.get(f"resblocks.{i}.convs.{j}.weight")
            ob = old_sd.get(f"resblocks.{i}.convs.{j}.bias")
            assign_conv(rb.convs1[j], ow, ob)  # dilated stack: same topology as old
    assign_conv(G.conv_post, old_sd.get("conv_post.weight"), old_sd.get("conv_post.bias"))
    return loaded, len(miss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-dir", default="/content/awa-cn/data/voc_wav")
    ap.add_argument("--out-dir", default="/content/awa-cn/out_voc")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-decay", type=float, default=0.999)
    ap.add_argument("--decay-every", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--full-every", type=int, default=4000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, "torch", torch.__version__, "weight_norm" if _HAS_WN else "no-weight_norm", flush=True)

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
    mpd = MultiPeriodDiscriminator().to(dev)
    msd = MultiScaleDiscriminator().to(dev)
    print("G params", sum(p.numel() for p in G.parameters()),
          "D params", sum(p.numel() for p in mpd.parameters()) + sum(p.numel() for p in msd.parameters()), flush=True)
    optG = torch.optim.AdamW(G.parameters(), lr=a.lr, betas=(0.8, 0.99))
    optD = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), lr=a.lr, betas=(0.8, 0.99))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    if a.resume and os.path.exists(a.resume):
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        if "optG" in ck:
            G.load_state_dict(ck["G"]); mpd.load_state_dict(ck["mpd"]); msd.load_state_dict(ck["msd"])
            optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
            if ck.get("scaler"):
                scaler.load_state_dict(ck["scaler"])
            step = int(ck["step"])
            print(f"fully resumed from {a.resume} at step {step}", flush=True)
        elif "G" in ck:
            sd_g = ck["G"]
            if any(k.endswith("weight_g") for k in sd_g):
                # G-only checkpoint from this script (weight_norm keys): restore G, fresh D/optim
                G.load_state_dict(sd_g)
                step = int(ck.get("step", 0))
                print(f"resumed G-only (new format) from {a.resume} at step {step}; D+optim fresh", flush=True)
            else:
                loaded, miss = warm_start_generator(G, sd_g)
                print(f"warm-started G from legacy ckpt {a.resume} (step {ck.get('step')}): "
                      f"{loaded} tensors loaded, {miss} missing/unmatched; D+optim fresh", flush=True)

    mean_t = torch.from_numpy(mel_mean).to(dev)
    std_t = torch.from_numpy(mel_std).to(dev)
    seg_frames = a.seg // HOP
    n = len(wavs)
    t0 = time.time()
    G.train(); mpd.train(); msd.train()
    run = {"d": 0.0, "g": 0.0, "mel": 0.0, "fm": 0.0, "adv": 0.0, "cnt": 0}

    def cur_lr(s):
        lr = a.lr
        if a.warmup > 0 and s < a.warmup:
            lr = a.lr * (0.1 + 0.9 * (s + 1) / a.warmup)
        else:
            lr = a.lr * (a.lr_decay ** ((s - a.warmup if a.warmup > 0 else s) / max(1, a.decay_every)))
        return lr

    while step < a.steps:
        for g in (optG, optD):
            g.param_groups[0]["lr"] = cur_lr(step)
        idx = np.random.randint(0, n, size=a.batch)
        mb = np.zeros((a.batch, NMEL, seg_frames), dtype=np.float32)
        wb = np.zeros((a.batch, a.seg), dtype=np.float32)
        for bi, ui in enumerate(idx):
            T = len(mels[ui])
            f0 = 0 if T <= seg_frames + 1 else np.random.randint(0, T - seg_frames - 1)
            mb[bi] = mels[ui][f0:f0 + seg_frames].T
            seg = wavs[ui][f0 * HOP:f0 * HOP + a.seg]
            wb[bi, :len(seg)] = seg
        m = torch.from_numpy(mb).to(dev)
        w = torch.from_numpy(wb).to(dev)
        mn = (m - mean_t[None, :, None]) / std_t[None, :, None]
        y = w.unsqueeze(1)

        # ---- D step ----
        optD.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            yg = G(mn)
            yg_mel = torch_logmel(yg.squeeze(1))
            Tp = min(yg_mel.shape[-1], m.shape[-1])
            loss_mel = F.l1_loss(yg_mel[..., :Tp], m[..., :Tp]) * 45.0
            mpd_r, mpd_g, fmp_r, fmp_g = mpd(y, yg.detach())
            msd_r, msd_g, fms_r, fms_g = msd(y, yg.detach())
            loss_d = discriminator_loss(mpd_r, mpd_g) + discriminator_loss(msd_r, msd_g)
        scaler.scale(loss_d).backward()
        scaler.step(optD)
        scaler.update()

        # ---- G step ----
        optG.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            mpd_r2, mpd_g2, fmp_r2, fmp_g2 = mpd(y, yg)
            msd_r2, msd_g2, fms_r2, fms_g2 = msd(y, yg)
            loss_adv = generator_loss(mpd_g2) + generator_loss(msd_g2)
            loss_fm = feature_loss(fmp_r2, fmp_g2) + feature_loss(fms_r2, fms_g2)
            loss_g = loss_adv + loss_fm + loss_mel
        scaler.scale(loss_g).backward()
        scaler.step(optG)
        scaler.update()
        step += 1

        run["d"] += loss_d.item(); run["g"] += loss_g.item(); run["mel"] += loss_mel.item()
        run["fm"] += loss_fm.item(); run["adv"] += loss_adv.item(); run["cnt"] += 1
        if step % a.log_every == 0:
            c = run["cnt"]; el = time.time() - t0
            print(f"step {step} d={run['d']/c:.3f} g={run['g']/c:.3f} adv={run['adv']/c:.3f} "
                  f"fm={run['fm']/c:.3f} mel={run['mel']/c:.4f} lr={cur_lr(step):.2e} "
                  f"({el:.0f}s, {step/el:.2f} it/s)", flush=True)
            run = {"d": 0.0, "g": 0.0, "mel": 0.0, "fm": 0.0, "adv": 0.0, "cnt": 0}

        if step % a.save_every == 0 or step == a.steps:
            G.eval()
            with torch.no_grad():
                vm = torch.from_numpy(mels[0].T).unsqueeze(0).to(dev)
                vn = (vm - mean_t[None, :, None]) / std_t[None, :, None]
                vw = G(vn)
                vm_pred = torch_logmel(vw.squeeze(1))
                vt = min(vm_pred.shape[-1], vm.shape[-1])
                val_mel = F.l1_loss(vm_pred[..., :vt], vm[..., :vt]).item()
                vw = vw.squeeze().float().cpu().numpy()
            sf.write(os.path.join(a.out_dir, f"val_step{step}.wav"), vw, SR)
            torch.save({"step": step, "G": G.state_dict(), "args": vars(a),
                        "val_mel": val_mel}, os.path.join(a.out_dir, f"g_step{step}.pt"))
            print(f"  [save] step {step} val_mel={val_mel:.4f}", flush=True)
            G.train()
            # keep disk tidy: last 3 G-only checkpoints
            gs = sorted(glob.glob(os.path.join(a.out_dir, "g_step*.pt")), key=os.path.getmtime)
            for old in gs[:-3]:
                try:
                    os.remove(old)
                except OSError:
                    pass
            vs = sorted(glob.glob(os.path.join(a.out_dir, "val_step*.wav")), key=os.path.getmtime)
            for old in vs[:-3]:
                try:
                    os.remove(old)
                except OSError:
                    pass

        if step % a.full_every == 0 or step == a.steps:
            torch.save({"step": step, "G": G.state_dict(), "mpd": mpd.state_dict(), "msd": msd.state_dict(),
                        "optG": optG.state_dict(), "optD": optD.state_dict(),
                        "scaler": scaler.state_dict(), "args": vars(a)},
                       os.path.join(a.out_dir, f"voc_step{step}.pt"))
            fs = sorted(glob.glob(os.path.join(a.out_dir, "voc_step*.pt")), key=os.path.getmtime)
            for old in fs[:-2]:
                if "voc_step12000.pt" in old:
                    continue  # keep legacy warm-start ckpt
                try:
                    os.remove(old)
                except OSError:
                    pass
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
