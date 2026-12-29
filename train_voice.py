#!/usr/bin/env python3
"""Unified, self-contained training script for awa-tts acoustic models (K2FN & A5V2).

Supported architectures (`--arch`):
  K2FN (1.5 - 2.0 KB, per-channel scales, 16-coeff loud glottal phase):
    - 2kb        : Separate Enc(D=22,H=28,L=4) + Dec(D=22,H=48,L=8), Mel-DCT 24v+12n (<= 2,048 B)
    - 2kb_shared : Shared ConvNeXt(D=24,H=52,L=4+8), Mel-DCT 24v+12n                 (<= 2,048 B)
    - 15kb       : Shared ConvNeXt(D=22,H=42,L=4+8), Mel-DCT 22v+12n                 (<= 1,536 B)

  A5V2 (512 - 768 B, 0-byte physical formant prior, 2-group Spike-Laplace CDF, 4-bit 12-coeff phase):
    - 754b       : Shared ConvNeXt(D=16,H=28,L=4+8), Mel-DCT 20v+12n                 (<=   768 B)
    - 640b       : Shared ConvNeXt(D=14,H=24,L=4+8), Mel-DCT 20v+10n                 (<=   640 B)
    - 512b       : Shared ConvNeXt(D=12,H=20,L=4+8), Mel-DCT 18v+10n                 (<=   512 B)

Exported `.k2fn` and `.a5v2` binaries are bit-exact compatible with `./awa-tts` and `web/awa_tts.wasm`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    DEFAULT_GLOTTAL_PHASE_16,
    LOG_STEP_B,
    N_BASE_TOK,
    N_BINS_H,
    N_BINS_N,
    N_PHASE_12,
    N_PHASE_16,
    N_PROS_V2,
    QMAX,
    VOCAB,
    StratifiedAcousticCache,
    build_analytic_spectral_prior,
    build_analytic_spectral_prior_mel,
    build_articulatory_matrix,
    build_cheb_layer_basis,
    build_duration_prior_56,
    build_exp_kernels,
    build_phoneme_factor_matrix,
    build_spike_laplace_cdf,
    calibrate_f0_bias,
    coarticulate_prior,
    compute_prosody_v2_np,
    fit_best_2byte_prior,
    fujisaki_f0_prior,
    make_mel_dct_basis,
    pack_i4_deltas,
    pack_i4_phase,
    pack_i8,
    q_i8_ste,
    range_decode,
    range_encode,
    rd_quant_noclip,
    rn,
    silky_native_loss,
    unpack_i4_deltas,
    unpack_i4_phase,
    unpack_i8,
    vocode_breathy,
    write_wav,
)


# Architecture tables — ID order MUST match src/awa_tts.cpp!
K2FN_ARCH_LIST = ["2kb_shared", "2kb", "15kb", "cn_probe", "cn_probe_s", "cn_probe_l"]
K2FN_ARCHS: Dict[str, dict] = {
    "2kb_shared": dict(
        target_bytes=2048, sep=False, D=24, eh=52, dh=52, el=4, dl=8, ek=7, dk=7, gb_r=6, ch=24, cn=12
    ),
    "2kb": dict(
        target_bytes=2048, sep=True, D=22, eh=28, dh=48, el=4, dl=8, ek=5, dk=7, gb_r=6, ch=24, cn=12
    ),
    "15kb": dict(
        target_bytes=1536, sep=False, D=22, eh=42, dh=42, el=4, dl=8, ek=7, dk=7, gb_r=5, ch=22, cn=12
    ),
    # --- Chinese probe architectures (no byte-budget pressure, for intelligibility PoC) ---
    "cn_probe": dict(
        target_bytes=262144, sep=False, D=48, eh=96, dh=96, el=4, dl=8, ek=7, dk=7, gb_r=8, ch=24, cn=12
    ),
    "cn_probe_s": dict(
        target_bytes=262144, sep=True, D=32, eh=48, dh=96, el=4, dl=8, ek=5, dk=7, gb_r=8, ch=24, cn=12
    ),
    "cn_probe_l": dict(
        target_bytes=262144, sep=False, D=80, eh=160, dh=160, el=6, dl=10, ek=7, dk=7, gb_r=12, ch=32, cn=16
    ),
}

A5V2_ARCH_LIST = ["512b", "640b", "754b"]
A5V2_ARCHS: Dict[str, dict] = {
    "512b": dict(
        target_bytes=512, D=12, H=20, el=4, dl=8, k=7, gb_r=3, pr_r=4, ch=18, cn=10
    ),
    "640b": dict(
        target_bytes=640, D=14, H=24, el=4, dl=8, k=7, gb_r=4, pr_r=4, ch=20, cn=10
    ),
    "754b": dict(
        target_bytes=768, D=16, H=28, el=4, dl=8, k=7, gb_r=4, pr_r=4, ch=20, cn=12
    ),
}

A5HF_ARCH_LIST = ["500b_d16", "500b", "500b_untied"]
A5HF_ARCHS: Dict[str, dict] = {
    "500b_d16": dict(
        target_bytes=512, tied=True, D=16, H=28, el=4, dl=8, k=7, art_r=5, pr_r=3, ch=18, cn=10
    ),
    "500b": dict(
        target_bytes=512, tied=True, D=14, H=24, el=4, dl=8, k=7, art_r=5, pr_r=3, ch=18, cn=10
    ),
    "500b_untied": dict(
        target_bytes=512, tied=False, D=12, H=16, el=4, dl=8, k=7, art_r=5, pr_r=3, ch=18, cn=10
    ),
}

ALL_ARCHS = list(K2FN_ARCHS.keys())  # Chinese fork: only K2FN family is wired up


# ---------------------------------------------------------------------------
# Model 1: K2FN (1.5 - 2.0 KB High-Quality Acoustic Model)
# ---------------------------------------------------------------------------
class AwaVoice2KB(nn.Module):
    format_ext = "k2fn"

    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        c = K2FN_ARCHS[arch]
        self.c = c
        self.ch, self.cn = c["ch"], c["cn"]
        self.mcep_tot = self.ch + self.cn
        self.use_qat = False
        self.frozen_masks = None
        D, eh, dh, el, dl, ek, dk, gb_r = (
            c["D"], c["eh"], c["dh"], c["el"], c["dl"], c["ek"], c["dk"], c["gb_r"]
        )

        self.register_buffer("M_phon", torch.from_numpy(build_phoneme_factor_matrix()))
        self.register_buffer("art", torch.from_numpy(build_articulatory_matrix()))
        s_h = [3.0] + [1.5 / (1.0 + 0.25 * i) for i in range(1, self.ch)]
        s_n = [2.5] + [1.2 / (1.0 + 0.28 * i) for i in range(1, self.cn)]
        self.register_buffer("scale_h", torch.tensor(s_h, dtype=torch.float32))
        self.register_buffer("scale_n", torch.tensor(s_n, dtype=torch.float32))

        self.mcep_mean = nn.Parameter(torch.zeros(self.mcep_tot))
        self.glottal_phase = nn.Parameter(torch.from_numpy(DEFAULT_GLOTTAL_PHASE_16.copy()), requires_grad=False)
        self.durb = nn.Parameter(torch.tensor([1.5, 0.0]))
        self.f0_bias = nn.Parameter(torch.tensor(0.85))
        self.f0_tau = nn.Parameter(torch.tensor([1.8, 1.8]))
        self.f0_lin = nn.Parameter(torch.zeros(N_PROS_V2, 3))
        self.dur_lin = nn.Parameter(torch.zeros(N_PROS_V2, 2))

        self.log_p0 = nn.Parameter(torch.tensor(-0.2))
        self.log_beta = nn.Parameter(torch.tensor(0.6))

        self.q_meta: List[Tuple[str, int, float]] = []
        self.log_steps = nn.ParameterDict()

        def reg_q(name: str, tensor: torch.Tensor, dim: int = -1, rwt: float = 1.0):
            setattr(self, name, nn.Parameter(tensor))
            if dim < 0:
                s0 = tensor.detach().abs().max().clamp_min(0.05) / 8.0
            else:
                s0 = tensor.detach().abs().amax(dim=dim, keepdim=True).clamp_min(0.05) / 8.0
            self.log_steps[name] = nn.Parameter(torch.log(s0))
            self.q_meta.append((name, dim, rwt))

        reg_q("base_dur", torch.zeros(N_BASE_TOK), -1, 0.30)
        reg_q("in_proj", torch.randn(24 + N_PROS_V2, D) / math.sqrt(24 + N_PROS_V2), 0, 0.65)
        if c["sep"]:
            reg_q("enc_dw", torch.randn(D, 1, ek) * 0.25, 2, 0.45)
            reg_q("enc_w1", torch.randn(D, eh) / math.sqrt(D), -1, 1.0)
            reg_q("enc_w2", torch.randn(eh, D) * (0.35 / math.sqrt(eh)), 0, 1.0)
            reg_q("dec_dw", torch.randn(D, 1, dk) * 0.25, 2, 0.45)
            reg_q("dec_w1", torch.randn(D, dh) / math.sqrt(D), -1, 1.0)
            reg_q("dec_w2", torch.randn(dh, D) * (0.35 / math.sqrt(dh)), 0, 1.0)
        else:
            reg_q("dw", torch.randn(D, 1, dk) * 0.25, 2, 0.45)
            reg_q("w1", torch.randn(D, dh) / math.sqrt(D), -1, 1.0)
            reg_q("w2", torch.randn(dh, D) * (0.35 / math.sqrt(dh)), 0, 1.0)

        n_loops = el + dl
        reg_q("gb_u", torch.randn(n_loops * 2, gb_r) * 0.25, -1, 0.55)
        reg_q("gb_v", torch.randn(gb_r, D) * 0.25, -1, 0.55)
        reg_q("pos", torch.randn(4, D) * 0.30, -1, 0.55)
        reg_q("out_v", torch.randn(D, self.ch) * (0.4 / math.sqrt(D)), 0, 0.55)
        reg_q("out_n", torch.randn(D, self.cn) * (0.4 / math.sqrt(D)), 0, 0.35)
        reg_q("dur_w", torch.zeros(D, 2), 0, 0.15)
        reg_q("f0_h", torch.zeros(D, 3), 0, 0.15)
        reg_q("f0_d", torch.zeros(D, 1), -1, 0.15)

    def init_from_cache(self, cache: StratifiedAcousticCache, glottal_phase: Optional[np.ndarray] = None):
        with torch.no_grad():
            dev = self.mcep_mean.device
            if glottal_phase is not None:
                gp = np.asarray(glottal_phase, dtype=np.float32).ravel()[:N_PHASE_16]
                self.glottal_phase.data[: len(gp)].copy_(torch.from_numpy(gp).to(dev))

            stride = max(1, len(cache.train_idx) // 512)
            sample_utts = cache.train_idx[::stride]
            zh_s = torch.cat([cache.zh[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            zn_s = torch.cat([cache.zn[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            f0_s = torch.cat([cache.f0[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            voiced_mask = zh_s[:, 0] > zh_s[:, 0].quantile(0.60)
            self.f0_bias.data.fill_(float(f0_s[voiced_mask].mean()))
            self.durb.data[0] = float(cache.raw[:, 0].float().mean())
            self.mcep_mean.data.copy_(torch.cat([zh_s, zn_s], dim=-1).mean(0))

            dur_sum = torch.zeros(VOCAB, device=dev)
            dur_cnt = torch.zeros(VOCAB, device=dev)
            for u in sample_utts:
                p0, p1 = cache.p_off[u], cache.p_off[u + 1]
                u_ids = cache.ids[p0:p1].long()
                u_d = cache.d[p0:p1].long()
                u_raw0 = cache.raw[p0:p1, 0].float()
                on = u_d > 0
                if on.any():
                    dur_sum.index_add_(0, u_ids[on], u_raw0[on] - self.durb[0])
                    dur_cnt.index_add_(0, u_ids[on], torch.ones(int(on.sum()), device=dev))
            d56 = dur_sum / dur_cnt.clamp_min(1.0)
            wt = (dur_cnt.sqrt() + 0.1).unsqueeze(-1)
            self.base_dur.data.copy_(torch.linalg.lstsq(self.M_phon * wt, d56.unsqueeze(-1) * wt).solution.squeeze(-1))

    def sync_log_steps_from_weights(self, div: float = 10.0):
        with torch.no_grad():
            for name, dim, _ in self.q_meta:
                w = getattr(self, name)
                if dim < 0:
                    s0 = w.abs().max().clamp_min(0.02) / div
                else:
                    s0 = w.abs().amax(dim=dim, keepdim=True).clamp_min(0.02) / div
                self.log_steps[name].data.copy_(torch.log(s0))

    @torch.no_grad()
    def nudge_steps_up(self, delta: float = 0.025):
        for nm, _, _ in self.q_meta:
            self.log_steps[nm].data.add_(delta)

    @torch.no_grad()
    def freeze_current_mask(self):
        masks = {}
        for name, dim, _ in self.q_meta:
            w = getattr(self, name)
            ql = torch.clamp(torch.round(self.log_steps[name] / LOG_STEP_B), -127.0, 127.0)
            s = torch.exp(ql * LOG_STEP_B)
            q_int = torch.clamp(torch.round(w / s), -float(QMAX), float(QMAX))
            m = (q_int != 0).float()
            masks[name] = m
            w_act = (w * m).abs()
            if dim < 0:
                s_need = w_act.max().clamp_min(0.015) / 11.5
            else:
                s_need = w_act.amax(dim=dim, keepdim=True).clamp_min(0.015) / 11.5
            self.log_steps[name].data.copy_(torch.maximum(self.log_steps[name].data, torch.log(s_need)))
        self.frozen_masks = masks

    def _q(self, name: str, rate_acc, sat_acc):
        rwt = self._rwt_map[name]
        fmask = self.frozen_masks[name] if self.frozen_masks is not None else None
        w_q, bits, sat = rd_quant_noclip(
            getattr(self, name), self.log_steps[name], self.use_qat, self.log_p0, self.log_beta, fmask
        )
        return w_q, rate_acc + rwt * bits, sat_acc + sat

    def _run_stack(self, h, mask, loop_offset, loops, gb_mat, dw, w1, w2):
        m = mask[..., None]
        n_loops = self.c["el"] + self.c["dl"]
        hk = dw.shape[-1] // 2
        D = self.c["D"]
        for l in range(loops):
            dl = 1 << (l % 3)
            g = 1.0 + gb_mat[loop_offset + l]
            b = gb_mat[n_loops + loop_offset + l]
            r = (rn(h) * g + b) * m
            r = F.conv1d(r.transpose(1, 2), dw, padding=dl * hk, dilation=dl, groups=D).transpose(1, 2)
            h = h + F.relu(r @ w1) @ w2
        return rn(h)

    def _encode(self, ids, pros, mask):
        if not hasattr(self, "_rwt_map"):
            self._rwt_map = {nm: rwt for nm, _, rwt in self.q_meta}
        q = self.use_qat
        r = ids.new_zeros((), dtype=torch.float32)
        sat = ids.new_zeros((), dtype=torch.float32)
        c = self.c
        base_dur, r, sat = self._q("base_dur", r, sat)
        W_in, r, sat = self._q("in_proj", r, sat)
        gb_u, r, sat = self._q("gb_u", r, sat)
        gb_v, r, sat = self._q("gb_v", r, sat)
        dur_w, r, sat = self._q("dur_w", r, sat)

        bd56 = self.M_phon @ base_dur
        x_in = torch.cat([self.art[ids], pros], dim=-1)
        gb_mat = gb_u @ gb_v
        h = rn(x_in @ W_in)
        if c["sep"]:
            edw, r, sat = self._q("enc_dw", r, sat)
            ew1, r, sat = self._q("enc_w1", r, sat)
            ew2, r, sat = self._q("enc_w2", r, sat)
            h = self._run_stack(h, mask, 0, c["el"], gb_mat, edw, ew1, ew2)
            shared = None
        else:
            dw, r, sat = self._q("dw", r, sat)
            w1, r, sat = self._q("w1", r, sat)
            w2, r, sat = self._q("w2", r, sat)
            h = self._run_stack(h, mask, 0, c["el"], gb_mat, dw, w1, w2)
            shared = (dw, w1, w2)
        dr_d = h @ dur_w + pros @ q_i8_ste(self.dur_lin, q)
        dr = torch.stack([bd56[ids] + dr_d[..., 0] + self.durb[0], dr_d[..., 1] + self.durb[1]], dim=-1)
        return h, dr, gb_mat, shared, r, sat

    def forward_batch(self, ids, pros, mask, ix, x_pos, fm, return_hidden: bool = False):
        q = self.use_qat
        c = self.c
        D = c["D"]
        h, dr, gb_mat, shared, r, sat = self._encode(ids, pros, mask)

        pos, r, sat = self._q("pos", r, sat)
        hd = h.gather(1, ix[..., None].expand(-1, -1, D)) + x_pos @ pos
        if c["sep"]:
            ddw, r, sat = self._q("dec_dw", r, sat)
            dw1, r, sat = self._q("dec_w1", r, sat)
            dw2, r, sat = self._q("dec_w2", r, sat)
            hd = self._run_stack(rn(hd), fm.float(), c["el"], c["dl"], gb_mat, ddw, dw1, dw2)
        else:
            dw, w1, w2 = shared
            hd = self._run_stack(rn(hd), fm.float(), c["el"], c["dl"], gb_mat, dw, w1, w2)

        f0_h, r, sat = self._q("f0_h", r, sat)
        f0_d, r, sat = self._q("f0_d", r, sat)
        f0_q = pros @ q_i8_ste(self.f0_lin, q) + (h @ f0_h)
        f0_f_q = f0_q.gather(1, ix[..., None].expand(-1, -1, 3))
        r0, r1 = x_pos[..., 0], x_pos[..., 1]
        f0_macro = (r1 * r1) * f0_f_q[..., 0] + (2.0 * r0 * r1) * f0_f_q[..., 1] + (r0 * r0) * f0_f_q[..., 2]
        kern_f0 = build_exp_kernels(self.f0_tau[0:1], self.f0_tau[1:2], half_k=5)
        f0 = F.conv1d(f0_macro.unsqueeze(1), kern_f0, padding=5).squeeze(1) + (hd @ f0_d).squeeze(-1) + self.f0_bias

        W_v, r, sat = self._q("out_v", r, sat)
        W_n, r, sat = self._q("out_n", r, sat)
        mu = q_i8_ste(self.mcep_mean, q)
        zh = (hd @ W_v) * self.scale_h + mu[: self.ch]
        zn = (hd @ W_n) * self.scale_n + mu[self.ch :]
        if return_hidden:
            return f0, zh, zn, dr, r, sat, h, hd
        return f0, zh, zn, dr, r, sat

    @torch.no_grad()
    def synthesize_wav(self, ids_list: List[int], pit_list: List[int], device, seed: int = 0) -> np.ndarray:
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        pros = torch.from_numpy(compute_prosody_v2_np(np.array(ids_list), np.array(pit_list))).unsqueeze(0).to(device)
        mask = torch.ones_like(ids, dtype=torch.float32)
        _, dr, _, _, _, _ = self._encode(ids, pros, mask)
        on = (ids == 1) | (ids == 2) | (ids == 4) | (ids >= 8) | (dr[..., 1] > 0)
        d = torch.where(on, dr[..., 0].clamp(0, 6).expm1().round().clamp_min(1), torch.zeros_like(dr[..., 0])).long()
        L = d.sum(1)
        T = int(L.max())
        end = d.cumsum(1)
        f = torch.arange(T, device=device)[None].expand(1, T).contiguous()
        ix = torch.searchsorted(end.contiguous(), f, right=True).clamp(max=d.shape[1] - 1)
        own = d.gather(1, ix).clamp_min(1)
        off = (f - (end.gather(1, ix) - own)).float()
        rel = (off + 0.5) / own
        x_pos = torch.stack(
            (rel, 1 - rel, torch.log1p(own.float()) / 4, torch.minimum(off, own - 1 - off).clamp(0, 8) / 8),
            -1,
        )
        fm = f < L[:, None]
        f0, zh, zn, _, _, _ = self.forward_batch(ids, pros, mask, ix, x_pos, fm)
        Bh = make_mel_dct_basis(N_BINS_H, self.ch, device)
        Bn = make_mel_dct_basis(N_BINS_N, self.cn, device)
        return vocode_breathy(
            f0[0].cpu().numpy(),
            (zh @ Bh)[0].cpu().numpy(),
            (zn @ Bn)[0].cpu().numpy(),
            seed=seed,
            ends=(int(d[0, 0]), int(d[0, -1])),
            fixed_phase=self.glottal_phase.detach().cpu().numpy(),
        )

    @torch.no_grad()
    def measure_exact_bytes(self) -> Tuple[int, float, int]:
        syms_list = []
        n_scales = 0
        n_sat = 0
        for name, _, _ in self.q_meta:
            w = getattr(self, name).detach().float().cpu()
            ql = torch.clamp(torch.round(self.log_steps[name].detach().float().cpu() / LOG_STEP_B), -127, 127)
            n_scales += ql.numel()
            s = torch.exp(ql * LOG_STEP_B)
            q_int = torch.clamp(torch.round(w / s), -QMAX, QMAX)
            if self.frozen_masks is not None:
                q_int = q_int * self.frozen_masks[name].cpu()
            n_sat += int((q_int.abs() >= QMAX).sum().item())
            syms_list.append(q_int.to(torch.int64).numpy().ravel() + QMAX)
        syms = np.concatenate(syms_list)
        _, _, bits = fit_best_2byte_prior(syms)
        meta_bytes = 5 + 6 + 2 + (self.mcep_tot + 2) + (N_PHASE_16 + 2) + 50 + 34 + n_scales + 2
        return meta_bytes + int(math.ceil(bits / 8.0)) + 2, float((syms == QMAX).mean() * 100.0), n_sat

    @torch.no_grad()
    def export_bytes(self) -> bytes:
        arch_id = K2FN_ARCH_LIST.index(self.arch)
        step_bytes = []
        syms_list = []
        for name, _, _ in self.q_meta:
            w = getattr(self, name).detach().float().cpu()
            ql = torch.clamp(torch.round(self.log_steps[name].detach().float().cpu() / LOG_STEP_B), -127, 127)
            step_bytes.append(ql.to(torch.int8).numpy().ravel())
            s = torch.exp(ql * LOG_STEP_B)
            q_int = torch.clamp(torch.round(w / s), -QMAX, QMAX)
            if self.frozen_masks is not None:
                q_int = q_int * self.frozen_masks[name].cpu()
            syms_list.append(q_int.to(torch.int64).numpy().ravel() + QMAX)
        syms = np.concatenate(syms_list)
        p0_b, beta_b, _ = fit_best_2byte_prior(syms)
        bitstream = range_encode(syms, build_spike_laplace_cdf(p0_b, beta_b))
        return b"".join([
            struct.pack("<4sB", b"K2FN", arch_id),
            np.array(
                [float(self.durb[0].detach().cpu()), float(self.durb[1].detach().cpu()), float(self.f0_bias.detach().cpu())],
                dtype="<f2",
            ).tobytes(),
            np.clip(np.round(self.f0_tau.detach().float().cpu().numpy() / (4.0 / 127.0)), -127, 127).astype(np.int8).tobytes(),
            pack_i8(self.mcep_mean),
            pack_i8(self.glottal_phase),
            pack_i8(self.f0_lin),
            pack_i8(self.dur_lin),
            np.concatenate(step_bytes).tobytes(),
            struct.pack("<BB", p0_b, beta_b),
            bitstream,
        ])

    @classmethod
    def from_bytes(cls, data: bytes) -> "AwaVoice2KB":
        magic, arch_id = struct.unpack("<4sB", data[:5])
        assert magic == b"K2FN", f"Expected K2FN, got {magic!r}"
        m = cls(K2FN_ARCH_LIST[arch_id])
        at = 5
        sc = np.frombuffer(data, dtype="<f2", count=3, offset=at).astype(np.float32); at += 6
        m.durb.data.copy_(torch.tensor([sc[0], sc[1]]))
        m.f0_bias.data.fill_(float(sc[2]))
        ftau = np.frombuffer(data, dtype=np.int8, count=2, offset=at).astype(np.float32) * (4.0 / 127.0); at += 2
        m.f0_tau.data.copy_(torch.from_numpy(ftau.copy()))
        vm, at = unpack_i8(data, at, (m.mcep_tot,)); m.mcep_mean.data.copy_(vm)
        vp, at = unpack_i8(data, at, (N_PHASE_16,)); m.glottal_phase.data.copy_(vp)
        vf, at = unpack_i8(data, at, tuple(m.f0_lin.shape)); m.f0_lin.data.copy_(vf)
        vd, at = unpack_i8(data, at, tuple(m.dur_lin.shape)); m.dur_lin.data.copy_(vd)

        q_logs = []
        for name, _, _ in m.q_meta:
            ls = m.log_steps[name]
            cnt = ls.numel()
            ql = torch.from_numpy(
                np.frombuffer(data, dtype=np.int8, count=cnt, offset=at).astype(np.float32).reshape(tuple(ls.shape)).copy()
            )
            at += cnt
            q_logs.append(ql)
        p0_b, beta_b = struct.unpack("<BB", data[at : at + 2]); at += 2
        n_syms = sum(getattr(m, nm).numel() for nm, _, _ in m.q_meta)
        syms = range_decode(data[at:], n_syms, build_spike_laplace_cdf(p0_b, beta_b))
        pos = 0
        for (name, _, _), ql in zip(m.q_meta, q_logs):
            p = getattr(m, name)
            cnt = p.numel()
            s = torch.exp(ql * LOG_STEP_B)
            vals = torch.from_numpy((syms[pos : pos + cnt] - QMAX).astype(np.float32).reshape(tuple(p.shape)).copy()) * s
            p.data.copy_(vals)
            m.log_steps[name].data.copy_(ql * LOG_STEP_B)
            pos += cnt
        m.use_qat = False
        m.frozen_masks = None
        return m


# ---------------------------------------------------------------------------
# Model 2: A5V2 (512 - 768 B Ultra-Compact Acoustic Model)
# ---------------------------------------------------------------------------
class AwaVoiceSub1KB(nn.Module):
    format_ext = "a5v2"

    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        c = A5V2_ARCHS[arch]
        self.c = c
        self.ch, self.cn = c["ch"], c["cn"]
        self.mcep_tot = self.ch + self.cn
        self.use_qat = False
        self.frozen_masks = None
        D, H, el, dl, k, gb_r, pr_r = c["D"], c["H"], c["el"], c["dl"], c["k"], c["gb_r"], c["pr_r"]

        self.register_buffer("M_phon", torch.from_numpy(build_phoneme_factor_matrix()))
        self.register_buffer("art", torch.from_numpy(build_articulatory_matrix()))
        P_h, P_n = build_analytic_spectral_prior(self.ch, self.cn)
        self.register_buffer("prior_h", torch.from_numpy(P_h))
        self.register_buffer("prior_n", torch.from_numpy(P_n))

        s_h = [3.0] + [1.5 / (1.0 + 0.25 * i) for i in range(1, self.ch)]
        s_n = [2.5] + [1.2 / (1.0 + 0.28 * i) for i in range(1, self.cn)]
        self.register_buffer("scale_h", torch.tensor(s_h, dtype=torch.float32))
        self.register_buffer("scale_n", torch.tensor(s_n, dtype=torch.float32))
        self.register_buffer("scale_mu", torch.tensor(s_h + s_n, dtype=torch.float32))

        self.glottal_phase = nn.Parameter(
            torch.from_numpy(DEFAULT_GLOTTAL_PHASE_16[:N_PHASE_12].copy()), requires_grad=False
        )
        self.durb = nn.Parameter(torch.tensor([1.5, 0.0]))
        self.f0_bias = nn.Parameter(torch.tensor(0.85))
        self.f0_tau = nn.Parameter(torch.tensor([1.8, 1.8]))
        self.alpha_prior = nn.Parameter(torch.tensor([0.50, 0.50]))
        self.mcep_dc = nn.Parameter(torch.tensor([-4.5, -5.0]))

        self.log_p0_d = nn.Parameter(torch.tensor(-1.0))
        self.log_beta_d = nn.Parameter(torch.tensor(-0.3))
        self.log_p0_s = nn.Parameter(torch.tensor(0.0))
        self.log_beta_s = nn.Parameter(torch.tensor(0.2))

        self.q_meta: List[Tuple[str, int, int, float]] = []
        self.log_steps = nn.ParameterDict()

        def reg_q(name: str, tensor: torch.Tensor, grp: int, dim: int, rwt: float):
            setattr(self, name, nn.Parameter(tensor))
            if dim < 0:
                s0 = tensor.detach().abs().max().clamp_min(0.04) / 8.0
                self.log_steps[name] = nn.Parameter(torch.log(s0).reshape(()))
            else:
                s0 = tensor.detach().abs().amax(dim=dim, keepdim=True).clamp_min(0.04) / 8.0
                self.log_steps[name] = nn.Parameter(torch.log(s0))
            self.q_meta.append((name, grp, dim, rwt))

        # Group 0: Dense small critical heads
        reg_q("mcep_ac", torch.zeros(self.mcep_tot), 0, -1, 0.12)
        reg_q("base_dur", torch.zeros(N_BASE_TOK), 0, -1, 0.20)
        reg_q("f0_lin", torch.zeros(N_PROS_V2, 3), 0, -1, 0.20)
        reg_q("dur_lin", torch.zeros(N_PROS_V2, 2), 0, -1, 0.20)
        reg_q("dw", torch.randn(D, 1, k) * 0.25, 0, -1, 0.40)
        n_loops = el + dl
        reg_q("gb_u", torch.randn(n_loops * 2, gb_r) * 0.25, 0, -1, 0.45)
        reg_q("gb_v", torch.randn(gb_r, D) * 0.25, 0, -1, 0.45)
        reg_q("pos", torch.randn(4, D) * 0.30, 0, -1, 0.40)
        reg_q("dur_w", torch.zeros(D, 2), 0, -1, 0.15)
        reg_q("f0_h", torch.zeros(D, 3), 0, -1, 0.15)
        reg_q("f0_d", torch.zeros(D, 1), 0, -1, 0.15)

        # Group 1: Main sparse weight matrices
        reg_q("art_proj", torch.randn(24, D) / math.sqrt(24), 1, -1, 0.70)
        reg_q("pros_u", torch.randn(N_PROS_V2, pr_r) / math.sqrt(N_PROS_V2), 1, -1, 0.55)
        reg_q("pros_v", torch.randn(pr_r, D) / math.sqrt(pr_r), 1, -1, 0.55)
        reg_q("w1", torch.randn(D, H) / math.sqrt(D), 1, -1, 1.00)
        reg_q("w2", torch.randn(H, D) * (0.35 / math.sqrt(H)), 1, -1, 1.00)
        reg_q("out_v", torch.randn(D, self.ch) * (0.4 / math.sqrt(D)), 1, 0, 0.55)
        reg_q("out_n", torch.randn(D, self.cn) * (0.4 / math.sqrt(D)), 1, -1, 0.40)

    def init_from_cache(self, cache: StratifiedAcousticCache, glottal_phase: Optional[np.ndarray] = None):
        with torch.no_grad():
            dev = self.mcep_ac.device
            if glottal_phase is not None:
                gp = np.asarray(glottal_phase, dtype=np.float32).ravel()[:N_PHASE_12]
                self.glottal_phase.data[: len(gp)].copy_(torch.from_numpy(gp).to(dev))

            stride = max(1, len(cache.train_idx) // 512)
            sample_utts = cache.train_idx[::stride]
            zh_s = torch.cat([cache.zh[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            zn_s = torch.cat([cache.zn[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            f0_s = torch.cat([cache.f0[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            voiced_mask = zh_s[:, 0] > zh_s[:, 0].quantile(0.60)
            self.f0_bias.data.fill_(float(f0_s[voiced_mask].mean()))
            self.durb.data[0] = float(cache.raw[:, 0].float().mean())

            mu = torch.cat([zh_s, zn_s], dim=-1).mean(0)
            self.mcep_dc.data[0] = mu[0]
            self.mcep_dc.data[1] = mu[self.ch]
            mu_rem = mu.clone()
            mu_rem[0] = 0.0
            mu_rem[self.ch] = 0.0
            self.mcep_ac.data.copy_(mu_rem / self.scale_mu)

            dur_sum = torch.zeros(VOCAB, device=dev)
            dur_cnt = torch.zeros(VOCAB, device=dev)
            for u in sample_utts:
                p0, p1 = cache.p_off[u], cache.p_off[u + 1]
                u_ids = cache.ids[p0:p1].long()
                u_d = cache.d[p0:p1].long()
                u_raw0 = cache.raw[p0:p1, 0].float()
                on = u_d > 0
                if on.any():
                    dur_sum.index_add_(0, u_ids[on], u_raw0[on] - self.durb[0])
                    dur_cnt.index_add_(0, u_ids[on], torch.ones(int(on.sum()), device=dev))
            d56 = dur_sum / dur_cnt.clamp_min(1.0)
            wt = (dur_cnt.sqrt() + 0.1).unsqueeze(-1)
            self.base_dur.data.copy_(torch.linalg.lstsq(self.M_phon * wt, d56.unsqueeze(-1) * wt).solution.squeeze(-1))

    def sync_log_steps_from_weights(self, div: float = 9.0):
        with torch.no_grad():
            for name, _, dim, _ in self.q_meta:
                w = getattr(self, name)
                if dim < 0:
                    s0 = w.abs().max().clamp_min(0.02) / div
                    self.log_steps[name].data.copy_(torch.log(s0).reshape(()))
                else:
                    s0 = w.abs().amax(dim=dim, keepdim=True).clamp_min(0.02) / div
                    self.log_steps[name].data.copy_(torch.log(s0))

    @torch.no_grad()
    def nudge_steps_up(self, delta: float = 0.025):
        for nm, g, _, _ in self.q_meta:
            if g == 1:
                self.log_steps[nm].data.add_(delta)

    @torch.no_grad()
    def freeze_current_mask(self):
        masks = {}
        for name, _, dim, _ in self.q_meta:
            w = getattr(self, name)
            ql = torch.clamp(torch.round(self.log_steps[name] / LOG_STEP_B), -127.0, 127.0)
            s = torch.exp(ql * LOG_STEP_B)
            q_int = torch.clamp(torch.round(w / s), -float(QMAX), float(QMAX))
            m = (q_int != 0).float()
            masks[name] = m
            w_act = (w * m).abs()
            if dim < 0:
                s_need = w_act.max().clamp_min(0.015) / 11.5
                self.log_steps[name].data.copy_(torch.maximum(self.log_steps[name].data, torch.log(s_need).reshape(())))
            else:
                s_need = w_act.amax(dim=dim, keepdim=True).clamp_min(0.015) / 11.5
                self.log_steps[name].data.copy_(torch.maximum(self.log_steps[name].data, torch.log(s_need)))
        self.frozen_masks = masks

    def _q(self, name: str, rate_acc, sat_acc):
        grp, rwt = self._meta_map[name]
        fmask = self.frozen_masks[name] if self.frozen_masks is not None else None
        lp0 = self.log_p0_d if grp == 0 else self.log_p0_s
        lb = self.log_beta_d if grp == 0 else self.log_beta_s
        w_q, bits, sat = rd_quant_noclip(getattr(self, name), self.log_steps[name], self.use_qat, lp0, lb, fmask)
        return w_q, rate_acc + rwt * bits, sat_acc + sat

    def _run_stack(self, h, mask, loop_offset, loops, gb_mat, dw, w1, w2):
        m = mask[..., None]
        n_loops = self.c["el"] + self.c["dl"]
        hk = dw.shape[-1] // 2
        D = self.c["D"]
        for l in range(loops):
            dl = 1 << (l % 3)
            g = 1.0 + gb_mat[loop_offset + l]
            b = gb_mat[n_loops + loop_offset + l]
            r = (rn(h) * g + b) * m
            r = F.conv1d(r.transpose(1, 2), dw, padding=dl * hk, dilation=dl, groups=D).transpose(1, 2)
            h = h + F.relu(r @ w1) @ w2
        return rn(h)

    def _encode(self, ids, pros, mask):
        if not hasattr(self, "_meta_map"):
            self._meta_map = {nm: (grp, rwt) for nm, grp, _, rwt in self.q_meta}
        r = ids.new_zeros((), dtype=torch.float32)
        sat = ids.new_zeros((), dtype=torch.float32)
        c = self.c
        base_dur, r, sat = self._q("base_dur", r, sat)
        dur_lin, r, sat = self._q("dur_lin", r, sat)
        W_art, r, sat = self._q("art_proj", r, sat)
        W_pu, r, sat = self._q("pros_u", r, sat)
        W_pv, r, sat = self._q("pros_v", r, sat)
        gb_u, r, sat = self._q("gb_u", r, sat)
        gb_v, r, sat = self._q("gb_v", r, sat)
        dur_w, r, sat = self._q("dur_w", r, sat)
        dw, r, sat = self._q("dw", r, sat)
        w1, r, sat = self._q("w1", r, sat)
        w2, r, sat = self._q("w2", r, sat)

        bd56 = self.M_phon @ base_dur
        gb_mat = gb_u @ gb_v
        h = rn(self.art[ids] @ W_art + (pros @ W_pu) @ W_pv)
        h = self._run_stack(h, mask, 0, c["el"], gb_mat, dw, w1, w2)
        dr_d = h @ dur_w + pros @ dur_lin
        dr = torch.stack([bd56[ids] + dr_d[..., 0] + self.durb[0], dr_d[..., 1] + self.durb[1]], dim=-1)
        return h, dr, gb_mat, (dw, w1, w2), r, sat

    def forward_batch(self, ids, pros, mask, ix, x_pos, fm, return_hidden: bool = False):
        c = self.c
        D = c["D"]
        h, dr, gb_mat, (dw, w1, w2), r, sat = self._encode(ids, pros, mask)

        pos, r, sat = self._q("pos", r, sat)
        hd = h.gather(1, ix[..., None].expand(-1, -1, D)) + x_pos @ pos
        hd = self._run_stack(rn(hd), fm.float(), c["el"], c["dl"], gb_mat, dw, w1, w2)

        f0_lin, r, sat = self._q("f0_lin", r, sat)
        f0_h, r, sat = self._q("f0_h", r, sat)
        f0_d, r, sat = self._q("f0_d", r, sat)
        f0_q = pros @ f0_lin + (h @ f0_h)
        f0_f_q = f0_q.gather(1, ix[..., None].expand(-1, -1, 3))
        r0, r1 = x_pos[..., 0], x_pos[..., 1]
        f0_macro = (r1 * r1) * f0_f_q[..., 0] + (2.0 * r0 * r1) * f0_f_q[..., 1] + (r0 * r0) * f0_f_q[..., 2]
        kern_f0 = build_exp_kernels(self.f0_tau[0:1], self.f0_tau[1:2], half_k=5)
        f0 = F.conv1d(f0_macro.unsqueeze(1), kern_f0, padding=5).squeeze(1) + (hd @ f0_d).squeeze(-1) + self.f0_bias

        mcep_ac, r, sat = self._q("mcep_ac", r, sat)
        W_v, r, sat = self._q("out_v", r, sat)
        W_n, r, sat = self._q("out_n", r, sat)

        mu = mcep_ac * self.scale_mu
        mu_h = mu[: self.ch].clone(); mu_h[0] = mu_h[0] + self.mcep_dc[0]
        mu_n = mu[self.ch :].clone(); mu_n[0] = mu_n[0] + self.mcep_dc[1]

        f_ids = ids.gather(1, ix)
        ap = self.alpha_prior.clamp(-1.5, 1.5)
        zh = ap[0] * self.prior_h[f_ids] + (hd @ W_v) * self.scale_h + mu_h
        zn = ap[1] * self.prior_n[f_ids] + (hd @ W_n) * self.scale_n + mu_n
        if return_hidden:
            return f0, zh, zn, dr, r, sat, h, hd
        return f0, zh, zn, dr, r, sat

    @torch.no_grad()
    def synthesize_wav(self, ids_list: List[int], pit_list: List[int], device, seed: int = 0) -> np.ndarray:
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        pros = torch.from_numpy(compute_prosody_v2_np(np.array(ids_list), np.array(pit_list))).unsqueeze(0).to(device)
        mask = torch.ones_like(ids, dtype=torch.float32)
        _, dr, _, _, _, _ = self._encode(ids, pros, mask)
        on = (ids == 1) | (ids == 2) | (ids == 4) | (ids >= 8) | (dr[..., 1] > 0)
        d = torch.where(on, dr[..., 0].clamp(0, 6).expm1().round().clamp_min(1), torch.zeros_like(dr[..., 0])).long()
        L = d.sum(1)
        T = int(L.max())
        end = d.cumsum(1)
        f = torch.arange(T, device=device)[None].expand(1, T).contiguous()
        ix = torch.searchsorted(end.contiguous(), f, right=True).clamp(max=d.shape[1] - 1)
        own = d.gather(1, ix).clamp_min(1)
        off = (f - (end.gather(1, ix) - own)).float()
        rel = (off + 0.5) / own
        x_pos = torch.stack(
            (rel, 1 - rel, torch.log1p(own.float()) / 4, torch.minimum(off, own - 1 - off).clamp(0, 8) / 8),
            -1,
        )
        fm = f < L[:, None]
        f0, zh, zn, _, _, _ = self.forward_batch(ids, pros, mask, ix, x_pos, fm)
        Bh = make_mel_dct_basis(N_BINS_H, self.ch, device)
        Bn = make_mel_dct_basis(N_BINS_N, self.cn, device)
        return vocode_breathy(
            f0[0].cpu().numpy(),
            (zh @ Bh)[0].cpu().numpy(),
            (zn @ Bn)[0].cpu().numpy(),
            seed=seed,
            ends=(int(d[0, 0]), int(d[0, -1])),
            fixed_phase=self.glottal_phase.detach().cpu().numpy(),
        )

    @torch.no_grad()
    def _collect_group_syms(self):
        step_parts = []
        syms_g: List[List[np.ndarray]] = [[], []]
        n_sat = 0
        for name, grp, _, _ in self.q_meta:
            w = getattr(self, name).detach().float().cpu()
            ql = torch.clamp(torch.round(self.log_steps[name].detach().float().cpu() / LOG_STEP_B), -127, 127)
            step_parts.append(ql.to(torch.int8).numpy().ravel())
            s = torch.exp(ql * LOG_STEP_B)
            q_int = torch.clamp(torch.round(w / s), -QMAX, QMAX)
            if self.frozen_masks is not None:
                q_int = q_int * self.frozen_masks[name].cpu()
            n_sat += int((q_int.abs() >= QMAX).sum().item())
            syms_g[grp].append(q_int.to(torch.int64).numpy().ravel() + QMAX)
        return np.concatenate(step_parts), np.concatenate(syms_g[0]), np.concatenate(syms_g[1]), n_sat

    @torch.no_grad()
    def measure_exact_bytes(self) -> Tuple[int, float, int]:
        steps, s0, s1, n_sat = self._collect_group_syms()
        _, _, b0 = fit_best_2byte_prior(s0)
        _, _, b1 = fit_best_2byte_prior(s1)
        meta_bytes = 5 + 10 + 2 + 2 + 8 + len(steps) + 6
        est = meta_bytes + int(math.ceil(b0 / 8.0)) + int(math.ceil(b1 / 8.0)) + 4
        zpct = float((np.concatenate([s0, s1]) == QMAX).mean() * 100.0)
        return est, zpct, n_sat

    @torch.no_grad()
    def export_bytes(self) -> bytes:
        arch_id = A5V2_ARCH_LIST.index(self.arch)
        steps, s0, s1, _ = self._collect_group_syms()
        p0_0, b_0, _ = fit_best_2byte_prior(s0)
        p0_1, b_1, _ = fit_best_2byte_prior(s1)
        bs0 = range_encode(s0, build_spike_laplace_cdf(p0_0, b_0))
        bs1 = range_encode(s1, build_spike_laplace_cdf(p0_1, b_1))
        ftau_i8 = np.clip(np.round(self.f0_tau.detach().float().cpu().numpy() / (4.0 / 127.0)), -127, 127).astype(np.int8)
        ap_i8 = np.clip(np.round(self.alpha_prior.detach().float().cpu().numpy() / (1.5 / 127.0)), -127, 127).astype(np.int8)
        sc5 = np.array(
            [
                float(self.durb[0].detach().cpu()), float(self.durb[1].detach().cpu()),
                float(self.f0_bias.detach().cpu()),
                float(self.mcep_dc[0].detach().cpu()), float(self.mcep_dc[1].detach().cpu()),
            ],
            dtype="<f2",
        )
        return b"".join([
            struct.pack("<4sB", b"A5V2", arch_id),
            sc5.tobytes(),
            ftau_i8.tobytes(),
            ap_i8.tobytes(),
            pack_i4_phase(self.glottal_phase),
            steps.tobytes(),
            struct.pack("<BBBBH", p0_0, b_0, p0_1, b_1, len(bs0)),
            bs0,
            bs1,
        ])

    @classmethod
    def from_bytes(cls, data: bytes) -> "AwaVoiceSub1KB":
        magic, arch_id = struct.unpack("<4sB", data[:5])
        assert magic == b"A5V2", f"Expected A5V2, got {magic!r}"
        m = cls(A5V2_ARCH_LIST[arch_id])
        at = 5
        sc = np.frombuffer(data, dtype="<f2", count=5, offset=at).astype(np.float32); at += 10
        m.durb.data.copy_(torch.tensor([sc[0], sc[1]]))
        m.f0_bias.data.fill_(float(sc[2]))
        m.mcep_dc.data.copy_(torch.tensor([sc[3], sc[4]]))
        ftau = np.frombuffer(data, dtype=np.int8, count=2, offset=at).astype(np.float32) * (4.0 / 127.0); at += 2
        m.f0_tau.data.copy_(torch.from_numpy(ftau.copy()))
        ap = np.frombuffer(data, dtype=np.int8, count=2, offset=at).astype(np.float32) * (1.5 / 127.0); at += 2
        m.alpha_prior.data.copy_(torch.from_numpy(ap.copy()))
        vp, at = unpack_i4_phase(data, at); m.glottal_phase.data.copy_(vp)

        q_logs = []
        for name, _, _, _ in m.q_meta:
            ls = m.log_steps[name]
            cnt = ls.numel()
            ql = torch.from_numpy(
                np.frombuffer(data, dtype=np.int8, count=cnt, offset=at).astype(np.float32).reshape(tuple(ls.shape)).copy()
            )
            at += cnt
            q_logs.append(ql)
        p0_0, b_0, p0_1, b_1, len0 = struct.unpack("<BBBBH", data[at : at + 6]); at += 6
        bs0 = data[at : at + len0]; at += len0
        bs1 = data[at:]

        n0 = sum(getattr(m, nm).numel() for nm, g, _, _ in m.q_meta if g == 0)
        n1 = sum(getattr(m, nm).numel() for nm, g, _, _ in m.q_meta if g == 1)
        syms_g = [
            range_decode(bs0, n0, build_spike_laplace_cdf(p0_0, b_0)),
            range_decode(bs1, n1, build_spike_laplace_cdf(p0_1, b_1)),
        ]
        pos = [0, 0]
        for (name, grp, _, _), ql in zip(m.q_meta, q_logs):
            p = getattr(m, name)
            cnt = p.numel()
            s = torch.exp(ql * LOG_STEP_B)
            vals = torch.from_numpy(
                (syms_g[grp][pos[grp] : pos[grp] + cnt] - QMAX).astype(np.float32).reshape(tuple(p.shape)).copy()
            ) * s
            p.data.copy_(vals)
            m.log_steps[name].data.copy_(ql * LOG_STEP_B)
            pos[grp] += cnt
        m.use_qat = False
        m.frozen_masks = None
        return m


# ---------------------------------------------------------------------------
# Model 3: A5HF (<= 512 B Tied-Sign Hopfield FFN + Coarticulated Priors)
# ---------------------------------------------------------------------------
class AwaVoice500B(nn.Module):
    format_ext = "a5hf"
    outputs_mel_spec = True

    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        c = A5HF_ARCHS[arch]
        self.c = c
        self.ch, self.cn = c["ch"], c["cn"]
        self.mcep_tot = self.ch + self.cn
        self.tied = c["tied"]
        self.use_qat = False
        self.frozen_masks = None
        D, H, el, dl, k, art_r, pr_r = c["D"], c["H"], c["el"], c["dl"], c["k"], c["art_r"], c["pr_r"]

        self.register_buffer("art", torch.from_numpy(build_articulatory_matrix()))
        self.register_buffer("L_emb", torch.from_numpy(build_cheb_layer_basis(el + dl)))
        self.register_buffer("prior_dur", torch.from_numpy(build_duration_prior_56()))
        sh_p, sn_p = build_analytic_spectral_prior_mel(64, 32)
        self.register_buffer("prior_sh64", torch.from_numpy(sh_p))
        self.register_buffer("prior_sn32", torch.from_numpy(sn_p))
        mel64 = np.linspace(0.0, math.pi, 64, dtype=np.float64)
        self.register_buffer("Bh64", torch.from_numpy(np.cos(np.outer(np.arange(self.ch), mel64)).astype(np.float32)))
        mel32 = np.linspace(0.0, math.pi, 32, dtype=np.float64)
        self.register_buffer("Bn32", torch.from_numpy(np.cos(np.outer(np.arange(self.cn), mel32)).astype(np.float32)))
        self.register_buffer("coart_k", torch.tensor([[[0.10, 0.22, 0.36, 0.22, 0.10]]], dtype=torch.float32))

        s_h = [3.0] + [1.5 / (1.0 + 0.25 * i) for i in range(1, self.ch)]
        s_n = [2.5] + [1.2 / (1.0 + 0.28 * i) for i in range(1, self.cn)]
        self.register_buffer("scale_h", torch.tensor(s_h, dtype=torch.float32))
        self.register_buffer("scale_n", torch.tensor(s_n, dtype=torch.float32))
        self.register_buffer("scale_mu", torch.tensor(s_h + s_n, dtype=torch.float32))

        self.glottal_phase = nn.Parameter(
            torch.from_numpy(DEFAULT_GLOTTAL_PHASE_16[:N_PHASE_12].copy()), requires_grad=False
        )
        self.durb = nn.Parameter(torch.tensor([1.80, 0.0]))
        self.f0_bias = nn.Parameter(torch.tensor(0.92))
        self.mcep_dc = nn.Parameter(torch.tensor([-4.5, -5.0]))
        self.f0_tau = nn.Parameter(torch.tensor([1.8, 1.8]))
        self.alpha_prior = nn.Parameter(torch.tensor([0.50, 0.50]))
        self.alpha_pros = nn.Parameter(torch.tensor([1.0, 0.50]))

        self.log_p0_d = nn.Parameter(torch.tensor(-1.0))
        self.log_beta_d = nn.Parameter(torch.tensor(-0.3))
        self.log_p0_s = nn.Parameter(torch.tensor(-0.4))
        self.log_beta_s = nn.Parameter(torch.tensor(0.2))

        self.q_meta: List[Tuple[str, int, int, float]] = []
        self.log_steps = nn.ParameterDict()

        def reg_q(name: str, tensor: torch.Tensor, grp: int, dim: int, rwt: float):
            setattr(self, name, nn.Parameter(tensor))
            if dim < 0:
                s0 = tensor.detach().abs().max().clamp_min(0.04) / 8.0
                self.log_steps[name] = nn.Parameter(torch.log(s0).reshape(()))
            else:
                s0 = tensor.detach().abs().amax(dim=dim, keepdim=True).clamp_min(0.04) / 8.0
                self.log_steps[name] = nn.Parameter(torch.log(s0))
            self.q_meta.append((name, grp, dim, rwt))

        reg_q("mcep_ac", torch.zeros(self.mcep_tot), 0, -1, 0.12)
        reg_q("f0_lin", torch.zeros(N_PROS_V2, 3), 0, -1, 0.20)
        reg_q("dw", torch.randn(D, 1, k) * 0.25, 0, -1, 0.40)
        reg_q("film_w", torch.randn(3, 2 * D) * 0.22, 0, -1, 0.45)
        reg_q("pos", torch.randn(4, D) * 0.30, 0, -1, 0.40)
        reg_q("dur_w", torch.zeros(D, 2), 0, -1, 0.15)
        reg_q("f0_h", torch.zeros(D, 3), 0, -1, 0.15)
        reg_q("f0_d", torch.zeros(D, 1), 0, -1, 0.15)
        if self.tied:
            s_init = torch.tensor([0.35 if i % 2 == 0 else -0.35 for i in range(H)], dtype=torch.float32)
            reg_q("ffn_s", s_init, 0, -1, 0.25)

        reg_q("art_u", torch.randn(24, art_r) / math.sqrt(24), 1, -1, 0.65)
        reg_q("art_v", torch.randn(art_r, D) / math.sqrt(art_r), 1, -1, 0.65)
        reg_q("pros_u", torch.randn(N_PROS_V2, pr_r) / math.sqrt(N_PROS_V2), 1, -1, 0.55)
        reg_q("pros_v", torch.randn(pr_r, D) / math.sqrt(pr_r), 1, -1, 0.55)
        reg_q("w1", torch.randn(D, H) / math.sqrt(D), 1, -1, 1.00)
        if not self.tied:
            reg_q("w2", torch.randn(H, D) * (0.35 / math.sqrt(H)), 1, -1, 1.00)
        reg_q("out_v", torch.randn(D, self.ch) * (0.4 / math.sqrt(D)), 1, 0, 0.55)
        reg_q("out_n", torch.randn(D, self.cn) * (0.4 / math.sqrt(D)), 1, -1, 0.45)

    def init_from_cache(self, cache: StratifiedAcousticCache, glottal_phase: Optional[np.ndarray] = None):
        with torch.no_grad():
            dev = self.mcep_ac.device
            if glottal_phase is not None:
                gp = np.asarray(glottal_phase, dtype=np.float32).ravel()[:N_PHASE_12]
                self.glottal_phase.data[: len(gp)].copy_(torch.from_numpy(gp).to(dev))
            stride = max(1, len(cache.train_idx) // 512)
            sample_utts = cache.train_idx[::stride]
            zh_s = torch.cat([cache.zh[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            zn_s = torch.cat([cache.zn[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            f0_s = torch.cat([cache.f0[cache.f_off[u] : cache.f_off[u + 1]].float() for u in sample_utts], dim=0)
            voiced_mask = zh_s[:, 0] > zh_s[:, 0].quantile(0.60)
            self.f0_bias.data.fill_(float(f0_s[voiced_mask].mean()))
            mu = torch.cat([zh_s, zn_s], dim=-1).mean(0)
            self.mcep_dc.data[0] = mu[0]
            self.mcep_dc.data[1] = mu[self.ch]
            mu_rem = mu.clone()
            mu_rem[0] = 0.0
            mu_rem[self.ch] = 0.0
            self.mcep_ac.data.copy_(mu_rem / self.scale_mu)

    @torch.no_grad()
    def clamp_outv_deltas(self):
        ls = self.log_steps["out_v"].data
        med = ls.median()
        ls.clamp_(med - 7.0 * LOG_STEP_B, med + 7.0 * LOG_STEP_B)

    def sync_log_steps_from_weights(self, div: float = 9.0):
        with torch.no_grad():
            for name, _, dim, _ in self.q_meta:
                w = getattr(self, name)
                if dim < 0:
                    s0 = w.abs().max().clamp_min(0.02) / div
                    self.log_steps[name].data.copy_(torch.log(s0).reshape(()))
                else:
                    s0 = w.abs().amax(dim=dim, keepdim=True).clamp_min(0.02) / div
                    ls = torch.log(s0)
                    med = ls.median()
                    self.log_steps[name].data.copy_(ls.clamp(med - 7.0 * LOG_STEP_B, med + 7.0 * LOG_STEP_B))

    @torch.no_grad()
    def nudge_steps_up(self, delta: float = 0.025):
        for nm, g, _, _ in self.q_meta:
            if g == 1:
                self.log_steps[nm].data.add_(delta)
        self.clamp_outv_deltas()

    @torch.no_grad()
    def freeze_current_mask(self):
        self.clamp_outv_deltas()
        masks = {}
        for name, _, dim, _ in self.q_meta:
            w = getattr(self, name)
            ql = torch.clamp(torch.round(self.log_steps[name] / LOG_STEP_B), -127.0, 127.0)
            s = torch.exp(ql * LOG_STEP_B)
            q_int = torch.clamp(torch.round(w / s), -float(QMAX), float(QMAX))
            m = (q_int != 0).float()
            masks[name] = m
            w_act = (w * m).abs()
            if dim < 0:
                s_need = w_act.max().clamp_min(0.015) / 11.5
                self.log_steps[name].data.copy_(torch.maximum(self.log_steps[name].data, torch.log(s_need).reshape(())))
            else:
                s_need = w_act.amax(dim=dim, keepdim=True).clamp_min(0.015) / 11.5
                self.log_steps[name].data.copy_(torch.maximum(self.log_steps[name].data, torch.log(s_need)))
        self.clamp_outv_deltas()
        self.frozen_masks = masks

    def _q(self, name: str, rate_acc, sat_acc):
        grp, rwt = self._meta_map[name]
        fmask = self.frozen_masks[name] if self.frozen_masks is not None else None
        lp0 = self.log_p0_d if grp == 0 else self.log_p0_s
        lb = self.log_beta_d if grp == 0 else self.log_beta_s
        w_q, bits, sat = rd_quant_noclip(getattr(self, name), self.log_steps[name], self.use_qat, lp0, lb, fmask)
        return w_q, rate_acc + rwt * bits, sat_acc + sat

    def _run_stack(self, h, mask, loop_offset, loops, gb_mat, dw, w1, w2_or_s):
        m = mask[..., None]
        hk = dw.shape[-1] // 2
        D = self.c["D"]
        for l in range(loops):
            dl = 1 << (l % 3)
            g = 1.0 + gb_mat[loop_offset + l, :D]
            b = gb_mat[loop_offset + l, D:]
            r = (rn(h) * g + b) * m
            r = F.conv1d(r.transpose(1, 2), dw, padding=dl * hk, dilation=dl, groups=D).transpose(1, 2)
            if self.tied:
                h = h + (F.relu(r @ w1) * w2_or_s) @ w1.T
            else:
                h = h + F.relu(r @ w1) @ w2_or_s
        return rn(h)

    def _encode(self, ids, pros, mask):
        if not hasattr(self, "_meta_map"):
            self._meta_map = {nm: (grp, rwt) for nm, grp, _, rwt in self.q_meta}
        r = ids.new_zeros((), dtype=torch.float32)
        sat = ids.new_zeros((), dtype=torch.float32)
        c = self.c
        art_u, r, sat = self._q("art_u", r, sat)
        art_v, r, sat = self._q("art_v", r, sat)
        pros_u, r, sat = self._q("pros_u", r, sat)
        pros_v, r, sat = self._q("pros_v", r, sat)
        film_w, r, sat = self._q("film_w", r, sat)
        dur_w, r, sat = self._q("dur_w", r, sat)
        dw, r, sat = self._q("dw", r, sat)
        w1, r, sat = self._q("w1", r, sat)
        w2_or_s, r, sat = self._q("ffn_s" if self.tied else "w2", r, sat)

        h = rn((self.art[ids] @ art_u) @ art_v + (pros @ pros_u) @ pros_v)
        gb_mat = self.L_emb @ film_w
        h = self._run_stack(h, mask, 0, c["el"], gb_mat, dw, w1, w2_or_s)
        apros = self.alpha_pros.clamp(-2.0, 2.0)
        dr_d = h @ dur_w
        dur_prior = self.prior_dur[ids] + apros[1] * pros[..., 12]
        dr = torch.stack([dur_prior + dr_d[..., 0] + self.durb[0], dr_d[..., 1] + self.durb[1]], dim=-1)
        return h, dr, gb_mat, (dw, w1, w2_or_s), r, sat

    def forward_batch(self, ids, pros, mask, ix, x_pos, fm, return_hidden: bool = False):
        c = self.c
        D = c["D"]
        h, dr, gb_mat, (dw, w1, w2_or_s), r, sat = self._encode(ids, pros, mask)

        pos, r, sat = self._q("pos", r, sat)
        hd = h.gather(1, ix[..., None].expand(-1, -1, D)) + x_pos @ pos
        hd = self._run_stack(rn(hd), fm.float(), c["el"], c["dl"], gb_mat, dw, w1, w2_or_s)

        f0_lin, r, sat = self._q("f0_lin", r, sat)
        f0_h, r, sat = self._q("f0_h", r, sat)
        f0_d, r, sat = self._q("f0_d", r, sat)
        apros = self.alpha_pros.clamp(-2.0, 2.0)
        f0_q = apros[0] * fujisaki_f0_prior(pros) + pros @ f0_lin + (h @ f0_h)
        f0_f_q = f0_q.gather(1, ix[..., None].expand(-1, -1, 3))
        r0, r1 = x_pos[..., 0], x_pos[..., 1]
        f0_macro = (r1 * r1) * f0_f_q[..., 0] + (2.0 * r0 * r1) * f0_f_q[..., 1] + (r0 * r0) * f0_f_q[..., 2]
        kern_f0 = build_exp_kernels(self.f0_tau[0:1], self.f0_tau[1:2], half_k=5)
        f0 = F.conv1d(f0_macro.unsqueeze(1), kern_f0, padding=5).squeeze(1) + (hd @ f0_d).squeeze(-1) + self.f0_bias

        mcep_ac, r, sat = self._q("mcep_ac", r, sat)
        W_v, r, sat = self._q("out_v", r, sat)
        W_n, r, sat = self._q("out_n", r, sat)

        mu = mcep_ac * self.scale_mu
        mu_h = mu[: self.ch].clone(); mu_h[0] = mu_h[0] + self.mcep_dc[0]
        mu_n = mu[self.ch :].clone(); mu_n[0] = mu_n[0] + self.mcep_dc[1]

        f_ids = ids.gather(1, ix)
        ap = self.alpha_prior.clamp(-1.5, 1.5)
        sh_prior = coarticulate_prior(self.prior_sh64[f_ids], self.coart_k)
        sn_prior = coarticulate_prior(self.prior_sn32[f_ids], self.coart_k)
        sh_p = ap[0] * sh_prior + ((hd @ W_v) * self.scale_h + mu_h) @ self.Bh64
        sn_p = ap[1] * sn_prior + ((hd @ W_n) * self.scale_n + mu_n) @ self.Bn32
        if return_hidden:
            return f0, sh_p, sn_p, dr, r, sat, h, hd
        return f0, sh_p, sn_p, dr, r, sat

    @torch.no_grad()
    def synthesize_wav(self, ids_list: List[int], pit_list: List[int], device, seed: int = 0) -> np.ndarray:
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        pros = torch.from_numpy(compute_prosody_v2_np(np.array(ids_list), np.array(pit_list))).unsqueeze(0).to(device)
        mask = torch.ones_like(ids, dtype=torch.float32)
        _, dr, _, _, _, _ = self._encode(ids, pros, mask)
        on = (ids == 1) | (ids == 2) | (ids == 4) | (ids >= 8) | (dr[..., 1] > 0)
        d = torch.where(on, dr[..., 0].clamp(0, 6).expm1().round().clamp_min(1), torch.zeros_like(dr[..., 0])).long()
        L = d.sum(1)
        T = int(L.max())
        end = d.cumsum(1)
        f = torch.arange(T, device=device)[None].expand(1, T).contiguous()
        ix = torch.searchsorted(end.contiguous(), f, right=True).clamp(max=d.shape[1] - 1)
        own = d.gather(1, ix).clamp_min(1)
        off = (f - (end.gather(1, ix) - own)).float()
        rel = (off + 0.5) / own
        x_pos = torch.stack(
            (rel, 1 - rel, torch.log1p(own.float()) / 4, torch.minimum(off, own - 1 - off).clamp(0, 8) / 8), -1
        )
        fm = f < L[:, None]
        f0, sh64, sn32, _, _, _ = self.forward_batch(ids, pros, mask, ix, x_pos, fm)

        mel_max = math.log1p(12000.0 / 700.0)
        hz_h = torch.linspace(0.0, 12000.0, N_BINS_H, device=device)
        u_h = (torch.log1p(hz_h / 700.0) / mel_max) * 63.0
        i0 = u_h.long().clamp(max=62); fr = (u_h - i0.float()).view(1, 1, -1)
        sh257 = sh64[..., i0] * (1.0 - fr) + sh64[..., i0 + 1] * fr
        hz_n = torch.linspace(0.0, 12000.0, N_BINS_N, device=device)
        u_n = (torch.log1p(hz_n / 700.0) / mel_max) * 31.0
        j0 = u_n.long().clamp(max=30); fn = (u_n - j0.float()).view(1, 1, -1)
        sn129 = sn32[..., j0] * (1.0 - fn) + sn32[..., j0 + 1] * fn
        return vocode_breathy(
            f0[0].cpu().numpy(),
            sh257[0].cpu().numpy(),
            sn129[0].cpu().numpy(),
            seed=seed,
            ends=(int(d[0, 0]), int(d[0, -1])),
            fixed_phase=self.glottal_phase.detach().cpu().numpy(),
        )

    @torch.no_grad()
    def _collect_group_syms(self):
        step_blob = bytearray()
        syms_g: List[List[np.ndarray]] = [[], []]
        n_sat = 0
        for name, grp, dim, _ in self.q_meta:
            w = getattr(self, name).detach().float().cpu()
            ql = torch.clamp(torch.round(self.log_steps[name].detach().float().cpu() / LOG_STEP_B), -127, 127)
            if dim < 0:
                step_blob.extend(ql.to(torch.int8).numpy().ravel().tobytes())
                s = torch.exp(ql * LOG_STEP_B)
            else:
                packed = pack_i4_deltas(ql.numpy().ravel())
                step_blob.extend(packed)
                ql_rec, _ = unpack_i4_deltas(packed, 0, self.ch)
                s = torch.exp(torch.from_numpy(ql_rec).reshape(tuple(ql.shape)) * LOG_STEP_B)
            q_int = torch.clamp(torch.round(w / s), -QMAX, QMAX)
            if self.frozen_masks is not None:
                q_int = q_int * self.frozen_masks[name].cpu()
            n_sat += int((q_int.abs() >= QMAX).sum().item())
            syms_g[grp].append(q_int.to(torch.int64).numpy().ravel() + QMAX)
        return bytes(step_blob), np.concatenate(syms_g[0]), np.concatenate(syms_g[1]), n_sat

    @torch.no_grad()
    def measure_exact_bytes(self) -> Tuple[int, float, int]:
        step_blob, s0, s1, n_sat = self._collect_group_syms()
        _, _, b0 = fit_best_2byte_prior(s0)
        _, _, b1 = fit_best_2byte_prior(s1)
        meta_bytes = 5 + 10 + 6 + 8 + len(step_blob) + 6
        est = meta_bytes + int(math.ceil(b0 / 8.0)) + int(math.ceil(b1 / 8.0)) + 4
        zpct = float((np.concatenate([s0, s1]) == QMAX).mean() * 100.0)
        return est, zpct, n_sat

    @torch.no_grad()
    def export_bytes(self) -> bytes:
        arch_id = A5HF_ARCH_LIST.index(self.arch)
        step_blob, s0, s1, _ = self._collect_group_syms()
        p0_0, b_0, _ = fit_best_2byte_prior(s0)
        p0_1, b_1, _ = fit_best_2byte_prior(s1)
        bs0 = range_encode(s0, build_spike_laplace_cdf(p0_0, b_0))
        bs1 = range_encode(s1, build_spike_laplace_cdf(p0_1, b_1))
        ftau_i8 = np.clip(np.round(self.f0_tau.detach().float().cpu().numpy() / (4.0 / 127.0)), -127, 127).astype(np.int8)
        ap_i8 = np.clip(np.round(self.alpha_prior.detach().float().cpu().numpy() / (1.5 / 127.0)), -127, 127).astype(np.int8)
        apros_i8 = np.clip(np.round(self.alpha_pros.detach().float().cpu().numpy() / (2.0 / 127.0)), -127, 127).astype(np.int8)
        sc5 = np.array(
            [
                float(self.durb[0].detach().cpu()), float(self.durb[1].detach().cpu()),
                float(self.f0_bias.detach().cpu()),
                float(self.mcep_dc[0].detach().cpu()), float(self.mcep_dc[1].detach().cpu()),
            ],
            dtype="<f2",
        )
        return b"".join([
            struct.pack("<4sB", b"A5HF", arch_id),
            sc5.tobytes(),
            ftau_i8.tobytes(),
            ap_i8.tobytes(),
            apros_i8.tobytes(),
            pack_i4_phase(self.glottal_phase),
            step_blob,
            struct.pack("<BBBBH", p0_0, b_0, p0_1, b_1, len(bs0)),
            bs0,
            bs1,
        ])

    @classmethod
    def from_bytes(cls, data: bytes) -> "AwaVoice500B":
        magic, arch_id = struct.unpack("<4sB", data[:5])
        assert magic == b"A5HF", f"Expected A5HF, got {magic!r}"
        m = cls(A5HF_ARCH_LIST[arch_id])
        at = 5
        sc = np.frombuffer(data, dtype="<f2", count=5, offset=at).astype(np.float32); at += 10
        m.durb.data.copy_(torch.tensor([sc[0], sc[1]]))
        m.f0_bias.data.fill_(float(sc[2]))
        m.mcep_dc.data.copy_(torch.tensor([sc[3], sc[4]]))
        ftau = np.frombuffer(data, dtype=np.int8, count=2, offset=at).astype(np.float32) * (4.0 / 127.0); at += 2
        m.f0_tau.data.copy_(torch.from_numpy(ftau.copy()))
        ap = np.frombuffer(data, dtype=np.int8, count=2, offset=at).astype(np.float32) * (1.5 / 127.0); at += 2
        m.alpha_prior.data.copy_(torch.from_numpy(ap.copy()))
        apros = np.frombuffer(data, dtype=np.int8, count=2, offset=at).astype(np.float32) * (2.0 / 127.0); at += 2
        m.alpha_pros.data.copy_(torch.from_numpy(apros.copy()))
        vp, at = unpack_i4_phase(data, at); m.glottal_phase.data.copy_(vp)

        q_logs = []
        for name, _, dim, _ in m.q_meta:
            ls = m.log_steps[name]
            if dim < 0:
                ql = torch.tensor(float(np.frombuffer(data, dtype=np.int8, count=1, offset=at)[0]))
                at += 1
            else:
                ql_np, at = unpack_i4_deltas(data, at, m.ch)
                ql = torch.from_numpy(ql_np.reshape(tuple(ls.shape)).copy())
            q_logs.append(ql)
        p0_0, b_0, p0_1, b_1, len0 = struct.unpack("<BBBBH", data[at : at + 6]); at += 6
        bs0 = data[at : at + len0]; at += len0
        bs1 = data[at:]

        n0 = sum(getattr(m, nm).numel() for nm, g, _, _ in m.q_meta if g == 0)
        n1 = sum(getattr(m, nm).numel() for nm, g, _, _ in m.q_meta if g == 1)
        syms_g = [
            range_decode(bs0, n0, build_spike_laplace_cdf(p0_0, b_0)),
            range_decode(bs1, n1, build_spike_laplace_cdf(p0_1, b_1)),
        ]
        pos = [0, 0]
        for (name, grp, _, _), ql in zip(m.q_meta, q_logs):
            p = getattr(m, name)
            cnt = p.numel()
            s = torch.exp(ql * LOG_STEP_B)
            vals = torch.from_numpy(
                (syms_g[grp][pos[grp] : pos[grp] + cnt] - QMAX).astype(np.float32).reshape(tuple(p.shape)).copy()
            ) * s
            p.data.copy_(vals)
            m.log_steps[name].data.copy_(ql * LOG_STEP_B)
            pos[grp] += cnt
        m.use_qat = False
        m.frozen_masks = None
        return m


# ---------------------------------------------------------------------------
# Evaluation, Binary Inspection & Unified 3-Stage Training Loop
# ---------------------------------------------------------------------------
def build_model(arch: str) -> nn.Module:
    if arch in K2FN_ARCHS:
        return AwaVoice2KB(arch)
    if arch in A5V2_ARCHS:
        return AwaVoiceSub1KB(arch)
    if arch in A5HF_ARCHS:
        return AwaVoice500B(arch)
    raise ValueError(f"Unknown --arch {arch!r}. Choices: {ALL_ARCHS}")


def load_binary(path: str) -> nn.Module:
    data = open(path, "rb").read()
    magic = data[:4]
    if magic == b"K2FN":
        return AwaVoice2KB.from_bytes(data)
    if magic == b"A5V2":
        return AwaVoiceSub1KB.from_bytes(data)
    if magic == b"A5HF":
        return AwaVoice500B.from_bytes(data)
    raise ValueError(f"Unsupported binary magic {magic!r} in {path}")


@torch.no_grad()
def evaluate_model(model: nn.Module, cache: StratifiedAcousticCache, val_batches) -> Tuple[str, np.ndarray]:
    stats = []
    mel_out = getattr(model, "outputs_mel_spec", False)
    Bh_id = torch.eye(64, device=cache.Bh.device) if mel_out else cache.Bh
    Bn_id = torch.eye(32, device=cache.Bn.device) if mel_out else cache.Bn
    for batch in val_batches:
        ids, pros, mask, raw, d, ix, x_pos, fm = batch[:8]
        f0_p, zh_p, zn_p, dr, _, _ = model.forward_batch(ids, pros, mask.float(), ix, x_pos, fm)
        _, m = silky_native_loss(f0_p, zh_p, zn_p, dr, batch, Bh_id, Bn_id)
        stats.append(m)
    m = np.mean(stats, axis=0)
    extra = ""
    if hasattr(model, "alpha_prior"):
        ap = model.alpha_prior.detach().cpu().numpy()
        extra = f" | ap=({ap[0]:.2f},{ap[1]:.2f})"
    msg = (
        f"v={m[0]:.2f}(ld {m[1]:.2f}/pk {m[2]:.2f}) n={m[3]:.2f}(br {m[4]:.2f}) "
        f"harsh={m[8]:+.2f}dB | p={m[5]:.0f}c({m[6]:+.0f}c) dur={m[7]:.3f}{extra}"
    )
    return msg, m


def score_metrics(m: np.ndarray) -> float:
    return float(
        m[0] + 1.2 * m[1] + 1.2 * m[2] + 0.9 * m[3] + 1.3 * m[4] + m[5] / 60.0 + 4.5 * m[7] + 0.5 * abs(m[8])
    )


def verify_binary(path: str) -> None:
    raw = open(path, "rb").read()
    model = load_binary(path)
    repacked = model.export_bytes()
    est, zpct, nsat = model.measure_exact_bytes()
    n_params = sum(getattr(model, item[0]).numel() for item in model.q_meta)
    n_scales = sum(model.log_steps[item[0]].numel() for item in model.q_meta)
    print(
        f"[VERIFY] {path}: magic={raw[:4].decode()} arch={model.arch} | "
        f"size={len(raw)} B (repacked={len(repacked)} B, exact_match={raw == repacked}) | "
        f"params={n_params:,} scales={n_scales} zero={zpct:.1f}% sat15={nsat}"
    )
    assert raw == repacked, "Round-trip binary mismatch!"


def main():
    ap = argparse.ArgumentParser(description="Train awa-tts K2FN (1.5-2.0 KB) or A5V2 (512-768 B) voice model.")
    ap.add_argument("--arch", default="2kb", choices=ALL_ARCHS, help="Model architecture preset.")
    ap.add_argument("--cache", default="data/acoustic_cache.pt", help="Path to acoustic feature cache (.pt).")
    ap.add_argument("--samples", default=None, help="Optional JSON list of {ids, pit} samples for WAV export.")
    ap.add_argument("--glottal-phase", default=None, help="Optional .npy file with 12 or 16 loud-vowel glottal phase coeffs.")
    ap.add_argument("--target-bytes", type=int, default=None, help="Override strict byte budget (defaults to arch preset).")
    ap.add_argument("--steps", type=int, default=None, help="Total training steps (default: 30000 for K2FN, 26000 for A5V2).")
    ap.add_argument("--batch-size", type=int, default=256, help="Mini-batch size in utterances.")
    ap.add_argument("--lr", type=float, default=None, help="Peak learning rate (default: 4.5e-3 K2FN, 5.0e-3 A5V2).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    ap.add_argument("--monitor-samples", default=None, help="JSON list of {ids,pit} to synthesize during training.")
    ap.add_argument("--monitor-every", type=int, default=500, help="Synthesize monitor samples every N steps.")
    ap.add_argument("--fp32-only", action="store_true", help="Chinese probe: skip RD/quant/freeze stages, train pure FP32.")
    ap.add_argument("--save-pt", default=None, help="Save FP32 (EMA) state_dict to this path at the end.")
    ap.add_argument("--no-amp", action="store_true", help="Disable CUDA autocast (use plain FP32; best for T4).")
    ap.add_argument("--init-pt", default=None, help="Initialize weights from a saved FP32 state_dict (.pt) before training/QAT.")
    ap.add_argument("--resume", action="store_true", help="Resume training from partial checkpoint given by --init-pt (state_dict+step+optimizer+ema).")
    ap.add_argument("--st-fp32", type=int, default=None, help="Override step at which QAT/RD starts (e.g. 1 for pure QAT fine-tune).")
    ap.add_argument("--st-freeze", type=int, default=None, help="Override step at which Freeze-Mask starts.")
    ap.add_argument("--out-dir", default="out", help="Output directory for model binary & optional WAVs.")
    ap.add_argument("--verify-bin", default=None, help="Inspect and round-trip verify an existing .k2fn or .a5v2 file.")
    args = ap.parse_args()

    if args.verify_bin:
        verify_binary(args.verify_bin)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    is_hf = args.arch in A5HF_ARCHS
    is_sub1kb = (args.arch in A5V2_ARCHS) or is_hf
    cfg = A5HF_ARCHS[args.arch] if is_hf else (A5V2_ARCHS[args.arch] if args.arch in A5V2_ARCHS else K2FN_ARCHS[args.arch])
    target_b = args.target_bytes or cfg["target_bytes"]
    total_steps = args.steps or (26000 if is_sub1kb else 30000)
    peak_lr = args.lr or (5.0e-3 if is_sub1kb else 4.5e-3)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    cache = StratifiedAcousticCache(args.cache, cfg["ch"], cfg["cn"], device)
    glottal_phase = np.load(args.glottal_phase) if args.glottal_phase else None

    val_batches = [
        cache.get_batch(cache.val_idx[k : k + 64], include_true_spec=True)
        for k in range(0, len(cache.val_idx), 64)
    ]
    train_idx = sorted(cache.train_idx, key=lambda u: int(cache.f_off[u + 1] - cache.f_off[u]))
    pre_batches = [
        cache.get_batch(train_idx[k : k + args.batch_size], include_true_spec=False)
        for k in range(0, len(train_idx), args.batch_size)
    ]
    cal_batches = pre_batches[:: max(1, len(pre_batches) // 10)]

    model = build_model(args.arch).to(device)
    model.init_from_cache(cache, glottal_phase=glottal_phase)
    start_step = 0
    resume_ck = None
    if args.init_pt:
        ck = torch.load(args.init_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"Initialized weights from {args.init_pt}", flush=True)
        if args.resume and "step" in ck:
            resume_ck = ck
            start_step = int(ck["step"])
            print(f"Resuming training at step {start_step}", flush=True)
    model_cls = type(model)
    b_init = model.export_bytes()
    model_cls.from_bytes(b_init)

    n_qparams = sum(getattr(model, item[0]).numel() for item in model.q_meta)
    n_scales = sum(model.log_steps[item[0]].numel() for item in model.q_meta)
    print(
        f"=== AWA-TTS {args.arch} ({model.format_ext.upper()}, target <= {target_b} B): "
        f"{n_qparams:,} 5-bit params, {n_scales} scales, init={len(b_init)} B, steps={total_steps} ===",
        flush=True,
    )

    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in ps if p.dim() > 1], "weight_decay": 1e-4},
            {"params": [p for p in ps if p.dim() <= 1], "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.98),
        fused=(device.type == "cuda"),
    )
    ema = [p.detach().clone() for p in ps]
    if resume_ck is not None:
        if "opt" in resume_ck:
            opt.load_state_dict(resume_ck["opt"])
        if "ema" in resume_ck:
            ema = [e.to(device).clone() for e in resume_ck["ema"]]
        print(f"Restored optimizer/EMA state from step {start_step}", flush=True)

    def swap_ema():
        for p, e in zip(ps, ema):
            tmp = p.data.clone()
            p.data.copy_(e)
            e.copy_(tmp)

    st_fp32 = int(total_steps * (0.23 if is_sub1kb else 0.24))
    st_freeze = int(total_steps * (0.56 if is_sub1kb else 0.54))
    if args.fp32_only:
        st_fp32 = total_steps + 1
        st_freeze = total_steps + 1
    if args.st_fp32 is not None:
        st_fp32 = args.st_fp32
    if args.st_freeze is not None:
        st_freeze = args.st_freeze
    teacher_fp32 = None
    lam = 4e-4 if is_sub1kb else 3e-4
    lam3 = 0.0
    monitor_samples = json.load(open(args.monitor_samples)) if args.monitor_samples else []
    mon_dir = os.path.join(args.out_dir, f"monitor_{args.arch}")
    if monitor_samples:
        os.makedirs(mon_dir, exist_ok=True)
    t0 = time.time()
    step = start_step
    best_sc = 1e9
    best_blob: Optional[bytes] = None
    order = list(range(len(pre_batches)))

    use_amp = device.type == "cuda" and not args.no_amp
    while step < total_steps:
        random.shuffle(order)
        for bi in order:
            if step >= total_steps:
                break
            model.use_qat = step >= st_fp32
            if step < st_fp32:
                zf = step / max(1, st_fp32)
                lr = peak_lr * (min(1.0, (step + 1) / 300.0) * (0.7 + 0.3 * math.cos(math.pi * zf)))
            elif step < st_freeze:
                lr = peak_lr * (0.40 if is_sub1kb else 0.38)
            else:
                zq = (step - st_freeze) / max(1, total_steps - st_freeze)
                lr = peak_lr * 0.30 * (0.5 + 0.5 * math.cos(math.pi * zq)) + 2e-5
            for g in opt.param_groups:
                g["lr"] = lr

            batch = pre_batches[bi]
            ids, pros, mask, raw, d, ix, x_pos, fm = batch[:8]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                f0_p, zh_p, zn_p, dr, rate_bits, sat_pen, h_p, hd_p = model.forward_batch(
                    ids, pros, mask.float(), ix, x_pos, fm, return_hidden=True
                )
                Bh_l = torch.eye(64, device=device) if is_hf else cache.Bh
                Bn_l = torch.eye(32, device=device) if is_hf else cache.Bn
                loss, _ = silky_native_loss(f0_p, zh_p, zn_p, dr, batch, Bh_l, Bn_l)
                if teacher_fp32 is not None:
                    with torch.no_grad():
                        _, zh_f, zn_f, _, _, _, h_f, hd_f = teacher_fp32.forward_batch(
                            ids, pros, mask.float(), ix, x_pos, fm, return_hidden=True
                        )
                    m_p = mask.float().unsqueeze(-1)
                    m_f = fm.float().unsqueeze(-1)
                    l_h_sd = ((h_p - h_f).pow(2) * m_p).sum() / (m_p.sum() * h_p.shape[-1]).clamp_min(1.0)
                    l_hd_sd = ((hd_p - hd_f).pow(2) * m_f).sum() / (m_f.sum() * hd_p.shape[-1]).clamp_min(1.0)
                    dv_sd = (zh_p - zh_f) if is_hf else ((zh_p - zh_f) @ cache.Bh)
                    dn_sd = (zn_p - zn_f) if is_hf else ((zn_p - zn_f) @ cache.Bn)
                    l_v_sd = (dv_sd.pow(2).mean(-1) * fm.float()).sum() / fm.float().sum().clamp_min(1.0)
                    l_n_sd = (dn_sd.pow(2).mean(-1) * fm.float()).sum() / fm.float().sum().clamp_min(1.0)
                    r_term = (lam * rate_bits) if model.frozen_masks is None else (lam3 * rate_bits)
                    w_h, w_hd = (0.9, 1.6) if is_sub1kb else (1.0, 1.8)
                    loss = loss + w_h * l_h_sd + w_hd * l_hd_sd + 0.8 * l_v_sd + 1.5 * l_n_sd + r_term + 0.08 * sat_pen
            loss.backward()
            nn.utils.clip_grad_norm_(ps, 1.5)
            opt.step()
            if hasattr(model, "clamp_outv_deltas"):
                model.clamp_outv_deltas()
            step += 1
            if monitor_samples and step % args.monitor_every == 0:
                model.eval()
                for k, smp in enumerate(monitor_samples):
                    mw = model.synthesize_wav(smp["ids"], smp["pit"], device, seed=0)
                    write_wav(os.path.join(mon_dir, f"step_{step:05d}_{k}.wav"), mw)
                model.train()
            torch._foreach_lerp_(ema, [p.detach() for p in ps], 1.0 - min(0.9985, step / (step + 100.0)))

            if args.save_pt and step % 250 == 0 and step < total_steps:
                tmp_ck = args.save_pt + ".part"
                torch.save({"arch": args.arch, "state_dict": model.state_dict(), "step": step,
                            "opt": opt.state_dict(), "ema": [e.detach().cpu() for e in ema]}, tmp_ck)
                os.replace(tmp_ck, args.save_pt)

            if step == st_fp32:
                model.use_qat = False
                ev, _ = evaluate_model(model, cache, val_batches)
                print(f"  step {step:5d} FP32 ({time.time()-t0:5.1f}s) | {ev}", flush=True)
                teacher_fp32 = copy.deepcopy(model).eval().requires_grad_(False)
                model.sync_log_steps_from_weights(div=9.0 if is_sub1kb else 10.0)
                ema = [p.detach().clone() for p in ps]
            elif st_fp32 < step < st_freeze and step % (100 if is_sub1kb else 120) == 0:
                swap_ema()
                est_b, _, _ = model.measure_exact_bytes()
                swap_ema()
                prog = min(1.0, (step - st_fp32) / max(1.0, (st_freeze - st_fp32) * 0.72))
                margin, ramp = (14, 180) if is_sub1kb else (36, 380)
                cur_t = int((target_b - margin) + (1.0 - prog) * ramp)
                if est_b > cur_t + (4 if is_sub1kb else 6):
                    lam = min(0.08, lam * (1.05 + 0.0006 * (est_b - cur_t)))
                elif est_b < cur_t - (8 if is_sub1kb else 10):
                    lam = max(1e-5, lam * 0.94)
            elif step == st_freeze:
                for p, e in zip(ps, ema):
                    p.data.copy_(e)
                guard = 10 if is_sub1kb else 22
                for _ in range(40):
                    eb, zpct, nsat = model.measure_exact_bytes()
                    if eb <= target_b - guard:
                        break
                    model.nudge_steps_up(0.025)
                model.freeze_current_mask()
                ema = [p.detach().clone() for p in ps]
                blob = model.export_bytes()
                rebuilt = model_cls.from_bytes(blob).to(device).eval()
                ev, m = evaluate_model(rebuilt, cache, val_batches)
                _, zpct, nsat = model.measure_exact_bytes()
                if len(blob) <= target_b:
                    best_blob = blob
                    best_sc = score_metrics(m)
                print(f"  step {step:5d} FREEZE-MASK z={zpct:.1f}% sat={nsat} | {ev} | {len(blob)} B", flush=True)
            elif step > st_freeze and step % (160 if is_sub1kb else 180) == 0:
                swap_ema()
                eb, _, _ = model.measure_exact_bytes()
                swap_ema()
                if eb > target_b - (4 if is_sub1kb else 8):
                    lam3 = max(4e-5, lam3 * 1.4) if lam3 > 0 else 4e-5
                elif eb <= target_b - (12 if is_sub1kb else 18):
                    lam3 = 0.0

            if step > st_fp32 and step != st_freeze and (step % 3000 == 0 or step == total_steps):
                swap_ema()
                model.eval()
                calibrate_f0_bias(model, cal_batches)
                blob = model.export_bytes()
                rebuilt = model_cls.from_bytes(blob).to(device).eval()
                ev, m = evaluate_model(rebuilt, cache, val_batches)
                _, zpct, nsat = model.measure_exact_bytes()
                sc = score_metrics(m)
                tag = ""
                if len(blob) <= target_b and sc < best_sc:
                    best_sc = sc
                    best_blob = blob
                    tag = " *BEST*"
                stage = "RD" if model.frozen_masks is None else f"FM(l3={lam3:.0e})"
                print(
                    f"  step {step:5d} {stage:11s} ({time.time()-t0:5.1f}s) | {ev} | "
                    f"z={zpct:.1f}% sat={nsat} {len(blob)} B{tag}",
                    flush=True,
                )
                model.train()
                swap_ema()

    if best_blob is None:
        swap_ema()
        calibrate_f0_bias(model, cal_batches)
        for _ in range(40):
            blob = model.export_bytes()
            if len(blob) <= target_b:
                break
            model.nudge_steps_up(0.025)
        best_blob = blob
        swap_ema()

    bin_path = os.path.join(args.out_dir, f"awa-voice-{args.arch}.{model.format_ext}")
    with open(bin_path, "wb") as f:
        f.write(best_blob)
    rebuilt = model_cls.from_bytes(best_blob).to(device).eval()
    ev, _ = evaluate_model(rebuilt, cache, val_batches)
    assert len(best_blob) <= target_b, f"Model exceeded byte budget: {len(best_blob)} > {target_b}"
    print(f"\n[DONE {args.arch}] EXACT {len(best_blob)} B (<= {target_b} B) -> {bin_path}\n  {ev}", flush=True)

    if args.save_pt:
        swap_ema()
        torch.save({"arch": args.arch, "state_dict": model.state_dict()}, args.save_pt)
        swap_ema()
        print(f"Saved FP32 EMA weights -> {args.save_pt}", flush=True)

    if args.samples:
        samples = json.load(open(args.samples))
        wav_dir = os.path.join(args.out_dir, f"wav_{args.arch}")
        os.makedirs(wav_dir, exist_ok=True)
        for k, s in enumerate(samples):
            wav = rebuilt.synthesize_wav(s["ids"], s["pit"], device, seed=0)
            write_wav(os.path.join(wav_dir, f"sample_{k:02d}.wav"), wav)
        print(f"Saved {len(samples)} sample WAVs -> {wav_dir}", flush=True)


if __name__ == "__main__":
    main()
