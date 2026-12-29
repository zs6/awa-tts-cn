#!/usr/bin/env python3
"""Build awa-tts acoustic cache (.pt) from Baker (BZNSYP) for the Chinese fork.

Feature contract (must match train/common.py StratifiedAcousticCache):
  ids  [N_phon]  int16  zh-l1-1 phone ids (0..37)
  pit  [N_phon]  int8   tone 1..5 on every phone of the syllable (0 for breaks)
  d    [N_phon]  int16  frame durations (hop 256 @ 24 kHz)
  raw  [N_phon,2] f32   [log1p(d), is_active_logit]
  p_off [U+1] int64, f_off [U+1] int64
  f0   [N_frame] f32    log(F0_Hz / 200)
  sh   [N_frame,64] f16 log-amplitude at 64 mel-spaced freqs (0..12 kHz), harmonic part
  sn   [N_frame,32] f16 log-amplitude at 32 mel-spaced freqs (0..12 kHz), noise part
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cn_frontend as fe  # noqa: E402

SR_OUT = 24000
HOP = 256
N_FFT = 512
N_BINS = N_FFT // 2 + 1
MEL_MAX = math.log1p(12000.0 / 700.0)
FREQ_H = 700.0 * np.expm1(np.linspace(0.0, MEL_MAX, 64))
FREQ_N = 700.0 * np.expm1(np.linspace(0.0, MEL_MAX, 32))
BIN_POS_H = FREQ_H / (SR_OUT / 2.0) * (N_BINS - 1)
BIN_POS_N = FREQ_N / (SR_OUT / 2.0) * (N_BINS - 1)
FRAME_MS = 1000.0 * HOP / SR_OUT


# ---------------------------------------------------------------------------
# Phone sequence from Baker pinyin line
# ---------------------------------------------------------------------------
def pinyin_line_to_syllables(pinyin_line: str) -> List[Tuple[str, int]]:
    out = []
    for tok in re.findall(r"[a-zü]+[1-5]", pinyin_line.strip().lower()):
        m = re.match(r"^([a-zü]+)([1-5])$", tok)
        base = m.group(1).replace("ü", "v")
        out.append((base, int(m.group(2))))
    return out


# ---------------------------------------------------------------------------
# Signal features
# ---------------------------------------------------------------------------
def _resample_24k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR_OUT:
        return wav.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(sr, SR_OUT)
    return resample_poly(wav, SR_OUT // g, sr // g).astype(np.float32)


def _sample_mel(L: np.ndarray, positions: np.ndarray) -> np.ndarray:
    i0 = np.floor(positions).astype(int)
    i1 = np.minimum(i0 + 1, N_BINS - 1)
    a = (positions - i0).astype(np.float32)
    return ((1.0 - a) * L[:, i0] + a * L[:, i1]).astype(np.float32)


def extract_features(wav48: np.ndarray, sr: int):
    """Return f0 [T], sh [T,64], sn [T,32] aligned on hop-256 grid (T = len(wav24)//HOP)."""
    import pyworld as pw

    wav = _resample_24k(wav48, sr)
    wav = np.ascontiguousarray(wav, dtype=np.float64)
    T = len(wav) // HOP
    frame_period = 1000.0 * HOP / SR_OUT

    f0, t = pw.harvest(wav, SR_OUT, f0_floor=60.0, f0_ceil=500.0, frame_period=frame_period)
    f0 = f0[:T]
    t = t[:T]
    if len(f0) < T:
        pad = T - len(f0)
        f0 = np.pad(f0, (0, pad))
        t = np.pad(t, (0, pad), mode="edge")
    f0_pos = f0.copy()
    f0_pos[f0_pos <= 0] = 100.0
    ap = pw.d4c(wav, f0_pos, t, SR_OUT, fft_size=2048)[:T, :N_BINS]
    if len(ap) < T:
        ap = np.pad(ap, ((0, T - len(ap)), (0, 0)), constant_values=1.0)
    ap = np.clip(ap, 1e-4, 1.0)

    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT) / N_FFT)
    pad = N_FFT // 2
    xp = np.pad(wav, (pad, pad + HOP), mode="reflect")
    idx = np.arange(T)[:, None] * HOP + np.arange(N_FFT)[None, :]
    frames = xp[idx] * win[None, :]
    mag = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1))
    logmag = np.log(mag + 1e-6)

    # harmonic / noise split by aperiodicity (ap = aperiodic amplitude ratio)
    log_h = logmag + 0.5 * np.log(np.maximum(1.0 - ap * ap, 1e-4))
    log_n = logmag + np.log(ap)
    log_h = np.maximum(log_h, -13.0)
    log_n = np.maximum(log_n, -13.0)

    sh = _sample_mel(log_h, BIN_POS_H)
    sn = _sample_mel(log_n, BIN_POS_N)
    return f0.astype(np.float32), sh, sn


def f0_to_log(f0: np.ndarray) -> np.ndarray:
    f = np.where(f0 > 0, f0, 60.0)
    return np.log(np.clip(f, 50.0, 1100.0) / 200.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Baker label parsing + utterance assembly
# ---------------------------------------------------------------------------
SUBW = {"i": 0.6, "u": 0.6, "v": 0.6, "a": 1.6, "o": 1.5, "e": 1.4, "ii": 1.4, "iii": 1.4,
        "n": 0.9, "ng": 0.9, "r": 0.6}
SIL_LABELS = {"sil", "sp", "sp1", "sp2", "sp3", "", "pau", "silence", "breath"}


def split_final_durations(final_phones: List[str], total_frames: int) -> List[int]:
    if len(final_phones) == 1:
        return [max(1, total_frames)]
    w = np.array([SUBW.get(p, 1.0) for p in final_phones], dtype=np.float64)
    raw = w / w.sum() * total_frames
    d = np.maximum(1, np.floor(raw + 0.5).astype(int))
    diff = total_frames - int(d.sum())
    k = int(np.argmax(w))
    d[k] = max(1, d[k] + diff)
    return d.tolist()


TG_PAT = re.compile(r'([0-9.]+)\s*\n\s*([0-9.]+)\s*\n\s*"([^"]*)"')
SIL_RE = re.compile(r"^(sil|sp\d*|pl|pau|breath)$", re.I)
FINAL_ALIAS = {"uen": "un", "uei": "ui", "iou": "iu", "io": "io"}


def parse_textgrid(path: str):
    """Baker .interval (Praat TextGrid long format) -> [(xmin, xmax, label)] in seconds."""
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    tail = txt.split("IntervalTier", 1)[-1]
    return [(float(a), float(b), lab.strip()) for a, b, lab in TG_PAT.findall(tail)]


def final_to_phones(fin: str, ini: str):
    """Baker final spelling (tone stripped) -> list of our phone symbols."""
    if fin in ("ii", "iii"):
        # Baker: ii = 舌尖前 (z/c/s), iii = 舌尖后 (zh/ch/sh/r); our table uses the opposite names
        return ["iii"] if fin == "ii" else ["ii"]
    if fin == "er":
        return ["e", "r"]
    if fin.endswith("r") and len(fin) > 1 and fin not in ("er",):
        # erhua: base final + rhotic coda
        return final_to_phones(fin[:-1], ini) + ["r"]
    if fin == "ng":
        return ["ng"]
    if fin == "io":
        return ["i", "o"]
    key = FINAL_ALIAS.get(fin, fin)
    if key not in fe.FINALS:
        raise KeyError(f"unknown final {fin!r}")
    phones = fe.FINALS[key][0].split(" ")
    if phones == ["i"]:
        if ini in ("z", "c", "s"):
            phones = ["iii"]
        elif ini in ("zh", "ch", "sh", "r"):
            phones = ["ii"]
    return phones


def labels_to_phones(segs):
    """[(xmin,xmax,label)] -> [(phone, tone, frames)] with tone attached to every phone of a syllable."""
    phones = []
    pending_ini = None  # (phone, frames)
    for xmin, xmax, lab in segs:
        dur_f = max(1, int(round((xmax - xmin) * SR_OUT / HOP)))
        if SIL_RE.match(lab):
            if pending_ini is not None:
                raise ValueError("initial not followed by final")
            phones.append(("_", 0, dur_f))
            continue
        if lab and lab[-1].isdigit():
            tone = int(lab[-1])
            fin = lab[:-1]
            ini = pending_ini[0] if pending_ini is not None else ""
            plist = final_to_phones(fin, ini)
            if pending_ini is not None:
                phones.append((pending_ini[0], tone, pending_ini[1]))
                pending_ini = None
            ds = split_final_durations(plist, dur_f)
            for ph, dd in zip(plist, ds):
                phones.append((ph, tone, dd))
            continue
        if lab in fe.SYM2ID and lab in fe.INITIALS:
            if pending_ini is not None:
                raise ValueError("two initials in a row")
            pending_ini = (lab, dur_f)
            continue
        raise KeyError(f"unknown label {lab!r}")
    if pending_ini is not None:
        raise ValueError("dangling initial")
    while phones and phones[0][0] == "_":
        phones.pop(0)
    while phones and phones[-1][0] == "_":
        phones.pop()
    if not phones:
        raise ValueError("no phones after trimming")
    return phones


def build_utt(wav_path: str, label_path: str):
    import soundfile as sf

    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav[:, 0]
    segs = parse_textgrid(label_path)
    if not segs:
        raise ValueError("empty label file")
    phones = labels_to_phones(segs)

    # trim leading/trailing silence from the feature timeline as well (phones already exclude it)
    voiced = [(a, b) for a, b, lab in segs if not SIL_RE.match(lab)]
    if not voiced:
        raise ValueError("no voiced segments")
    t0, t1 = voiced[0][0], voiced[-1][1]
    f0, sh, sn = extract_features(wav, sr)
    T_all = len(f0)
    s_f = max(0, int(round(t0 * SR_OUT / HOP)))
    e_f = min(T_all, int(round(t1 * SR_OUT / HOP)))
    if e_f - s_f < 5:
        raise ValueError("voiced span too short")
    f0 = f0[s_f:e_f]
    sh = sh[s_f:e_f]
    sn = sn[s_f:e_f]
    T_feat = len(f0)
    dsum = sum(p[2] for p in phones)
    if dsum != T_feat:
        ratio = T_feat / max(dsum, 1)
        dd = [max(1, int(round(p[2] * ratio))) for p in phones]
        k = int(np.argmax(dd))
        dd[k] = max(1, dd[k] + (T_feat - sum(dd)))
        phones = [(p[0], p[1], x) for p, x in zip(phones, dd)]
    ids, pit, d = [], [], []
    for ph, tone, dd in phones:
        ids.append(fe.SYM2ID[ph])
        pit.append(int(tone) if ph != "_" else 0)
        d.append(int(dd))
    return dict(ids=ids, pit=pit, d=d, f0=f0_to_log(f0), sh=sh, sn=sn)


def _worker(job):
    utt_id, wav_path, label_path = job
    try:
        r = build_utt(wav_path, label_path)
        r["id"] = utt_id
        return r
    except Exception as e:  # noqa: BLE001
        return {"id": utt_id, "error": f"{type(e).__name__}: {e}"}


def read_prosody_labels(path: str):
    """Return [(utt_id, text, pinyin_line)] from ProsodyLabeling/000001-010000.txt."""
    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.rstrip("\n") for ln in f]
    i = 0
    while i + 1 < len(lines):
        a, b = lines[i].strip(), lines[i + 1].strip()
        if not a:
            i += 1
            continue
        parts = a.split(None, 1)
        if len(parts) == 2 and re.fullmatch(r"\d+", parts[0]):
            out.append((parts[0], parts[1], b))
            i += 2
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bznsyp", default="data/BZNSYP")
    ap.add_argument("--out", default="data/acoustic_cache.pt")
    ap.add_argument("--limit", type=int, default=0, help="only first N utts (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-frames", type=int, default=20)
    ap.add_argument("--max-frames", type=int, default=1400)
    a = ap.parse_args()

    import torch

    label_txt = os.path.join(a.bznsyp, "ProsodyLabeling", "000001-010000.txt")
    items = read_prosody_labels(label_txt)
    print(f"prosody entries: {len(items)}", flush=True)

    jobs = []
    for utt_id, text, py in items:
        wav = os.path.join(a.bznsyp, "Wave", f"{utt_id}.wav")
        lab = os.path.join(a.bznsyp, "PhoneLabeling", f"{utt_id}.interval")
        if not (os.path.exists(wav) and os.path.exists(lab)):
            continue
        jobs.append((utt_id, wav, lab))
        if a.limit and len(jobs) >= a.limit:
            break
    print(f"jobs: {len(jobs)}", flush=True)

    t0 = time.time()
    results, errs = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, r in enumerate(ex.map(_worker, jobs, chunksize=8)):
            if "error" in r:
                errs.append(r)
            elif a.min_frames <= len(r["f0"]) <= a.max_frames:
                results.append(r)
            else:
                errs.append({"id": r["id"], "error": f"frames {len(r['f0'])} out of range"})
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(jobs)} ok={len(results)} err={len(errs)} ({time.time() - t0:.0f}s)", flush=True)

    print(f"done: ok={len(results)} err={len(errs)} in {time.time() - t0:.0f}s", flush=True)
    for e in errs[:15]:
        print("  ERR", e["id"], e["error"])

    ids, pit, d, raw = [], [], [], []
    f0s, shs, sns = [], [], []
    p_off, f_off = [0], [0]
    for r in results:
        ids += r["ids"]
        pit += r["pit"]
        d += r["d"]
        raw += [[float(np.log1p(x)), 1.0] for x in r["d"]]
        f0s.append(r["f0"])
        shs.append(r["sh"])
        sns.append(r["sn"])
        p_off.append(len(ids))
        f_off.append(f_off[-1] + len(r["f0"]))

    cache = dict(
        ids=torch.tensor(ids, dtype=torch.int16),
        pit=torch.tensor(pit, dtype=torch.int8),
        d=torch.tensor(d, dtype=torch.int16),
        raw=torch.tensor(raw, dtype=torch.float32),
        p_off=torch.tensor(p_off, dtype=torch.int64),
        f_off=torch.tensor(f_off, dtype=torch.int64),
        f0=torch.from_numpy(np.concatenate(f0s).astype(np.float32)),
        sh=torch.from_numpy(np.concatenate(shs).astype(np.float16)),
        sn=torch.from_numpy(np.concatenate(sns).astype(np.float16)),
    )
    torch.save(cache, a.out)
    dur_h = f_off[-1] * HOP / SR_OUT / 3600.0
    print(f"saved {a.out}: {len(results)} utts, {len(ids)} phones, {f_off[-1]} frames ({dur_h:.2f} h)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].endswith(".wav"):
        import soundfile as sf

        wav, sr = sf.read(sys.argv[1], dtype="float32")
        t0 = time.time()
        f0, sh, sn = extract_features(wav, sr)
        dt = time.time() - t0
        print(f"sr={sr} dur={len(wav)/sr:.2f}s frames={len(f0)} feat_time={dt:.2f}s speed={len(wav)/sr/dt:.1f}x")
        print("f0 voiced frac", float((f0 > 0).mean()), "f0 range", float(f0[f0 > 0].min()), float(f0.max()))
        print("sh range", float(sh.min()), float(sh.max()), "mean", float(sh.mean()))
        print("sn range", float(sn.min()), float(sn.max()), "mean", float(sn.mean()))
    else:
        main()
