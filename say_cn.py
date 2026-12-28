#!/usr/bin/env python3
"""Text -> WAV with a trained Chinese awa-tts model (Python reference path, no C++ needed).

Usage:
  say_cn.py "文本" --weights out/awa-voice-cn_probe.pt -o out/say.wav   # FP32 EMA weights
  say_cn.py "文本" --model out/awa-voice-cn_probe.k2fn -o out/say.wav   # quantized binary
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import cn_frontend as fe
import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default=None, help="Quantized .k2fn binary")
    ap.add_argument("--weights", default=None, help="FP32 state_dict .pt saved by train_voice.py --save-pt")
    ap.add_argument("-o", "--out", default="out/say_cn.wav")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw-phones", action="store_true", help="print phone/tone sequence only")
    a = ap.parse_args()

    ids, pit = fe.text_to_ids(a.text)
    print("phones:", " ".join(f"{fe.SYMBOLS[i]}/{p}" for i, p in zip(ids, pit) if i >= 5))
    if a.raw_phones:
        return
    if a.weights:
        from train_voice import build_model
        ck = torch.load(a.weights, map_location="cpu", weights_only=False)
        model = build_model(ck["arch"])
        model.load_state_dict(ck["state_dict"])
        src = a.weights
    else:
        from train_voice import load_binary
        model = load_binary(a.model or "out/awa-voice-cn_probe.k2fn")
        src = a.model or "out/awa-voice-cn_probe.k2fn"
    model.eval()
    wav = model.synthesize_wav(ids, pit, torch.device("cpu"), seed=a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    C.write_wav(a.out, wav)
    print(f"saved {a.out} ({len(wav) / 24000:.2f}s, from {src})")


if __name__ == "__main__":
    main()
