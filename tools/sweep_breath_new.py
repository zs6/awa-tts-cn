import os, subprocess, sys
sys.path.insert(0, ".")
from eval_final import asr, cer
from make_tokens import text_to_tokens
import numpy as np, soundfile as sf, pyworld as pw

JS = os.path.abspath("tools/synth_style.js")
WASM = "cpp/awa_tts_cn.wasm"
MODEL = "out/manbo_colab/awa-voice-cn-manbo-12kb.k2fn"
OUT = "out/manbo_new12"
TESTS = ["今天天气不错，我们一起去公园散步吧。", "银行的行长说，2024年12月31号下午三点开会，不要迟到。",
         "你好，世界！", "请问，去火车站怎么走？", "北京大学的学生在图书馆里看书。", "绿色的小鸟在雪地里唱歌。"]


def ap_of(p):
    w, sr = sf.read(p, dtype="float32")
    w = w.astype(np.float64)
    f0, t = pw.harvest(w, sr, f0_floor=70, f0_ceil=900, frame_period=1000 * 256 / sr)
    ap = pw.d4c(w, f0, t, sr); v = f0 > 0; a = ap[v]; nb = a.shape[1]
    return np.array([a[:, :max(1, nb // 12)].mean(), a[:, nb // 12:nb // 3].mean(), a[:, nb // 3:].mean()])


for b in ["0.3", "0.4", "0.5", "0.6"]:
    aps, cers = [], []
    for i, t in enumerate(TESTS):
        out = f"{OUT}/b{b}_{i}.wav"
        r = subprocess.run(["node", JS, WASM, MODEL, text_to_tokens(t), out, "1", "1", "1", "0", b, "0", "0", "0"], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL", b, i, r.stderr[-100:]); continue
        aps.append(ap_of(out)); h, _ = asr(out); c, _, _ = cer(t, h); cers.append(c)
    print(f"breath={b} AP={np.round(np.mean(aps,0),3)} (ref [0.2 0.368 0.715]) CER={[round(c,2) for c in cers]} mean={np.mean(cers):.3f}")
