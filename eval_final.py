import glob, os, re, subprocess, sys
sys.path.insert(0, ".")
import soundfile as sf
import sherpa_onnx as so

ASR_DIR = os.path.join("..", "tts-cn-bench", "models", "sherpa-onnx-paraformer-zh-small-2024-03-09")
rec = so.OfflineRecognizer.from_paraformer(paraformer=os.path.join(ASR_DIR, "model.int8.onnx"),
                                           tokens=os.path.join(ASR_DIR, "tokens.txt"),
                                           num_threads=4, provider="cpu", debug=False)

DIG = "零一二三四五六七八九"


def num2cn(s):
    """Arabic integer -> spoken Chinese (handles years by caller)."""
    n = int(s)
    if n == 0:
        return "零"
    units = ["", "十", "百", "千", "万", "亿"]
    t = str(n)
    out, zero = [], False
    L = len(t)
    for i, ch in enumerate(t):
        d = int(ch)
        pos = L - 1 - i
        if d == 0:
            zero = True
            continue
        if zero and out:
            out.append("零")
        zero = False
        out.append(DIG[d] + units[pos] if pos < 5 else DIG[d])
    r = "".join(out)
    return re.sub(r"^一十", "十", r)


def norm(s):
    s = re.sub(r"[，。、；：！？,.;:!?\s]", "", s)
    s = re.sub(r"(\d{4})(?=年)", lambda m: "".join(DIG[int(c)] for c in m.group(1)), s)
    s = re.sub(r"\d+", lambda m: num2cn(m.group(0)), s)
    return s


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (rc != hc))
            prev = cur
    return dp[len(h)] / max(1, len(r)), r, h


def asr(path):
    d, sr = sf.read(path, dtype="float32")
    s = rec.create_stream()
    s.accept_waveform(sr, d)
    rec.decode_stream(s)
    return s.result.text, len(d) / sr


if __name__ == "__main__":
    REF = {0: "今天天气不错，我们一起去公园散步吧。", 1: "银行的行长说，2024年12月31号下午三点开会，不要迟到。"}
    print("== monitor WAVs (Colab T4, 6000 steps) ==")
    for st in (250, 500, 750, 1500, 3000, 6000):
        for k in (0, 1):
            p = f"out/colab_final/out/monitor_cn_probe/step_{st:05d}_{k}.wav"
            h, dur = asr(p)
            c, r, hh = cer(REF[k], h)
            print(f"step {st:5d} S{k+1} dur={dur:.2f}s CER={c:.3f} | {h}")
    print("\n== novel sentences, local synthesis ==")
    tests = [
        ("你好，世界！", None),
        ("请问，去火车站怎么走？", None),
        ("北京大学的学生在图书馆里看书。", None),
        ("绿色的小鸟在雪地里唱歌。", None),
    ]
    w = "out/colab_final/out/awa-voice-cn_probe.pt"
    m = "out/colab_final/out/awa-voice-cn_probe.k2fn"
    os.makedirs("out/final_demo", exist_ok=True)
    for i, (t, _) in enumerate(tests):
        for tag, args in (("fp32", ["--weights", w]), ("k2fn", ["--model", m])):
            out = f"out/final_demo/demo{i}_{tag}.wav"
            r = subprocess.run([sys.executable, "say_cn.py", t, *args, "-o", out], capture_output=True, text=True, encoding="utf-8", errors="ignore")
            if r.returncode != 0:
                print("synth failed", tag, r.stderr[-200:])
                continue
            h, dur = asr(out)
            c, _, _ = cer(t, h)
            print(f"[{tag}] CER={c:.3f} dur={dur:.2f}s | ref: {t} | asr: {h}")
