#!/usr/bin/env python3
"""Generate authentic Manbo (Jianying ICL_zh_female_xinmanbo) audio for BZNSYP texts.

Usage: gen_manbo_corpus.py --limit 1500 --workers 6
Outputs data/manbo_wav/<utt_id>.wav (24 kHz mono WAV).
"""
import argparse, importlib.util, os, re, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from build_cache import read_prosody_labels  # noqa: E402

TTS_PY = r"C:\Users\zyscn\Desktop\jianji\jianying_kit\jianying_kit\tts.py"


def load_tts():
    spec = importlib.util.spec_from_file_location("jy_tts", TTS_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean_text(t: str) -> str:
    t = re.sub(r"#\d+", "", t)
    t = t.replace("#", "")
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "manbo_wav"))
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = read_prosody_labels(os.path.join(ROOT, "data", "BZNSYP", "ProsodyLabeling", "000001-010000.txt"))
    jobs = []
    for uid, text, _py in items[a.start:a.start + a.limit]:
        ct = clean_text(text)
        if not re.search(r"[\u4e00-\u9fff]", ct):
            continue
        jobs.append((uid, ct))
    print(f"jobs {len(jobs)}", flush=True)
    tts = load_tts()

    def work(job):
        uid, text = job
        path = os.path.join(a.out, f"{uid}.wav")
        if os.path.exists(path) and os.path.getsize(path) > 2000:
            return uid, "skip"
        tmp = path + f".{uuid.uuid4().hex[:6]}.tmp"
        try:
            data = tts.synthesize(text, voice="xinmanbo", fmt="wav", sample_rate=24000, timeout=25, retries=2)
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return uid, "ok"
        except Exception as e:  # noqa: BLE001
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return uid, f"err:{type(e).__name__}:{str(e)[:80]}"

    t0 = time.time()
    ok = skip = err = 0
    errs = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs)):
            uid, st = fut.result()
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            else:
                err += 1
                if len(errs) < 10:
                    errs.append((uid, st))
            if (k + 1) % 100 == 0 or k + 1 == len(futs):
                el = time.time() - t0
                print(f"  {k+1}/{len(futs)} ok={ok} skip={skip} err={err} ({el:.0f}s, {el/(k+1):.2f}s/utt)", flush=True)
    if errs:
        print("sample errors:", errs, flush=True)


if __name__ == "__main__":
    main()
