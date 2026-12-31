import subprocess, os, sys

worker = r'''
import importlib.util, json, os, time, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

WORK = "/content/awa-cn"
spec = importlib.util.spec_from_file_location("jy_tts", WORK + "/jy_tts.py")
tts = importlib.util.module_from_spec(spec); spec.loader.exec_module(tts)
texts = json.load(open(WORK + "/data/manbo_texts.json", encoding="utf-8"))
out = WORK + "/data/voc_wav"
os.makedirs(out, exist_ok=True)

def work(uid):
    p = os.path.join(out, uid + ".wav")
    if os.path.exists(p) and os.path.getsize(p) > 2000:
        return uid, "skip"
    tmp = p + "." + uuid.uuid4().hex[:6] + ".tmp"
    try:
        data = tts.synthesize(texts[uid], voice="xinmanbo", fmt="wav", sample_rate=24000, timeout=25, retries=2)
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        return uid, "ok"
    except Exception as e:
        try:
            if os.path.exists(tmp): os.remove(tmp)
        except OSError:
            pass
        return uid, "err:" + str(e)[:80]

ids = sorted(texts)
t0 = time.time(); ok = skip = err = 0; errs = []
with ThreadPoolExecutor(max_workers=16) as ex:
    futs = [ex.submit(work, u) for u in ids]
    for k, fut in enumerate(as_completed(futs)):
        uid, st = fut.result()
        if st == "ok": ok += 1
        elif st == "skip": skip += 1
        else:
            err += 1
            if len(errs) < 10: errs.append((uid, st))
        if (k + 1) % 200 == 0 or k + 1 == len(futs):
            el = time.time() - t0
            print(f"  {k+1}/{len(futs)} ok={ok} skip={skip} err={err} ({el:.0f}s)", flush=True)
if errs: print("errors:", errs, flush=True)
print("DONE", ok, skip, err, flush=True)
'''
open("/content/awa-cn/voc_gen_worker.py", "w").write(worker)
log = open("/content/awa-cn/out_voc/gen.log", "wb")
p = subprocess.Popen([sys.executable, "-u", "/content/awa-cn/voc_gen_worker.py"], cwd="/content/awa-cn",
                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print("launched gen pid", p.pid)
