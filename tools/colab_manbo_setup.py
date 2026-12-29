import os, shutil, subprocess, sys, hashlib, time

print("python", sys.version.split()[0])
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")

REPO = "/content/awa-tts-cn"
WORK = "/content/awa-cn"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/zs6/awa-tts-cn.git", REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "-q"], check=False)
os.makedirs(WORK + "/data", exist_ok=True)
os.makedirs(WORK + "/out", exist_ok=True)
for f in os.listdir(REPO):
    if f.endswith((".py", ".json")):
        shutil.copy(os.path.join(REPO, f), os.path.join(WORK, f))
print("scripts:", sorted(x for x in os.listdir(WORK) if x.endswith((".py", ".json"))))

URL = ("https://sddownload.pan.wo.cn:31443/openapi/download?fid="
       "4Jt2o_gLYLxZVOu0ml8cDPN0M0Dw6p1G7Bapo5ovRtNcbYr6meEB7a1qeHVGib%2Bp0ylIK2zAq3Yuz5aiSVJoRRWwik0g==")
SIZE = 129035077
SHA = "fd9b742fce4b4077e651a92949286d34ea8f60ad8dc960507fa811d5e4069948"
CACHE = WORK + "/data/manbo_cache.pt"


def ok(p):
    if not (os.path.exists(p) and os.path.getsize(p) == SIZE):
        return False
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(8 << 20), b""):
            h.update(c)
    return h.hexdigest() == SHA


if not ok(CACHE):
    t0 = time.time()
    r = subprocess.run(["curl", "-sL", "-m", "300", "-o", CACHE, URL])
    print("curl rc", r.returncode, "in", round(time.time() - t0, 1), "s", "size", os.path.getsize(CACHE) if os.path.exists(CACHE) else -1)
print("cache_ok:", ok(CACHE))
