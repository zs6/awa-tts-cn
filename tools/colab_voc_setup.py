import os, subprocess, sys, shutil

REPO = "/content/awa-tts-cn"
WORK = "/content/awa-cn"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", "https://github.com/zs6/awa-tts-cn.git", REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "-q"], check=False)
os.makedirs(WORK + "/data", exist_ok=True)
os.makedirs(WORK + "/out_voc", exist_ok=True)
for f in os.listdir(REPO):
    if f.endswith((".py", ".json")):
        shutil.copy(os.path.join(REPO, f), os.path.join(WORK, f))
tv = os.path.join(REPO, "tools", "train_vocoder.py")
if os.path.exists(tv):
    shutil.copy(tv, os.path.join(WORK, "train_vocoder.py"))
txt = os.path.join(REPO, "data", "manbo_texts.json")
shutil.copy(txt, os.path.join(WORK, "data", "manbo_texts.json"))
print("scripts:", len([x for x in os.listdir(WORK) if x.endswith(".py")]), "texts:", os.path.getsize(os.path.join(WORK, "data", "manbo_texts.json")))
print("has jy_tts:", os.path.exists(WORK + "/jy_tts.py"))
import torch
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
