import subprocess, os, sys

os.makedirs("/content/awa-cn/out_voc", exist_ok=True)
log = open("/content/awa-cn/out_voc/train.log", "wb")
cmd = [sys.executable, "-u", "/content/awa-cn/train_vocoder.py",
       "--wav-dir", "/content/awa-cn/data/voc_wav", "--out-dir", "/content/awa-cn/out_voc",
       "--steps", "12000", "--batch", "8", "--seg", "8192", "--lr", "2e-4"]
p = subprocess.Popen(cmd, cwd="/content/awa-cn", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True)
print("launched vocoder train pid", p.pid)
