import subprocess, os, sys

os.makedirs("/content/awa-cn/out_voc", exist_ok=True)
log = open("/content/awa-cn/out_voc/train.log", "wb")
BATCH = os.environ.get("BATCH", "16")
STEPS = os.environ.get("STEPS", "60000")
RESUME = os.environ.get("RESUME", "/content/awa-cn/out_voc/voc_step12000.pt")
cmd = [sys.executable, "-u", "/content/awa-cn/train_vocoder.py",
       "--wav-dir", "/content/awa-cn/data/voc_wav", "--out-dir", "/content/awa-cn/out_voc",
       "--steps", STEPS, "--batch", BATCH, "--seg", "8192", "--lr", "2e-4",
       "--save-every", "500", "--full-every", "4000", "--log-every", "50"]
if RESUME:
    cmd += ["--resume", RESUME]
p = subprocess.Popen(cmd, cwd="/content/awa-cn", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True)
print("launched vocoder train pid", p.pid)
