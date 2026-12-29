import subprocess, os, sys

os.makedirs("/content/awa-cn/out_big", exist_ok=True)
log = open("/content/awa-cn/out/train_big_fp32.log", "wb")
cmd = [
    sys.executable, "-u", "/content/awa-cn/train_voice.py", "--arch", "cn_probe_l",
    "--cache", "/content/awa-cn/data/manbo_cache.pt", "--steps", "6000", "--batch-size", "128",
    "--no-amp", "--fp32-only", "--monitor-samples", "/content/awa-cn/samples_cn.json",
    "--monitor-every", "250", "--save-pt", "/content/awa-cn/out/awa-voice-cn-big.pt",
    "--out-dir", "/content/awa-cn/out_big",
]
p = subprocess.Popen(cmd, cwd="/content/awa-cn", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True)
print("launched big fp32 pid", p.pid)
