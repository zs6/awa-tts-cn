import subprocess, os, sys

os.makedirs("/content/awa-cn/out_qat", exist_ok=True)
log = open("/content/awa-cn/out/train_qat.log", "wb")
cmd = [
    sys.executable, "-u", "/content/awa-cn/train_voice.py", "--arch", "cn_probe",
    "--cache", "/content/awa-cn/data/manbo_cache.pt", "--steps", "3000", "--batch-size", "128",
    "--lr", "1.5e-3", "--no-amp", "--init-pt", "/content/awa-cn/out/awa-voice-cn-manbo.pt",
    "--st-fp32", "1", "--st-freeze", "1500", "--monitor-samples", "/content/awa-cn/samples_cn.json",
    "--monitor-every", "250", "--save-pt", "/content/awa-cn/out/awa-voice-cn-manbo-qat.pt",
    "--out-dir", "/content/awa-cn/out_qat",
]
p = subprocess.Popen(cmd, cwd="/content/awa-cn", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     start_new_session=True)
print("launched qat pid", p.pid)
