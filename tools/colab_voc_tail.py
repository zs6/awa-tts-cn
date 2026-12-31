import subprocess
cmd = "ls -la /content/awa-cn/out_voc | head -20; echo ---; tail -n 15 /content/awa-cn/out_voc/train.log 2>&1; echo ---; ps aux | grep train_vocoder | grep -v grep | wc -l; ls /content/awa-cn/data/voc_wav | wc -l"
r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
print(r.stdout)
