import subprocess, os
cmd = "ls /content/awa-cn/data/voc_wav 2>/dev/null | wc -l; echo ---; ps aux | grep voc_gen | grep -v grep | wc -l; echo ---; tail -n 5 /content/awa-cn/out_voc/gen.log"
r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
print(r.stdout)
