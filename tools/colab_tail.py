import subprocess, sys
# env var LOGFILE selects which log to tail (default train_fp32.log)
import os
log = os.environ.get("MANBO_LOG", "out/train_fp32.log")
r = subprocess.run(["bash", "-c", f"tail -n 8 /content/awa-cn/{log}; echo ---; ls /content/awa-cn/out/monitor_cn_probe 2>/dev/null | tail -2; ps aux | grep train_voice | grep -v grep | wc -l"], capture_output=True, text=True)
print(r.stdout)
