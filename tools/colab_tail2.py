import subprocess, os
log = os.environ.get("MANBO_LOG", "out/train_big_fp32.log")
cmd = (
    f"tail -n 6 /content/awa-cn/{log}; echo ---; "
    "ls -t /content/awa-cn/out_big*/monitor*/ 2>/dev/null | head -4; echo ---; "
    "ps aux | grep train_voice | grep -v grep | wc -l"
)
r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
print(r.stdout)
