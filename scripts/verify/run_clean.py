"""Clean verification driver (T16). Sequential, resumable via checklist.json."""
import json, subprocess, sys, time, os, hashlib
from pathlib import Path
V = Path(__file__).resolve().parent
W = V / "work"
CK = V / "checklist.json"
ck = json.loads(CK.read_text(encoding="utf-8")) if CK.exists() else {}
env = dict(os.environ, PYTHONUTF8="1", WANDB_MODE="offline", WANDB_SILENT="true", PYTHONHASHSEED="0")
env.pop("TWF_NO_WANDB", None)
vpy = str(V / "venv" / "Scripts" / "python.exe")

def step(name, cmd, cwd=W, timeout=14400):
    if ck.get(name, {}).get("exit") == 0:
        return True
    t0 = time.time()
    log = V / "logs" / f"{name}.log"
    log.parent.mkdir(exist_ok=True)
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        r = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    ck[name] = {"exit": r.returncode, "sec": round(time.time() - t0, 1), "end": time.strftime("%Y-%m-%d %H:%M:%S")}
    CK.write_text(json.dumps(ck, indent=1), encoding="utf-8")
    print(name, ck[name], flush=True)
    return r.returncode == 0

ok = step("venv", [sys.executable, "-m", "venv", str(V / "venv")], cwd=V)
ok = ok and step("pip_install", [vpy, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
ok = ok and step("pip_check", [vpy, "-m", "pip", "check"])
ok = ok and step("pip_freeze", [vpy, "-c", "import subprocess,sys;print(subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True).stdout)"])
ok = ok and step("pytest", [vpy, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider"])
ok = ok and step("marimo_check", [str(V / "venv" / "Scripts" / "marimo.exe"), "check"] + sorted(str(p) for p in (W / "notebooks").glob("*.py")))
ok = ok and step("raw_sha256", [vpy, "-I", "-c", "import hashlib,sys;h=hashlib.sha256();f=open(sys.argv[1],'rb')\nwhile True:\n b=f.read(1<<24)\n if not b:break\n h.update(b)\nprint(h.hexdigest())", str(W / "data" / "raw" / "data.tar.gz")])
ok = ok and step("cache_data", [vpy, "-I", "scripts/prepare_data.py", "cache", "Hollywood_extended", "YTI", "gesture"])
for nb in ["04_gesture", "02_yti", "01_hollywood", "05_k_sensitivity", "03_ablation"]:
    ok = ok and step("nb_" + nb, [vpy, "-X", "utf8", f"notebooks/{nb}.py"], timeout=3 * 3600)
ok = ok and step("collect", [vpy, "-X", "utf8", "scripts/collect_results.py"])
print("DONE", ok, flush=True)
