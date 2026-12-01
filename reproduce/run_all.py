"""Recompute every result in the paper from the call records in data/.

Usage: python reproduce/run_all.py [--with-simulation]

Each script's printed output goes to outputs/reproduced/<script>.txt; files the scripts write go there too.
The scripts run with Python's UTF-8 mode on, since the frozen code opens files in the default encoding."""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import OUT  # noqa: E402

scripts = sorted(f for f in os.listdir(HERE) if f[:2].isdigit() and f.endswith(".py") and not f.startswith("20_"))
if "--with-simulation" in sys.argv[1:]:
    scripts.append("20_simulation.py")
env = dict(os.environ, PYTHONUTF8="1")
for s in scripts:
    name = s[:-3]
    print("running", name, flush=True)
    with open(os.path.join(OUT, name + ".txt"), "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, os.path.join(HERE, s)], stdout=f, stderr=subprocess.STDOUT,
                           env=env, cwd=os.path.dirname(HERE))
    if r.returncode:
        sys.exit(f"{s} failed (exit code {r.returncode}); see outputs/reproduced/{name}.txt")
print("done: results in outputs/reproduced/")
