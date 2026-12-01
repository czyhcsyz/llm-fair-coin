"""Table 2 caption: GPT's p = 0.3 position whose returned list contains neither side."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M, coin_add_analysis as CA
recs = [r for r in M.read_main([RUN1], [])
        if r["provider"] == "openai" and not r.get("error") and r["cond"] == "p0.3"]
sl = [s for s in (CA.slot_bounds(r) for r in recs) if s]
print(len(sl), "positions; heads", sum(s["y"] for s in sl), "; without r:", [(s["y"], s["lo"], s["hi"]) for s in sl if s["r"] is None])
