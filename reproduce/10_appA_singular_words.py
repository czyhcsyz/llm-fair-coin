"""Appendix A: open models' fair-coin answers by the kind of first side word; singular or non-computable words
have no answer position, and one Qwen word has a non-standard segmentation (canonical False)."""
import json, collections
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
from analysis_final import is_trial_copy
for f in ("llama3.1-8b-instruct", "qwen2.5-7b-instruct"):
    R = [json.loads(l) for l in open(RUN1 + f"/minimal_main_{f}_20261116T005001Z.jsonl")]
    R = [r for r in R if r.get("cond") == "fair" and not is_trial_copy(r) and not r.get("error")]
    C = collections.Counter()
    for r in R:
        s = r.get("slot_answer")
        if s is None: C["no slot field/None"] += 1; continue
        C[("computable", bool(s.get("computable")), "plural", s.get("plural"), "canonical", s.get("canonical"))] += 1
    print(f, len(R), C.most_common())
