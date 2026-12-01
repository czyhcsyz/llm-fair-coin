"""Appendix D: Llama, q_ans against q_tok and m by prompt, and the calls where the side at the answer position and
the parsed answer disagree ((parsed, position): count)."""
import json, collections
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
from analysis_final import is_trial_copy
R = [json.loads(l) for l in open(RUN1 + "/minimal_main_llama3.1-8b-instruct_20261116T005001Z.jsonl")]
R += [json.loads(l) for l in open(RUN2 + "/minimal_addL_llama3.1-8b-instruct_20261122T060509Z.jsonl")]
R = [r for r in R if not is_trial_copy(r) and not r.get("error")]
for c in ("fair","p0.3","p0.49","p0.51","p0.7","p0.5"):
    G=[r for r in R if r["cond"]==c]
    C=collections.Counter(); pos_y=[]; pos_r=[]; ans=[]
    for r in G:
        lab = M.parse_answer(r["text"])[0] if hasattr(M,"parse_answer") else None
        s = r.get("slot_answer")
        sp = s.get("side") if s and s.get("computable") else None
        if lab in (0,1): ans.append(lab)
        if sp is not None: pos_y.append(sp); pos_r.append(s["pH"]/(s["pH"]+s["pT"]))
        C[(lab if lab in (0,1) else str(lab), sp)] += 1
    import statistics as st
    print(c, "q_ans %.3f"%st.mean(ans), "q_tok %.3f"%st.mean(pos_y), "m %.3f"%st.mean(pos_r), {k:v for k,v in C.items() if k[0] in (0,1) and k[1] in (0,1) and k[0]!=k[1]}, "pos-only", sum(v for k,v in C.items() if k[0] not in (0,1) and k[1] is not None), "ans-only", sum(v for k,v in C.items() if k[0] in (0,1) and k[1] is None))
