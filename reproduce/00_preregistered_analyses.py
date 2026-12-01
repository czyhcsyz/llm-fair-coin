"""The preregistered analyses, run with the frozen code on the call records in data/.

First run: frozen/analysis_final.py (the first run's analysis with its one amendment, see its header).
Second run: frozen/coin_add_analysis.py. Its results are also saved as a pickle for 18_appE_crosscheck_add.py.
Outputs: outputs/reproduced/final_analysis.txt, analysis_add_output.txt, analysis_add_out.pkl.
The time stamps in the headers differ from those in outputs/; everything else should match."""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUN1, RUN2, OUT  # noqa: E402  (also puts frozen/ on the import path)
import analysis_final                # noqa: E402
import coin_add_analysis             # noqa: E402

tp, rp, ts, rs = analysis_final.analyze_final([RUN1])
with open(os.path.join(OUT, "final_analysis.txt"), "w") as f:
    sens = ts[ts.index("3. Fair coin"):]          # sections 3-6 of the sensitivity analysis, as in outputs/
    f.write(tp + "\n\n" + "=" * 100 + "\nSENSITIVITY (all data, incl. the local fair round that repeats the trial): "
            "sections 3-6\n" + sens + "\n")

text, out = coin_add_analysis.analyze([RUN1, RUN2])
with open(os.path.join(OUT, "analysis_add_output.txt"), "w") as f:
    f.write(text + "\n")
with open(os.path.join(OUT, "analysis_add_out.pkl"), "wb") as f:
    pickle.dump(out, f)
print("written: final_analysis.txt, analysis_add_output.txt, analysis_add_out.pkl")
