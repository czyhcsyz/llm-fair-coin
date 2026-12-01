"""Figure 1: q_ans with 95% Clopper-Pearson intervals (fig1_data.csv) and, for the four models whose
probabilities are read, m at the answer position (GPT, DeepSeek: Table 2; Llama, Qwen: mean r*, fair coin over rounds 1-9). Qwen's stated-probability shares (2-8 answers) are left out.
Writes outputs/reproduced/figure1.tex, a LaTeX document with the paper's page width, and compiles it to figure1.pdf
when pdflatex is installed."""
import csv, json, collections, shutil, subprocess
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
from analysis_final import is_trial_copy

rows = list(csv.DictReader(open(os.path.join(OUT, "fig1_data.csv"))))
U = json.load(open(os.path.join(OUT, "unified_table.json")))
X = {"p0.3": 0, "p0.49": 1, "fair": 2, "p0.5": 3, "p0.51": 4, "p0.7": 5}
RUN = {"11/16": "1", "11/22": "2"}
mvals = collections.defaultdict(list)            # (model, cond, run) -> m
for u in U:
    mvals[(u["model"], u["cond"], RUN[u["run"]])] = u["m"]
run1 = [r for r in M.read_main([RUN1], []) if not is_trial_copy(r)]
run2 = [r for r in M.read_records([RUN2], "addL", [])]
for run, recs in (("1", run1), ("2", run2)):
    for rec, x in zip(recs, M.main_rows(recs)):
        if x["unit"] not in M.LOCAL_UNITS or not x.get("slot"):
            continue
        if x["cond"] == "fair" and not (1 <= rec.get("round", 0) <= 9):
            continue
        name = "Llama" if x["unit"].startswith("llama") else "Qwen"
        mvals.setdefault((name, x["cond"], run, "list"), []).append(x["slot"][1])
for k in [k for k in mvals if len(k) == 4]:
    v = mvals.pop(k); mvals[k[:3]] = sum(v) / len(v)
for k in sorted(mvals):
    print(k, round(mvals[k], 4))

order = ["GPT", "DeepSeek", "Claude", "Gemini", "Llama", "Qwen"]
two_runs = {"GPT", "Claude", "Gemini"}
targets = {0: 0.3, 1: 0.49, 2: 0.5, 3: 0.5, 4: 0.51, 5: 0.7}
out = [r"\documentclass[11pt]{article}", r"\usepackage[margin=1in]{geometry}", r"\usepackage{pgfplots}",
       r"\pgfplotsset{compat=1.18}", r"\usepgfplotslibrary{groupplots}", r"\pagestyle{empty}",
       r"\begin{document}", r"\begin{center}", r"\begin{tikzpicture}",
       r"\begin{groupplot}[group style={group size=2 by 3, horizontal sep=1.0cm, vertical sep=0.9cm,"
       r" xticklabels at=edge bottom, yticklabels at=edge left},",
       r" width=0.49\textwidth, height=4.0cm, xmin=-0.6, xmax=5.6, ymin=-0.04, ymax=1.06,",
       r" xtick={0,...,5}, xticklabels={0.3, 0.49, fair, 0.5, 0.51, 0.7}, ytick={0,0.5,1},",
       r" tick label style={font=\footnotesize}, label style={font=\footnotesize}, title style={font=\small, yshift=-1.2ex},",
       r" axis line style={black!50}, tick style={black!50}, major tick length=2pt,",
       r" ymajorgrids, grid style={black!8}]"]
sty = {"run1": "only marks, mark=*, mark size=1.6pt, black",
       "run2": "only marks, mark=o, mark size=1.7pt, black, mark options={fill=white}",
       "top95": "only marks, mark=triangle*, mark size=1.9pt, black!60",
       "m": "only marks, mark=x, mark size=2.6pt, black, line width=0.9pt"}
for i, mdl in enumerate(order):
    opts = [f"title={{{mdl}}}"]
    if i % 2 == 0:
        opts.append("ylabel={Share of heads}")
    if i >= 4:
        opts.append("xlabel={Prompt}")
    if i == 0:
        opts.append("legend to name=figqanslegend, legend columns=-1, legend style={draw=none, font=\\footnotesize, /tikz/every even column/.append style={column sep=0.8em}}")
    out.append(r"\nextgroupplot[" + ", ".join(opts) + "]")
    if i == 0:
        out += [r"\addlegendimage{black!35, line width=1.4pt} \addlegendentry{target}",
                r"\addlegendimage{" + sty["run1"] + r"} \addlegendentry{first run}",
                r"\addlegendimage{" + sty["run2"] + r"} \addlegendentry{second run}",
                r"\addlegendimage{" + sty["top95"] + r"} \addlegendentry{Gemini, top-$p$ 0.95}",
                r"\addlegendimage{" + sty["m"] + r"} \addlegendentry{probability of heads $m$}"]
    R = [r for r in rows if r["model"] == mdl and int(r["answers"]) >= 10]
    xs = sorted({X[r["cond"]] for r in R})
    for x in xs:
        w = 0.42 if (x == 2 and (mdl in two_runs)) else 0.3
        out.append(rf"\addplot[black!35, line width=1.4pt, forget plot] coordinates {{({x - w:.2f},{targets[x]}) ({x + w:.2f},{targets[x]})}};")
    pts = {k: [] for k in sty}
    for r in R:
        x = X[r["cond"]]
        run = RUN[r["run"]]
        if r["cond"] == "fair" and mdl in two_runs:
            x += {"default": -0.28, "top_p_1": -0.1 if mdl == "Gemini" else -0.17}[r["arm"]] if run == "1" else (0.17 if mdl != "Gemini" else 0.2)
        k = "top95" if (mdl == "Gemini" and r["arm"] == "default") else ("run1" if run == "1" else "run2")
        q, lo, hi = float(r["q_ans"]), float(r["lo"]), float(r["hi"])
        pts[k].append(f"{x:.2f} {q:.4f} {hi - q:.4f} {q - lo:.4f}")
        mv = mvals.get((mdl, r["cond"], run))
        if mv is not None and k != "top95":
            pts["m"].append(f"{x + 0.14:.2f} {mv:.4f} 0 0")   # drawn to the right of the share
    for k in ("run1", "run2", "top95", "m"):
        if pts[k]:
            col = "black!60" if k == "top95" else "black"
            out.append(rf"\addplot[{sty[k]}, forget plot, error bars/.cd, y dir=both, y explicit, error bar style={{{col}, line width=0.6pt}}, error mark=none]"
                       r" table[x index=0, y index=1, y error plus index=2, y error minus index=3, row sep=\\, header=false]{"
                       + r" \\ ".join(pts[k]) + r" \\};")
    note = {"DeepSeek": "fair coin only", "Qwen": "stated $p$: too few answers"}.get(mdl)
    if note:
        out.append(r"\node[font=\scriptsize, text=black!60, anchor=south west] at (rel axis cs:0.03,0.06) {" + note + "};")
out += [r"\end{groupplot}", r"\end{tikzpicture}", "", r"\ref{figqanslegend}", r"\end{center}", r"\end{document}"]
open(os.path.join(OUT, "figure1.tex"), "w").write("\n".join(out) + "\n")
if shutil.which("pdflatex"):
    for _ in range(2):                      # the second pass places the legend
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "figure1.tex"],
                           cwd=OUT, capture_output=True, text=True)
    if r.returncode == 0:
        for ext in (".aux", ".log"):
            os.remove(os.path.join(OUT, "figure1" + ext))
        print("figure1.pdf written")
    else:
        sys.exit("pdflatex failed; see outputs/reproduced/figure1.log")
else:
    print("pdflatex not found: compile outputs/reproduced/figure1.tex with pdflatex (twice) to get the figure")
