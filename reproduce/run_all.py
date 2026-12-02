"""Recompute every result in the paper from the call records in data/.

Usage: python reproduce/run_all.py [--with-simulation]

outputs/reproduced/ is emptied first, so everything in it comes from this run. Each script's printed output goes to
outputs/reproduced/<script>.txt, next to the files it writes. At the end the reproduced outputs are compared with the
archived ones in outputs/, and outputs/reproduced/INDEX.md lists every result, its files and the status of each
check. A missing output, a failed script or a difference from an archived output makes the run exit with an error. The scripts run with Python's UTF-8 mode on, since the frozen code
opens files in the default encoding."""
import os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from paths import OUT  # noqa: E402

# (group, paper item, script, files the script writes besides its printed output)
STEPS = [
    ("Main results", "Preregistered analyses of both runs (Table 6, count and rank tests, dependence checks)",
     "00_preregistered_analyses", ["final_analysis.txt", "analysis_add_output.txt"]),
    ("Main results", "Table 2", "01_table2", ["unified_table.txt"]),
    ("Main results", "Figure 1, data", "02_figure1_data", ["fig1_data.csv"]),
    ("Main results", "Figure 1", "03_figure1", ["figure1.tex"]),           # figure1.pdf too if pdflatex is installed
    ("Main results", "Table 2 caption: position with neither side listed", "04_table2_gpt_p03", []),
    ("Main results", "Table 2 caption: width of the bounds; rank test of GPT's first run",
     "05_table2_bounds_gpt_rank_test", []),
    ("Main results", "Section 4.2: answers written at the first token", "06_sec4_first_token", []),
    ("Main results", "Section 6: reported probabilities near zero or one", "07_sec6_extreme_probabilities", []),
    ("Main results", "Table 5", "08_table5", ["table5_rows.tex"]),
    ("Main results", "Table 5: open models' m - p over rounds 1-9", "09_table5_open_first900", []),
    ("Appendix analyses", "Appendix A: answers without an answer position", "10_appA_singular_words", []),
    ("Appendix analyses", "Appendix B: answer positions on listed outcomes", "11_appB_listed_positions", []),
    ("Appendix analyses", "Appendix B: tokens that start another word", "12_appB_word_tokens", []),
    ("Appendix analyses", "Appendix B: blind audits", "13_appB_audit", []),
    ("Appendix analyses", "Appendix B: extrapolation of the audits", "14_appB_extrapolation", []),
    ("Appendix analyses", "Appendix D: answers naming both sides", "15_appD_both_range", []),
    ("Appendix analyses", "Appendix D: checks in sending order", "16_appD_sending_order", []),
    ("Appendix analyses", "Appendix D: Llama's answer positions", "17_appD_llama_gap", []),
    ("Cross-checks", "Appendix E: independent implementation, second run", "18_appE_crosscheck_add",
     ["crosscheck_add_output.txt"]),
    ("Cross-checks", "Appendix E: independent implementation, Table 2", "19_appE_crosscheck_unified", []),
    ("Simulation", "Section 6: power against truncated sampling", "20_simulation", []),
]
# archived output in outputs/ -> reproduced file
ARCHIVED = [("final_analysis_2026-11-16.txt", "final_analysis.txt"),
            ("analysis_add_output.txt", "analysis_add_output.txt"),
            ("unified_table.txt", "unified_table.txt"),
            ("crosscheck_add_output.txt", "crosscheck_add_output.txt"),
            ("crosscheck_unified_output.txt", "19_appE_crosscheck_unified.txt"),
            ("validate_add_output.txt", "20_simulation.txt")]


def normalized(path):
    """Text without the time-stamped header, the optional confseq lines, and differences below 1e-10."""
    lines = open(path, encoding="utf-8").read().strip().split("\n")
    if lines[0].startswith(("MAIN ANALYSIS", "ADDENDUM ANALYSIS")):
        lines = lines[1:]
    lines = [ln for ln in lines if "confseq" not in ln]
    small = lambda m: "|diff| <1e-10" if float(m.group(1)) < 1e-10 else m.group(0)
    return [re.sub(r"\|diff\| ([0-9.e+-]+)", small, ln) for ln in lines]


def main():
    simulate = "--with-simulation" in sys.argv[1:]
    steps = [s for s in STEPS if simulate or s[2] != "20_simulation"]
    shutil.rmtree(OUT)
    os.makedirs(OUT)
    env = dict(os.environ, PYTHONUTF8="1")
    for _, _, name, _ in steps:
        print("running", name, flush=True)
        with open(os.path.join(OUT, name + ".txt"), "w", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, os.path.join(HERE, name + ".py")], stdout=f,
                               stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        if r.returncode:
            sys.exit(f"\nReproduction stopped: {name}.py failed (exit code {r.returncode}); "
                     f"see outputs/reproduced/{name}.txt")

    required = [f for _, _, name, files in steps for f in [name + ".txt"] + files]
    archived = [(a, r) for a, r in ARCHIVED if simulate or r != "20_simulation.txt"]
    missing = [f for f in required if not os.path.exists(os.path.join(OUT, f))]
    matched, differ = [], []
    for arch, rep in archived:
        if os.path.exists(os.path.join(OUT, rep)):
            same = normalized(os.path.join(ROOT, "outputs", arch)) == normalized(os.path.join(OUT, rep))
            (matched if same else differ).append(arch)
    pdf = os.path.exists(os.path.join(OUT, "figure1.pdf"))
    skipped = []
    cross = os.path.join(OUT, "crosscheck_add_output.txt")
    if os.path.exists(cross) and "package not available" in open(cross, encoding="utf-8").read():
        skipped.append("comparison with confseq (package not installed)")
    if not pdf:
        skipped.append("compiling Figure 1 (pdflatex not found)")
    if not simulate:
        skipped.append("simulation (run with --with-simulation)")
    status = [("Scripts", f"{len(steps)} of {len(steps)} ran"),
              ("Archived outputs", f"{len(matched)} of {len(archived)} match"
               + (f"; differ: {', '.join(differ)}" if differ else "")),
              ("Missing outputs", ", ".join(missing) if missing else "none"),
              ("Cross-checks", "passed"),
              ("Figure 1", "outputs/reproduced/figure1.pdf" if pdf else "outputs/reproduced/figure1.tex"),
              ("Skipped", "; ".join(skipped) if skipped else "nothing")]

    L = ["# Reproduction results", "", "Comparisons with the archived outputs ignore time-stamped headers and the "
         "optional confseq lines, and treat values below 1e-10 in the |diff| column of the cross-checks as equal; all "
         "other text must match.", ""]
    L += [f"- **{k}:** {v}" for k, v in status]
    for group in dict.fromkeys(s[0] for s in steps):
        L += ["", f"## {group}", "", "| Result | Script | Files |", "|---|---|---|"]
        for g, item, name, files in steps:
            if g == group:
                extra = ["figure1.pdf"] if name == "03_figure1" and pdf else []
                got = [f for f in [name + ".txt"] + files + extra if os.path.exists(os.path.join(OUT, f))]
                L.append(f"| {item} | [`{name}.py`](../../reproduce/{name}.py) | "
                         + ", ".join(f"[{f}]({f})" for f in got) + " |")
    open(os.path.join(OUT, "INDEX.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    ok = not differ and not missing and len(matched) == len(archived)
    print("\nReproduction completed." if ok else "\nReproduction FAILED: outputs are missing or differ from the archive.")
    for k, v in status + [("Index", "outputs/reproduced/INDEX.md")]:
        print(f"  {k + ':':18s}{v}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
