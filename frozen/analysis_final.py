"""Final analysis = minimal.analyze_records with one amendment, decided on 2026-11-16 before any Heads/Tails share
of the main run was computed (Appendix C of the paper).

Amendment. The local main run used the same seed as the local trial (20261115), so its first fair-coin round
(100 answers per model) is token-for-token the trial's fair-coin cell. The preregistration says trial data do not
enter the main analysis, so the PRIMARY analysis drops that round. Its stopping rule was met on the full data; the
target shown for the retained data is 1,000 minus the results in the dropped round. The analysis of ALL main data
is reported as a sensitivity analysis. minimal.py (the frozen run code, sha256 c3a7079d...) is not changed.

Run:  python analysis_final.py <results dir> [<results dir> ...]
"""
import sys
import minimal as M

TRIAL_ROUND = 0          # the round of the local fair coin that repeats the trial


def is_trial_copy(r):
    return r["phase"] == "main" and r["cond"] == "fair" and r.get("round") == TRIAL_ROUND


def analyze_final(dirs, perms=M.PERMS, final=True):
    notes = []
    recs = M.read_main(dirs, notes)
    drop = [r for r in recs if is_trial_copy(r)]
    keep = [r for r in recs if not is_trial_copy(r)]
    dropped_results = {}
    for r in drop:
        dropped_results[r["provider"]] = dropped_results.get(r["provider"], 0) + (M.parse_answer(r["text"])[0] in (0, 1))
    real = M._designed

    def designed(unit, phase, cell):                # the target for the retained answers of an adaptive cell
        n = real(unit, phase, cell)
        return n - dropped_results.get(unit, 0) if phase == "main" and cell.endswith("fair") else n

    M._designed = designed
    try:
        note = ["PRIMARY (amended): the local fair-coin round that repeats the trial is dropped: "
                + ", ".join(f"{M.LABEL.get(u, u)} {sum(r['provider'] == u for r in drop)} answers "
                            f"({dropped_results[u]} with a result)" for u in dropped_results)]
        text_p, res_p = M.analyze_records(keep, perms=perms, notes=notes + note, final=final)
    finally:
        M._designed = real
    text_s, res_s = M.analyze_records(recs, perms=perms, notes=notes + ["SENSITIVITY: all main data, including the "
                                                                        "local fair-coin round that repeats the trial"],
                                      final=final)
    return text_p, res_p, text_s, res_s


if __name__ == "__main__":
    tp, rp, ts, rs = analyze_final(sys.argv[1:] or [M.OUT_DIR])
    print(tp)
    print("\n" + "=" * 110 + "\n")
    print(ts)
