# Can a Language Model Toss a Fair Coin?

This repository recomputes every result reported in the paper from the archived model responses, without API keys
or a GPU.

## Reproduce the results

```bash
pip install -r requirements.txt
python reproduce/run_all.py
```

The run takes a few minutes and ends with a summary:

```text
Reproduction completed.
  Scripts:          20 of 20 ran
  Archived outputs: 5 of 5 match
  Missing outputs:  none
  Cross-checks:     passed
  Figure 1:         outputs/reproduced/figure1.pdf
  Skipped:          comparison with confseq (package not installed); simulation (run with --with-simulation)
  Index:            outputs/reproduced/INDEX.md
```

`outputs/reproduced/INDEX.md` lists each table, figure and number in the paper with the script and files that
produce it. "Archived outputs" compares the reproduced outputs with those saved when the analyses were first run,
in `outputs/`. The comparison ignores time-stamped headers and the optional confseq lines, and treats values below
10⁻¹⁰ in the |diff| column of the cross-checks as equal; all other text must match. A failed script, a missing
output or a difference makes the run exit with an error. Figure 1 is compiled to PDF if `pdflatex` is installed.
Add `--with-simulation` to also rerun the simulation quoted in Section 6, which takes a few more minutes. Tested on
Linux with Python 3.11–3.13 and on Windows with Python 3.12.

## Layout

| Path | Contents |
|---|---|
| `reproduce/` | `run_all.py` and the scripts it runs, one per result |
| `data/` | Call records of both runs and the blind audit samples |
| `frozen/` | Frozen code of both runs; the run, date and fingerprint of each file are in `SHA256SUMS.md` |
| `outputs/` | Outputs saved when the analyses were first run |
| `notebooks/` | Kaggle notebooks for rerunning the calls |
| `docs/details.md` | Data format, rerunning the calls, run settings, the rank test and the dependence checks |

## Using the check on other data

For each call, choose the answer position by a rule that does not look at which answer was drawn (Appendix A).
At that position, let `y` be 1 if the drawn token begins option A, `a` and `b` the returned probabilities of
tokens that begin A and B with the same leading non-letter characters as the drawn token, and `u` one minus the
total returned probability. With `lo = a/(a+b+u)` and `hi = (a+u)/(a+b+u)` as arrays over calls in sending order:

```python
import sys; sys.path.insert(0, "frozen")
import coin_add_stats as S
S.pb_box_test(y, lo, hi)["p"]    # count test of the draws against the reported probabilities
S.residual_interval(y, lo, hi)   # 95% betting interval for q_tok - m
S.mean_interval(lo, hi)          # 95% betting interval for m
```

Notation follows Section 3 of the paper; `reproduce/01_table2.py` applies these functions to the paper's data.

## Licence

Code: MIT (`LICENSE`). Call records, audits and outputs: CC BY 4.0.
