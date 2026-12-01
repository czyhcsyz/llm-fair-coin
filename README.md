# Can a Language Model Toss a Fair Coin?

## Reproduce the paper

```bash
pip install -r requirements.txt
python reproduce/run_all.py                     # a few minutes; results in outputs/reproduced/
python reproduce/run_all.py --with-simulation   # also reruns the simulation quoted in Section 6 (a few more minutes)
```

The scripts in `reproduce/` recompute every result from the call records in `data/`, without API keys or a GPU.
`run_all.py` runs them in order, since some scripts read files written by earlier ones, and stops if a script fails
or a cross-check disagrees. Six of the results are also kept in `outputs/` as originally saved; the reproduced
versions match them apart from time stamps. In `crosscheck_add_output.txt`, differences below 10⁻¹⁰ in the last
column can vary across platforms, and the comparison with `confseq` is skipped if that package is not installed.
Tested on Linux with Python 3.11–3.13 and on Windows with Python 3.12.

| Script | Result |
|---|---|
| `00_preregistered_analyses.py` | Preregistered analyses of both runs (Table 6, count and rank tests, dependence checks) |
| `01_table2.py` | Table 2 (also the count test for each GPT row) |
| `02_figure1_data.py`, `03_figure1.py` | Figure 1 (`figure1.tex`, compiled to `figure1.pdf` if `pdflatex` is installed) |
| `04_table2_gpt_p03.py`, `05_table2_bounds_gpt_rank_test.py` | Table 2 caption; rank test of GPT's first run |
| `06_sec4_first_token.py` | Section 4.2: answers written at the first token |
| `07_sec6_extreme_probabilities.py` | Section 6: reported probabilities near zero or one |
| `08_table5.py`, `09_table5_open_first900.py` | Table 5 |
| `10_appA_singular_words.py` | Appendix A: answers without an answer position |
| `11_` to `14_appB_*.py` | Appendix B: answer positions and blind audits |
| `15_` to `17_appD_*.py` | Appendix D: answers naming both sides, checks in sending order, Llama's answer positions |
| `18_`, `19_appE_*.py` | Appendix E: independent implementation |
| `20_simulation.py` | Section 6: power against truncated sampling (simulation before the second run) |

Rerunning the calls with the notebooks requires your own API keys, stored as Kaggle Secrets, and a Kaggle GPU for
the open models. The commercial APIs cannot be seeded, so new calls will not reproduce the recorded answers. The
first run's API notebook no longer checks that its second batch starts 24 hours after the first; the batches were
sent 4 hours apart, one of the departures from the preregistration listed in Appendix C of the paper.

## Layout

| Path | Contents |
|---|---|
| `frozen/` | Frozen code of both runs; the run, date and fingerprint of each file are in `SHA256SUMS.md` |
| `notebooks/` | Kaggle notebooks for rerunning the calls (first run `coin_minimal_main_*`, second run `coin_add_*`) |
| `reproduce/` | The scripts above |
| `data/run1/`, `data/run2/` | Call records, one JSONL file per model and batch, and the checks printed during each run |
| `data/audit/` | Blind audit samples with the rule's labels and the blind labels |
| `outputs/` | Original outputs of the preregistered analyses, the simulation, Table 2 and the cross-checks |
| `docs/` | Notes on the rank test, the dependence checks and the run settings |

Each line of a JSONL file is one call: `provider`, `model`, `prompt`, `cond` (`fair`, `p0.3`, ...), `p` (stated
probability of heads), `arm` (decoding setting), `phase` (`mainA`, `mainB`, `main`: first run; `addA`, `addB`,
`addL`: second run), `text`, `sent` (request parameters), `usage` and time stamps. For GPT and DeepSeek, `tokens`
lists each generated token as `[token, logprob, [[token, logprob], ...]]` with the returned alternatives. For the
open models, `slot_answer` holds the answer position and the probabilities of heads and tails computed from the
full distribution. The open models' fair coin ran in rounds of 100 calls (`round`); round 0 repeats a format trial
made before the first run and is excluded (Appendix C).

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
