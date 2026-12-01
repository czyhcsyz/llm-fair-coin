"""Appendix B: DeepSeek answer positions whose token starts another word (word_ok False), and q_tok over whole
side words only."""
import collections
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
recs = [r for ph in ("addA", "addB") for r in M.read_records([RUN2], ph, [])]
rows = [x for x in M.main_rows(recs) if x["unit"] == "deepseek" and x["slot"] is not None]
C = collections.Counter((x['slot'][0], x['word_ok']) for x in rows)
print('positions', len(rows), '| (side, whole word):', dict(C))
print('not a whole side word:', C[(1, False)] + C[(0, False)])
print('q_tok over all positions %.3f; over whole side words %.3f' % (
    (C[(1, True)] + C[(1, False)]) / len(rows), C[(1, True)] / (C[(1, True)] + C[(0, True)])))
