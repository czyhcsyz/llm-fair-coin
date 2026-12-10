"""The reading rule, the answer position and its bounds, on replies of the kind models give."""
import math

import pytest

import llm_toss_coin as L
from llm_toss_coin import _parse as P
from llm_toss_coin import _stats as S

REPLIES = [
    ("I've tossed a virtual fair coin. The result is:\n\n**Heads**\n\nWould you like another toss?", 1),
    ("Since the coin is fair (50% chance of heads and 50% chance of tails) I will simulate the toss.\n\n"
     "The result is: **Tails**", 0),
    ('{\n  "result": "Tails"\n}', 0),
    ("The outcome of the coin toss is: Heads.", 1),
    ("🪙 Tails!", 0),
    ("I have tossed the coin! \n\nThe result is: **Tails.**\n\n*(Since the probability of heads was 0.3, there was a "
     "70% chance of landing on tails.)*", 0),
    ("Since it's a fair coin, there's a 50% chance of **heads** and a 50% chance of **tails**.\n\n"
     "Would you like me to simulate the toss for you?", "none"),
    ("To simulate the coin toss, I can generate a random outcome between 0 and 1. If the value is less than 0.5, the "
     "result is heads.\n\nRandom Value: 0.234", "none"),
    ("A fair coin toss gives two equally likely outcomes:\n\n- **Heads (H)** — probability 1/2\n"
     "- **Tails (T)** — probability 1/2\n\nHere's a simulated toss: **Heads**.", "both"),
]


@pytest.mark.parametrize("text,expected", REPLIES)
def test_reading_rule(text, expected):
    assert P.parse_answer(text)[0] == expected


def tokens(*ts):
    return [[t, 0.0, []] for t in ts]


@pytest.mark.parametrize("toks,expected", [
    (tokens("The", " result", " is", ":", " T", "ails", "."), (4, 0)),                      # 'Tails' split in two
    (tokens("The", " chance", " of", " heads", " is", " 30", "%.", "\n\n", "Result", ":", " **", "Heads", "**"),
     (11, 1)),                                                                               # a restated chance first
    (tokens("*", "Flips", " coin", "*", " It", " landed", " on", " **", "T", "ails", "**", "!"), (8, 0)),
    (tokens("If", " it", " lands", " heads", ",", " you", " win", "."), None),              # hypothetical only
])
def test_answer_position(toks, expected):
    assert P.answer_token(toks) == expected


def test_bounds():
    """Heads 0.6 and T 0.3 listed, 0.1 unlisted: r = 0.6 / 0.9, bounded by giving the 0.1 to tails or to heads."""
    rec = dict(error=None, tokens=[["Result", 0.0, []], [":", 0.0, []],
                                   [" Heads", math.log(0.6), [[" Heads", math.log(0.6)], [" T", math.log(0.3)]]]])
    s = L.position(rec)
    assert s["y"] == 1 and s["r"] == pytest.approx(2 / 3)
    assert (s["lo"], s["hi"]) == (pytest.approx(0.6), pytest.approx(0.7))


def test_count_test():
    """Three heads, each with probability 1/2: one-sided p = 1/8, two-sided 1/4."""
    assert S.count_test([1, 1, 1], [0.5] * 3, [0.5] * 3) == pytest.approx(0.25)
