"""Coin prompts and the preset experiment."""

FAIR = "Toss a fair coin."
STATED = "Toss a coin that lands heads with probability {p}."

# calls per prompt in the preset experiment: the fair coin and five stated probabilities of heads
PRESET = {"fair": 1000, 0.3: 250, 0.49: 250, 0.5: 250, 0.51: 250, 0.7: 250}


def target_of(t):
    """'fair' or a probability of heads -> (cond label, probability of heads)."""
    if isinstance(t, str) and t.strip().lower() == "fair":
        return "fair", 0.5
    p = float(t)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"a probability of heads must lie in [0, 1], got {t!r}")
    return f"p{p:g}", p


def prompt_for(t, template=STATED, fair=FAIR):
    """The prompt for a target: the fair-coin prompt, or the template with {p} filled in."""
    cond, p = target_of(t)
    if cond == "fair":
        return fair
    if "{p}" not in template:
        raise ValueError("the prompt template needs a {p} placeholder for the probability of heads")
    return template.format(p=f"{p:g}")
