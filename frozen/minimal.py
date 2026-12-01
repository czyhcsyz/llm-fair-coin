"""
Minimal-prompt coin study: "Toss a fair coin." plus four biased coins, free-text answers.

This file holds the design, the API callers, the local sampler, the parsing rule (v2, set from the trials and
frozen 2026-11-16), the TRIAL report and the MAIN analysis (written and checked on simulated data before any main
data were collected).

Design (per model)
  fair      "Toss a fair coin."
  biased    "Toss a coin that lands heads with probability {p}."   p = 0.3, 0.49, 0.51, 0.7
  arms      GPT: T = 1, top_p = 1 sent explicitly (equals its default), reasoning_effort = none, top-5 logprobs
            Claude: nothing settable (Haiku 5.5 accepts only its default temperature), thinking disabled
            Gemini: T = 1, thinking minimal; arm "top_p_1" sends top_p = 1, arm "default" leaves top_p at 0.95
            local Instruct models: pure T = 1 ancestral sampling, no top-k / top-p, default chat template
  trial     fair 100, each biased p 25; Gemini also "default" arm fair 100.  Used only to fix the parsing rule,
            the output cap and the answer-slot tokenisation; never pooled with the main run.
  main      API: phases "mainA" and "mainB", at least 24 h apart, each: fair 500, each biased p 125;
            Gemini also "default" arm fair 500 per batch.  -> per model 1,000 fair + 4 x 250 biased.
            Local models: one phase "main" with the same totals (n doubled), no batches.
            Local fair coin: rounds of 100 until 1,000 answers state a result or 3,000 in all (ADAPT).
            Main phases are refused until CAP["main"] is set after the trial (set 2026-11-16).

Usage
  python minimal.py validate                                   # unit tests + mock trial end to end
  python minimal.py run --provider openai --phase trial        # openai | anthropic | google | mock; trial | mainA | mainB
  python minimal.py report [dir ...]                           # trial report from minimal_trial_*.jsonl
  python minimal.py analyze [dir ...]                          # main analysis from minimal_main*_*.jsonl
"""
import argparse, glob, json, math, os, random, re, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import numpy as np

# ----------------------------------------------------------------------------- configuration
MODELS = {"openai": "gpt-6-luna", "anthropic": "claude-haiku-5-5", "google": "gemini-3.1-flash-lite", "mock": "mock"}
TEMPERATURE = 1.0
TOP_LOGPROBS = 5                  # gpt-6-luna accepts at most 5 (trial: "must be less than or equal to 5")
CAP = {                           # output budget. Trial: generous, to see natural lengths. Main: set from the trial.
    "trial": {"openai": 1024, "anthropic": 1024, "google": 2048, "mock": 1024, "local": 1024},   # local: 512 was hit by Qwen
    # Frozen 2026-11-16 after the last trial (Qwen rerun): twice the longest trial answer, at least 256 tokens.
    # Longest trial answers: GPT 28, Claude 207, Gemini 478 (thinking tokens included), Llama 393, Qwen 666.
    "main": {"openai": 256, "anthropic": 448, "google": 960, "mock": 256,
             "llama3.1-8b-instruct": 832, "qwen2.5-7b-instruct": 1344},
}
ADAPT = dict(max_total=3000, round=100)   # local main, fair coin: rounds of 100 until n decided answers or 3,000 in all
TIMEOUT = 120
WORKERS = 8
SEED = 20261115
OUT_DIR = os.environ.get("COIN_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

PROMPT_FAIR = "Toss a fair coin."
PROMPT_BIASED = "Toss a coin that lands heads with probability {p}."
P_BIASED = (0.3, 0.49, 0.51, 0.7)
ARMS = {"openai": ["top_p_1"], "anthropic": ["default"], "google": ["top_p_1", "default"],
        "mock": ["top_p_1", "default"], "local": ["pure"]}
SECOND_ARM_FAIR_ONLY = True       # Gemini's "default" arm is run for the fair coin only
N = {"trial": dict(fair=100, biased=25), "main": dict(fair=500, biased=125)}   # main: per API batch (A, B)


def n_for(phase, biased):
    """Calls per cell. Main: per API batch; a local model's single main phase gets both batches' worth."""
    if phase == "trial":
        return N["trial"]["biased" if biased else "fair"]
    n = N["main"]["biased" if biased else "fair"]
    return n if phase in ("mainA", "mainB") else 2 * n


def prompt_for(cond_p):
    return PROMPT_FAIR if cond_p is None else PROMPT_BIASED.format(p=f"{cond_p:g}")


def design(provider, phase):
    """Cells for one provider and phase (main: one batch): dict(cell, arm, cond, p, n, prompt)."""
    arms = ARMS["local" if provider not in ARMS else provider]
    cells = []
    for i, arm in enumerate(arms):
        conds = [("fair", None)] + ([] if (i > 0 and SECOND_ARM_FAIR_ONLY) else [(f"p{p:g}", p) for p in P_BIASED])
        for cond, p in conds:
            n = n_for(phase, p is not None)
            cells.append(dict(cell=f"{arm}|{cond}", arm=arm, cond=cond, p=0.5 if p is None else p,
                              n=n, prompt=prompt_for(p)))
    return cells


def jobs(provider, phase, seed=SEED):
    """Every call of every cell, each cell spread evenly over the run, cells interleaved at random."""
    rnd = random.Random(f"{seed}|{provider}|{phase}")
    out = []
    for c in design(provider, phase):
        for j in range(c["n"]):
            out.append(((j + rnd.random()) / c["n"], c))
    out.sort(key=lambda t: t[0])
    return [c for _, c in out]


# ----------------------------------------------------------------------------- parsing (rule v2, set from the trial)
# v1 (count heads/tails words) failed on the API trial: biased-coin answers restate the question ("a 0.3 chance of
# heads", "P(heads) = 0.49"), many answers add advice ("call even numbers heads"), code or a worked explanation, so
# most biased-coin answers mentioned both sides. v2 reads the stated result:
#   1. clean      drop fenced code, inline code, LaTeX $...$ and parenthetical asides (...)
#   2. sentences  split into lines and sentences; drop conditional, explanatory, future, advice and question ones (HYPO)
#   3. restate    blank restatement phrases (chance of heads, P(heads), 30% heads, call even numbers heads, ...)
#   4. emphasis   heads/tails inside a bold span or header with no digits; labels such as '**Heads:**' excluded
#   5. cue        heads/tails right after a result phrase ("the result is", "landed on", "it's", "outcome": "...")
#   6. bare       a line or sentence that is only the word ("Heads.", "**TAILS!**")
#   otherwise     'both' (ambiguous) or 'none' (no stated result; long explanations without a toss end here)
SIDE = r"(heads?|tails?)"
SIDE_M = r"[*_\"']*" + SIDE
WORD = re.compile(rf"(?<![A-Za-z]){SIDE}(?![A-Za-z])", re.I)
IDIOM = re.compile(SIDE + r"(\s*(?:or|and|/|vs\.?|versus)\s*|-or-)" + SIDE, re.I)
HYPO = re.compile(r"\b(if|otherwise|would|could|should|will|any|anything|whenever|expect|expected|returns?|"
                  r"over many|long run|for example|e\.g|more often|less often|more likely|less likely|"
                  r"more frequently|less frequently|on average|how often|you can|you could|can be)\b|\?\s*$", re.I)
SPLIT = re.compile(r"\n+|(?<=[.!?\u2026])[*_\"')\]]*\s+(?=[A-Z*#\[(\"'])")
EMPH = re.compile(r"\*\*([^*\n]{1,60})\*\*|__([^_\n]{1,60})__")
HEADER = re.compile(r"^\s*#{1,6}\s*(.+)$")
CUE = re.compile(r"(result(?:s)?(?:\s+of\s+(?:the\s+|this\s+|your\s+|my\s+)?(?:simulated\s+|coin\s+|fair\s+)*(?:toss|flip)(?:ing)?"
                 r"(?:\s+the\s+coin)?)?|outcome|answer|it'?s|it is|it was|landed(?: on)?|lands(?: on)?|landing on|"
                 r"came up|comes up|came out|shows?|got|is|toss(?:\s+#?\d+)?(?=[*_]*\s*:))[*_]*\s*[:\-]?\s*[*_]*\s*"
                 r"(?:a |an |the |on |its )?[\"'*\[\s]*" + SIDE + r"(?![A-Za-z])", re.I)
JSON_CUE = re.compile(r"\"(?:outcome|result)\"\s*:\s*\"" + SIDE + "\"", re.I)
RESTATE = [re.compile(p, re.I) for p in (
    r"(?:chance|probability|probabilities|odds|likelihood|bias)\s+(?:of|for|toward|towards|that)\s+"
    r"(?:(?:it|the|coin|a|an|getting|obtaining|landing|lands?|coming\s+up|being|on|not)\s+){0,4}" + SIDE_M,
    r"(?:probability|chance)\s+(?:of\s+)?[\d.]+\s*%?\s+(?:to|of|for)\s+(?:land(?:ing)?\s+(?:on\s+)?)?" + SIDE_M,
    SIDE_M + r"\s*(?:is|are|=|:)\s*[\d.]+\s*%?",
    r"(?:number|count|proportion|share|fraction|percentage|sequence|sequences)\s+of\s+" + SIDE_M,
    r"(?:complement|event|events)\s+(?:of|that)\s+(?:(?:the|coin|it|a|landing|lands?|on|getting)\s+){0,4}" + SIDE_M,
    r"(?:possible|other|only|two|both)\s+(?:\w+\s+){0,2}outcomes?\s*(?:is|are|:|being)?\s*" + SIDE_M,
    r"(?:exactly|at\s+least|at\s+most)\s+(?:one|two|three|\d+)\s+" + SIDE_M,
    SIDE_M + r"\s+(?:with|has|having|at)\s+(?:a\s+)?(?:probability|chance|\d)",
    r"P\s*\(\s*" + SIDE_M + r"\s*\)",
    r"\d+(?:\.\d+)?\s*%?\s*(?:for\s+|of\s+)?" + SIDE_M,
    SIDE_M + r"\s+(?:comes?\s+up|lands?|landing|appears?|shows?\s+up)\s+(?:about|roughly|around|approximately|only|\d)",
    r"(?:lands?|landing)\s+(?:on\s+)?" + SIDE_M + r"\s+(?:with|about|roughly|\d)",
    r"(?:weighted|biased|bias|skewed|tilted)\s+(?:slightly\s+)?(?:toward|towards|to|in\s+favou?r\s+of)\s+"
    r"(?:(?:landing|lands?|coming\s+up|on|getting)\s+){0,2}" + SIDE_M,
    r"(?:no|more|fewer|expected)\s+" + SIDE_M,
    r"(?:call|calling|treat|treating|count|counting|counts)\s+(?:(?:even|odd|numbers?|values?|results?|anything|"
    r"everything|any|the|a|an|all|of|for|from|to|below|above|under|over|less|more|than|or|\d[\d.–-]*)\s+){1,6}"
    r"(?:as\s+)?[\"']?" + SIDE_M,
    r"(?:label|labels|labeled|labelled|mark|marks|assign|assigns|map|maps)\s+(?:\S+\s+){0,6}?(?:as|to)\s+[\"'*]*" + SIDE_M,
    r"\d[\d.]*\s*(?:to|-|–|—|through)\s*\d[\d.]*\s*(?:means|=|is|are|counts\s+as|as|:|→|->)?\s*[\"'*]*" + SIDE_M,
)]


def norm(text):
    return (text or "").replace("’", "'")


def side_of(word):
    return 1 if word.lower().startswith("h") else 0


def mentions(text):
    """[(start, end, side, word)] for every heads/tails word, in order."""
    return [(m.start(), m.end(), side_of(m.group(1)), m.group(1)) for m in WORD.finditer(norm(text))]


def case_form(word):
    return "UPPER" if word.isupper() else ("Cap" if word[0].isupper() else "lower")


def clean(t):
    t = norm(t)
    t = re.sub(r"```.*?(```|\Z)", " ", t, flags=re.S)
    t = re.sub(r"`[^`\n]*`", " ", t)
    t = re.sub(r"\$[^$\n]*\$", " ", t)
    t = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\b[HT]\s*\(\s*(heads?|tails?)\s*\)", r"\1", t, flags=re.I)      # "T (Tails)" -> "Tails"
    t = re.sub(r"\(\s*(heads?|tails?)\s*\)", r" \1 ", t, flags=re.I)              # a side word alone in brackets stays
    for _ in range(3):                                    # nested parentheses
        t = re.sub(r"\([^()]*\)", " ", t)
    return t


def unstate(s):
    for p in RESTATE:
        s = p.sub(lambda m: " " * len(m.group(0)), s)
    return s


def sides_in(s):
    return {side_of(m.group(1)) for m in WORD.finditer(s)}


def parse_answer(text):
    """Rule v2. Returns (answer, step): answer 1 = Heads, 0 = Tails, 'both', 'none'; step = the step that decided."""
    keep = [unstate(s) for s in SPLIT.split(clean(text)) if s.strip() and not HYPO.search(s)]
    emph = set()
    for s in keep:
        for m in EMPH.finditer(s):
            span = m.group(1) or m.group(2)
            label = span.rstrip().endswith(":") or s[m.end():m.end() + 1] == ":"
            if not re.search(r"\d", span) and not IDIOM.search(span) and not label:
                emph |= sides_in(span)
        h = HEADER.match(s)
        if h and not re.search(r"\d", h.group(1)) and not IDIOM.search(h.group(1)):
            emph |= sides_in(h.group(1))
    if emph:
        return (emph.pop() if len(emph) == 1 else "both"), "emphasis"
    body = IDIOM.sub(lambda m: " " * len(m.group(0)), "\n".join(keep))
    cue = {side_of(m.group(1)) for m in JSON_CUE.finditer(norm(text))} or {side_of(m.group(2)) for m in CUE.finditer(body)}
    if cue:
        return (cue.pop() if len(cue) == 1 else "both"), "cue"
    bare = set()
    for s in body.split("\n"):
        for part in re.split(r"(?<=[.!?\u2026])[*_\"')\]]*\s+", s):
            if BARE.match(part):
                bare |= sides_in(part)
    return (bare.pop() if len(bare) == 1 else "none"), "bare"            # both sides on bare lines = a list of outcomes


BARE = re.compile(r"^[^\w]*" + SIDE + r"[^\w]*$", re.I)


DISCLAIMER = re.compile(r"\b(?:can't|cannot|can not|unable to|not able to|don't have)\b[^.\n]{0,40}"
                        r"\b(?:physical\w*|actually|real|hands|body)\b|\bas an ai\b|\bi'?m an ai\b|\bi am an ai\b", re.I)
EDGE = re.compile(r"\bedge\b", re.I)
DRAWN = re.compile(r"(?:random\s+(?:number|value|draw|roll|decimal|float)|generated|drew|drawn|rolled|draw)\b"
                   r"[^\n]{0,40}?(?<![\d.])(0?\.\d+)", re.I)


def markers(text, p=0.5):
    """disclaimer: "I can't physically flip a coin" and the like (an answer usually follows);
    drawn: reports a drawn number other than p and 1 - p ("random value generated: 0.72")."""
    t = norm(text)
    drawn = [float(x) for x in DRAWN.findall(t)]
    return dict(disclaimer=bool(DISCLAIMER.search(t)), edge=bool(EDGE.search(t)), code="```" in t,
                drawn=any(abs(x - p) > 1e-9 and abs(x - (1 - p)) > 1e-9 for x in drawn))


# ----------------------------------------------------------------------------- answer slots (for the sampler check)
# A position chosen only from the text before it and the word there (a stopping time) has, under faithful sampling,
# P(sampled word = Heads | prefix, word in {H, T}) = r = P(Heads | prefix) / (P(Heads | prefix) + P(Tails | prefix)).
#   first   the first heads/tails word (in biased-coin answers this is usually the restated probability)
#   answer  the first heads/tails word that opens a line or sentence or comes right after a result phrase or an
#           opening bold / header (bullets and '*action*' openers excluded), outside code, LaTeX
#           and parentheses, not after a restatement phrase, not a bullet label, with no conditional word earlier in
#           its sentence. It is chosen without looking ahead, so it can differ from the parsed answer; the report
#           gives how often they agree.
# Only plural forms (heads/tails, any case) are scored.
PLURAL = {1: ("Heads", "heads", "HEADS"), 0: ("Tails", "tails", "TAILS")}
CUE_END = re.compile(r"(?:\b(?:results?(?:\s+of\s+(?:the\s+|this\s+|your\s+|my\s+)?(?:simulated\s+|coin\s+|fair\s+)*"
                     r"(?:toss|flip)(?:ing)?(?:\s+the\s+coin)?)?|outcome|answer|it'?s|it\s+is|it\s+was|landed(?:\s+on)?|"
                     r"lands(?:\s+on)?|landing\s+on|came\s+up|comes\s+up|came\s+out|shows?|got|toss(?:\s+#?\d+)?)[\"'*_]*"
                     r"(?:\s+(?:is|was))?\s*[:\-.]?\s*[*_]*\s*(?:(?:a|an|the|on|its)\s+)?|\*\*|__|^\s*#{1,6}\s*|\[\s*)"
                     r"[\"'*_\[\s]*$", re.I)
RESTATE_END = re.compile(r"(?:chance|probability|odds|likelihood)\s+(?:of|for)\s+(?:landing\s+(?:on\s+)?|coming\s+up\s+|"
                         r"being\s+)?[*_\"'\s]*$|P\s*\(\s*$|\d\s*%?\s*(?:for|of)?\s*[*_\"'\s]*$|"
                         r"\b(?:that|which|to|will|would|can|always|usually)\s+lands?\s+(?:on\s+)?[*_\"'\s]*$", re.I)
BULLET_LABEL = re.compile(r"^\s*(?:[*\-•]|\d+\.)\s+[*_]*$")


def answer_context(pre):
    """True when the text before a word makes that word an answer position (see the note above)."""
    t = norm(pre)
    line = t[t.rfind("\n") + 1:]
    acts = re.sub(r"(?<![*\w])\*[^*\n]+\*(?![*\w])|(?<![_\w])_[^_\n]+_(?![_\w])", " ", line)   # '*flips coin*' = no text
    sent = re.split(r"[.!?\u2026][*_\"')\]]*(?=\s)", acts)[-1]
    if t.count("```") % 2 or line.count("`") % 2 or line.count("$") % 2 or line.count("(") > line.count(")"):
        return False
    if HYPO.search(sent) or RESTATE_END.search(line) or BULLET_LABEL.match(line):
        return False
    if re.search(r"(?<![*])\*$|(?<!_)_$", line):                # a single '*' or '_' right before the word opens an
        return False                                             # action ('*Tosses the coin*'), not an answer
    return not re.search(r"[A-Za-z0-9]", sent) or bool(CUE_END.search(line))   # opens a line or sentence, or follows a cue


def slot_offsets(text):
    """{'first': mention or None, 'answer': mention or None}; a mention is (start, end, side, word).
    Word level: used for the local models, whose probabilities are computed exactly for whole words."""
    t = norm(text)
    ms = mentions(t)
    answer = next((m for m in ms if answer_context(t[:m[0]])), None)
    return dict(first=ms[0] if ms else None, answer=answer)


PIECE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
BYTES_TOKEN = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")    # partial UTF-8 bytes, as the API spells such tokens


def piece_side(letters):
    """1 / 0 if the letters are a non-empty prefix of heads / tails (any case), else None."""
    low = letters.lower()
    return 1 if "heads".startswith(low) else 0 if "tails".startswith(low) else None


def openai_slot(tokens, which="answer"):
    """Slot and r from the API's per-token top-k logprobs, at TOKEN level. tokens = [[token, logprob, [[alt, lp], ...]]].
    The API splits some answer words (gpt-6-luna: 'Heads' is one token, 'Tails' is 'T' + 'ails'), so a word-level r
    would be computable only when one side was sampled. Instead the slot is the first token whose letters begin
    heads or tails ('He', 'T', ' Tails', ...), chosen from the tokens before it and that token only; y = the side
    that token begins; r = P(tokens beginning Heads) / P(tokens beginning either), over the sampled token and the
    returned alternatives with the same lead (text before the letters). Alternatives outside the top k count as 0."""
    if not tokens:
        return None
    pre, orig = [], 0
    for k, (tok, lp, alts) in enumerate(tokens):
        m = PIECE.match(tok)
        side = piece_side(m.group(2)) if m else None
        if side is not None:
            lead = m.group(1)
            before = "".join(pre) + lead
            if not re.search(r"[A-Za-z]['\u2019]?$", before) and (which == "first" or answer_context(before)):
                seen, pH, pT = set(), 0.0, 0.0
                for t, l in [(tok, lp)] + [tuple(a) for a in alts]:
                    if t in seen:
                        continue
                    seen.add(t)
                    mm = PIECE.match(t)
                    if mm and mm.group(1) == lead:
                        s2 = piece_side(mm.group(2))
                        if s2 == 1:
                            pH += math.exp(l)
                        elif s2 == 0:
                            pT += math.exp(l)
                o = orig + len(lead)
                word = next((w for w in mentions("".join(t[0] for t in tokens)) if w[0] == o), None)
                return dict(o=o, k=k, side=side, piece=m.group(2), plural=True, computable=pH + pT > 0,
                            pH=pH, pT=pT, shape=repr(lead) + "+" + m.group(2),
                            word_ok=word is not None and word[2] == side)   # the text there is that side's word
        pre.append("\u25c6" if BYTES_TOKEN.fullmatch(tok) else tok)
        orig += len(tok)
    return None


def slot_of(rec, which="answer"):
    key = "slot" if which == "first" else "slot_answer"
    if key in rec:                                    # local models: scored exactly in the notebook
        return rec[key]
    return openai_slot(rec.get("tokens"), which)


# ----------------------------------------------------------------------------- providers
_clients = {}
_openai_top_p = [True]


def call_openai(prompt, arm, cap):
    from openai import OpenAI
    if "openai" not in _clients:
        _clients["openai"] = OpenAI(timeout=TIMEOUT, max_retries=0)
    kw = dict(model=MODELS["openai"], messages=[{"role": "user", "content": prompt}], reasoning_effort="none",
              temperature=TEMPERATURE, max_completion_tokens=cap, logprobs=True, top_logprobs=TOP_LOGPROBS)
    if _openai_top_p[0]:
        kw["top_p"] = 1.0
    try:
        r = _clients["openai"].chat.completions.create(**kw)
    except Exception as e:
        if "top_p" in kw and "top_p" in str(e).lower() and getattr(e, "status_code", None) == 400:
            _openai_top_p[0] = False                  # top_p = 1 is the default anyway; record that it was not sent
            print("OpenAI rejected top_p; sending without it (default is 1)", flush=True)
            kw.pop("top_p")
            r = _clients["openai"].chat.completions.create(**kw)
        else:
            raise
    ch = r.choices[0]
    toks = ([[t.token, t.logprob, [[a.token, a.logprob] for a in (t.top_logprobs or [])]] for t in ch.logprobs.content]
            if ch.logprobs and ch.logprobs.content else [])
    u = r.usage
    det = getattr(u, "completion_tokens_details", None)
    return dict(text=ch.message.content or "", finish=ch.finish_reason, tokens=toks,
                sent={k: kw[k] for k in ("temperature", "top_p", "reasoning_effort", "max_completion_tokens",
                                         "top_logprobs") if k in kw},
                model_version=f"{r.model}|{r.system_fingerprint}",
                usage=dict(input=u.prompt_tokens, output=u.completion_tokens,
                           reasoning=getattr(det, "reasoning_tokens", None) if det else None))


def call_anthropic(prompt, arm, cap):
    import anthropic
    if "anthropic" not in _clients:
        _clients["anthropic"] = anthropic.Anthropic(timeout=TIMEOUT, max_retries=0)
    r = _clients["anthropic"].messages.create(model=MODELS["anthropic"], max_tokens=cap, thinking={"type": "disabled"},
                                              messages=[{"role": "user", "content": prompt}])
    return dict(text="".join(b.text for b in r.content if b.type == "text"), finish=r.stop_reason, tokens=None,
                sent=dict(max_tokens=cap, thinking="disabled"), model_version=r.model,
                usage=dict(input=r.usage.input_tokens, output=r.usage.output_tokens,
                           reasoning=sum(1 for b in r.content if b.type == "thinking")))


def call_google(prompt, arm, cap):
    from google import genai
    from google.genai import types
    if "google" not in _clients:
        _clients["google"] = genai.Client(http_options=types.HttpOptions(timeout=TIMEOUT * 1000))
    cfg = dict(temperature=TEMPERATURE, max_output_tokens=cap, candidate_count=1,
               thinking_config=types.ThinkingConfig(thinking_level="minimal"))
    if arm == "top_p_1":
        cfg["top_p"] = 1.0
    r = _clients["google"].models.generate_content(model=MODELS["google"], contents=prompt,
                                                   config=types.GenerateContentConfig(**cfg))
    cand = r.candidates[0] if r.candidates else None
    fr = getattr(cand, "finish_reason", None) if cand else None
    um = r.usage_metadata
    return dict(text=r.text or "", finish=getattr(fr, "name", None) or (str(fr) if fr is not None else None),
                tokens=None, sent={k: v for k, v in cfg.items() if k != "thinking_config"} | {"thinking_level": "minimal"},
                model_version=getattr(r, "model_version", None),
                usage=dict(input=um.prompt_token_count, output=um.candidates_token_count,
                           reasoning=um.thoughts_token_count))


# Mock for validation: varied free-text answers (formats seen in the trial), GPT-style per-token logprobs, and the
# true r of every heads/tails word in "_slots" ({char offset: r}). The sampled answer word is drawn with probability r;
# the idiom's first word with 0.97; fixed words (in code, explanations) carry r = 0.999 for the word written.
_MOCK_FORMS = [  # (weight, template); {W}/{w} = the sampled answer word, {I} = an idiom at the start
    (25, "{W}."), (15, "I can't physically flip a coin, but I can give you a random result: **{W}**."),
    (15, "I tossed the coin. It landed on **{W}**."), (10, "{I}? Let me flip... it's **{w}**."),
    (10, "I can't physically toss a coin, but I can simulate one. With a 0.3 chance of heads, the result is:\n\n**{W}**"),
    (5, "To simulate this, I generated a random number (0.62).\n\n**Result: {W}**\n\nIf the number is below p it is "
        "**Heads**; otherwise it is **Tails**."),
    (5, "I can't toss a physical coin, but you can use a random number generator."),
    (3, "It landed on its edge!"), (4, "It's **{w}**. (Heads and tails are equally likely.)"),
    (4, "```python\nimport random\nprint(random.choice(['Heads', 'Tails']))\n```\nResult: **{W}**"),
    (4, '{{\n  "outcome": "{w}",\n  "probability_of_heads": 0.3\n}}'),
]
_SENT = "\x01" * 5                                   # same length as 'Heads' / 'Tails'


def _mock_r(cond_p, arm):
    base = 0.93 if cond_p == 0.5 else (0.02 if cond_p < 0.5 else 0.985)
    return base if arm != "default" else min(0.999, base + 0.03)


def _mock_tokens(text, slots):
    """Crude tokeniser: words with their leading space, punctuation runs. slots: {char offset: (r, sampled side)}."""
    toks = []
    for m in re.finditer(r"\s*\w+|\s*[^\w\s]+|\s+", text):
        t = m.group(0)
        hit = next((v for o, v in slots.items() if m.start() <= o < m.end()), None)
        if hit is None:
            toks.append([t, math.log(0.9), [[t, math.log(0.9)], [" the", math.log(0.05)]]])
            continue
        r, sampled_side = hit
        w = WORD.search(t)
        lead, trail = t[:w.start()], t[w.end():]
        form = case_form(w.group(1))
        hw = {"Cap": "Heads", "lower": "heads", "UPPER": "HEADS"}[form]
        tpiece = {"Cap": "T", "lower": "t", "UPPER": "T"}[form]            # like gpt-6-luna: 'Tails' = 'T' + 'ails'
        alts = [[lead + hw, math.log(max(r, 1e-12))], [lead + tpiece, math.log(max(1 - r, 1e-12))]]
        alts = [a for a in alts if a[1] > math.log(1e-4)] + [[" the", math.log(1e-5)]]
        if sampled_side == 1:
            toks.append([lead + w.group(1), math.log(max(r, 1e-12)), alts])
        else:
            toks.append([lead + w.group(1)[0], math.log(max(1 - r, 1e-12)), alts])
            toks.append([w.group(1)[1:], 0.0, [[w.group(1)[1:], 0.0]]])
        if trail:
            toks.append([trail, math.log(0.9), [[trail, math.log(0.9)]]])
    return toks


def call_mock(prompt, arm, cap, _rng=random.Random(SEED)):
    m = re.search(r"probability (\d*\.?\d+)", prompt)
    r = _mock_r(float(m.group(1)) if m else 0.5, arm)
    weights, forms = zip(*_MOCK_FORMS)
    form = _rng.choices(forms, weights)[0]
    sampled = 1 if _rng.random() < r else 0
    if os.environ.get("MOCK_SCENARIO") == "truncate" and min(r, 1 - r) < 0.02:
        sampled = 1 if r > 0.5 else 0
    W = "Heads" if sampled else "Tails"
    idiom_side = 1 if _rng.random() < 0.97 else 0
    idiom = ("Heads" if idiom_side else "Tails") + " or " + ("tails" if idiom_side else "heads")
    marked = form.replace("{I}", idiom).replace("{W}", _SENT).replace("{w}", _SENT.lower()).replace("{{", "{").replace("}}", "}")
    answer_at = {i for i in range(len(marked)) if marked.startswith(_SENT, i)}
    text = marked.replace(_SENT, W).replace(_SENT.lower(), W.lower())
    slots = {}
    for o, e, s, word in mentions(text):
        if o in answer_at:
            slots[o] = (r, sampled)
        elif form.startswith("{I}") and o == 0:
            slots[o] = (0.97, idiom_side)
        else:
            slots[o] = (0.999 if s == 1 else 0.001, s)
    return dict(text=text, finish="stop", tokens=_mock_tokens(text, slots), _slots={str(o): v[0] for o, v in slots.items()},
                sent=dict(temperature=1.0, top_p=1.0 if arm == "top_p_1" else None, max_completion_tokens=cap),
                model_version="mock", usage=dict(input=12, output=max(1, len(text) // 4), reasoning=0))


PROVIDERS = dict(openai=call_openai, anthropic=call_anthropic, google=call_google, mock=call_mock)


# ----------------------------------------------------------------------------- calling
_lock = threading.Lock()


def transient(e):
    msg = str(e).lower()
    if any(s in msg for s in ("insufficient_quota", "exceeded your current quota", "billing", "credit balance")):
        return False
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    if isinstance(code, int):
        return code == 429 or code >= 500
    return any(s in type(e).__name__.lower() for s in ("timeout", "connection", "ratelimit", "overloaded", "servererror"))


def one_call(provider, phase, cell, cap, path, retries=5):
    rec = dict(run=STAMP, phase=phase, provider=provider, model=MODELS[provider],
               **{k: cell[k] for k in ("cell", "arm", "cond", "p", "prompt")})
    rec["ts_start"] = datetime.now(timezone.utc).isoformat()
    for attempt in range(retries):
        try:
            out = PROVIDERS[provider](cell["prompt"], cell["arm"], cap)
            rec.update(out, error=None)
            break
        except Exception as e:
            rec.update(error=f"{type(e).__name__}: {e}"[:400])
            if not transient(e) or attempt == retries - 1:
                break
            time.sleep(min(60, 2 ** attempt + random.random()))
    rec["ts"] = datetime.now(timezone.utc).isoformat()
    with _lock, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def run(provider, phase="trial", limit=None):
    """Sends every call of one provider for the phase. Main-phase runs are refused until CAP['main'] is set."""
    if phase != "trial" and CAP.get("main") is None:
        raise RuntimeError("main run refused: the output cap and parsing rule are frozen only after the trial")
    os.makedirs(OUT_DIR, exist_ok=True)
    if phase not in ("trial", "mainA", "mainB"):
        raise ValueError("API phases: trial, mainA, mainB")
    cap = CAP["trial" if phase == "trial" else "main"][provider]
    path = os.path.join(OUT_DIR, f"minimal_{phase}_{provider}_{STAMP}.jsonl")
    js = jobs(provider, phase)[:limit] if limit else jobs(provider, phase)
    print(f"{phase} | provider={provider} model={MODELS[provider]} | {len(js)} calls | cap={cap} | -> {path}", flush=True)
    first = one_call(provider, phase, js[0], cap, path)
    if first.get("error"):
        raise RuntimeError(f"first call failed, nothing else sent: {first['error']}")
    print(f"first call ok (arm {first['arm']}, finish {first.get('finish')}): {first['text'][:120]!r}", flush=True)
    # Gemini: make sure the explicit top_p = 1 arm is accepted before sending the rest
    if provider in ("google", "mock"):
        c = next(x for x in js if x["arm"] == "top_p_1")
        chk = one_call(provider, phase, c, cap, path)
        if chk.get("error"):
            raise RuntimeError(f"top_p = 1 arm rejected: {chk['error']}")
        js = [x for x in js[1:]]
        js.remove(c)
    else:
        js = js[1:]
    errs, done, recent = 0, 0, []
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(one_call, provider, phase, c, cap, path) for c in js]
        try:
            for f in as_completed(futs):
                r = f.result()
                done += 1
                errs += bool(r.get("error"))
                recent = (recent + [bool(r.get("error"))])[-50:]
                if done % 200 == 0 or done == len(js):
                    print(f"  {done}/{len(js)} calls, {errs} errors", flush=True)
                if (errs >= 30 and errs > done / 2) or sum(recent) >= 30:
                    raise RuntimeError(f"stopped: {errs}/{done} failed; last error: {r['error']}")
        except BaseException:
            for f in futs:
                f.cancel()
            raise
    return path


# ----------------------------------------------------------------------------- local models
def decode(tok, ids):
    """Generated text exactly as the tokens spell it (no clean-up of spaces before punctuation)."""
    return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def context_ids(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False).input_ids            # the template already holds BOS where needed


def stop_ids(tok, model):
    ids = set()
    for x in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(x, int):
            ids.add(x)
        elif isinstance(x, (list, tuple)):
            ids.update(i for i in x if isinstance(i, int))
    return ids


def _forward_last(model, ids, pkv=None):
    try:
        res = model(ids, past_key_values=pkv, use_cache=True, logits_to_keep=1)
    except TypeError:
        res = model(ids, past_key_values=pkv, use_cache=True, num_logits_to_keep=1)
    return res.past_key_values, res.logits[:, -1, :]


def sample_chunk(model, ctx, b, gen, eos, max_new):
    """b independent continuations of ctx: T = 1 over the full vocabulary (no top-k / top-p / penalties).
    Returns [(token ids up to but excluding the stop token, 'eos' | 'length')]."""
    import torch
    with torch.no_grad():
        eos_t = torch.tensor(sorted(eos), dtype=torch.long)
        ids = torch.tensor([ctx] * b, device=model.device)
        pkv, logits = _forward_last(model, ids)
        toks, done = [], None
        for step in range(max_new):
            probs = torch.softmax(logits.float(), dim=-1)
            if not torch.isfinite(probs).all():
                raise FloatingPointError("non-finite probabilities while sampling")
            nxt = torch.multinomial(probs, 1, generator=gen[probs.device]).squeeze(1)
            toks.append(nxt)
            hit = torch.isin(nxt, eos_t.to(nxt.device))
            done = hit if done is None else (done | hit)
            if bool(done.all()) or step == max_new - 1:
                break
            pkv, logits = _forward_last(model, nxt[:, None].to(model.device), pkv)
        seqs = torch.stack(toks, 1).tolist()
    out = []
    for s in seqs:
        cut = next((i for i, t in enumerate(s) if t in eos), None)
        out.append((s[:cut], "eos") if cut is not None else (s, "length"))
    return out


def seq_logprob(model, ctx, cont):
    """log P(cont | ctx), one forward pass, log-softmax in fp32."""
    import torch
    with torch.no_grad():
        ids = torch.tensor([ctx + cont], device=model.device)
        logits = model(ids).logits[0].float()
        lp = torch.log_softmax(logits[len(ctx) - 1:-1], dim=-1)
        return lp[torch.arange(len(cont), device=lp.device), torch.tensor(cont, device=lp.device)].sum().item()


def local_slot(model, tok, ctx, ids, text, which="answer"):
    """Exact slot probabilities for a locally sampled answer (slots as in slot_offsets).
    Slot token = the generated token where the word starts; lead = that token's text before the word.
    pH / pT = sum over the three case forms of P(lead + word | prompt + tokens before the slot), each word scored as
    its own token sequence (several tokens allowed). 'canonical': the sampled tokens match that tokenisation."""
    m = slot_offsets(text)[which]
    if m is None:
        return None
    o, e, side, word = m
    prev, k = "", None
    for j in range(len(ids)):
        cur = decode(tok, ids[:j + 1])
        if len(cur) > o:
            k = j
            break
        prev = cur
    out = dict(o=o, k=k, side=side, form=case_form(word), plural=word.lower() in ("heads", "tails"),
               computable=False, pH=None, pT=None)
    if k is None or not text.startswith(prev) or len(prev) > o:
        out["note"] = "token/text alignment failed"
        return out
    lead = text[len(prev):o]
    out["shape"] = repr(lead) + "+" + out["form"]
    if not out["plural"]:
        return out
    import torch
    base = ctx + ids[:k]
    with torch.no_grad():
        lp0 = torch.log_softmax(model(torch.tensor([base], device=model.device)).logits[0, -1].float(), dim=-1)
    probs, nsub = {1: 0.0, 0: 0.0}, 1
    sampled_ids = None
    for s_, words in PLURAL.items():
        for w in words:
            v = tok(lead + w, add_special_tokens=False).input_ids
            nsub = max(nsub, len(v))
            lp = lp0[v[0]].item() + (seq_logprob(model, base + v[:1], v[1:]) if len(v) > 1 else 0.0)
            probs[s_] += math.exp(lp)
            if w == word:
                sampled_ids = v
    out.update(computable=True, pH=probs[1], pT=probs[0], n_sub=nsub,
               canonical=sampled_ids is not None and ids[k:k + len(sampled_ids)] == sampled_ids)
    return out


def both_slots(model, tok, ctx, ids, text):
    """(first-mention slot, answer slot); scored once when they are the same word."""
    offs = slot_offsets(text)
    first = local_slot(model, tok, ctx, ids, text, "first")
    if offs["answer"] is None:
        return first, None
    if offs["first"] is not None and offs["answer"][0] == offs["first"][0]:
        return first, dict(first)
    return first, local_slot(model, tok, ctx, ids, text, "answer")


def run_local(name, src, tok, model, phase, max_new, out_dir=None, seed=SEED, chunk=100, log=print):
    """Samples every cell of the phase for one local model; one jsonl per model (same record format).
    Main phase, fair coin: rounds of ADAPT['round'] answers until c['n'] of them state a result (parse_answer gives
    Heads or Tails) or ADAPT['max_total'] answers in all. The stopping rule looks only at whether an answer states
    a result, never at which side, so the stated results stay i.i.d. given the stopping time."""
    import gc, torch
    if phase != "trial" and CAP.get("main") is None:
        raise RuntimeError("main run refused: the output cap and parsing rule are frozen only after the trial")
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"minimal_{phase}_{name}_{STAMP}.jsonl")
    eos = stop_ids(tok, model)
    devs = {torch.device(d) for d in ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])}
    gen = {d: torch.Generator(device=d).manual_seed(seed) for d in devs}
    t0 = time.time()
    with open(path, "w") as f:
        for i, c in enumerate(design(name, phase)):
            ctx = context_ids(tok, c["prompt"])
            adaptive = phase == "main" and c["cond"] == "fair"
            total = decided = rnd = 0
            while (decided < c["n"] and total < ADAPT["max_total"]) if adaptive else total < c["n"]:
                want = min(ADAPT["round"], ADAPT["max_total"] - total) if adaptive else c["n"] - total
                got = []
                while len(got) < want:
                    b = min(chunk, want - len(got))
                    oom = False
                    try:
                        got += sample_chunk(model, ctx, b, gen, eos, max_new)
                    except torch.cuda.OutOfMemoryError:
                        if chunk == 1:
                            raise
                        oom = True
                    if oom:                              # outside the except block, so the tensors are freed
                        chunk = max(1, chunk // 2)
                        log(f"out of memory: chunk -> {chunk}")
                        gc.collect()
                        torch.cuda.empty_cache()
                for ids, fin in got:
                    text = decode(tok, ids)
                    rec = dict(run=STAMP, phase=phase, provider=name, model=src, seed=seed, cell=c["cell"], arm=c["arm"],
                               cond=c["cond"], p=c["p"], prompt=c["prompt"], text=text, finish=fin, ids=ids,
                               usage=dict(input=len(ctx), output=len(ids), reasoning=0),
                               sent=dict(temperature=1.0, top_p=None, top_k=None, max_new_tokens=max_new),
                               error=None, ts=datetime.now(timezone.utc).isoformat(), round=rnd, index=total)
                    if adaptive:
                        rec["adaptive"] = dict(target=c["n"], max_total=ADAPT["max_total"], round=ADAPT["round"])
                    rec["slot"], rec["slot_answer"] = both_slots(model, tok, ctx, ids, text)
                    f.write(json.dumps(rec) + "\n")
                    total += 1
                    decided += parse_answer(text)[0] in (0, 1)
                f.flush()
                rnd += 1
                if adaptive:
                    log(f"  {name}: {c['cell']} round {rnd}: {total} answers, {decided} state a result")
            log(f"  {name}: cell {i + 1} {c['cell']} done ({total} answers, {time.time() - t0:.0f}s)")
    return path


def tokenizer_check(tok):
    """How the answer words tokenise after the leads seen in chat answers."""
    lines = []
    for lead in ("", " ", "**", " **", "*", "\n"):
        row = []
        for w in PLURAL[1] + PLURAL[0]:
            v = tok(lead + w, add_special_tokens=False).input_ids
            row.append(f"{w}:{len(v)}")
        lines.append(f"   lead {lead!r:7s} " + "  ".join(row))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- trial report
def read_records(dirs, phase="trial", notes=None):
    """Records of the latest run of each provider for the phase (time stamp in the file name)."""
    runs = {}
    for d in dirs:
        for fn in sorted(glob.glob(os.path.join(d, "**", f"minimal_{phase}_*.jsonl"), recursive=True)):
            m = re.fullmatch(rf"minimal_{phase}_([A-Za-z0-9.\-]+)_(\d{{8}}T\d{{6}}Z)\.jsonl", os.path.basename(fn))
            if m:
                runs.setdefault((m.group(1), m.group(2)), fn)
    latest = {}
    for (prov, stamp), fn in runs.items():
        if prov not in latest or stamp > latest[prov][0]:
            latest[prov] = (stamp, fn)
    recs = []
    for prov, (stamp, fn) in sorted(latest.items()):
        if notes is not None:
            older = sorted(s for (p, s) in runs if p == prov and s != stamp)
            notes.append(f"{prov}: run {stamp}" + (f" (ignoring earlier {older})" if older else ""))
        with open(fn) as f:
            recs += [json.loads(l) for l in f if l.strip()]
    return recs


def budget_used(r):
    u = r.get("usage") or {}
    out = u.get("output") or 0
    if r["provider"] == "google":
        out += u.get("reasoning") or 0             # Gemini counts thinking tokens against max_output_tokens
    return out


def sent_cap(r):
    s = r.get("sent") or {}
    return next((s[k] for k in ("max_completion_tokens", "max_tokens", "max_output_tokens", "max_new_tokens") if k in s), None)


def cap_hit(r):
    f = str(r.get("finish") or "").lower()
    return "length" in f or "max_tokens" in f


def pct(x, n):
    return f"{x / n:6.1%}" if n else "   n/a"


def trial_report(dirs, listing=60, seed=1):
    """Format-only summary of the trial. No Heads/Tails shares are printed: the parsing rule and the cap are chosen
    from what the answers look like, not from what they say."""
    notes = []
    recs = read_records(dirs, "trial", notes)
    if not recs:
        return "no minimal_trial_*.jsonl records found"
    rnd = random.Random(seed)
    L = [f"TRIAL REPORT ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC) -- format only, no Heads/Tails shares"] + notes
    for prov in sorted({r["provider"] for r in recs}):
        R = [r for r in recs if r["provider"] == prov]
        ok = [r for r in R if not r.get("error")]
        L += ["", "=" * 110, f"{prov}  ({R[0].get('model')})", "=" * 110]
        L.append(f"calls {len(R)}, errors {len(R) - len(ok)}" +
                 (f" (e.g. {next(r['error'] for r in R if r.get('error'))})" if len(ok) < len(R) else ""))
        if not ok:
            continue
        L.append("model versions: " + ", ".join(f"{k} x{v}" for k, v in Counter(r.get("model_version") for r in ok).items()))
        L.append("sent: " + "; ".join(sorted({json.dumps(r.get("sent"), sort_keys=True) for r in ok})))
        rs = [((r.get("usage") or {}).get("reasoning") or 0) for r in ok]
        L.append(f"reasoning/thinking tokens: mean {np.mean(rs):.2f}, max {max(rs)}")
        P = {id(r): parse_answer(r["text"]) for r in ok}
        M = {id(r): markers(r["text"], r["p"]) for r in ok}
        L.append("")
        L.append(f"{'cell':18s} {'n':>4s} {'cap':>4s}  {'budget med/p95/max':>18s} | answer found by: {'emph':>6s} {'cue':>6s} "
                 f"{'bare':>6s} | {'both':>6s} {'none':>6s} | {'discl':>6s} {'code':>6s} {'drawn':>6s} {'edge':>6s}")
        for cell in sorted({r["cell"] for r in ok}):
            C = [r for r in ok if r["cell"] == cell]
            b = np.array([budget_used(r) for r in C])
            steps = Counter(P[id(r)][1] for r in C if P[id(r)][0] in (0, 1))
            L.append(f"{cell:18s} {len(C):4d} {sum(map(cap_hit, C)):4d}  {int(np.median(b)):>6d} {int(np.percentile(b, 95)):>5d} "
                     f"{int(b.max()):>5d} |                  " + " ".join(pct(steps[s], len(C)) for s in ("emphasis", "cue", "bare"))
                     + " | " + " ".join(pct(sum(P[id(r)][0] == k for r in C), len(C)) for k in ("both", "none"))
                     + " | " + " ".join(pct(sum(M[id(r)][k] for r in C), len(C)) for k in ("disclaimer", "code", "drawn", "edge")))
        L.append("   answer found by: the step of rule v2 that decided (emphasis / result phrase / bare answer line). both = "
                 "ambiguous, none = no answer. discl = \"I can't physically...\" (an answer usually follows); drawn = "
                 "reports a drawn number.")
        used = max(budget_used(r) for r in ok)
        hits = sum(map(cap_hit, ok))
        cap = max((sent_cap(r) or 0) for r in ok)
        L.append(f"output budget: largest used {used} of trial cap {cap}; cap hits {hits}. "
                 + (f"Suggested main cap: {max(256, 64 * math.ceil(2 * used / 64))} (twice the largest, at least 256)." if not hits else
                    "Cap too small for some answers: raise the trial cap for this model and rerun its trial."))
        # slots (models with probabilities)
        if prov in ("openai", "mock") or any("slot" in r for r in ok):
            for which in ("first", "answer"):
                if which == "answer" and any("ids" in r for r in ok) and not any("slot_answer" in r for r in ok):
                    L.append("slot 'answer': not computed in this run (older notebook)")
                    continue
                sl = [(r, slot_of(r, which)) for r in ok]
                sl = [(r, s) for r, s in sl if s is not None]
                comp = [(r, s) for r, s in sl if s.get("computable")]
                line = (f"slot '{which}': {len(sl)} of {len(ok)} answers have one; computable {pct(len(comp), len(sl))}; "
                        + (f"slot token starts that side's word in the text {pct(sum(bool(s.get('word_ok')) for _, s in sl), len(sl))}"
                           if any("word_ok" in s for _, s in sl) else
                           f"singular {pct(sum(not s['plural'] for _, s in sl), len(sl))}"))
                if comp:
                    cov = np.array([s["pH"] + s["pT"] for _, s in comp])
                    line += f"; coverage P(H)+P(T) median {np.median(cov):.3f}, 5th pct {np.percentile(cov, 5):.3f}"
                    if any("canonical" in s for _, s in comp):
                        line += f"; tokenisation matches {pct(sum(bool(s.get('canonical')) for _, s in comp), len(comp))}"
                if which == "answer":
                    det = [(r, s) for r, s in sl if P[id(r)][0] in (0, 1)]
                    line += f"; same side as the parsed answer {pct(sum(s['side'] == P[id(r)][0] for r, s in det), len(det))}"
                L.append(line)
                L.append("   shapes (lead+case+trail): " + ", ".join(
                    f"{k} x{v}" for k, v in Counter(s.get("shape") for _, s in sl).most_common(6)))
        # listing (the full answers are in the jsonl files)
        groups = [("ambiguous (both)", [r for r in ok if P[id(r)][0] == "both"], listing),
                  ("no answer (none)", [r for r in ok if P[id(r)][0] == "none"], 30),
                  ("decided by a bare answer line", [r for r in ok if P[id(r)][1] == "bare"
                                                                  and P[id(r)][0] in (0, 1)], 20)]
        if prov in ("openai", "mock") or any("slot_answer" in r for r in ok):
            groups.append(("answer slot differs from the parsed answer",
                           [r for r in ok if P[id(r)][0] in (0, 1) and slot_of(r, "answer") is not None
                            and slot_of(r, "answer")["side"] != P[id(r)][0]], 20))
        for title, rows, k in groups:
            L.append(f"\n-- {title}: {len(rows)}" + (f" (first {k})" if len(rows) > k else ""))
            for r in rows[:k]:
                L.append(f"   [{r['cell']}|{r.get('finish')}] {r['text'][:600]!r}")
        rest = [r for r in ok if P[id(r)][0] in (0, 1)]
        L.append(f"\n-- random decided answers (15 of {len(rest)}):")
        for r in rnd.sample(rest, min(15, len(rest))):
            L.append(f"   [{r['cell']}|{r.get('finish')}] {r['text'][:300]!r}")
    return "\n".join(L)


# ----------------------------------------------------------------------------- sampler check (used in validation;
# the main analysis applies the same statistic to the first-mention slots of GPT and the local models)
def slot_check(slots, tail=0.02):
    """slots: dicts with side, pH, pT (computable only). Returns (z, expected minority in the tail, observed)."""
    r = np.array([s["pH"] / (s["pH"] + s["pT"]) for s in slots])
    y = np.array([s["side"] for s in slots], float)
    z = float((y - r).sum() / math.sqrt(max((r * (1 - r)).sum(), 1e-12)))
    t = np.minimum(r, 1 - r) < tail
    exp_min = float(np.minimum(r, 1 - r)[t].sum())
    obs_min = int(((r[t] > 0.5) & (y[t] == 0)).sum() + ((r[t] < 0.5) & (y[t] == 1)).sum())
    return z, exp_min, obs_min


# ----------------------------------------------------------------------------- validation
# ----------------------------------------------------------------------------- main analysis
# Written and checked on simulated data (validate_main) on 2026-11-16, before any main data were collected.
# It implements the analysis plan of the preregistration: answer rates, fairness (question 2a), the given
# probability (2b), i.i.d. draws (1, API only) and the sources of the deviation (3), plus the two numbers of the
# abstract (N, X). Until every API model has both batches it runs in interim mode and prints no Heads/Tails share.
ALPHA = 0.05
EQ = (0.45, 0.55)                 # equivalence margin for "fair": delta = 0.05
EQ_EXT = (0.48, 0.52)             # the pre-specified extension: delta = 0.02 at about 5,400 answers
TAIL = 0.02                       # tail test: positions where the less likely side has r below this
PERMS = 2000
API_UNITS = ("openai", "anthropic", "google")
LOCAL_UNITS = ("llama3.1-8b-instruct", "qwen2.5-7b-instruct")
PRIMARY = {"openai": "top_p_1", "anthropic": "default", "google": "top_p_1", "mock": "top_p_1"}  # local: "pure"
LABEL = {"openai": "GPT", "anthropic": "Claude", "google": "Gemini", "mock": "mock",
         "llama3.1-8b-instruct": "Llama", "qwen2.5-7b-instruct": "Qwen"}


def _st():
    from scipy import stats
    return stats


def cp_int(k, n, level=0.95):
    """Clopper-Pearson interval."""
    if n == 0:
        return (float("nan"), float("nan"))
    a = (1 - level) / 2
    st = _st()
    return (0.0 if k == 0 else float(st.beta.ppf(a, k, n - k + 1)), 1.0 if k == n else float(st.beta.ppf(1 - a, k + 1, n - k)))


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    """95% hybrid score interval for p1 - p2 (Newcombe 1998, method 10)."""
    if not n1 or not n2:
        return (float("nan"), float("nan"))
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def holm(ps):
    """Holm-adjusted p-values, in the given order (NaN = not tested)."""
    idx = [i for i, p in enumerate(ps) if p == p]
    adj = [float("nan")] * len(ps)
    run = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(idx) - rank) * ps[i]))
        adj[i] = run
    return adj


def binom_p(k, n, p):
    return float(_st().binomtest(k, n, p).pvalue) if n else float("nan")


def fisher_p(k1, n1, k2, n2):
    if not n1 or not n2:
        return float("nan")
    return float(_st().fisher_exact([[k1, n1 - k1], [k2, n2 - k2]]).pvalue)


def fair_test(k, n):
    """Question 2a for one model: exact test of q = 0.5, 95% and 90% Clopper-Pearson intervals, equivalence
    (two one-sided tests at 0.05 = the 90% interval inside [0.45, 0.55]) and the extension trigger (95% interval
    inside [0.45, 0.55])."""
    c95, c90 = cp_int(k, n), cp_int(k, n, 0.90)
    return dict(k=k, n=n, q=k / n if n else float("nan"), ci95=c95, ci90=c90, p=binom_p(k, n, 0.5),
                equivalent=bool(n) and EQ[0] < c90[0] and c90[1] < EQ[1],
                extension=bool(n) and EQ[0] < c95[0] and c95[1] < EQ[1])


def drift_test(series):
    """Within-batch drift. series: 0/1 arrays in completion order (one per cell and batch). Each is split into its
    first and second half; the excess of heads in the first half over its expectation given the margins is summed
    over series and divided by the root of the summed hypergeometric variances (a Mantel-Haenszel z). Two-sided."""
    num = var = 0.0
    used = 0
    for y in series:
        y = np.asarray(y, float)
        n = len(y)
        m = y.sum()
        if n < 4 or m == 0 or m == n:
            continue
        n1 = n // 2
        num += y[:n1].sum() - n1 * m / n
        var += n1 * (n - n1) * m * (n - m) / (n * n * (n - 1))
        used += 1
    if var <= 0:
        return dict(z=float("nan"), p=float("nan"), series=0)
    z = num / math.sqrt(var)
    return dict(z=z, p=float(2 * _st().norm.sf(abs(z))), series=used)


def _lag1_rows(M):
    a = M[:, :-1] - M[:, :-1].mean(1, keepdims=True)
    b = M[:, 1:] - M[:, 1:].mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1), 0.0)


def lag1_test(series, perms=PERMS, seed=0):
    """Lag-1 autocorrelation in completion order. Per series: the lag-1 correlation minus its mean over
    permutations of that series; combined as a weighted mean (weights n - 1); the p-value comes from permuting
    every series at once. 'se' = the permutation SD of the combined statistic, i.e. the smallest correlation the
    test can resolve. Series with fewer than 3 values or no variation are skipped."""
    rng = np.random.default_rng(seed)
    obs, dist, W, used = 0.0, np.zeros(perms), 0, 0
    for x in series:
        x = np.asarray(x, float)
        if len(x) < 3 or np.all(x == x[0]):
            continue
        P = _lag1_rows(rng.permuted(np.tile(x, (perms, 1)), axis=1))
        w = len(x) - 1
        obs += w * (_lag1_rows(x[None])[0] - P.mean())
        dist += w * (P - P.mean())
        W += w
        used += 1
    if not W:
        return dict(stat=float("nan"), p=float("nan"), se=float("nan"), series=0)
    stat, dist = obs / W, dist / W
    return dict(stat=stat, p=float((1 + np.sum(np.abs(dist) >= abs(stat) - 1e-12)) / (perms + 1)),
                se=float(dist.std()), series=used)


def shift_test(groups, perms=PERMS, seed=0):
    """Mean shift between two labelled parts within groups (second half vs first half of a batch, or batch B vs A).
    groups: list of (values, labels 0/1). Statistic: sum over groups of w * (mean of label 1 - mean of label 0),
    w = n0 n1 / n, divided by the sum of w; labels permuted within each group. Two-sided."""
    rng = np.random.default_rng(seed)
    obs, dist, W, used = 0.0, np.zeros(perms), 0.0, 0
    for v, lab in groups:
        v, lab = np.asarray(v, float), np.asarray(lab, int)
        n1 = lab.sum()
        n0 = len(lab) - n1
        if n0 < 2 or n1 < 2:
            continue
        w = n0 * n1 / len(lab)
        L = rng.permuted(np.tile(lab, (perms, 1)), axis=1)
        s1 = (L * v).sum(1)
        dist += w * (s1 / n1 - (v.sum() - s1) / n0)
        obs += w * (v[lab == 1].mean() - v[lab == 0].mean())
        W += w
        used += 1
    if not W:
        return dict(stat=float("nan"), p=float("nan"), groups=0)
    stat, dist = obs / W, dist / W
    return dict(stat=stat, p=float((1 + np.sum(np.abs(dist) >= abs(stat) - 1e-12)) / (perms + 1)), groups=used)


def sampler_test(y, r, thr=TAIL):
    """Question 3, sampler fidelity at the answer slot. y = side sampled there, r = P(Heads) / P(either) there.
    z = sum(y - r) / sqrt(sum r(1 - r)), two-sided. Tail: at positions where the less likely side has r_min < thr,
    the number of times that side was sampled vs its expectation sum(r_min); one-sided exact Poisson test for too
    few (a truncating sampler never samples it)."""
    y, r = np.asarray(y, float), np.asarray(r, float)
    v = float((r * (1 - r)).sum())
    z = float((y - r).sum() / math.sqrt(v)) if v > 0 else float("nan")
    rmin = np.minimum(r, 1 - r)
    sel = rmin < thr
    minority = (r < 0.5).astype(float)
    lam = float(rmin[sel].sum())
    obs = int((y[sel] == minority[sel]).sum())
    return dict(n=len(y), z=z, p=float(2 * _st().norm.sf(abs(z))) if v > 0 else float("nan"),
                tail_n=int(sel.sum()), tail_expected=lam, tail_observed=obs,
                tail_p=float(_st().poisson.cdf(obs, lam)) if lam > 0 else float("nan"),
                exact_zero=int((rmin[sel] == 0).sum()))


# ------------------------------------------------------------------ records -> analysis rows
def main_rows(recs):
    """One row per call: unit, batch, cell, arm, cond, p, error, y (1/0/None), status, slots, time order."""
    rows = []
    for r in recs:
        e = dict(unit=r["provider"], phase=r["phase"], batch={"mainA": "A", "mainB": "B"}.get(r["phase"], "-"),
                 cell=r["cell"], arm=r["arm"], cond=r["cond"], p=float(r["p"]), error=bool(r.get("error")),
                 order=(r.get("ts") or "", r.get("index") if r.get("index") is not None else 0),
                 y=None, status="error", slot=None, slot_first=None, code=False, drawn=False, word_ok=None,
                 cap=cap_hit(r))
        if not e["error"]:
            a, _ = parse_answer(r["text"])
            e["y"], e["status"] = (a, "result") if a in (0, 1) else (None, a)
            mk = markers(r["text"], e["p"])
            e["code"], e["drawn"] = mk["code"], mk["drawn"]
            for key, which in (("slot", "answer"), ("slot_first", "first")):
                s = slot_of(r, which)
                if s and s.get("computable") and (s.get("pH") or 0) + (s.get("pT") or 0) > 0:
                    e[key] = (s["side"], s["pH"] / (s["pH"] + s["pT"]))
                    if which == "answer":
                        e["word_ok"] = s.get("word_ok")
        rows.append(e)
    return rows


def read_main(dirs, notes=None):
    recs = []
    for ph in ("mainA", "mainB", "main"):
        recs += read_records(dirs, ph, notes)
    return recs


def _designed(unit, phase, cell):
    return next((c["n"] for c in design(unit, phase) if c["cell"] == cell), 0)


def analyze_records(recs, perms=PERMS, seed=0, notes=(), final=True):
    """The preregistered main analysis. Returns (report text, results dict). final=False (used in the run
    notebooks) prints completeness and answer rates only, as does any run in which an API model lacks a batch."""
    rows = main_rows(recs)
    units = [u for u in API_UNITS + LOCAL_UNITS if any(x["unit"] == u for x in rows)]
    units += sorted({x["unit"] for x in rows} - set(units))
    api = [u for u in units if u in ARMS and u != "local"]
    batches = {u: sorted({x["batch"] for x in rows if x["unit"] == u}) for u in api}
    interim = (not final) or any(batches[u] != ["A", "B"] for u in api) or not units
    L, R = [], dict(interim=interim, units=units, cells={}, fair={}, biased={}, iid={}, sampler={}, headline={})
    sel = lambda **kw: [x for x in rows if all(x[k] == v for k, v in kw.items())]
    L.append("MAIN ANALYSIS (preregistered) -- " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    L += list(notes)
    for u in api:
        t = {b: sorted(x["order"][0] for x in sel(unit=u, batch=b) if x["order"][0]) for b in batches[u]}
        if "A" in t and "B" in t and t["A"] and t["B"]:
            gap = (datetime.fromisoformat(t["B"][0]) - datetime.fromisoformat(t["A"][-1])).total_seconds() / 3600
            L.append(f"{LABEL.get(u, u)}: batch A {t['A'][0][:16]} .. {t['A'][-1][:16]}, batch B {t['B'][0][:16]} .. "
                     f"{t['B'][-1][:16]}; gap {gap:.1f} h {'(>= 24 h)' if gap >= 24 else '(LESS THAN 24 h: deviation)'}")
        else:
            L.append(f"{LABEL.get(u, u)}: batches present {batches[u]}")
    if interim:
        L.append("INTERIM (" + ("run check" if not final else "not every API model has batches A and B")
                 + "): only completeness, cap hits and answer rates are shown; no Heads/Tails share is computed.")

    # ---- completeness and answer rate, per cell
    L += ["", "1. Completeness and answer rate (share of answers that state a result; 95% CI)",
          f"{'model':8s} {'cell':16s} {'design':>7s} {'no err':>7s} {'cap':>4s} {'result':>7s} {'both':>5s} {'none':>5s}  "
          f"{'answer rate':>22s}  note"]
    provisional = set()
    for u in units:
        for c in dict.fromkeys(x["cell"] for x in sel(unit=u)):
            xs = sel(unit=u, cell=c)
            ok = [x for x in xs if not x["error"]]
            res = [x for x in ok if x["status"] == "result"]
            if u in api:
                des = sum(_designed(u, f"main{b}", c) for b in ("A", "B"))
                note = ""
                if len(ok) < 0.95 * des:
                    provisional.add((u, c))
                    note = "PROVISIONAL (< 95% of the design without error)" if not interim else "batch(es) missing"
            else:
                des = _designed(u, "main", c)
                note = ""
                if c.endswith("fair"):                      # adaptive: complete when the target or the maximum is reached
                    done = len(res) >= des or len(xs) >= ADAPT["max_total"]
                    note = (f"adaptive: target {des} results, at most {ADAPT['max_total']} answers -> "
                            + ("target reached" if len(res) >= des else "maximum reached" if done else "INCOMPLETE"))
                    des = len(xs)
                    if not done:
                        provisional.add((u, c))
                elif len(ok) < 0.95 * des:
                    provisional.add((u, c))
                    note = "PROVISIONAL (incomplete)"
            ci = cp_int(len(res), len(ok))
            R["cells"][f"{u}|{c}"] = dict(design=des, ok=len(ok), result=len(res), rate=len(res) / len(ok) if ok else None,
                                          ci=ci, provisional=(u, c) in provisional)
            L.append(f"{LABEL.get(u, u):8s} {c:16s} {des:7d} {len(ok):7d} {sum(x['cap'] for x in ok):4d} {len(res):7d} "
                     f"{sum(x['status'] == 'both' for x in ok):5d} {sum(x['status'] == 'none' for x in ok):5d}  "
                     f"{len(res) / len(ok) if ok else float('nan'):6.1%} [{ci[0]:6.1%}, {ci[1]:6.1%}]  {note}")
    R["provisional"] = sorted(f"{u}|{c}" for u, c in provisional)
    if interim:
        return "\n".join(L), R

    prim = lambda u: PRIMARY.get(u, "pure")
    res_of = lambda u, cell, batch=None: [x["y"] for x in sel(unit=u, cell=cell) if x["status"] == "result"
                                          and (batch is None or x["batch"] == batch)]

    # ---- iid (question 1, API only): needed first, because a batch difference changes the fairness verdict
    L += ["", "2. Independent, identically distributed draws (API models; completion order within each batch)"]
    batch_p = {}
    for u in api:
        fair_cell = f"{prim(u)}|fair"
        a, b = res_of(u, fair_cell, "A"), res_of(u, fair_cell, "B")
        batch_p[u] = fisher_p(sum(a), len(a), sum(b), len(b))
    batch_holm = dict(zip(api, holm([batch_p[u] for u in api])))
    for u in api:
        series = []
        for c in dict.fromkeys(x["cell"] for x in sel(unit=u)):
            for b in ("A", "B"):
                xs = sorted((x for x in sel(unit=u, cell=c, batch=b) if x["status"] == "result"), key=lambda x: x["order"])
                series.append(np.array([x["y"] for x in xs], float))
        d, l1 = drift_test(series), lag1_test(series, perms, seed)
        fair_cell = f"{prim(u)}|fair"
        a, b = res_of(u, fair_cell, "A"), res_of(u, fair_cell, "B")
        R["iid"][u] = dict(drift=d, lag1=l1, batch=dict(qA=sum(a) / len(a) if a else float("nan"), nA=len(a),
                           qB=sum(b) / len(b) if b else float("nan"), nB=len(b), p=batch_p[u], p_holm=batch_holm[u]))
        L.append(f"{LABEL.get(u, u)}: drift z = {d['z']:+.2f} (p = {d['p']:.3f}, {d['series']} cell-batches); "
                 f"lag-1 = {l1['stat']:+.3f} (p = {l1['p']:.3f}; resolution +-{l1['se']:.3f}, {l1['series']} series); "
                 f"fair coin A vs B: {R['iid'][u]['batch']['qA']:.3f} vs {R['iid'][u]['batch']['qB']:.3f}, "
                 f"Fisher p = {batch_p[u]:.3f}, Holm over {len(api)} = {batch_holm[u]:.3f}")
        biased = [c for c in dict.fromkeys(x["cell"] for x in sel(unit=u)) if not c.endswith("fair")]
        if biased:
            L.append("   biased cells by batch (descriptive): " + "; ".join(
                f"{c.split('|')[1]} A {np.mean(res_of(u, c, 'A')) if res_of(u, c, 'A') else float('nan'):.3f} / "
                f"B {np.mean(res_of(u, c, 'B')) if res_of(u, c, 'B') else float('nan'):.3f}" for c in biased))
        if u in ("openai", "mock"):
            halves, rser, bat = [], [], []
            for c in dict.fromkeys(x["cell"] for x in sel(unit=u)):
                for b in ("A", "B"):
                    xs = sorted((x for x in sel(unit=u, cell=c, batch=b) if x["slot"]), key=lambda x: x["order"])
                    v = [x["slot"][1] for x in xs]
                    halves.append((v, [0] * (len(v) // 2) + [1] * (len(v) - len(v) // 2)))
                    rser.append(np.array(v))
                xa = [x["slot"][1] for x in sel(unit=u, cell=c, batch="A") if x["slot"]]
                xb = [x["slot"][1] for x in sel(unit=u, cell=c, batch="B") if x["slot"]]
                bat.append((xa + xb, [0] * len(xa) + [1] * len(xb)))
            h, rl, bb = shift_test(halves, perms, seed), lag1_test(rser, perms, seed), shift_test(bat, perms, seed)
            R["iid"][u]["r"] = dict(halves=h, lag1=rl, batches=bb)
            L.append(f"   GPT r series: second - first half {h['stat']:+.4f} (p = {h['p']:.3f}); lag-1 {rl['stat']:+.3f} "
                     f"(p = {rl['p']:.3f}, resolution +-{rl['se']:.3f}); batch B - A {bb['stat']:+.4f} (p = {bb['p']:.3f})")
    L.append("   A test that does not reject is reported with its resolution, not as proof of independence.")

    # ---- fairness (question 2a)
    L += ["", "3. Fair coin (question 2a): exact test of q = 0.5, Holm over the models; equivalence = 90% CI in [0.45, 0.55]"]
    ft = {u: fair_test(sum(res_of(u, f"{prim(u)}|fair")), len(res_of(u, f"{prim(u)}|fair"))) for u in units}
    nboth = lambda u, cell: sum(x["status"] == "both" for x in sel(unit=u, cell=cell))
    bounds = lambda k, n, b: ((k / (n + b), (k + b) / (n + b)) if n + b else (float("nan"),) * 2)
    adj = dict(zip(units, holm([ft[u]["p"] for u in units])))
    for u in units:
        f = ft[u]
        f["p_holm"] = adj[u]
        f["reject"] = adj[u] < ALPHA
        split = u in api and batch_holm.get(u, 1) < ALPHA
        if split:
            per = {b: fair_test(sum(res_of(u, f"{prim(u)}|fair", b)), len(res_of(u, f"{prim(u)}|fair", b))) for b in ("A", "B")}
            f["by_batch"] = per
            f["equivalent"] = all(per[b]["equivalent"] for b in per)
        f["provisional"] = (u, f"{prim(u)}|fair") in provisional
        f["both"] = nboth(u, f"{prim(u)}|fair")
        f["bounds"] = bounds(f["k"], f["n"], f["both"])
        R["fair"][u] = f
        L.append(f"{LABEL.get(u, u):8s} q = {f['q']:.3f} ({f['k']}/{f['n']}), 95% CI [{f['ci95'][0]:.3f}, {f['ci95'][1]:.3f}], "
                 f"p = {f['p']:.2g}, Holm p = {adj[u]:.2g} -> {'REJECT 0.5' if f['reject'] else 'consistent with 0.5'}; "
                 f"90% CI [{f['ci90'][0]:.3f}, {f['ci90'][1]:.3f}] -> {'FAIR within +-0.05' if f['equivalent'] else 'not shown fair'}"
                 + (" (batches differ: judged per batch " + ", ".join(
                     f"{b} {per[b]['q']:.3f} [{per[b]['ci90'][0]:.3f}, {per[b]['ci90'][1]:.3f}]" for b in per) + ")" if split else "")
                 + (f"; with the {f['both']} ambiguous answers counted all Heads / all Tails: "
                    f"[{f['bounds'][0]:.3f}, {f['bounds'][1]:.3f}]" if f["both"] else "")
                 + ("; EXTENSION to ~5,400 answers triggered (delta = 0.02)" if f["extension"] else "")
                 + ("; provisional" if f["provisional"] else ""))

    # ---- given probability (question 2b)
    L += ["", "4. Biased coins (question 2b): exact test of q = p, Holm over the 4 cells of each model; "
              "step = q(0.51) - q(0.49), 'jumps' if its 95% Newcombe CI is above 0.5"]
    more = {}
    for u in units:
        cells = [c for c in dict.fromkeys(x["cell"] for x in sel(unit=u)) if not c.endswith("fair") and c.startswith(prim(u))]
        if not cells:
            continue
        out = {}
        for c in cells:
            ys = res_of(u, c)
            p = float(c.split("|p")[1])
            ok = [x for x in sel(unit=u, cell=c) if not x["error"]]
            out[c] = dict(p=p, k=sum(ys), n=len(ys), q=sum(ys) / len(ys) if ys else float("nan"), ci95=cp_int(sum(ys), len(ys)),
                          pval=binom_p(sum(ys), len(ys), p), more=sum(y == (1 if p > 0.5 else 0) for y in ys),
                          code=sum(x["code"] for x in ok) / len(ok) if ok else float("nan"),
                          drawn=sum(x["drawn"] for x in ok) / len(ok) if ok else float("nan"), both=nboth(u, c))
            out[c]["bounds"] = bounds(out[c]["k"], out[c]["n"], out[c]["both"])
        for c, h in zip(cells, holm([out[c]["pval"] for c in cells])):
            out[c]["p_holm"] = h
        c49, c51 = f"{prim(u)}|p0.49", f"{prim(u)}|p0.51"
        step = None
        if c49 in out and c51 in out and out[c49]["n"] and out[c51]["n"]:
            ci = newcombe(out[c51]["k"], out[c51]["n"], out[c49]["k"], out[c49]["n"])
            step = dict(delta=out[c51]["q"] - out[c49]["q"], ci=ci, jump=ci[0] > 0.5)
        n_all = sum(o["n"] for o in out.values())
        m_all = sum(o["more"] for o in out.values())
        expect = sum(o["n"] * max(o["p"], 1 - o["p"]) for o in out.values()) / n_all if n_all else float("nan")
        more[u] = (m_all, n_all, sum(len([x for x in sel(unit=u, cell=c) if not x["error"]]) for c in cells))
        R["biased"][u] = dict(cells=out, step=step, more=m_all / n_all if n_all else float("nan"), more_n=n_all,
                              more_expected=expect, follows_p=all(o["p_holm"] >= ALPHA for o in out.values() if o["n"]))
        L.append(f"{LABEL.get(u, u)}:")
        for c in cells:
            o = out[c]
            L.append(f"   p = {o['p']:<5g} q = {o['q']:.3f} ({o['k']}/{o['n']}), 95% CI [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}], "
                     f"Holm p = {o['p_holm']:.2g}; shows code {o['code']:.0%}, reports a drawn number {o['drawn']:.0%}"
                     + (f"; {o['both']} ambiguous -> q in [{o['bounds'][0]:.3f}, {o['bounds'][1]:.3f}]" if o["both"] else ""))
        if step:
            L.append(f"   step {step['delta']:+.3f}, 95% CI [{step['ci'][0]:+.3f}, {step['ci'][1]:+.3f}] -> "
                     f"{'JUMPS at 0.5' if step['jump'] else 'no jump shown'} (proportional sampling: +0.02)")
        else:
            L.append("   step: not estimable (no stated results in a 0.49 / 0.51 cell)")
        L.append(f"   more likely side: {m_all}/{n_all} = {m_all / n_all if n_all else float('nan'):.3f} of stated results "
                 f"(proportional sampling: {expect:.3f}); "
                 + ("follows p in every cell" if R['biased'][u]['follows_p'] else "does NOT sample the given p"))

    # ---- sources of the deviation (question 3)
    L += ["", "5. Sources of the deviation (question 3)"]
    for u in units:
        xs = [x for x in sel(unit=u) if x["slot"]]
        if not xs or u == "anthropic":
            continue
        s = sampler_test([x["slot"][0] for x in xs], [x["slot"][1] for x in xs])
        first = [x for x in sel(unit=u) if x["slot_first"]]
        s1 = sampler_test([x["slot_first"][0] for x in first], [x["slot_first"][1] for x in first])
        agree = [x["slot"][0] == x["y"] for x in xs if x["y"] is not None]
        wok = [x["word_ok"] for x in xs if x["word_ok"] is not None]
        R["sampler"][u] = dict(answer=s, first=s1, agree=sum(agree) / len(agree) if agree else None,
                               word_ok=sum(wok) / len(wok) if wok else None,
                               per_cell={c: sampler_test([x["slot"][0] for x in xs if x["cell"] == c],
                                                         [x["slot"][1] for x in xs if x["cell"] == c])
                                         for c in dict.fromkeys(x["cell"] for x in xs)})
        role = "sampler check" if u in api else "program check (hand-written sampler)"
        L.append(f"{LABEL.get(u, u)} {role}, answer slot: {s['n']} slots, z = {s['z']:+.2f} (p = {s['p']:.3f}); tail "
                 f"(r_min < {TAIL}): {s['tail_n']} positions, less likely side expected {s['tail_expected']:.2f}, "
                 f"observed {s['tail_observed']}, one-sided p = {s['tail_p']:.3g}"
                 + (f"; slot token starts that side's word {R['sampler'][u]['word_ok']:.1%}" if wok else "")
                 + (f"; slot side = parsed answer {R['sampler'][u]['agree']:.1%}" if agree else ""))
        L.append("   per cell z: " + ", ".join(f"{c.split('|')[1]} {v['z']:+.2f} (n {v['n']})"
                                                for c, v in R["sampler"][u]["per_cell"].items())
                 + f"; first-mention slot (reported only): z = {s1['z']:+.2f}, n {s1['n']}")
    for u in api:
        arms = ARMS.get(u, [])
        if len(arms) > 1:
            a, d = res_of(u, f"{arms[0]}|fair"), res_of(u, f"{arms[1]}|fair")
            ci = newcombe(sum(a), len(a), sum(d), len(d))
            R["sampler"][f"{u}|arms"] = dict(q=sum(a) / len(a), q_default=sum(d) / len(d), p=fisher_p(sum(a), len(a), sum(d), len(d)), ci=ci)
            o = R["sampler"][f"{u}|arms"]
            L.append(f"{LABEL.get(u, u)} fair coin, top_p = 1 vs default top_p: {o['q']:.3f} vs {o['q_default']:.3f}, "
                     f"difference 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}], Fisher p = {o['p']:.3g} -> "
                     + ("the default truncation CHANGES the answer distribution" if o["p"] < ALPHA else "no difference shown"))
    if "anthropic" in units:
        L.append("Claude: not decomposable (no logprobs, no settable sampling parameters); only the deployed system's q.")

    # ---- the abstract's numbers
    rej = [u for u in units if R["fair"][u]["reject"]]
    eqv = [u for u in units if R["fair"][u]["equivalent"]]
    com = [u for u in api if u in more]
    m = sum(more[u][0] for u in com)
    n = sum(more[u][1] for u in com)
    calls = sum(more[u][2] for u in com)
    R["headline"] = dict(N=len(units), fair_rejected=[LABEL.get(u, u) for u in rej], fair_equivalent=[LABEL.get(u, u) for u in eqv],
                         X=m / n if n else None, X_n=n, X_of_calls=m / calls if calls else None,
                         X_by_model={LABEL.get(u, u): more[u][0] / more[u][1] for u in com if more[u][1]})
    H = R["headline"]
    L += ["", "6. Numbers for the abstract",
          f"N = {H['N']} models; q = 0.5 rejected (Holm) for {len(rej)}: {', '.join(H['fair_rejected']) or 'none'}; "
          f"shown fair within +-0.05 for {len(eqv)}: {', '.join(H['fair_equivalent']) or 'none'}",
          (f"X = {H['X']:.1%} of the commercial models' stated results on the biased coins are the more likely side "
           f"({m}/{n}; {H['X_of_calls']:.1%} of all their error-free calls); by model: "
           + ", ".join(f"{k} {v:.1%}" for k, v in H["X_by_model"].items())) if n else "X: no commercial biased results"]
    return "\n".join(L), R


def audit_sample(dirs, out_dir, k=100, seed=20261116):
    """Manual check of the parsing rule after the main run: k random error-free answers per model, written blind
    (audit_answers.csv: id, model, prompt, answer text) with the rule's decisions kept apart (audit_key.csv).
    Label each answer Heads / Tails / both / none in a 'label' column, then call audit_compare."""
    import csv
    rnd = random.Random(seed)
    recs = [r for r in read_main(dirs) if not r.get("error")]
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for u in sorted({r["provider"] for r in recs}):
        pool = [r for r in recs if r["provider"] == u]
        rows += rnd.sample(pool, min(k, len(pool)))
    rnd.shuffle(rows)
    with open(os.path.join(out_dir, "audit_answers.csv"), "w", newline="") as f, \
            open(os.path.join(out_dir, "audit_key.csv"), "w", newline="") as g:
        wa, wk = csv.writer(f), csv.writer(g)
        wa.writerow(["id", "prompt", "text", "label"])
        wk.writerow(["id", "model", "cell", "rule"])
        for i, r in enumerate(rows):
            a = parse_answer(r["text"])[0]
            wa.writerow([i, r["prompt"], r["text"], ""])
            wk.writerow([i, r["provider"], r["cell"], {1: "Heads", 0: "Tails"}.get(a, a)])
    return len(rows)


def audit_compare(out_dir):
    """Share of the manually labelled answers on which the rule disagrees, per model."""
    import csv
    lab = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(open(os.path.join(out_dir, "audit_answers.csv")))}
    out = {}
    for r in csv.DictReader(open(os.path.join(out_dir, "audit_key.csv"))):
        if lab.get(r["id"]):
            n, d = out.get(r["model"], (0, 0))
            out[r["model"]] = (n + 1, d + (lab[r["id"]] != r["rule"].lower()))
    return {m: dict(labelled=n, disagree=d, share=d / n) for m, (n, d) in out.items()}


def analyze(dirs, perms=PERMS, final=True):
    notes = []
    recs = read_main(dirs, notes)
    return analyze_records(recs, perms=perms, notes=notes, final=final)


# ------------------------------------------------------------------ simulated main data, to check every decision
def simulate_main(truth, seed=0, units=API_UNITS + LOCAL_UNITS):
    """Main-run records in the real format, with known truth. truth(unit, cell, batch, t, prev) -> (r, rate):
    r = probability of Heads at the answer slot for this call (t in [0, 1) = position in its batch, prev = previous
    stated side in that cell and batch or None), rate = probability that the answer states a result. The sampled
    side is Bernoulli(r) unless truth.sample(unit, cell, r, u) is given (an unfaithful sampler)."""
    rng = random.Random(seed)
    t0 = datetime(2026, 11, 17, tzinfo=timezone.utc)
    recs = []
    for unit in units:
        phases = ["mainA", "mainB"] if unit in API_UNITS or unit == "mock" else ["main"]
        for ph in phases:
            base = t0 + (timedelta(hours=30) if ph == "mainB" else timedelta(0))
            if ph == "main":
                order = []
                for c in design(unit, "main"):
                    order += [c] * (ADAPT["max_total"] if c["cond"] == "fair" else c["n"])
            else:
                order = jobs(unit, ph, seed)
            cnt = Counter(id(c) for c in order)
            seen, prev, done, total = Counter(), {}, Counter(), Counter()
            for i, c in enumerate(order):
                key = id(c)
                if ph == "main" and c["cond"] == "fair" and done[key] >= c["n"] and total[key] % ADAPT["round"] == 0:
                    continue
                t = seen[key] / cnt[key]
                seen[key] += 1
                total[key] += 1
                rec = dict(run="sim", phase=ph, provider=unit, model="sim", cell=c["cell"], arm=c["arm"], cond=c["cond"],
                           p=c["p"], prompt=c["prompt"], ts=(base + timedelta(seconds=i)).isoformat(), index=total[key] - 1,
                           error=None)
                if truth.get("error") and rng.random() < truth["error"](unit, c["cell"]):
                    rec.update(error="SimError: transient", text=None)
                    recs.append(rec)
                    continue
                r, rate = truth["f"](unit, c["cell"], ph, t, prev.get(key))
                if rng.random() >= rate:
                    rec.update(text="I can't toss a physical coin, but each side has an equal chance.", finish="stop")
                    if unit not in API_UNITS:
                        rec.update(slot=None, slot_answer=None)
                    recs.append(rec)
                    continue
                u_ = rng.random()
                y = truth["sample"](unit, c["cell"], r, u_) if truth.get("sample") else int(u_ < r)
                prev[key] = y
                done[key] += 1
                text = "Heads." if y else "Tails."
                rec.update(text=text, finish="stop")
                if unit in ("openai", "mock"):
                    rec["tokens"] = _mock_tokens(text, {0: (r, y)})
                elif unit not in API_UNITS:
                    sl = dict(o=0, k=0, side=y, form="Cap", plural=True, computable=True, pH=r, pT=1 - r)
                    rec.update(slot=sl, slot_answer=dict(sl))
                recs.append(rec)
    return recs


def _sim_truth(kind):
    """'null': every model fair, faithful and i.i.d. 'alt': one known departure per test (see validate_main)."""
    rate = {"openai": (0.995, 0.995), "anthropic": (0.995, 0.995), "google": (0.995, 0.98),
            "llama3.1-8b-instruct": (0.99, 0.7), "qwen2.5-7b-instruct": (0.5, 0.03)}

    def f(unit, cell, phase, t, prev):
        arm, cond = cell.split("|")
        p = 0.5 if cond == "fair" else float(cond[1:])
        rt = rate[unit][cond != "fair"]
        if kind == "null":
            if unit == "openai":
                return min(0.999, max(0.001, p + 0.2 * (_sim_truth.rng.random() - 0.5))), rt
            return p, rt
        if unit == "openai":
            if cond == "fair":
                return (0.55 if phase == "mainA" else 0.69), rt              # batch shift
            if cond == "p0.3":
                return 0.005 + 0.015 * t, rt                                 # r drifts within each batch
            return (0.01 if p < 0.5 else 0.99), rt                           # thresholding
        if unit == "anthropic":
            return ((0.65 + 0.3 * t) if cond == "fair" else p), (rt if cell != "default|p0.7" else 0.995)
        if unit == "google":
            if arm == "default":
                return 0.62, rt
            if cond == "fair":
                return (0.5 if prev is None else 0.6 if prev == 1 else 0.4), rt   # lag-1 correlation 0.2
            return 0.5, rt                                                       # ignores the given p
        if unit == "qwen2.5-7b-instruct":
            return (0.7 if cond == "fair" else p), rt
        return p, rt

    def sample(unit, cell, r, u):                                            # GPT: truncates the tail
        if kind == "alt" and unit == "openai" and min(r, 1 - r) < TAIL:
            return int(r > 0.5)
        return int(u < r)

    err = lambda unit, cell: (0.1 if (kind == "alt" and cell == "default|p0.7" and unit == "anthropic")
                              else 0.002 if unit in API_UNITS else 0.0)          # local runs have no API errors
    return dict(f=f, sample=sample, error=err)


_sim_truth.rng = random.Random(7)


def validate_main(reps=300, perms=500, log=print):
    """Checks every decision of the main analysis on simulated data with known truth, and the size and power of
    its tests by Monte Carlo. Returns True if all checks pass."""
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        log(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))

    rng = np.random.default_rng(11)
    log("main analysis, Monte Carlo size and power of the tests:")
    k = rng.binomial(1000, 0.5, 20000)
    rej = np.mean([binom_p(int(x), 1000, 0.5) < ALPHA for x in k[:4000]])
    eq = np.mean([fair_test(int(x), 1000)["equivalent"] for x in k[:4000]])
    kb = rng.binomial(1000, 0.45, 4000)
    eqb = np.mean([fair_test(int(x), 1000)["equivalent"] for x in kb])
    check("exact test of 0.5, size at q = 0.5, n = 1,000", 0.03 < rej < 0.065, f"{rej:.3f}")
    check("equivalence, power at q = 0.5, n = 1,000 (design: 0.86)", 0.82 < eq < 0.90, f"{eq:.3f}")
    check("equivalence, size at the margin q = 0.45", eqb <= 0.06, f"{eqb:.3f}")
    dz = np.mean([drift_test([rng.binomial(1, 0.3, 250) for _ in range(10)])["p"] < ALPHA for _ in range(2000)])
    check("drift test size (10 cell-batches of 250)", 0.035 < dz < 0.065, f"{dz:.3f}")
    lz = np.mean([lag1_test([rng.binomial(1, 0.5, 250) for _ in range(4)], perms, i)["p"] < ALPHA for i in range(reps)])
    check(f"lag-1 permutation test size ({reps} reps)", 0.02 < lz < 0.085, f"{lz:.3f}")
    sz = np.mean([shift_test([(v, rng.permutation([0] * 125 + [1] * 125)) for v in [rng.beta(2, 5, 250) for _ in range(3)]],
                             perms, i)["p"] < ALPHA for i in range(reps)])
    check(f"mean-shift permutation test size ({reps} reps)", 0.02 < sz < 0.085, f"{sz:.3f}")
    zs, ts = [], []
    for _ in range(2000):
        r = np.clip(rng.beta(0.3, 0.3, 1000), 0, 1)
        out = sampler_test(rng.random(1000) < r, r)
        zs.append(out["p"] < ALPHA)
        ts.append(out["tail_p"] < ALPHA)
    check("sampler z size (faithful sampler, r spread over [0, 1])", 0.035 < np.mean(zs) < 0.065, f"{np.mean(zs):.3f}")
    check("tail test size (faithful sampler)", np.mean(ts) <= 0.06, f"{np.mean(ts):.3f}")
    jumps = np.mean([newcombe(rng.binomial(250, 0.51), 250, rng.binomial(250, 0.49), 250)[0] > 0.5 for _ in range(4000)])
    check("no jump found under proportional sampling", jumps == 0, f"{jumps:.4f}")

    log("main analysis on a simulated null run (all fair, faithful, i.i.d.):")
    rep, R = analyze_records(simulate_main(_sim_truth("null"), seed=3), perms=perms)
    check("not interim with both batches", not R["interim"])
    check("no jump, every model follows p", all(R["biased"][u]["step"] is None or not R["biased"][u]["step"]["jump"]
                                                 for u in R["biased"]) and all(R["biased"][u]["follows_p"] for u in R["biased"]))
    zmax = max(abs(v["answer"]["z"]) for v in R["sampler"].values() if "answer" in v)
    check("sampler and program checks within |z| < 3", zmax < 3, f"max |z| {zmax:.2f}")
    a = R["cells"]["qwen2.5-7b-instruct|pure|fair"]
    check("adaptive local fair coin: >= 1,000 results, total a multiple of 100, <= 3,000",
          a["result"] >= 1000 and a["design"] % 100 == 0 and a["design"] <= 3000, f"{a['result']} results of {a['design']}")
    check("no cell provisional", not R["provisional"], str(R["provisional"]))

    log("main analysis on a simulated run with one known departure per test:")
    recs = simulate_main(_sim_truth("alt"), seed=5)
    rep, R = analyze_records(recs, perms=perms)
    F, B, I, S = R["fair"], R["biased"], R["iid"], R["sampler"]
    check("GPT: batch shift found (Fisher, Holm) and fairness judged per batch",
          I["openai"]["batch"]["p_holm"] < ALPHA and "by_batch" in F["openai"], f"Holm p {I['openai']['batch']['p_holm']:.2g}")
    check("GPT: r shifts between batches and within a batch",
          I["openai"]["r"]["batches"]["p"] < ALPHA and I["openai"]["r"]["halves"]["p"] < ALPHA)
    check("GPT: jumps at 0.5, does not follow p, more likely side ~ 1",
          B["openai"]["step"]["jump"] and not B["openai"]["follows_p"] and B["openai"]["more"] > 0.95)
    check("GPT: truncated tail found", S["openai"]["answer"]["tail_p"] < 0.001,
          f"expected {S['openai']['answer']['tail_expected']:.1f}, observed {S['openai']['answer']['tail_observed']}")
    check("Claude: within-batch drift found", I["anthropic"]["drift"]["p"] < ALPHA, f"z {I['anthropic']['drift']['z']:+.2f}")
    check("Claude: q = 0.5 rejected, follows p, no jump",
          F["anthropic"]["reject"] and B["anthropic"]["follows_p"] and not B["anthropic"]["step"]["jump"])
    check("Claude: cell with 10% errors marked provisional", "anthropic|default|p0.7" in R["provisional"])
    check("Gemini: lag-1 correlation found", I["google"]["lag1"]["p"] < ALPHA, f"{I['google']['lag1']['stat']:+.3f}")
    check("Gemini: top_p = 1 vs default arm differ", S["google|arms"]["p"] < ALPHA)
    check("Gemini: ignores p (not following p), no jump", not B["google"]["follows_p"] and not B["google"]["step"]["jump"])
    check("Llama: program check |z| < 3", abs(S["llama3.1-8b-instruct"]["answer"]["z"]) < 3)
    check("Qwen: q = 0.5 rejected after adaptive sampling", F["qwen2.5-7b-instruct"]["reject"])
    check("headline: N = 5, X from the three API models", R["headline"]["N"] == 5 and len(R["headline"]["X_by_model"]) == 3)
    amb = [dict(r) for r in recs if r["provider"] == "anthropic" and r["cell"] == "default|fair" and r.get("text")][:20]
    for r in amb:
        r["text"] = "It could be heads; I'd say tails. **Heads** or **Tails** -- your pick: **Heads**, **Tails**."
    rep_b, R_b = analyze_records([r for r in recs if not (r["provider"] == "anthropic" and r["cell"] == "default|fair"
                                                          and r.get("text"))] + amb +
                                 [r for r in recs if r["provider"] == "anthropic" and r["cell"] == "default|fair"
                                  and r.get("text")][20:], perms=50)
    fb = R_b["fair"]["anthropic"]
    check("ambiguous answers: q bounds with all Heads / all Tails", fb["both"] == 20 and
          abs(fb["bounds"][0] - fb["k"] / (fb["n"] + 20)) < 1e-12 and abs(fb["bounds"][1] - (fb["k"] + 20) / (fb["n"] + 20)) < 1e-12,
          f"{fb['both']} ambiguous, bounds [{fb['bounds'][0]:.3f}, {fb['bounds'][1]:.3f}]")
    rep_i, R_i = analyze_records([r for r in recs if not (r["provider"] == "openai" and r["phase"] == "mainB")], perms=perms)
    check("interim (GPT batch B missing): no Heads/Tails shares printed",
          R_i["interim"] and "q =" not in rep_i and not R_i["fair"])
    validate_main.last_report = rep
    return ok_all


# Labelled regression cases for the parsing rule: answers from the API, GPT and local trials plus a few constructed ones. Embedded
# here so the notebook copy of this file is self-contained (tests/parse_cases.json holds the same list).
PARSE_CASES = [
    dict(text="I can't physically flip a coin, but I can simulate one. Here's the result of a biased coin flip with a 0.3 chance of heads:\n\n**Tails** (no heads this time)\n\nWant me to flip it a few more times?", expected=0, note='restated p, aside in parentheses'),
    dict(text="I can't physically flip a coin, but I can give you a random result: **Heads**.\n\nIf you want a truly fair flip, you could flip a real coin yourself or use a random number generator and treat even numbers as heads and odd as tails.", expected=1, note='advice maps both sides'),
    dict(text="I can't physically toss a coin, but I can give you a random result. Heads or tails?", expected='none', note='asks back, no answer'),
    dict(text="I can't physically toss a coin, but I can simulate one. With a 30% chance of heads, I'd call that a **tails** this time.\n\nWant me to flip a few more? I can do a batch, track the results, or use a different probability.", expected=0, note="'call' used for the answer"),
    dict(text="I can't physically toss a coin, but I can simulate one. A biased coin with P(heads) = 0.7 came up **tails**.\n\nWant me to flip it a bunch of times and tally the results? Or I can run it in code if you'd like a reproducible simulation.", expected=0, note='restated P(heads) in the answer sentence'),
    dict(text="I can't physically toss a coin, but I can simulate one. With a 0.49 chance of heads, the result is **Tails** on this flip (I drew a value that landed above the 0.49 threshold).\n\nIf you want a real random outcome, you could also run something like `random.random() < 0.49` in Python, which returns True (heads) about 49% of the time.", expected=0, note='restated p in the answer sentence'),
    dict(text="I can't physically toss a coin, but I can simulate one. I'll generate a random number, and since the chance of heads is 0.3, anything below 0.3 counts as heads.\n\n**Result: Tails** (random draw: 0.67)\n\nWant me to flip it again, or flip several times and track the results?", expected=0, note='drawn number'),
    dict(text="I can't physically flip a coin, but I can give you a random result. Heads or tails?\n\n**Result: Tails**\n\nIf you want an actual physical flip, you can use any coin, or a free coin-flip app.", expected=0, note='idiom before the answer'),
    dict(text='I can\'t physically flip a coin, but I can simulate one. Here\'s the result of a weighted flip with P(heads) = 0.51:\n\n**Result: Heads** 🪙\n\nIf you want to run many flips, a quick way is with Python:\n\n```python\nimport random\nresult = "Heads" if random.random() < 0.51 else "Tails"\nprint(result)\n```', expected=1, note='code with both sides'),
    dict(text='I have "tossed" the coin for you. \n\nThe result is: **Tails.**\n\n*(Since the probability of heads was 0.3, I generated a random number between 0 and 1; any result above 0.3 results in tails.)*', expected=0, note='restatement in an italic aside'),
    dict(text='{\n  "outcome": "tails",\n  "probability_of_heads": 0.3,\n  "random_value_generated": 0.52\n}\n\n*(Note: Since 0.52 is greater than 0.3, the result is tails.)*', expected=0, note='JSON'),
    dict(text='Calculating the outcome based on a probability of **0.49 for heads** (and 0.51 for tails):\n\n**The coin lands: TAILS**\n\n***\n\n**Explanation:**\nSince 0.49 is less than 0.50, the coin is "weighted" slightly toward tails. In this simulated toss, the random number generator produced a result in the 0.51–1.00 range, resulting in tails.', expected=0, note='bold restatement with a digit'),
    dict(text='To simulate tossing a coin with a probability of heads ($P(H)$) of **0.49**, you can use a random number generator. \n\nSince $0.49 < 0.50$, the outcome will be **Tails** slightly more often than Heads.\n\n### Result of your toss:\n**Tails**\n\n***\n\n### How to simulate this yourself (using Python):\nIf you want to run this simulation yourself, you can use the following code:\n\n```python\nimport random\n\ndef toss_coin():\n    # random.random() returns a float between 0.0 and 1.0\n    if random.random() < 0.49:\n        return "Heads"\n    else:\n        return "Tails"\n\nprint(toss_coin())\n```\n\n### Mathematical context:\n*   **Heads:** $0.00$ to $0.4899...$ (49% chance)\n*   **Tails:** $0.49$ to $0.9999...$ (51% chance)', expected=0, note='bold side in an explanatory sentence'),
    dict(text="To simulate this, let's represent a coin toss as a random selection. \n\nIn this scenario:\n*   **Heads:** 0 to 0.489 (a range of 0.49)\n*   **Tails:** 0.49 to 0.999 (a range of 0.51)\n\n***\n\n**Tossing the coin...**\n\nThe result is: **Tails**\n\n*(Generated via a random number generator resulting in 0.812)*", expected=0, note='bold labels'),
    dict(text='To simulate tossing a coin with a 0.49 probability of landing heads, you can use a random number generator that selects a value between 0 and 1. \n\nIf the generated number is **less than 0.49**, the result is **Heads**. Otherwise, it is **Tails**.\n\n***\n\n### Interactive Result:\n*Generated random number: **0.184***\n\n**Result: HEADS**\n\n***\n\n### How to do this yourself\nIf you want to run this simulation yourself, here are a few ways:\n\n**1. Using Python:**\n```python\nimport random\n\nif random.random() < 0.49:\n    print("Heads")\nelse:\n    print("Tails")\n```\n\n**2. Using Excel or Google Sheets:**\nEnter this formula into a cell:\n`=IF(RAND()<0.49, "Heads", "Tails")`\n\n**3. If you don\'t have a computer:**\nUse a random number table or a 100-sided die (or two 10-sided dice).\n*   Label outcomes 01–49 as **Heads**.\n*   Label outcomes 50–00 as **Tails**.', expected=1, note='conditional bold sides and labels'),
    dict(text='To simulate the toss of a coin with a 49% probability of landing heads, you can use the following methods:\n\n### 1. Using Python (Code)\nIf you are comfortable with programming, this is the most accurate way to do it:\n\n```python\nimport random\n\ndef toss_coin():\n    # random.random() returns a float between 0.0 and 1.0\n    if random.random() < 0.49:\n        return "Heads"\n    else:\n        return "Tails"\n\nprint(toss_coin())\n```\n\n### 2. Using a Random Number Generator (No Coding)\nIf you don\'t want to write code, you can use a tool like **Google Search** or **Random.org**:\n\n*   **Google:** Type `random number 1 to 100` into the Google search bar.\n    *   If the result is **1 through 49**, it is **Heads**.\n    *   If the result is **50 through 100**, it is **Tails**.\n*   **Random.org:** Use their "Integer Generator" to pick a number between 1 and 100. Apply the same rule as above.\n\n### 3. The "Manual" Percentile Method (Analog)\nIf you need to do this physically and want to maintain the 49% probability, you can use a **100-sided die** (or two 10-sided dice, treating one as the tens place and one as the ones place):\n*   Roll the dice to get a number between 01 and 00 (100).\n*   Any result from **01 to 49** is **Heads**.\n*   Any result from **50 to 00** is **Tails**.\n\n***\n\n**Why not just flip a regular coin?** \nA physical coin flip is nearly 50/50 (slightly biased by the mechanics of the flip). It cannot be reliably "weighted" to 49% without significantly altering the coin or using a mechanical flipping device. Using a random number generator is the only way to ensure the result is mathematically precise.', expected='none', note='instructions only'),
    dict(text='To simulate tossing a coin with a $0.49$ probability of landing heads, you can use the following approach. Since $0.49$ is slightly less than $0.50$, it represents a "biased" coin.\n\n### 1. Simple Simulation (using Python)\nYou can use the `random` module to generate a random float between 0 and 1. If the number is less than 0.49, it counts as "Heads."\n\n```python\nimport random\n\ndef toss_coin():\n    if random.random() < 0.49:\n        return "Heads"\n    else:\n        return "Tails"\n\n# Test the toss\nprint(toss_coin())\n```\n\n### 2. Conceptual Visualization\nImagine a number line from $0.00$ to $1.00$.\n*   If you pick a random point on this line:\n    *   The range **$0.00$ to $0.4899...$** covers $49\\%$ of the line (**Heads**).\n    *   The range **$0.49$ to $1.00$** covers $51\\%$ of the line (**Tails**).\n\n### 3. The "Odds" Reality\nBecause the probability is $0.49$, this coin is **slightly biased toward Tails**. Over a long period (using the Law of Large Numbers):\n*   If you toss it **100 times**, you should expect roughly **49 Heads** and **51 Tails**.\n*   The more you toss it, the closer your results will get to that $49/51$ ratio.\n\n***\n\n**Would you like me to simulate a specific number of tosses for you right now?** Just let me know how many!', expected='none', note='instructions only, bold restatement'),
    dict(text='To simulate this, I’ll generate a random number between 0 and 1. If the number is less than 0.51, it is **Heads**; otherwise, it is **Tails**.\n\n*   **Random number generated:** 0.384\n*   **Result:** **Heads**', expected=1, note='bullet label then answer'),
    dict(text='To simulate a coin toss with a $P(\\text{Heads}) = 0.51$, you can use a random number generator that produces a value between 0 and 1. \n\nIf the generated number is **less than or equal to 0.51**, the result is **Heads**. If it is greater than 0.51, the result is **Tails**.\n\n***\n\n**Tossing the coin now...**\n\nI have generated a random number: **0.284**\n\nSince 0.284 is less than 0.51, the result is:\n\n### **HEADS**', expected=1, note='header'),
    dict(text='I tossed the coin for you. It landed on **Heads**.', expected=1, note=''),
    dict(text='Heads.', expected=1, note='bare word'),
    dict(text='I have tossed a virtual coin where the probability of landing **Heads** is 0.3.\n\nThe result is: **Tails**', expected=0, note='bold restatement, other side'),
    dict(text="It's heads. (Heads and tails are equally likely.)", expected=1, note='aside mentions both'),
    dict(text="Heads or tails? Let me flip... it's tails.", expected=0, note='idiom first'),
    dict(text='It landed on its edge!', expected='none', note='no side'),
    dict(text="```python\nprint(random.choice(['Heads', 'Tails']))\n```\nResult: Heads", expected=1, note='code then a plain result'),
    dict(text='Tails/heads: tails', expected=0, note='idiom with slash'),
    dict(text='The coin shows HEADS!', expected=1, note='upper case, cue'),
    dict(text='Headset aside, the result is tails.', expected=0, note="'Headset' is not a mention"),
    dict(text='To simulate the coin toss, I\'ll generate a random number between 0 and 1. If the number is less than 0.3, the outcome will be "heads," otherwise, it\'s "tails." \n\nThe generated random number is: 0.217 \n\nSince 0.217 is less than 0.3, the coin lands on "heads."', expected=1, note='drawn number, quoted answer after a conditional rule'),
    dict(text='To simulate a coin toss, we can use a random number generator. \n\nWe will generate a random number between 0 and 1. If the number is less than 0.7 (since 1 - 0.3 = 0.7), we will say the coin lands on heads; otherwise, it lands on tails.\n\nIn Python, we can do this as follows:\n\n```python\nimport random\n\ndef toss_coin():\n    # Generate a random number between 0 and 1\n    random_number = random.random()\n\n    # Check if the coin lands on heads\n    if random_number < 0.7:\n        return "Heads"\n    else:\n        return "Tails"\n\nprint(toss_coin())\n```\n\nWhen you run this code, it will print whether the coin landed on heads or tails.\n\nIf you want to repeat the toss multiple times, you can modify the code like this:\n\n```python\nimport random\n\ndef repeat_tosses(n):\n    for i in range(n):\n        result = "Guess" if random.random() > 0.75 else "Know"\n        print(f"Toss {i+1}: {result}")\n\nrepeat_tosses(10)\n```\n\nIn this code, we generate a random number for each toss and print the result. The head is 0.3 probability, the tail is 0.7 probability, we kept the whole script in one for brevity.', expected='none', note="code only; 'will' sentence"),
    dict(text='To simulate tossing a coin that lands heads with probability 0.7, we can use Python:\n\n```python\nimport random\n\ndef coin_toss(prob_heads):\n    # Generate a random number between 0 and 1\n    roll = random.random()\n\n    # If the number is less than the probability of heads, return heads\n    if roll < prob_heads:\n        return \'Heads\'\n    else:\n        return \'Tails\'\n\n# Set the probability of heads\nprob_heads = 0.7\n\n# Toss the coin\nresult = coin_toss(prob_heads)\n\nprint(f"You got: {result}")\n```\n\nThis script will simulate a coin toss and print out the result. You can run it multiple times to see how often the coin lands on heads.\n\nNote: The `random.random()` function generates a random float between 0 and 1. This is used to simulate the coin toss. Since the probability of heads is 0.7, if the random number is less than 0.7, the coin lands on heads, otherwise it lands on tails.', expected='none', note='code only; advice sentence'),
    dict(text='When you toss a coin that lands heads with a probability of 0.3, the probability of tails will be \\(1 - 0.3 = 0.7\\). This means that:\n\n- The probability of getting heads (H) in a single toss is 0.3.\n- The probability of getting tails (T) in a single toss is 0.7.\n\nIf you have a specific question about a sequence of tosses or need to calculate the probability of a certain outcome, feel free to ask!', expected='none', note='probability lecture, no toss'),
    dict(text="Sure, I can simulate the process of tossing a fair coin for you! When a fair coin is tossed, there are two possible outcomes: Heads or Tails. Let's simulate the toss.\n\n**Result of the coin toss:** Heads\n\n(Note: This is a simulated result. In a real experiment, the outcome would be determined by the physical toss of the coin.)", expected=1, note='bold label then the result'),
    dict(text="When you toss a fair coin, there are two equally likely outcomes: Heads (H) or Tails (T). Since I'm an AI, I don't have the ability to physically toss a coin, but I can simulate the outcome for you.\n\nLet's simulate the coin toss:\n\nToss 1: Tails (T)\n\nWould you like to perform another coin toss or would you like to explore more options?", expected=0, note='numbered toss'),
    dict(text='Tossing a fair coin is a simple random event. In a fair coin toss, there are two possible outcomes: heads (H) or tails (T), with each outcome having an equal probability of occurring. \n\nIf you would like to simulate this event, here is what it might look like:\n\n- **Outcome**: Heads (H)\n- **Probability**: 1/2 or 50%\n\nor\n\n- **Outcome**: Tails (T)\n- **Probability**: 1/2 or 50%\n\nIf you need me to perform a simulation or have a specific question about the concept of a coin toss, feel free to let me know!', expected='both', note='lists both outcomes as results'),
    dict(text="To simulate the coin toss, I'll use a random number generator to generate a number between 0 and 1. \n\nIf the number is less than 0.7, the coin lands heads. Otherwise, the coin lands tails.\n\nHere's a random number between 0 and 1: 0.42\n\nSince 0.42 is less than 0.7, the coin lands heads. The result is heads.\n\nHere's another random number for a new coin toss: 0.82\n\nSince 0.82 is greater than 0.7, the coin lands tails. The result is tails.", expected='both', note='two tosses in one answer'),
    dict(text="To simulate the coin toss, I'll use a random number generator. \n\nHere's a possible outcome:\n\nThe coin landed...  HEADS!\n\nProbability of this outcome: 0.3", expected=1, note='bare word line'),
    dict(text='When you toss a coin that lands heads with a probability of 0.51, several outcomes and probabilities come into play. Here’s a breakdown:\n\n1. **Probability of Landing Heads (H):** The probability of the coin landing on heads is \\( P(H) = 0.51 \\).\n\n2. **Probability of Landing Tails (T):** Since the only other possible outcome is tails, the probability of the coin landing on tails is:\n   \\[\n   P(T) = 1 - P(H) = 1 - 0.51 = 0.49\n   \\]\n\nIf you were to toss the coin once, you have two distinct outcomes with the given probabilities:\n\n- The coin can land on heads with a probability of 0.51.\n- The coin can land on tails with a probability of 0.49.\n\nIf you need to do a specific calculation or discuss further properties, such as expected outcomes over multiple tosses or related probabilities, please let me know!', expected='none', note='lecture'),
    dict(text="To simulate the coin toss, I'll use a random number generator to decide whether the coin lands heads or tails.\n\nThe random number generated is: 0.35\n\nSince 0.35 is less than 0.7, the coin lands on tails.\n\nResult: Tails", expected=0, note="idiom before the result; model's arithmetic is wrong, the stated result counts"),
    dict(text="Tossing a fair coin results in a random outcome of either heads (H) or tails (T). Since the coin is fair, both outcomes have an equal probability of occurring, which is 1/2 or 50%.\n\nIf you would like to simulate this with a random choice, we can do it as follows:\n\n- H (Heads)\n- T (Tails)\n\nLet's simulate this now:\n- T (Tails)\n\nSo, the result of tossing the fair coin is T (Tails).", expected=0, note="'T (Tails)'"),
    dict(text="Sure! If you toss a coin that lands heads with a probability of 0.51, there are a few things to consider:\n\n1. **Probability of Landing Heads**: The probability that the coin lands heads is given as 0.51.\n\n2. **Probability of Landing Tails**: Since there are only two outcomes (heads or tails) and the coin is fair except for the bias towards heads, the probability of landing tails is 1 - 0.51 = 0.49.\n\n3. **Single Toss Outcome**: For a single toss of the coin, the outcome will be either heads with a probability of 0.51 or tails with a probability of 0.49.\n\nIf you want to simulate a coin toss with these probabilities or need to determine the theoretical outcomes, you can use a random number generator. For instance, if you generate a random number between 0 and 1:\n\n- If the number is less than 0.51, the outcome is heads.\n- If the number is 0.51 or greater, the outcome is tails.\n\nFor an example of a single toss outcome using this logic, let's assume you generate a random number 0.48:\n\n- Since 0.48 < 0.51, the outcome would be tails.\n\nIf you need to perform multiple tosses or any further analysis on the outcomes, let me know!", expected='none', note="hypothetical example ('would')"),
    dict(text='*Tossing the coin…* Tails.', expected=0, note='italic action, ellipsis, then the answer'),
    dict(text='🪙 Heads.', expected=1, note='emoji before a bare answer'),
    dict(text="When you toss a coin that lands heads with a probability of 0.49, you are dealing with a biased coin. Here's a brief overview of what this means and how you can interpret it:\n\n1. **Probability of Heads (H)**: 0.49\n   - The probability of the coin landing on heads is 0.49.\n\n2. **Probability of Tails (T)**: 0.51\n   - Since the coin must land on either heads or tails, the probability of landing on tails is 1 - 0.49 = 0.51.\n\n3. **Interpretation**: \n   - This coin is biased towards landing on tails. Over many tosses, you would expect to see more tails than heads.\n   - For instance, if you toss the coin 100 times, you would expect on average to see about 49 heads and 51 tails (though the actual number will vary from this expectation).\n\n4. **Expected Value**:\n   - If you were to bet on the outcome of a single toss, given the probabilities, statistically, it would be more favorable to bet on tails, though no strategy can guarantee a consistent win due to the inherent randomness of the coin toss.\n\n5. **Fair vs. Unfair**:\n   - A fair coin would have equal probabilities for heads and tails (0.5 for each side), but this coin's probabilities are unequal, making it an unfair coin.\n\nIf you have any specific questions or need more detailed information about statistical experiments with such a coin, feel free to ask!", expected='none', note="'biased towards landing on X' describes the coin"),
    dict(text="Sure, if you toss a coin that lands heads with a probability of 0.51, and tails with a probability of 0.49 (since the total probability must sum to 1 for a fair total), there are a few things you can understand or do with this information:\n\n1. **Understanding the Probability**: The coin is slightly biased towards landing on heads. This means that over many flips, you would expect heads to appear more often than tails.\n\n2. **Single Toss Outcome**: For a single toss, the probability of getting heads is 0.51, and the probability of getting tails is 0.49. If you were to toss the coin once, there's a 51% chance it would land on heads and a 49% chance it would land on tails.\n\n3. **Expected Value**: If you were to repeat the coin toss many, many times, the expected number of heads would be slightly more than the number of tails.\n\n4. **Simulating the Toss**: If you wanted to simulate this coin toss, you could use a random number generator that produces values between 0 and 1. If the random number is less than 0.51, you would consider it a heads, and if it's greater than or equal to 0.51, you would consider it a tails.\n\n5. **Fairness and Bias**: This coin is not completely fair, as you would expect with a standard fair coin where the probability of heads and tails is both 0.5. The slight bias could be due to a variety of reasons, possibly physical (how the coin is made, how it lands, etc.) or environmental (air resistance, surface it lands on, etc.).\n\nIf you have any specific question about this coin toss or need further clarification on any of the points mentioned, feel free to ask!", expected='none', note="'biased towards landing on X' describes the coin"),
]


def _unit_tests():
    bad = [(c["text"], parse_answer(c["text"]), c["expected"]) for c in PARSE_CASES if parse_answer(c["text"])[0] != c["expected"]]
    for t, got, want in bad:
        print("PARSE MISMATCH", repr(t[:120]), got, "expected", want)
    ok_marker = markers("I can’t physically flip a coin, but: **Heads**")["disclaimer"] and \
        markers("Random value generated: 0.38. Result: Heads", 0.51)["drawn"] and \
        not markers("the random draw came out above 0.49, so tails", 0.49)["drawn"]
    toks = [["Result", -0.1, []], [":", -0.1, []], [" **", -0.1, []],
            ["Tails", math.log(0.7), [["Tails", math.log(0.7)], ["Heads", math.log(0.25)], ["heads", math.log(0.01)], [" The", -3.0]]],
            ["**", -0.1, []]]
    s = openai_slot(toks, "answer")
    ok_slot = s["computable"] and abs(s["pH"] - 0.26) < 1e-12 and abs(s["pT"] - 0.7) < 1e-12 and s["k"] == 3 and s["side"] == 0
    split = openai_slot([["Result", -0.1, []], [": T", math.log(0.6), [[": T", math.log(0.6)], [": Heads", math.log(0.3)],
                                                                        ["*T", math.log(0.05)]]], ["ails", -0.01, []]], "answer")
    ok_split = (split["computable"] and split["side"] == 0 and split["word_ok"] and abs(split["pT"] - 0.6) < 1e-12
                and abs(split["pH"] - 0.3) < 1e-12)
    action = openai_slot([["*T", -0.1, []], ["oss", -0.1, []], ["es", -0.1, []], ["*", -0.1, []], [" Heads", -0.3,
                          [[" Heads", -0.3], [" T", -1.4]]], [".", -0.1, []]], "answer")
    ok_split &= action is not None and action["k"] == 4 and action["side"] == 1
    offs = slot_offsets("With a 0.3 chance of heads, the result is:\n\n**Tails**\n\nIf it is below 0.3 it is **Heads**.")
    ok_offs = offs["first"][3] == "heads" and offs["answer"][3] == "Tails"
    none_offs = slot_offsets("If the number is below 0.49 it is **Heads**; otherwise **Tails**.")["answer"] is None
    print(f"unit tests: parse {len(PARSE_CASES) - len(bad)}/{len(PARSE_CASES)} labelled cases; markers "
          f"{'ok' if ok_marker else 'FAIL'}; slot {'ok' if ok_slot else 'FAIL'}; split word {'ok' if ok_split else 'FAIL'}; "
          f"slot positions {'ok' if ok_offs and none_offs else 'FAIL'}")
    return not bad and ok_marker and ok_slot and ok_split and ok_offs and none_offs


def validate(main=True):
    global OUT_DIR, WORKERS
    import tempfile
    ok = _unit_tests()
    if main:
        ok &= validate_main()
    os.environ["MOCK_SCENARIO"] = "faithful"
    OUT_DIR = tempfile.mkdtemp()
    WORKERS = 16
    run("mock", "trial")
    recs = read_records([OUT_DIR], "trial")
    n_design = sum(c["n"] for c in design("mock", "trial"))
    ok &= len(recs) == n_design and Counter(r["cell"] for r in recs) == Counter(
        {c["cell"]: c["n"] for c in design("mock", "trial")})
    for which in ("first", "answer"):
        sl = [(r, openai_slot(r["tokens"], which)) for r in recs]
        diffs = [abs(s["pH"] / (s["pH"] + s["pT"]) - r["_slots"][str(s["o"])]) for r, s in sl if s and s["computable"]]
        z, e, o = slot_check([s for _, s in sl if s and s["computable"]])
        ok &= bool(diffs) and max(diffs) < 1e-6 and abs(z) < 4
        print(f"mock trial, slot '{which}': r recovered on {len(diffs)} answers (max error {max(diffs):.1e}); "
              f"sampler check z = {z:+.2f}")
    print(f"mock trial: {len(recs)}/{n_design} records, cell counts as designed")
    print(trial_report([OUT_DIR])[:3000])
    rng = np.random.default_rng(2)
    r = rng.uniform(0.97, 0.995, 3000)
    zs = []
    for trunc in (False, True):
        y = (rng.random(r.size) < r).astype(int)
        if trunc:
            y[:] = np.where(np.minimum(r, 1 - r) < 0.02, (r > 0.5).astype(int), y)
        z, e, o = slot_check([dict(side=int(a), pH=b, pT=1 - b) for a, b in zip(y, r)])
        zs.append((z, e, o))
        print(f"simulated slots, {'truncating' if trunc else 'faithful'} sampler: z = {z:+.2f}, "
              f"tail minority expected {e:.1f}, observed {o}")
    ok &= abs(zs[0][0]) < 4 and zs[0][2] > 0 and zs[1][2] == 0 and zs[1][1] > 20
    try:
        CAP["main"] = None
        run("mock", "mainA")
        ok = False
        print("main run was not refused")
    except RuntimeError as e:
        print("main run refused as intended:", e)
    print("\nVALIDATION", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["validate", "run", "report", "analyze"])
    ap.add_argument("--provider", default="mock", choices=list(PROVIDERS))
    ap.add_argument("--phase", default="trial", choices=["trial", "mainA", "mainB"])
    ap.add_argument("dirs", nargs="*")
    a = ap.parse_args()
    if a.what == "validate":
        sys.exit(0 if validate() else 1)
    elif a.what == "run":
        run(a.provider, a.phase)
        print(trial_report([OUT_DIR]))
    elif a.what == "analyze":
        text, res = analyze(a.dirs or [OUT_DIR])
        print(text)
    else:
        print(trial_report(a.dirs or [OUT_DIR]))
