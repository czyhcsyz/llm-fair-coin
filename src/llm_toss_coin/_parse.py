"""The paper's reading rule (which result a reply names) and answer position (where in its tokens it names it)."""
import re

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
    """(answer, step): answer 1 = heads, 0 = tails, 'both' or 'none'; step = the step that decided it."""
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
    """True when the text before a heads/tails word puts the word where a result is stated."""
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


PIECE = re.compile(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)$")
BYTES_TOKEN = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")    # partial UTF-8 bytes, as the API spells such tokens


def piece_side(letters):
    """1 / 0 if the letters are a non-empty prefix of heads / tails (any case), else None."""
    low = letters.lower()
    return 1 if "heads".startswith(low) else 0 if "tails".startswith(low) else None


def answer_token(tokens):
    """The answer position in a reply's tokens, given as [[token, logprob, alternatives], ...]: (index, side) of the
    first token whose letters begin heads or tails ('He', 'T', ' Tails', ...) where a result is stated, judged from
    the text before it and that token only, never from which side it begins; None if there is no such token."""
    pre = []
    for k, (tok, _, _) in enumerate(tokens or []):
        m = PIECE.match(tok)
        side = piece_side(m.group(2)) if m else None
        if side is not None:
            before = "".join(pre) + m.group(1)
            if not re.search(r"[A-Za-z]['\u2019]?$", before) and answer_context(before):
                return k, side
        pre.append("\u25c6" if BYTES_TOKEN.fullmatch(tok) else tok)
    return None
