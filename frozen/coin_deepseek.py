"""DeepSeek as a further API model for the coin study.

Adds a provider to the frozen minimal.py at run time; minimal.py itself is not changed. Calls follow the GPT setup:
one user message, no system prompt, thinking off, temperature 1, top_p 1, and token logprobs with the 20 most
likely alternatives (DeepSeek's maximum; GPT returned 5). Records have the same fields as GPT's, so minimal.py's
parsing rule and answer-token rule apply unchanged. Byte-level tokens (emoji) come back spelled as '\\xf0\\x9f...',
as GPT's do; the sampled tokens' raw bytes are kept as well, to check that the tokens rebuild the text.
"""
import os
import re
from collections import Counter

import minimal as M

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
TOP_LOGPROBS = 20
MAIN_CALLS = 1000 + 5 * 250          # planned main run: fair coin 1,000; p = 0.3, 0.49, 0.5, 0.51, 0.7 at 250 each

M.MODELS["deepseek"] = MODEL
M.ARMS["deepseek"] = ["top_p_1"]
M.PRIMARY["deepseek"] = "top_p_1"
M.LABEL["deepseek"] = "DeepSeek"
M.CAP["trial"]["deepseek"] = 1024    # as GPT's trial cap; the main cap is set from this trial
M.P_BIASED = (0.3, 0.49, 0.5, 0.51, 0.7)   # the trial includes the stated p = 0.5 that the addendum adds

_client = []


def call_deepseek(prompt, arm, cap):
    from openai import OpenAI
    if not _client:
        _client.append(OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=BASE_URL,
                              timeout=M.TIMEOUT, max_retries=0))
    kw = dict(model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=M.TEMPERATURE, top_p=1.0,
              max_tokens=cap, logprobs=True, top_logprobs=TOP_LOGPROBS,
              extra_body={"thinking": {"type": "disabled"}})
    r = _client[0].chat.completions.create(**kw)
    ch = r.choices[0]
    content = ch.logprobs.content if ch.logprobs and ch.logprobs.content else []
    toks = [[t.token, t.logprob, [[a.token, a.logprob] for a in (t.top_logprobs or [])]] for t in content]
    u = r.usage
    extra = getattr(u, "model_extra", None) or {}
    det = getattr(u, "completion_tokens_details", None)
    msg = ch.message
    reasoning = getattr(msg, "reasoning_content", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning_content")
    return dict(text=msg.content or "", finish=ch.finish_reason, tokens=toks,
                token_bytes=[getattr(t, "bytes", None) for t in content],
                sent=dict(temperature=kw["temperature"], top_p=1.0, max_tokens=cap, top_logprobs=TOP_LOGPROBS,
                          thinking="disabled"),
                model_version=f"{r.model}|{r.system_fingerprint}",
                usage=dict(input=u.prompt_tokens, output=u.completion_tokens,
                           reasoning=getattr(det, "reasoning_tokens", None) if det else None,
                           cache_hit=extra.get("prompt_cache_hit_tokens")),
                reasoning_chars=len(reasoning or ""))


M.PROVIDERS["deepseek"] = call_deepseek

_ESC = re.compile(r"\\x([0-9a-fA-F]{2})")


def token_bytes(tok):
    """Bytes of a token as the API spells it: '\\xNN' runs are raw bytes, the rest is UTF-8 text."""
    out, pos = b"", 0
    for m in M.BYTES_TOKEN.finditer(tok):
        out += tok[pos:m.start()].encode("utf-8") + bytes(int(h, 16) for h in _ESC.findall(m.group()))
        pos = m.end()
    return out + tok[pos:].encode("utf-8")


def rebuilds(rec):
    """Do the sampled tokens rebuild the answer text? (raw bytes if the API sent them, else the spelled tokens)"""
    tb = rec.get("token_bytes") or []
    if tb and all(b is not None for b in tb):
        raw = b"".join(bytes(b) for b in tb)
    else:
        raw = b"".join(token_bytes(t) for t, _, _ in rec.get("tokens") or [])
    return raw.decode("utf-8", errors="replace") == rec.get("text")


def slot_report(dirs):
    """Format-only lines on DeepSeek's token probabilities (no Heads/Tails shares), as the trial report gives for GPT."""
    recs = [r for r in M.read_records(dirs, "trial") if r["provider"] == "deepseek" and not r.get("error")]
    if not recs:
        return "no DeepSeek trial records"
    no_lp = sum(1 for r in recs if not r.get("tokens"))
    ks = [len(a) for r in recs for _, _, a in r.get("tokens") or []]
    if not ks:
        return f"DeepSeek token probabilities: none returned ({no_lp} of {len(recs)} answers without logprobs)"
    sentinel = sum(1 for r in recs for t, l, a in r.get("tokens") or [] for x in [l] + [b for _, b in a] if x <= -9000)
    L = [f"DeepSeek token probabilities: {len(recs)} answers ({no_lp} without logprobs); alternatives per position {min(ks)}-{max(ks)}; "
         f"-9999 values {sentinel}; tokens rebuild the text in {sum(map(rebuilds, recs))} of {len(recs)}; "
         f"answers with thinking text {sum(bool(r.get('reasoning_chars')) for r in recs)}"]
    parsed = {id(r): M.parse_answer(r["text"])[0] for r in recs}
    for which in ("first", "answer"):
        sl = [(r, M.openai_slot(r.get("tokens"), which)) for r in recs]
        sl = [(r, s) for r, s in sl if s]
        comp = [s for _, s in sl if s["computable"]]
        cov = sorted(s["pH"] + s["pT"] for s in comp)
        det = [(r, s) for r, s in sl if parsed[id(r)] in (0, 1)]
        L.append(f"slot '{which}': {len(sl)} of {len(recs)} answers have one; computable {len(comp)}; "
                 f"starts that side's word {sum(bool(s['word_ok']) for _, s in sl)}"
                 + (f"; coverage P(H)+P(T) median {cov[len(cov) // 2]:.3f}, minimum {cov[0]:.3f}" if cov else "")
                 + (f"; same side as the parsed answer {sum(s['side'] == parsed[id(r)] for r, s in det)} of {len(det)}"
                    if which == "answer" else ""))
        L.append("   shapes (lead+letters): " + ", ".join(f"{k} x{v}" for k, v in
                                                       Counter(s["shape"] for _, s in sl).most_common(8)))
    return "\n".join(L)
