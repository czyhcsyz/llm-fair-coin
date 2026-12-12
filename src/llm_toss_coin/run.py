"""Calling a model through any OpenAI-compatible chat API, with token probabilities, and saving each call."""
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from .prompts import FAIR, STATED, prompt_for, target_of
from .records import read, setting_key


def _now():
    return datetime.now(timezone.utc).isoformat()


def _default_label(base_url, temperature, top_p, top_logprobs, max_tokens, system, extra):
    """The setting's name in the table when no label is given."""
    parts = [re.sub(r"^\w+://", "", base_url).rstrip("/")] if base_url else []
    parts += [f"temperature {temperature:g}" if temperature is not None else "default temperature",
              f"top-p {top_p:g}" if top_p is not None else "default top-p"]
    if top_logprobs != 20:
        parts.append(f"top logprobs {top_logprobs or 0}")
    if max_tokens:
        parts.append(f"max tokens {max_tokens}")
    if system:
        parts.append(f"system prompt {json.dumps(system, ensure_ascii=False)}")
    if extra:
        parts.append(json.dumps(extra, sort_keys=True))
    return ", ".join(parts)


def run(model, targets="fair", n=None, *, base_url=None, api_key=None, label=None, temperature=1.0, top_p=1.0,
        top_logprobs=20, max_tokens=None, system=None, extra=None, prompt=STATED, fair_prompt=FAIR, workers=8,
        seed=0, out=None, client=None, progress=True):
    """Toss the coin with a model and save every call to a JSONL file; returns the file's path.

    targets: 'fair', a probability of heads, a list of these, or a dict giving the number of calls for each
    (llm_toss_coin.PRESET is the preset experiment). n: calls per prompt (default 250, or the dict's numbers). Calls are
    sent in a random order (seed). temperature or top_p None leaves it to the API. label names the setting in the
    table. If `out` exists, the new calls are added to it: calls it already holds with the same model, endpoint,
    system prompt, request parameters and prompt count towards n, and calls that failed are made again."""
    if not isinstance(targets, dict):
        targets = dict.fromkeys([targets] if isinstance(targets, (str, int, float)) else targets, 250)
    label = label or _default_label(base_url, temperature, top_p, top_logprobs, max_tokens, system, extra)
    params = {k: v for k, v in dict(temperature=temperature, top_p=top_p, max_tokens=max_tokens).items()
              if v is not None}
    if top_logprobs:
        params.update(logprobs=True, top_logprobs=top_logprobs)
    if out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = f"llm-toss-coin_{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}_{stamp}.jsonl"

    saved = read(out) if os.path.exists(out) else []
    if any(r["error"] for r in saved):                                 # drop failed calls; they are made again
        saved = [r for r in saved if not r["error"]]
        with open(out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in saved)
    base = dict(model=model, label=label, base_url=base_url, system=system, params=params, extra=extra)
    have = Counter(r["prompt"] for r in saved if setting_key(r) == setting_key(base))
    jobs = []
    for t, k in targets.items():
        cond, p = target_of(t)
        text = prompt_for(t, prompt, fair_prompt)
        jobs += [dict(cond=cond, p=p, prompt=text) for _ in range((n or k) - have[text])]
    random.Random(seed).shuffle(jobs)
    start = max((r["job"] for r in saved), default=-1) + 1
    for i, j in enumerate(jobs):
        j["job"] = start + i

    if client is None:
        from openai import OpenAI
        client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY") or "none",
                        timeout=120, max_retries=5)
    system_msg = [{"role": "system", "content": system}] if system else []
    lock, t0, done = threading.Lock(), time.time(), 0

    def one(j):
        nonlocal done
        rec = dict(base, **j, ts_start=_now())
        try:
            messages = system_msg + [{"role": "user", "content": j["prompt"]}]
            r = client.chat.completions.create(model=model, messages=messages, extra_body=extra, **params)
            ch = r.choices[0]
            content = getattr(ch.logprobs, "content", None) or []
            tokens = [[t.token, t.logprob, [[a.token, a.logprob] for a in t.top_logprobs or []]] for t in content]
            rec.update(text=ch.message.content or "", finish=ch.finish_reason, tokens=tokens or None,
                       model_version=r.model, fingerprint=r.system_fingerprint,
                       usage=dict(input=r.usage.prompt_tokens, output=r.usage.completion_tokens) if r.usage else None,
                       error=None)
        except Exception as e:                                       # noqa: BLE001
            rec.update(text=None, tokens=None, error=f"{type(e).__name__}: {e}"[:500])
        rec["ts"] = _now()
        with lock:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            if progress and (done % 50 == 0 or done == len(jobs)):
                print(f"llm-toss-coin: {done:,}/{len(jobs):,} calls ({time.time() - t0:.0f} s)", file=sys.stderr,
                      flush=True)
        return rec

    if progress:
        print(f"llm-toss-coin: {len(jobs):,} calls to {model}, writing to {out}", file=sys.stderr, flush=True)
    if jobs:
        first = one(jobs[0])                    # one call first, so a wrong key, model or parameter stops the run here
        if first["error"]:
            raise RuntimeError(f"the first call failed, so the run stopped: {first['error']}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, jobs[1:]))
    return out
