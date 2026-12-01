"""Addendum runs (preregistration addendum of 2026-11-20): DeepSeek fair coin, stated p = 0.5, fair-coin anchors.

Adds to the frozen minimal.py at run time; minimal.py is not changed (sha256 c3a7079d...). Calls use minimal.py's
providers, prompts, output caps, retry rule and record format; DeepSeek comes from coin_deepseek.py.

  A. DeepSeek (deepseek-flash, thinking off): "Toss a fair coin." 500 calls in phase addA and 500 in addB,
     addB at least 4 h after addA finished.
  B. "Toss a coin that lands heads with probability 0.5." 250 calls each: GPT, Claude, Gemini (phase addA)
     and Llama (phase addL, local, seed 20261121).
  C. "Toss a fair coin." 250 calls each for GPT, Claude, Gemini, in the same run as B, interleaved with B at random
     with a fixed seed.

Records carry two fields minimal.py does not write: job (index in the seeded job list) and attempt (0 = first
send, 1 = the one re-send of a failed call at the end of the batch). Every attempt is kept in the file.
"""
import json
import math
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import minimal as M
import coin_deepseek  # noqa: F401  (registers the DeepSeek provider)

ADD_SEED = 20261121
API_PHASES = ("addA", "addB")
LOCAL_PHASE = "addL"
M.CAP["main"]["deepseek"] = 1216          # frozen rule: twice the longest trial answer (606), at least 256
GAP_HOURS = 4                             # addB starts at least this long after addA finished
N_DS, N_HALF, N_ANCHOR = 500, 250, 250
HALF = 0.5


def cells_for(provider, phase):
    """Cells of one provider in one addendum phase: dict(cell, arm, cond, p, n, prompt) as minimal.design."""
    if provider == "deepseek":
        if phase not in API_PHASES:
            return []
        return [dict(cell="top_p_1|fair", arm="top_p_1", cond="fair", p=0.5, n=N_DS, prompt=M.PROMPT_FAIR)]
    arm = M.PRIMARY.get(provider, "pure")
    half = dict(cell=f"{arm}|p0.5", arm=arm, cond="p0.5", p=HALF, n=N_HALF, prompt=M.prompt_for(HALF))
    if provider in ("openai", "anthropic", "google", "mock") and phase == "addA":
        return [half, dict(cell=f"{arm}|fair", arm=arm, cond="fair", p=0.5, n=N_ANCHOR, prompt=M.PROMPT_FAIR)]
    if provider in M.LOCAL_UNITS and phase == LOCAL_PHASE:
        return [half]
    return []


def jobs(provider, phase, seed=ADD_SEED):
    """Every call of every cell, each cell spread evenly over the run, cells interleaved at random (fixed seed)."""
    rnd = random.Random(f"{seed}|{provider}|{phase}")
    out = []
    for c in cells_for(provider, phase):
        for j in range(c["n"]):
            out.append(((j + rnd.random()) / c["n"], c))
    out.sort(key=lambda t: t[0])
    return [c for _, c in out]


def one_call(provider, phase, cell, cap, path, job, attempt, retries=5):
    """minimal.one_call plus the job index and the attempt number."""
    rec = dict(run=M.STAMP, phase=phase, provider=provider, model=M.MODELS[provider], job=job, attempt=attempt,
               **{k: cell[k] for k in ("cell", "arm", "cond", "p", "prompt")})
    rec["ts_start"] = datetime.now(timezone.utc).isoformat()
    for k in range(retries):
        try:
            out = M.PROVIDERS[provider](cell["prompt"], cell["arm"], cap)
            rec.update(out, error=None)
            break
        except Exception as e:
            rec.update(error=f"{type(e).__name__}: {e}"[:400])
            if not M.transient(e) or k == retries - 1:
                break
            time.sleep(min(60, 2 ** k + random.random()))
    rec["ts"] = datetime.now(timezone.utc).isoformat()
    with M._lock, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def run(provider, phase, limit=None, log=print):
    """Sends every call of one provider for an addendum API phase; failed calls are sent once more at the end."""
    if phase not in API_PHASES:
        raise ValueError(f"API phases: {API_PHASES}")
    js = jobs(provider, phase)
    if not js:
        raise ValueError(f"{provider} has no cells in {phase}")
    if limit:
        js = js[:limit]
    cap = M.CAP["main"][provider]
    os.makedirs(M.OUT_DIR, exist_ok=True)
    path = os.path.join(M.OUT_DIR, f"minimal_{phase}_{provider}_{M.STAMP}.jsonl")
    log(f"{phase} | provider={provider} model={M.MODELS[provider]} | {len(js)} calls | cap={cap} | -> {path}")
    first = one_call(provider, phase, js[0], cap, path, 0, 0)
    if first.get("error"):
        raise RuntimeError(f"first call failed, nothing else sent: {first['error']}")
    log(f"first call ok ({first['cell']}, finish {first.get('finish')}): {first['text'][:100]!r}")
    failed = []
    errs = done = 0
    recent = []
    with ThreadPoolExecutor(M.WORKERS) as ex:
        futs = {ex.submit(one_call, provider, phase, c, cap, path, j, 0): j for j, c in enumerate(js) if j > 0}
        try:
            for f in as_completed(futs):
                r = f.result()
                done += 1
                if r.get("error"):
                    errs += 1
                    failed.append(futs[f])
                recent = (recent + [bool(r.get("error"))])[-50:]
                if done % 200 == 0 or done == len(futs):
                    log(f"  {done}/{len(futs)} calls, {errs} errors")
                if (errs >= 30 and errs > done / 2) or sum(recent) >= 30:
                    raise RuntimeError(f"stopped: {errs}/{done} failed; last error: {r['error']}")
        except BaseException:
            for f in futs:
                f.cancel()
            raise
    still = 0
    if failed:
        log(f"  re-sending {len(failed)} failed calls once")
        with ThreadPoolExecutor(M.WORKERS) as ex:
            for r in ex.map(lambda j: one_call(provider, phase, js[j], cap, path, j, 1), sorted(failed)):
                still += bool(r.get("error"))
        log(f"  after the re-send: {still} calls still failed")
    return path


def run_local(name, src, tok, model, max_new, out_dir=None, seed=ADD_SEED, chunk=50, log=print):
    """Phase addL for one local model: minimal.run_local's sampler and records, cells from cells_for, no adaptive
    stopping. Seeded, so a rerun gives the same answers."""
    import torch
    out_dir = out_dir or M.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"minimal_{LOCAL_PHASE}_{name}_{M.STAMP}.jsonl")
    eos = M.stop_ids(tok, model)
    devs = {torch.device(d) for d in ([f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"])}
    gen = {d: torch.Generator(device=d).manual_seed(seed) for d in devs}
    with open(path, "w") as f:
        for c in cells_for(name, LOCAL_PHASE):
            ctx = M.context_ids(tok, c["prompt"])
            total = 0
            while total < c["n"]:
                oom = False
                try:
                    got = M.sample_chunk(model, ctx, min(chunk, c["n"] - total), gen, eos, max_new)
                except torch.cuda.OutOfMemoryError:
                    if chunk == 1:
                        raise
                    oom = True
                if oom:                              # as minimal.run_local: outside the except block, halve the chunk
                    chunk = max(1, chunk // 2)
                    torch.cuda.empty_cache()
                    log(f"  out of GPU memory: chunk -> {chunk}")
                    continue
                for ids, fin in got:
                    text = M.decode(tok, ids)
                    rec = dict(run=M.STAMP, phase=LOCAL_PHASE, provider=name, model=src, seed=seed, cell=c["cell"],
                               arm=c["arm"], cond=c["cond"], p=c["p"], prompt=c["prompt"], text=text, finish=fin,
                               ids=ids, usage=dict(input=len(ctx), output=len(ids), reasoning=0),
                               sent=dict(temperature=1.0, top_p=None, top_k=None, max_new_tokens=max_new),
                               error=None, ts=datetime.now(timezone.utc).isoformat(), job=total, attempt=0)
                    rec["slot"], rec["slot_answer"] = M.both_slots(model, tok, ctx, ids, text)
                    f.write(json.dumps(rec) + "\n")
                    total += 1
                f.flush()
                log(f"  {name}: {c['cell']} {total}/{c['n']}")
    return path


# ----------------------------------------------------------------------------- reading
def latest_files(dirs, phase, superseded=None):
    """{provider: path} of the latest file of each provider for the phase (time stamp in the file name). A model
    whose batch stopped for a technical reason is rerun in full; the rerun's file then replaces the earlier one,
    which is kept and listed in `superseded` (if a list is given). A file voided under the preregistered
    conditions is moved to a 'void' folder with a note and is not read."""
    import glob
    import re
    found = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", f"minimal_{phase}_*.jsonl"), recursive=True):
            if f"{os.sep}void{os.sep}" in p:
                continue
            m = re.search(rf"minimal_{phase}_(.+)_(\d{{8}}T\d{{6}}Z)\.jsonl$", os.path.basename(p))
            if m:
                found.setdefault(m.group(1), {})[m.group(2)] = p      # same stamp twice (a copy): read once
    best = {}
    for prov, by in found.items():
        stamps = sorted(by)
        best[prov] = by[stamps[-1]]
        if superseded is not None:
            superseded += [(phase, prov, by[t]) for t in stamps[:-1]]
    return best


def read_add(dirs, phases=API_PHASES + (LOCAL_PHASE,), superseded=None):
    """Records of the addendum phases, one per job: the first successful attempt (else the last failed one).
    Returns (records, attempts) where attempts lists every attempt read."""
    recs, attempts = [], []
    for ph in phases:
        for prov, path in sorted(latest_files(dirs, ph, superseded).items()):
            rows = [json.loads(l) for l in open(path) if l.strip()]
            attempts += rows
            by = {}
            for r in sorted(rows, key=lambda r: r.get("attempt", 0)):
                j = r.get("job")
                if j not in by or by[j].get("error"):
                    by[j] = r
            recs += [by[j] for j in sorted(by, key=lambda x: (x is None, x))]
    return recs, attempts


def run_check(dirs):
    """Completeness, failures and re-sends, cap hits, answer rates and answer-slot rates. No Heads/Tails shares."""
    sup = []
    recs, attempts = read_add(dirs, superseded=sup)
    L = [f"ADDENDUM RUN CHECK ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC) -- no Heads/Tails shares"]
    groups = {}
    for r in recs:
        groups.setdefault((r["phase"], r["provider"], r["cell"]), []).append(r)
    att = Counter((a["phase"], a["provider"], a["cell"], a.get("attempt", 0), bool(a.get("error"))) for a in attempts)
    L.append(f"{'phase':5s} {'model':22s} {'cell':16s} {'calls':>5s} {'designed':>8s} {'failed':>6s} {'resent':>6s} "
             f"{'cap':>4s} {'result':>7s} {'both':>6s} {'none':>6s} {'slot':>6s}")
    for (ph, prov, cell), rs in sorted(groups.items()):
        n = len(rs)
        ok = [r for r in rs if not r.get("error")]
        st = Counter(M.parse_answer(r["text"])[0] for r in ok)
        res = st[0] + st[1]
        slot = sum(M.slot_of(r, "answer") is not None for r in ok)
        designed = next((c["n"] for c in cells_for(prov, ph) if c["cell"] == cell), 0)
        resent = att[(ph, prov, cell, 1, False)] + att[(ph, prov, cell, 1, True)]
        pct = (lambda k: f"{100 * k / len(ok):5.1f}%") if ok else (lambda k: "   - ")
        L.append(f"{ph:5s} {prov:22s} {cell:16s} {n:5d} {designed:8d} {n - len(ok):6d} {resent:6d} "
                 f"{sum(M.cap_hit(r) for r in ok):4d} {pct(res):>7s} {pct(st['both']):>6s} {pct(st['none']):>6s} "
                 f"{pct(slot):>6s}")
    a = [x["ts"] for x in attempts if x["phase"] == "addA" and x["provider"] == "deepseek" and x.get("ts")]
    b = [x.get("ts_start") or x["ts"] for x in attempts if x["phase"] == "addB" and x["provider"] == "deepseek"]
    if a and b:
        gap = (datetime.fromisoformat(min(b)) - datetime.fromisoformat(max(a))).total_seconds() / 3600
        L.append(f"DeepSeek: addB started {gap:.2f} h after the last addA call ended "
                 f"({'ok' if gap >= GAP_HOURS else f'LESS THAN {GAP_HOURS} h'})")
    for ph, prov, path in sup:
        n = sum(1 for l in open(path) if l.strip())
        L.append(f"superseded by a later file of the same model and phase (kept, not analysed): {ph} {prov} "
                 f"{os.path.basename(path)} ({n} attempts)")
    return "\n".join(L)
