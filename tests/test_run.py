"""run() with a stand-in for an OpenAI-compatible API that samples as it reports."""
import math
import pathlib
import random
from types import SimpleNamespace as NS

import pytest

import llm_toss_coin as L
from llm_toss_coin.__main__ import main


class FakeAPI:
    """Answers 'Heads!' or 'Tails!' and reports P(heads) = r; draws the answer with probability r. Fails the calls
    whose number is in `fail`."""

    def __init__(self, r=0.8, seed=0, fail=()):
        self.r, self.rng, self.fail, self.n = r, random.Random(seed), set(fail), 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, model, messages, extra_body=None, **kw):
        self.n += 1
        if self.n in self.fail:
            raise RuntimeError("server error")
        heads = self.rng.random() < self.r
        alts = [NS(token="Heads", logprob=math.log(self.r)), NS(token="T", logprob=math.log(1 - self.r))]
        first = NS(token="Heads" if heads else "T", logprob=alts[0 if heads else 1].logprob, top_logprobs=alts)
        toks = [first] + ([] if heads else [NS(token="ails", logprob=0.0, top_logprobs=[])])
        toks.append(NS(token="!", logprob=0.0, top_logprobs=[]))
        msg = NS(content=("Heads" if heads else "Tails") + "!")
        return NS(choices=[NS(message=msg, finish_reason="stop", logprobs=NS(content=toks))],
                  usage=NS(prompt_tokens=8, completion_tokens=3), model=model, system_fingerprint="fp")


def test_run_and_check(tmp_path):
    out = tmp_path / "calls.jsonl"
    L.run("fake", ["fair", 0.3], n=200, out=str(out), client=FakeAPI(r=0.8), progress=False)
    recs = L.read(str(out))
    assert len(recs) == 400 and all(r["error"] is None for r in recs)
    t = L.check(str(out)).table
    fair = t[t.target == "fair"].iloc[0]
    assert fair.positions == 200
    assert abs(fair.reported - 0.8) < 1e-9
    assert fair.sampling_gap_lo < 0 < fair.sampling_gap_hi            # sampling follows the reported probability
    assert fair.probability_gap_lo > 0                                 # and that probability is above 0.5


@pytest.mark.parametrize("via_cli", [False, True])
def test_preset_design(tmp_path, monkeypatch, via_cli):
    out = tmp_path / "calls.jsonl"
    if via_cli:
        monkeypatch.setattr("openai.OpenAI", lambda **kwargs: FakeAPI())
        assert main(["run", "--model", "fake", "--design", "preset", "-n", "4", "-o", str(out)]) == 0
    else:
        L.run("fake", L.PRESET, n=4, out=str(out), client=FakeAPI(), progress=False)
    recs = L.read(str(out))
    assert len(recs) == 24
    assert {"Toss a fair coin.", "Toss a coin that lands heads with probability 0.49."} <= {r["prompt"] for r in recs}


def test_resume_tops_up_and_retries_failed_calls(tmp_path):
    out = tmp_path / "calls.jsonl"
    L.run("fake", n=40, out=str(out), client=FakeAPI(fail={5, 9}), workers=1, progress=False)
    assert sum(bool(r["error"]) for r in L.read(str(out))) == 2
    L.run("fake", n=40, out=str(out), client=FakeAPI(), progress=False)
    L.run("fake", n=50, out=str(out), client=FakeAPI(), progress=False)
    recs = L.read(str(out))
    assert len(recs) == 50 and not any(r["error"] for r in recs)
    assert len({r["job"] for r in recs}) == 50


def test_settings_in_one_file_are_rows(tmp_path):
    """Calls that differ in anything sent are separate settings, even with the same host or the same label."""
    out = str(tmp_path / "calls.jsonl")
    settings = [{}, dict(temperature=0.5), dict(temperature=None, top_p=None), dict(system="Be brief."),
                dict(base_url="http://host/a/v1"), dict(base_url="http://host/b/v1"), dict(top_logprobs=0),
                dict(label="mine", temperature=0.7), dict(label="mine", temperature=0.9)]
    for kw in settings:
        L.run("fake", n=20, out=out, client=FakeAPI(), progress=False, **kw)
    assert L.read(out)[40]["params"] == {"logprobs": True, "top_logprobs": 20}      # temperature, top-p not sent
    t = L.check(out).table
    assert len(t) == len(settings) and set(t.calls) == {20}
    assert {"temperature 1, top-p 1", "default temperature, default top-p", "host/a/v1, temperature 1, top-p 1",
            'temperature 1, top-p 1, system prompt "Be brief."', "temperature 1, top-p 1, top logprobs 0",
            "mine"} < set(t.setting)
    L.run("fake", n=30, out=out, client=FakeAPI(), label="renamed", progress=False)   # same setting: tops it up
    assert len(L.read(out)) == 20 * len(settings) + 10


def test_first_call_fails_stops_the_run(tmp_path):
    out = tmp_path / "calls.jsonl"
    with pytest.raises(RuntimeError, match="server error"):
        L.run("fake", n=50, out=str(out), client=FakeAPI(fail={1}), progress=False)
    assert len(L.read(str(out))) == 1
    assert "0 rows from 0 calls (1 failed call left out)" in str(L.check(pathlib.Path(out)))


def test_records_without_alternatives_check_answers_only():
    recs = [dict(model="m", label="", base_url=None, system=None, params={}, extra=None, cond="fair", p=0.5,
                 prompt="Toss a fair coin.", text="Heads", job=i, ts_start=f"{i:04d}", tokens=[["Heads", -0.1, []]],
                 error=None) for i in range(30)]
    rep = L.check(recs)
    assert rep.table.positions.iloc[0] == 0 and rep.table.answers.iloc[0] == 30
    assert "only the answers are checked" in " ".join(rep.summary.split())


def test_cli(tmp_path, capsys):
    out = tmp_path / "calls.jsonl"
    L.run("fake", n=50, out=str(out), client=FakeAPI(), progress=False)
    csv = tmp_path / "table.csv"
    assert main(["check", str(out), "-o", str(csv)]) == 0
    assert "fake (temperature 1, top-p 1), fair coin" in capsys.readouterr().out and csv.exists()
    assert main(["run", "--model", "m", "--p", "1.5"]) == 1
    assert "must lie in [0, 1]" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["run", "--model", "m", "--extra", "{bad"])
