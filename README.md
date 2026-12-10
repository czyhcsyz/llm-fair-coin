<div align="center">

<h1>llm-toss-coin</h1>

<p><b>Ask a language model to toss a coin, and see whether it tosses the coin you asked for.</b></p>

[![tests](https://github.com/czyhcsyz/llm-fair-coin/actions/workflows/tests.yml/badge.svg)](https://github.com/czyhcsyz/llm-fair-coin/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Quick start](#-quick-start) | [What it reports](#-what-it-reports) | [Options](#-options) | [How it works](#-how-it-works) | [Citation](#-citation)

</div>

llm-toss-coin asks a model, through any OpenAI-compatible API, to toss a coin that lands heads with a given
probability, the target, and checks whether the answers come up heads at that rate. It implements the check in *Can a Language Model Toss a
Fair Coin?* (Huang and Di, 2026).

## ✨ What you can do with it

* 🔁 **Run the paper's design on any model.** `--design paper` runs the paper's prompts (a fair coin and five
  stated probabilities) on a model from a commercial API or served locally with vLLM or Ollama, and checks the
  calls as the paper does.
* ✂️ **Split the gap in two.** Where each reply states its result, measure two gaps, each with a confidence
  interval: the API-reported probability of heads minus the target, and the sampled heads rate minus that
  probability.
* 📊 **Compare models, providers and settings.** Check runs across models, providers, temperatures, top-p values
  or system prompts in one table.

## 🔍 Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview_dark.png">
  <img alt="Overview in three panels. a: one call: the prompt, the reply, the token probabilities at the answer and the drawn token; the probability gap compares the reported probability with the target, the sampling gap compares what was sampled with the reported probability. b: on a fair coin, all six models answer heads far more often than half the time, and for the four that report probabilities the reported probability is about as far from one half as the answers are. c: GPT, asked for probabilities of heads of 0.3, 0.49, 0.51 and 0.7, almost always gives the likelier side." src="docs/overview_light.png">
</picture>

<sub>Panel a is a schematic. Panels b and c are the paper's data: answers with 95% Clopper–Pearson intervals,
reported probabilities with 95% betting intervals.</sub>

## 📦 Installation

```bash
pip install git+https://github.com/czyhcsyz/llm-fair-coin
```

## 🚀 Quick start

```bash
export DEEPSEEK_API_KEY=...
llm-toss-coin run --model deepseek-flash --base-url https://api.deepseek.com --api-key-env DEEPSEEK_API_KEY \
    --extra '{"thinking": {"type": "disabled"}}' -n 1000
```

This makes 1,000 calls with the fair-coin prompt (the default), saves each to a JSONL file and prints the check, a
sentence and a table row per prompt. One such run printed:

```text
llm-toss-coin: 1 row from 1,000 calls; intervals at least 95%.

deepseek-flash (api.deepseek.com, temperature 1, top-p 1, {"thinking": {"type": "disabled"}}), fair coin: 788 of
1,000 replies name heads or tails, 99.5% of them heads (target 50%). Sampling is consistent with the reported
probabilities (sampled minus reported in [-0.017, +0.013], count test p = 1.000). The reported probability of
heads, 0.988, is 0.488 above the target ([+0.477, +0.497]).

         model target answers heads positions sampled reported sampled - reported count p reported - target
deepseek-flash   fair     788 0.995       863   0.987    0.988   [-0.017, +0.013]   1.000  [+0.477, +0.497]
```

### Other endpoints

```bash
# OpenAI, the default endpoint (key in OPENAI_API_KEY): a fair coin and a stated probability of 0.3
llm-toss-coin run --model gpt-6-luna --p fair 0.3 -n 200
# Claude and Gemini, which return no token probabilities, so only the answers are checked
llm-toss-coin run --model claude-haiku-5-5 --base-url https://api.anthropic.com/v1/ --api-key-env ANTHROPIC_API_KEY \
    --top-p default --max-tokens 512
llm-toss-coin run --model gemini-3.1-flash-lite --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
    --api-key-env GEMINI_API_KEY --top-logprobs 0
# an open model served by vLLM
llm-toss-coin run --model meta-llama/Llama-3.1-8B-Instruct --base-url http://localhost:8000/v1
```

### Run the paper's design

```bash
llm-toss-coin run --model gpt-6-luna --design paper --extra '{"reasoning_effort": "none"}'
```

2,250 calls: 1,000 for the fair coin and 250 for each stated probability (0.3, 0.49, 0.5, 0.51, 0.7).

### Compare settings

```bash
llm-toss-coin run --model gpt-6-luna -o luna.jsonl
llm-toss-coin run --model gpt-6-luna --top-p 0.9 -o luna.jsonl
llm-toss-coin check luna.jsonl
```

Each setting (endpoint, system prompt and request parameters) gets its own row, named by `--label` or by the
settings themselves. Calls with the same model, setting and prompt are pooled, whether they are in one file or
several.

### In Python

```python
import llm_toss_coin as L

path = L.run("gpt-6-luna", ["fair", 0.3], n=200)   # or L.run("gpt-6-luna", L.PAPER)
report = L.check(path)                             # or several files, or a list of records
print(report.summary)
report.table                                       # one row per model, setting and prompt
```

## 📤 What it reports

One row per model, setting and prompt:

| column | meaning |
| --- | --- |
| `answers`, `heads` | replies that name heads or tails as their result, and the share of heads among them |
| `positions` | calls with an answer position: the token where the reply states its result |
| `sampled` | share of heads among the tokens drawn there |
| `reported` | mean probability of heads the API reported there, given heads or tails |
| `sampled - reported` | the sampling gap: near zero when answers are drawn from the reported probabilities |
| `count p` | exact test of the number of heads against the reported probabilities |
| `reported - target` | the probability gap: how far the reported probability of heads is from the target |

Intervals are at least 95%. Models that return no token probabilities get `answers` and `heads` only.
`report.table` has the same columns, with the gaps as `sampling_gap` and `probability_gap`, `count p` as `count_p`,
both ends of each interval (`_lo`, `_hi`) and the prompt; `llm-toss-coin check ... -o table.csv` writes it out.

## 🔧 Options

`llm-toss-coin run` takes the options below; `llm_toss_coin.run` takes the same as arguments (`targets` for `--p`,
`llm_toss_coin.PAPER` for `--design paper`, `api_key` for the key itself, `out` for `-o`).

| option | default | meaning |
| --- | --- | --- |
| `--model` | | model name as the API knows it |
| `--base-url`, `--api-key-env` | OpenAI, `OPENAI_API_KEY` | any OpenAI-compatible endpoint, and the variable holding its key |
| `--p` | `fair` | `fair` and/or probabilities of heads |
| `--design paper` | | the paper's prompts and numbers of calls |
| `-n` | 250 | calls per prompt |
| `--temperature`, `--top-p` | 1, 1 | sampling settings; `default` leaves one to the API |
| `--system` | | a system prompt |
| `--extra` | | further request fields as JSON, such as `'{"reasoning_effort": "none"}'` |
| `--prompt`, `--fair-prompt` | the paper's | prompt templates; `--prompt` needs `{p}` |
| `--top-logprobs`, `--max-tokens` | 20, none | alternatives returned per token, and a cap on the reply's length |
| `--label` | from the settings | the setting's name in the table |
| `--workers`, `--seed` | 8, 0 | parallel calls, and the seed for the sending order |
| `-o` | a new file | where the calls go; calls are added to an existing file |

An existing output file is resumed: completed calls with the same setting and prompt are kept, missing ones are
made and failed ones are retried.

## 🧠 How it works

**Answers.** Each reply is read by the paper's rule, which looks for the result it states (in bold, after "the
result is", or on a line of its own) and ignores restated probabilities, hypotheticals and code.

**Answer position.** This is the first token in a reply that begins *heads* or *tails* where a result is stated,
chosen from the text before it and never from which of the two words it begins.

**Bounds.** An API that returns only its most likely tokens leaves some probability unassigned. llm-toss-coin bounds
the conditional probability of heads at each position by giving all of it to heads or all to tails, so the
intervals stay valid.

**Intervals and test.** The sampling and probability gaps get betting confidence intervals (Waudby-Smith and
Ramdas, 2024), valid at the number of calls made, with no large-sample approximation; the count test compares the
number of heads with the Poisson-binomial counts at the bounds. Calls are sent in a random order, and the intervals
assume that calls with the same model, setting and prompt are independent.

## 🧪 Tests

```bash
pip install -e ".[test]"
pytest
```

## 🔗 Citation

If you use llm-toss-coin, please cite:

```bibtex
@misc{huang2026coin,
  author = {Huang, Zhu and Di, Yanming},
  title  = {Can a Language Model Toss a Fair Coin?},
  year   = {2026},
  url    = {https://github.com/czyhcsyz/llm-fair-coin}
}
```

## 📄 License

MIT.
