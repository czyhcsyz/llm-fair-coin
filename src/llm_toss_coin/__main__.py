"""Command line: llm-toss-coin run ... | llm-toss-coin check FILE ..."""
import argparse
import json
import os
import sys

from . import __version__
from .check import check
from .prompts import FAIR, PAPER, STATED
from .run import run


def target(v):
    return "fair" if v.lower() == "fair" else float(v)


def number(v):
    return None if v == "default" else float(v)


def _json(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"not valid JSON ({e.msg})") from None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="llm-toss-coin", description="Does a language model toss the coin you ask for?")
    ap.add_argument("--version", action="version", version=f"llm-toss-coin {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="toss the coin with a model, save every call, then check them")
    r.add_argument("--model", required=True, help="model name as the API knows it")
    r.add_argument("--base-url", help="any OpenAI-compatible endpoint (default: OpenAI)")
    r.add_argument("--api-key-env", default="OPENAI_API_KEY",
                   help="environment variable holding the API key (default: OPENAI_API_KEY)")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--design", choices=["paper"], help="the paper's prompts and numbers of calls")
    g.add_argument("--p", nargs="+", type=target, default=["fair"], metavar="P",
                   help="'fair' and/or probabilities of heads (default: fair)")
    r.add_argument("-n", type=int, help="calls per prompt (default: 250; with --design paper, the paper's numbers)")
    r.add_argument("--label", help="name of this setting in the table (default: made from the settings)")
    r.add_argument("--temperature", type=number, default=1.0, help="a number, or 'default' for the API's (default: 1)")
    r.add_argument("--top-p", type=number, default=1.0, help="a number, or 'default' for the API's (default: 1)")
    r.add_argument("--top-logprobs", type=int, default=20,
                   help="alternatives returned per token, 0 for none (default: 20)")
    r.add_argument("--max-tokens", type=int, help="cap on each reply's length (default: none)")
    r.add_argument("--system", help="a system prompt")
    r.add_argument("--extra", type=_json, metavar="JSON",
                   help='further request fields, e.g. \'{"reasoning_effort": "none"}\'')
    r.add_argument("--prompt", default=STATED, help="prompt for a stated probability, with {p} (default: the paper's)")
    r.add_argument("--fair-prompt", default=FAIR, help="prompt for the fair coin (default: the paper's)")
    r.add_argument("--workers", type=int, default=8, help="calls in parallel (default: 8)")
    r.add_argument("--seed", type=int, default=0, help="seed for the sending order (default: 0)")
    r.add_argument("-o", "--out", help="JSONL file for the calls; calls are added to an existing file "
                   "(default: a new file)")

    c = sub.add_parser("check", help="check saved calls")
    c.add_argument("files", nargs="+", help="JSONL files, directories or glob patterns")
    c.add_argument("-o", "--out", help="also write the table as CSV")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            path = run(a.model, PAPER if a.design else a.p, a.n, base_url=a.base_url,
                       api_key=os.environ.get(a.api_key_env), label=a.label, temperature=a.temperature,
                       top_p=a.top_p, top_logprobs=a.top_logprobs, max_tokens=a.max_tokens, system=a.system,
                       extra=a.extra, prompt=a.prompt, fair_prompt=a.fair_prompt, workers=a.workers, seed=a.seed,
                       out=a.out)
            files = [path]
        else:
            files = a.files
        rep = check(files)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"llm-toss-coin: error: {e}", file=sys.stderr)
        return 1
    print(rep)
    if a.cmd == "check" and a.out:
        rep.table.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
