"""Reading call records: JSONL files, one call per line, as written by run()."""
import glob
import json
import os


def read(paths):
    """Records from one or more JSONL files (paths, directories or glob patterns), in file order."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files = []
    for p in map(os.fspath, paths):
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.jsonl")))
        elif any(c in p for c in "*?["):
            files += sorted(glob.glob(p))
        else:
            files.append(p)
    out = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return out


def setting_key(r):
    """What makes calls one setting: the model, the endpoint, the system prompt and every request parameter."""
    return (r["model"], r["base_url"], r["system"], json.dumps(r["params"], sort_keys=True),
            json.dumps(r["extra"], sort_keys=True))
