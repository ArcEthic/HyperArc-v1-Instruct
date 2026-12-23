#!/usr/bin/env python3
"""Quick preview of a JSONL dataset. The trainer runs stricter audits of its own."""
import json
import sys

PROMPT_KEYS = ("user", "prompt", "instruction", "input")
ANSWER_KEYS = ("response", "assistant", "output", "completion")


def check(path):
    good = bad = 0
    with open(path, encoding="utf-8-sig") as handle:
        for line in filter(str.strip, handle):
            try:
                row = json.loads(line)
                valid = any(row.get(k) for k in PROMPT_KEYS) and any(row.get(k) for k in ANSWER_KEYS)
            except (ValueError, AttributeError):
                valid = False
            good += bool(valid)
            bad += not valid
    return good, bad


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: validate_data.py FILE.jsonl")
    good, bad = check(sys.argv[1])
    print(f"{good} usable rows, {bad} rows needing repair or skipped")
    raise SystemExit(0 if good else 1)
