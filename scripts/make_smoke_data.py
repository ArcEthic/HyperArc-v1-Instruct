#!/usr/bin/env python3
"""Write a tiny arithmetic dataset to test the pipeline. Not for real training."""
import json
from pathlib import Path

target = Path(__file__).resolve().parents[1] / "data" / "smoke_train.jsonl"
target.parent.mkdir(exist_ok=True)
with target.open("w", encoding="utf-8") as handle:
    for i in range(20):
        for j in range(10):
            row = {"user": f"What is {i} plus {j}?", "assistant": f"{i} plus {j} is {i + j}."}
            handle.write(json.dumps(row) + "\n")
print(target)
