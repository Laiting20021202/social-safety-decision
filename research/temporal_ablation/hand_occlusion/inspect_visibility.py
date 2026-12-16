"""Count raw exposures independently of neural-network results."""

import json
import sys
from collections import Counter
from pathlib import Path

from visibility import measure


def inspect(sim):
    raw = Counter()
    examples = {}
    for line in (sim / "preview-exposures.jsonl").open():
        if "sim_elapsed_s" not in line:
            continue
        row = json.loads(line)
        hands = measure(sim, row)
        stage = tuple(h["category"] for h in hands)
        raw[stage] += 1
        examples.setdefault(
            stage,
            (
                round(row["sim_elapsed_s"], 3),
                [
                    (
                        h["chest_visible"],
                        h["wrist_visible"],
                        h["chest_fraction"],
                        h["wrist_fraction"],
                    )
                    for h in hands
                ],
            ),
        )
    print(
        sim.parent.parent.name if sim.parent.name == "evidence" else sim.parent.name,
        raw,
        flush=True,
    )
    for x in examples:
        if "both_blocked" in x:
            print("First", x, examples[x], flush=True)


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        inspect(Path(folder))
