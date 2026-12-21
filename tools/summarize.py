"""Print mean +- std of test accuracy / macro-F1 over seeds for every setting under a directory.

python tools/summarize.py runs/main
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main(root: str):
    groups = defaultdict(list)
    for path in sorted(Path(root).rglob("summary.json")):
        s = json.loads(path.read_text())
        groups[path.parent.parent.relative_to(root)].append(s["test"])
    print(f"{'setting':40s} {'n':>2s} {'acc':>14s} {'mF1':>14s}")
    for name, tests in groups.items():
        cells = []
        for key in ("acc", "mF1"):
            vals = [100 * t[key] for t in tests]
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{statistics.mean(vals):6.2f} +- {std:4.2f}")
        print(f"{str(name):40s} {len(tests):2d} {cells[0]:>14s} {cells[1]:>14s}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
